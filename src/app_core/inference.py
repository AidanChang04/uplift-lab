"""Unified single- and multi-model uplift scoring service with output integrity checks."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Union

import numpy as np
import pandas as pd

from .config import CUSTOMER_ID_COL, MODEL_SPECS, OperatingMode, resolve_model_id
from .preprocessing import prepare_canonical_dataframe
from .registry import ModelRegistry, PredictionResult
from .validation import ValidatedDataset, ValidationReport, validate_dataset


class PredictionIntegrityError(RuntimeError):
    """Raised when a model produces malformed, non-finite, or out-of-bounds outputs."""


@dataclass
class MultiModelScoredBatch:
    """Standardised batch-scoring output for one or more frozen Checkpoint 10 models."""

    validated_dataset: ValidatedDataset
    validation_report: ValidationReport
    results: Dict[str, PredictionResult]
    predictions_df: pd.DataFrame
    inference_seconds: Dict[str, float]


def _validate_prediction_result(res: PredictionResult, expected_n: int) -> None:
    if not isinstance(res.uplift, np.ndarray) or res.uplift.ndim != 1 or len(res.uplift) != expected_n:
        shape_desc = getattr(res.uplift, "shape", type(res.uplift).__name__)
        raise PredictionIntegrityError(
            f"Model '{res.model_id}' produced shape {shape_desc}, expected ({expected_n},)."
        )
    if not np.isfinite(res.uplift).all():
        raise PredictionIntegrityError(f"Model '{res.model_id}' produced NaN or Inf uplift predictions.")
    if np.any(res.uplift < -1.0 - 1e-9) or np.any(res.uplift > 1.0 + 1e-9):
        raise PredictionIntegrityError(
            f"Model '{res.model_id}' produced uplift outside theoretical probability difference bounds [-1, 1]."
        )
    for label, arr in (
        ("p_control", res.p_control),
        ("p_treatment", res.p_treatment),
        ("propensity", res.propensity),
    ):
        if arr is not None:
            if arr.ndim != 1 or len(arr) != expected_n or not np.isfinite(arr).all():
                raise PredictionIntegrityError(f"Model '{res.model_id}' produced invalid '{label}' array.")
            if np.any(arr < -1e-9) or np.any(arr > 1.0 + 1e-9):
                raise PredictionIntegrityError(f"Model '{res.model_id}' produced '{label}' outside [0, 1].")


class UpliftInferenceService:
    """High-level prediction service combining validation, canonical prep, and frozen adapters."""

    def __init__(self, registry: Optional[ModelRegistry] = None, verify_hash: bool = True) -> None:
        self.registry = registry if registry is not None else ModelRegistry()
        self.verify_hash = verify_hash

    def score(
        self,
        data: Union[pd.DataFrame, ValidatedDataset],
        model_ids: Optional[Iterable[str]] = None,
        mode: OperatingMode = OperatingMode.PRODUCTION_SCORING,
        is_validated_benchmark: bool = False,
    ) -> MultiModelScoredBatch:
        """Validate input data (if raw DataFrame) and score one or more frozen CP10 models."""
        if isinstance(data, ValidatedDataset):
            validated = data
            report = data.report
        else:
            report, validated = validate_dataset(
                data, mode=mode, is_validated_benchmark=is_validated_benchmark
            )
            if not report.is_valid or validated is None:
                msgs = "; ".join(f"[{e.code}] {e.message}" for e in report.errors)
                raise ValueError(f"Input validation failed: {msgs}")

        X_canonical = prepare_canonical_dataframe(validated)
        n_rows = len(X_canonical)

        resolved_ids: List[str] = (
            list(MODEL_SPECS.keys())
            if model_ids is None
            else list(dict.fromkeys(resolve_model_id(mid) for mid in model_ids))
        )
        if not resolved_ids:
            raise ValueError("At least one model_id must be specified for scoring.")

        results: Dict[str, PredictionResult] = {}
        timings: Dict[str, float] = {}
        out_cols: Dict[str, object] = {
            CUSTOMER_ID_COL: validated.customer_ids.to_numpy(),
            "ood_flag": report.ood_row_mask.astype(bool) if report.ood_row_mask is not None else np.zeros(n_rows, dtype=bool),
        }

        for mid in resolved_ids:
            adapter = self.registry.load_model(mid, verify_hash=self.verify_hash)
            t0 = time.perf_counter()
            res = adapter.predict(X_canonical)
            timings[mid] = time.perf_counter() - t0
            _validate_prediction_result(res, expected_n=n_rows)
            results[mid] = res
            out_cols[MODEL_SPECS[mid].prediction_col] = res.uplift

            if len(resolved_ids) == 1:
                if res.p_control is not None:
                    out_cols["pred_p_control"] = res.p_control
                if res.p_treatment is not None:
                    out_cols["pred_p_treatment"] = res.p_treatment
                if res.propensity is not None:
                    out_cols["pred_propensity"] = res.propensity

        predictions_df = pd.DataFrame(out_cols, index=range(n_rows))
        return MultiModelScoredBatch(
            validated_dataset=validated,
            validation_report=report,
            results=results,
            predictions_df=predictions_df,
            inference_seconds=timings,
        )
