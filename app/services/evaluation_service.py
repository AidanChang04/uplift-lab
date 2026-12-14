"""Strictly separated Ground-Truth Benchmark and Observational Causal evaluation service."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from src.app_core.config import OperatingMode, resolve_model_id
from src.app_core.evaluation import (
    GroundTruthEvaluationResult,
    ObservationalEvaluationResult,
    evaluate_ground_truth,
    evaluate_observational,
)
from src.app_core.registry import PredictionResult
from src.app_core.validation import ValidatedDataset


def check_ground_truth_eligibility(validated: Optional[ValidatedDataset]) -> Tuple[bool, str]:
    """Pre-flight check verifying whether a dataset carries SHA-256 registry-verified benchmark provenance.

    Arbitrary uploaded datasets and caller-supplied `is_validated_benchmark=True` flags
    are always rejected (`is_registry_verified_benchmark == False`).
    """
    if validated is None:
        return False, "No validated dataset is currently loaded."
    if not validated.is_registry_verified_benchmark:
        return (
            False,
            "Ground-truth evaluation (PEHE, true ATE error, Oracle policy value) is strictly locked "
            "to SHA-256-verified synthetic benchmarks loaded via load_validated_benchmark(). "
            "Uploaded CSV/Parquet files and observational datasets cannot access ground-truth metrics.",
        )
    return True, f"Verified synthetic benchmark '{validated.benchmark_id}' ({len(validated.features_raw):,} rows)."


def check_observational_eligibility(
    validated: Optional[ValidatedDataset],
    min_rows_required: int = 200,
    min_arm_rows_required: int = 25,
) -> Tuple[bool, str]:
    """Pre-flight check indicating whether an active dataset satisfies observational audit prerequisites."""
    if validated is None:
        return False, "No validated dataset is currently loaded."
    if validated.mode == OperatingMode.PRODUCTION_SCORING or validated.observational_cols is None:
        return (
            False,
            "Observational Causal Audit requires binary 'treatment' and 'conversion' columns "
            "(load a dataset in Observational Audit mode or a benchmark with observed outcomes).",
        )
    obs = validated.observational_cols
    t_arr = obs["treatment"].to_numpy(dtype=np.int64)
    y_arr = obs["conversion"].to_numpy(dtype=np.int64)
    n = len(t_arr)
    n1 = int(np.sum(t_arr == 1))
    n0 = int(np.sum(t_arr == 0))
    if n < min_rows_required:
        return False, f"Requires at least {min_rows_required} rows for cross-fitted nuisances (got {n})."
    if n1 < min_arm_rows_required or n0 < min_arm_rows_required:
        return (
            False,
            f"Each treatment arm requires at least {min_arm_rows_required} rows (got treated={n1}, control={n0}).",
        )
    if len(np.unique(y_arr[t_arr == 1])) < 2 or len(np.unique(y_arr[t_arr == 0])) < 2:
        return False, "Both conversion outcomes (0 and 1) must be present in both treated and control arms."
    return True, f"Eligible ({n:,} rows: {n1:,} treated, {n0:,} control)."


def make_gt_eval_signature(
    dataset_key: Optional[str],
    model_ids: Sequence[str],
    budget_pcts: Sequence[float] = (10.0, 20.0, 30.0, 50.0, 75.0, 100.0),
    random_seed: int = 42,
    n_random_draws: int = 1000,
) -> Tuple[Any, ...]:
    """Deterministic freshness signature for cached Ground-Truth evaluation results."""
    resolved = tuple(sorted(resolve_model_id(m) for m in model_ids))
    return ("gt", dataset_key, resolved, tuple(float(b) for b in budget_pcts), int(random_seed), int(n_random_draws))


def make_obs_eval_signature(
    dataset_key: Optional[str],
    model_ids: Sequence[str],
    n_splits: int = 5,
    propensity_clip: Tuple[float, float] = (0.02, 0.98),
    random_state: int = 42,
) -> Tuple[Any, ...]:
    """Deterministic freshness signature for cached Observational evaluation results."""
    resolved = tuple(sorted(resolve_model_id(m) for m in model_ids))
    return ("obs", dataset_key, resolved, int(n_splits), (float(propensity_clip[0]), float(propensity_clip[1])), int(random_state))


def is_eval_fresh(result: Any, stored_signature: Any, expected_signature: Tuple[Any, ...]) -> bool:
    """Return True iff a stored evaluation result matches the exact current dataset, models, and config."""
    return result is not None and stored_signature == expected_signature


def run_ground_truth_evaluation(
    validated: ValidatedDataset,
    predictions: Dict[str, PredictionResult | np.ndarray],
    budget_pcts: Sequence[float] = (10.0, 20.0, 30.0, 50.0, 75.0, 100.0),
    random_seed: int = 42,
    n_random_draws: int = 1000,
) -> GroundTruthEvaluationResult:
    """Delegate strictly to src.app_core.evaluation.evaluate_ground_truth (enforces sealed provenance)."""
    return evaluate_ground_truth(
        validated=validated,
        predictions=predictions,
        budget_pcts=budget_pcts,
        random_seed=random_seed,
        n_random_draws=n_random_draws,
    )


def run_observational_evaluation(
    validated: ValidatedDataset,
    predictions: Dict[str, PredictionResult | np.ndarray],
    n_splits: int = 5,
    propensity_clip: Tuple[float, float] = (0.02, 0.98),
    random_state: int = 42,
) -> ObservationalEvaluationResult:
    """Delegate strictly to src.app_core.evaluation.evaluate_observational (cross-fitted nuisances)."""
    return evaluate_observational(
        validated=validated,
        predictions=predictions,
        n_splits=n_splits,
        propensity_clip=propensity_clip,
        random_state=random_state,
    )
