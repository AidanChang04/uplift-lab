"""Thin scoring, ranking, and customer-inspection service over src.app_core."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from src.app_core.config import CANONICAL_FEATURES, FEATURE_SPECS, MODEL_SPECS, resolve_model_id
from src.app_core.inference import MultiModelScoredBatch, UpliftInferenceService
from src.app_core.ranking import rank_customers, summarize_uplift_deciles
from src.app_core.registry import ModelRegistry
from src.app_core.validation import ValidatedDataset


@st.cache_resource(show_spinner=False)
def get_model_registry() -> ModelRegistry:
    """Return process-wide cached ModelRegistry for frozen Checkpoint 10 artifacts."""
    return ModelRegistry()


@st.cache_resource(show_spinner=False)
def get_inference_service() -> UpliftInferenceService:
    """Return process-wide cached UpliftInferenceService with strict SHA-256 verification."""
    return UpliftInferenceService(registry=get_model_registry(), verify_hash=True)


def score_dataset(
    validated: ValidatedDataset,
    model_ids: Optional[Sequence[str]] = None,
) -> MultiModelScoredBatch:
    """Score a ValidatedDataset using one or more frozen CP10 models via UpliftInferenceService."""
    svc = get_inference_service()
    return svc.score(validated, model_ids=model_ids)


def build_ranked_outputs(
    batch: MultiModelScoredBatch,
    model_id: str,
    n_deciles: int = 10,
    sort_by_rank: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Produce deterministic customer rankings and decile summaries delegating strictly to src.app_core.ranking."""
    mid = resolve_model_id(model_id)
    if mid not in batch.results:
        raise KeyError(f"Model '{mid}' was not scored in the active batch.")
    res = batch.results[mid]
    ranked = rank_customers(
        predicted_uplift=res.uplift,
        customer_ids=batch.validated_dataset.customer_ids,
        n_deciles=n_deciles,
        sort_by_rank=sort_by_rank,
    )
    # Attach OOD flag and optional auxiliary probabilities aligned by original_row_index
    orig_idx = ranked["original_row_index"].to_numpy()
    if batch.validation_report.ood_row_mask is not None:
        ranked["ood_flag"] = batch.validation_report.ood_row_mask[orig_idx].astype(bool)
    else:
        ranked["ood_flag"] = False
    if res.p_control is not None:
        ranked["pred_p_control"] = res.p_control[orig_idx]
    if res.p_treatment is not None:
        ranked["pred_p_treatment"] = res.p_treatment[orig_idx]
    if res.propensity is not None:
        ranked["pred_propensity"] = res.propensity[orig_idx]

    deciles = summarize_uplift_deciles(ranked)
    return ranked, deciles


def extract_customer_profile(batch: MultiModelScoredBatch, row_index: int) -> Dict[str, Any]:
    """Extract a single customer's features, OOD status, and predictions across all scored models."""
    n_rows = len(batch.validated_dataset.features_raw)
    if row_index < 0 or row_index >= n_rows:
        raise IndexError(f"row_index {row_index} out of bounds for batch of length {n_rows}.")

    cid = batch.validated_dataset.customer_ids.iloc[row_index]
    ood_flag = (
        bool(batch.validation_report.ood_row_mask[row_index])
        if batch.validation_report.ood_row_mask is not None
        else False
    )

    feature_rows = []
    for col in CANONICAL_FEATURES:
        spec = FEATURE_SPECS[col]
        val = float(batch.validated_dataset.features_raw[col].iloc[row_index])
        in_range = spec.train_min <= val <= spec.train_max
        feature_rows.append({
            "Feature": col,
            "Value": val,
            "Train_Median": spec.train_q50,
            "Train_P05": spec.train_q05,
            "Train_P95": spec.train_q95,
            "Within_Train_Range": in_range,
        })

    model_rows = []
    for mid, res in batch.results.items():
        spec = MODEL_SPECS[mid]
        model_rows.append({
            "model_id": mid,
            "Model": spec.display_name,
            "Predicted_Uplift": float(res.uplift[row_index]),
            "Pred_P_Control": float(res.p_control[row_index]) if res.p_control is not None else None,
            "Pred_P_Treatment": float(res.p_treatment[row_index]) if res.p_treatment is not None else None,
            "Pred_Propensity": float(res.propensity[row_index]) if res.propensity is not None else None,
            "Supports_Potential_Proba": spec.supports_potential_proba,
            "Supports_Propensity": spec.supports_propensity,
        })

    return {
        "row_index": row_index,
        "customer_id": cid,
        "ood_flag": ood_flag,
        "features_df": pd.DataFrame(feature_rows),
        "models_df": pd.DataFrame(model_rows),
    }


def build_model_comparison_summary(
    batch: MultiModelScoredBatch,
    neutral_eps: float = 1e-4,
) -> pd.DataFrame:
    """Build a descriptive prediction-distribution summary across all scored models in a batch.

    Reports model-predicted uplift statistics only; makes no causal superiority claims.
    """
    rows = []
    for mid, res in batch.results.items():
        spec = MODEL_SPECS[mid]
        u = res.uplift
        rows.append({
            "model_id": mid,
            "Model": spec.display_name,
            "Selected_Rounds": spec.selected_rounds,
            "Mean_Pred_Uplift": float(np.mean(u)),
            "Std_Pred_Uplift": float(np.std(u)),
            "Median_Pred_Uplift": float(np.median(u)),
            "Pct_Positive": float(100.0 * np.mean(u > neutral_eps)),
            "Pct_Near_Zero": float(100.0 * np.mean(np.abs(u) <= neutral_eps)),
            "Pct_Negative": float(100.0 * np.mean(u < -neutral_eps)),
            "Supports_Potential_Proba": spec.supports_potential_proba,
            "Supports_Propensity": spec.supports_propensity,
            "Inference_Ms": float(batch.inference_seconds.get(mid, 0.0) * 1000.0),
        })
    return pd.DataFrame(rows)


def build_ranked_export_dataframe(
    batch: MultiModelScoredBatch,
    primary_model_id: str,
    n_deciles: int = 10,
    sort_by_rank: bool = True,
) -> pd.DataFrame:
    """Build a clean, user-facing ranked CSV export table without private or provenance fields."""
    mid = resolve_model_id(primary_model_id)
    ranked, _ = build_ranked_outputs(batch, model_id=mid, n_deciles=n_deciles, sort_by_rank=sort_by_rank)
    orig_idx = ranked["original_row_index"].to_numpy()

    export_cols = [
        "customer_id",
        "uplift_rank",
        "top_targeting_pct",
        "uplift_decile",
        "uplift_segment",
        "predicted_uplift",
    ]
    for aux_col in ("pred_p_control", "pred_p_treatment", "pred_propensity"):
        if aux_col in ranked.columns:
            export_cols.append(aux_col)

    out = ranked[export_cols].copy()
    out.insert(1, "primary_model", MODEL_SPECS[mid].display_name)

    # Include other scored models' predicted uplift columns aligned by original_row_index
    for other_mid, res in batch.results.items():
        if other_mid == mid:
            continue
        out[MODEL_SPECS[other_mid].prediction_col] = res.uplift[orig_idx]

    out["ood_flag"] = ranked["ood_flag"].to_numpy(dtype=bool)
    return out.reset_index(drop=True)
