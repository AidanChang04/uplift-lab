"""Thin campaign targeting policy orchestration delegating strictly to src.app_core.policy."""

from __future__ import annotations

import math
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from src.app_core.config import MODEL_SPECS, resolve_model_id
from src.app_core.inference import MultiModelScoredBatch
from src.app_core.policy import (
    CampaignEconomics,
    DEFAULT_BUDGET_PCTS,
    PolicySimulationResult,
    find_profit_maximising_policy,
    simulate_policy_curve,
    simulate_single_budget,
)
from src.app_core.ranking import rank_customers


def simulate_budget(
    predicted_uplift: np.ndarray,
    budget_pct: float,
    economics: CampaignEconomics,
    exclude_negative_uplift: bool = False,
) -> PolicySimulationResult:
    """Simulate a single targeting budget via src.app_core.policy.simulate_single_budget."""
    return simulate_single_budget(
        predicted_uplift=predicted_uplift,
        budget_pct=budget_pct,
        economics=economics,
        exclude_negative_uplift=exclude_negative_uplift,
    )


def simulate_curve(
    predicted_uplift: np.ndarray,
    economics: CampaignEconomics,
    budget_pcts: Iterable[float] = DEFAULT_BUDGET_PCTS,
    exclude_negative_uplift: bool = False,
) -> pd.DataFrame:
    """Simulate a budget curve via src.app_core.policy.simulate_policy_curve."""
    return simulate_policy_curve(
        predicted_uplift=predicted_uplift,
        budget_pcts=budget_pcts,
        economics=economics,
        exclude_negative_uplift=exclude_negative_uplift,
    )


def build_fine_policy_curve(
    predicted_uplift: np.ndarray,
    economics: CampaignEconomics,
    *,
    exclude_negative_uplift: bool = False,
    step_pct: float = 5.0,
) -> pd.DataFrame:
    """Simulate a fine budget grid (0%..100%) strictly via simulate_policy_curve."""
    if step_pct <= 0.0 or step_pct > 50.0:
        raise ValueError(f"step_pct must be in (0, 50] (got {step_pct}).")
    grid = list(np.arange(0.0, 100.0, step_pct)) + [100.0]
    return simulate_policy_curve(
        predicted_uplift=predicted_uplift,
        budget_pcts=grid,
        economics=economics,
        exclude_negative_uplift=exclude_negative_uplift,
    )


def find_optimal_policy(
    predicted_uplift: np.ndarray,
    economics: CampaignEconomics,
) -> PolicySimulationResult:
    """Find model-estimated net-return-maximising policy via src.app_core.policy."""
    return find_profit_maximising_policy(
        predicted_uplift=predicted_uplift,
        economics=economics,
    )


def format_roi(roi_value: float) -> str:
    """Format ROI safely as percentage or 'N/A' when campaign cost is zero / ROI undefined."""
    if not np.isfinite(roi_value):
        return "N/A"
    return f"{roi_value * 100.0:+.1f}%"


def format_breakeven(breakeven_uplift: float) -> str:
    """Format breakeven uplift cleanly (handling +inf when conversion_value == 0 with positive cost)."""
    if math.isinf(breakeven_uplift):
        return "N/A (∞ — zero conversion value)"
    return f"{breakeven_uplift:.4f}"


def is_batch_valid_for_dataset_and_model(
    scored_batch: Optional[MultiModelScoredBatch],
    scored_dataset_key: Optional[str],
    active_dataset_key: Optional[str],
    expected_n_rows: int,
    model_id: str,
) -> bool:
    """Return True iff cached scored_batch matches active dataset identity, row count, and model_id."""
    if scored_batch is None or active_dataset_key is None:
        return False
    if scored_dataset_key != active_dataset_key:
        return False
    mid = resolve_model_id(model_id)
    if mid not in scored_batch.results:
        return False
    return len(scored_batch.predictions_df) == expected_n_rows


def build_target_audience_dataframe(
    batch: MultiModelScoredBatch,
    model_id: str,
    budget_pct: float,
    economics: CampaignEconomics,
    exclude_negative_uplift: bool = False,
) -> Tuple[PolicySimulationResult, pd.DataFrame]:
    """Return the single-budget PolicySimulationResult and exact top-k target audience DataFrame."""
    mid = resolve_model_id(model_id)
    if mid not in batch.results:
        raise KeyError(f"Model '{mid}' was not scored in the active batch.")
    uplift = batch.results[mid].uplift
    sim = simulate_single_budget(
        predicted_uplift=uplift,
        budget_pct=budget_pct,
        economics=economics,
        exclude_negative_uplift=exclude_negative_uplift,
    )
    ranked = rank_customers(
        predicted_uplift=uplift,
        customer_ids=batch.validated_dataset.customer_ids,
        sort_by_rank=True,
    )
    target_df = ranked.iloc[: sim.customers_targeted].copy().reset_index(drop=True)
    if batch.validation_report.ood_row_mask is not None and len(target_df) > 0:
        orig_idx = target_df["original_row_index"].to_numpy()
        target_df["ood_flag"] = batch.validation_report.ood_row_mask[orig_idx].astype(bool)
    else:
        target_df["ood_flag"] = pd.Series(dtype=bool)
    return sim, target_df


def build_target_export_dataframe(
    batch: MultiModelScoredBatch,
    model_id: str,
    budget_pct: float,
    economics: CampaignEconomics,
    exclude_negative_uplift: bool = False,
) -> Tuple[PolicySimulationResult, pd.DataFrame]:
    """Return single-budget PolicySimulationResult and clean CSV-exportable target audience table.

    Preserves customer_id, deterministic rank, decile, segment, predicted_uplift, and ood_flag.
    Strictly excludes internal provenance tokens and private implementation columns.
    """
    mid = resolve_model_id(model_id)
    sim, target_df = build_target_audience_dataframe(
        batch=batch,
        model_id=mid,
        budget_pct=budget_pct,
        economics=economics,
        exclude_negative_uplift=exclude_negative_uplift,
    )
    cols = [
        "customer_id",
        "uplift_rank",
        "top_targeting_pct",
        "uplift_decile",
        "uplift_segment",
        "predicted_uplift",
        "ood_flag",
    ]
    out = target_df[cols].copy()
    out.insert(1, "target_model", MODEL_SPECS[mid].display_name)
    out["simulated_budget_pct"] = float(sim.budget_pct)
    out["outcome_basis"] = sim.outcome_basis
    return sim, out
