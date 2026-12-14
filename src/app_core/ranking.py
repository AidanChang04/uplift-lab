"""Deterministic customer uplift ranking, decile bucketing, and segmentation."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .config import CUSTOMER_ID_COL


def rank_customers(
    predicted_uplift: np.ndarray,
    customer_ids: Optional[pd.Series] = None,
    n_deciles: int = 10,
    neutral_eps: float = 1e-4,
    sort_by_rank: bool = False,
) -> pd.DataFrame:
    """Rank customers deterministically by predicted uplift with deciles and segments.

    Tie-breaking rule: (-predicted_uplift, original_row_index), ensuring 100% deterministic
    ordering across runs. By default preserves the caller's original row order while adding
    `uplift_rank` (1 = highest predicted uplift), `uplift_percentile`, `uplift_decile`
    (10 = highest uplift decile, 1 = lowest), and `uplift_segment`.
    """
    uplift = np.asarray(predicted_uplift, dtype=np.float64).ravel()
    n = len(uplift)
    if n == 0:
        raise ValueError("Cannot rank an empty prediction array.")
    if not np.isfinite(uplift).all():
        raise ValueError("predicted_uplift contains NaN or Inf values.")
    if n_deciles < 1:
        raise ValueError("n_deciles must be >= 1.")

    if customer_ids is None:
        cid_arr = np.arange(n, dtype=np.int64)
    else:
        cid_arr = np.asarray(customer_ids)
        if len(cid_arr) != n:
            raise ValueError(f"customer_ids length ({len(cid_arr)}) != predicted_uplift length ({n}).")

    orig_idx = np.arange(n, dtype=np.int64)
    # Deterministic descending order: primary = -uplift, secondary = original row index
    desc_order = np.lexsort((orig_idx, -uplift))

    # Rank 1..n (1 = highest uplift)
    ranks = np.empty(n, dtype=np.int64)
    ranks[desc_order] = np.arange(1, n + 1, dtype=np.int64)

    # Top percentile in (0, 100]: e.g. top customer -> small percentile; also decile 10 = highest, 1 = lowest
    top_pct = (ranks.astype(np.float64) / float(n)) * 100.0

    # Assign equal-sized buckets from lowest (1) to highest (n_deciles) using deterministic ascending order
    asc_pos = (n - 1) - (ranks - 1)  # 0 for lowest uplift .. n-1 for highest uplift
    eff_buckets = min(n_deciles, n)
    deciles = (np.floor(asc_pos.astype(np.float64) * eff_buckets / float(n)).astype(np.int64) + 1)
    # Rescale if n < n_deciles? Keep 1..eff_buckets cleanly documented.

    segments = np.where(
        uplift > neutral_eps,
        "Positive Uplift (Persuadable)",
        np.where(
            uplift < -neutral_eps,
            "Negative Uplift (Do-Not-Disturb)",
            "Near-Zero Uplift (Neutral)",
        ),
    )

    out = pd.DataFrame({
        CUSTOMER_ID_COL: cid_arr,
        "original_row_index": orig_idx,
        "predicted_uplift": uplift,
        "uplift_rank": ranks,
        "top_targeting_pct": top_pct,
        "uplift_decile": deciles,
        "uplift_segment": segments,
    })

    if sort_by_rank:
        out = out.iloc[desc_order].reset_index(drop=True)
    return out


def summarize_uplift_deciles(ranked_df: pd.DataFrame) -> pd.DataFrame:
    """Summarise predicted uplift distribution and model-estimated cumulative gain by decile."""
    required = {"uplift_decile", "predicted_uplift"}
    if not required.issubset(ranked_df.columns):
        raise ValueError(f"ranked_df must contain columns {required}.")

    agg = (
        ranked_df.groupby("uplift_decile", as_index=False)
        .agg(
            customers=("predicted_uplift", "count"),
            min_predicted_uplift=("predicted_uplift", "min"),
            mean_predicted_uplift=("predicted_uplift", "mean"),
            max_predicted_uplift=("predicted_uplift", "max"),
            pct_positive_uplift=("predicted_uplift", lambda s: float(100.0 * np.mean(s > 0.0))),
            model_estimated_incr_conversions=("predicted_uplift", "sum"),
        )
        .sort_values("uplift_decile", ascending=False)
        .reset_index(drop=True)
    )
    agg["cumulative_customers"] = agg["customers"].cumsum()
    agg["cumulative_model_est_incr_conversions"] = agg["model_estimated_incr_conversions"].cumsum()
    return agg
