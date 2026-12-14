"""Unit tests for src.app_core.ranking."""

import numpy as np
import pandas as pd
import pytest

from src.app_core.ranking import rank_customers, summarize_uplift_deciles


def test_deterministic_tie_breaking_and_original_order_preservation():
    cids = pd.Series([501, 502, 503, 504, 505])
    uplift = np.array([0.05, 0.10, 0.05, -0.02, 0.0])

    r1 = rank_customers(uplift, customer_ids=cids, sort_by_rank=False)
    r2 = rank_customers(uplift, customer_ids=cids, sort_by_rank=False)
    pd.testing.assert_frame_equal(r1, r2)

    # Original customer order preserved
    assert list(r1["customer_id"]) == [501, 502, 503, 504, 505]
    # Rank 1 = highest (502: 0.10); tie at 0.05 broken deterministically: 501 (idx 0) -> rank 2, 503 (idx 2) -> rank 3
    assert list(r1["uplift_rank"]) == [2, 1, 3, 5, 4]
    assert r1.loc[3, "uplift_segment"] == "Negative Uplift (Do-Not-Disturb)"
    assert r1.loc[4, "uplift_segment"] == "Near-Zero Uplift (Neutral)"


def test_sort_by_rank_and_decile_summary():
    rng = np.random.default_rng(7)
    uplift = rng.normal(0.01, 0.04, size=1000)
    ranked = rank_customers(uplift, sort_by_rank=True)
    assert list(ranked["uplift_rank"]) == list(range(1, 1001))
    assert np.all(np.diff(ranked["predicted_uplift"].to_numpy()) <= 0.0)

    dec_sum = summarize_uplift_deciles(ranked)
    assert len(dec_sum) == 10
    assert dec_sum["customers"].sum() == 1000
    assert dec_sum.iloc[0]["uplift_decile"] == 10  # highest decile first
    assert dec_sum.iloc[0]["mean_predicted_uplift"] > dec_sum.iloc[-1]["mean_predicted_uplift"]


def test_empty_or_nonfinite_raises():
    with pytest.raises(ValueError):
        rank_customers(np.array([]))
    with pytest.raises(ValueError):
        rank_customers(np.array([0.01, np.nan]))
