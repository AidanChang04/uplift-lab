"""Phase 3 exhaustive edge-case and mathematical identity tests for src.app_core.policy."""

from __future__ import annotations

import math
import numpy as np
import pytest

from src.app_core.policy import (
    CampaignEconomics,
    find_profit_maximising_policy,
    simulate_policy_curve,
    simulate_single_budget,
)
from src.app_core.ranking import rank_customers


def test_zero_and_full_budget_identities():
    uplift = np.array([0.12, 0.05, 0.0, -0.02, -0.08])
    econ = CampaignEconomics(conversion_value=80.0, contact_cost=1.0, offer_cost=2.0)

    # 0% budget
    r0 = simulate_single_budget(uplift, budget_pct=0.0, economics=econ)
    assert r0.customers_targeted == 0
    assert r0.total_customers == 5
    assert r0.model_est_incr_conversions == 0.0
    assert r0.random_est_incr_conversions == 0.0
    assert r0.model_est_lift_vs_random_conversions == 0.0
    assert r0.model_est_incr_revenue == 0.0
    assert r0.estimated_campaign_cost == 0.0
    assert r0.model_est_net_return == 0.0
    assert r0.random_est_net_return == 0.0
    assert math.isnan(r0.model_est_roi)
    assert math.isnan(r0.min_selected_predicted_uplift)
    assert math.isnan(r0.mean_selected_predicted_uplift)
    assert r0.n_negative_uplift_targeted == 0
    assert r0.outcome_basis == "MODEL_ESTIMATED_SIMULATION_NOT_OBSERVED"

    # 100% budget: model selection == random selection == entire population
    r100 = simulate_single_budget(uplift, budget_pct=100.0, economics=econ)
    assert r100.customers_targeted == 5
    assert math.isclose(r100.model_est_incr_conversions, float(uplift.sum()), abs_tol=1e-14)
    assert math.isclose(r100.random_est_incr_conversions, float(uplift.sum()), abs_tol=1e-14)
    assert math.isclose(r100.model_est_lift_vs_random_conversions, 0.0, abs_tol=1e-14)
    assert math.isclose(r100.estimated_campaign_cost, 5 * 3.0, abs_tol=1e-14)
    assert math.isclose(r100.model_est_incr_revenue, float(uplift.sum()) * 80.0, abs_tol=1e-14)
    assert math.isclose(r100.model_est_net_return, r100.model_est_incr_revenue - r100.estimated_campaign_cost, abs_tol=1e-14)
    assert math.isclose(r100.random_est_net_return, r100.model_est_net_return, abs_tol=1e-14)
    assert math.isclose(r100.model_est_roi, r100.model_est_net_return / r100.estimated_campaign_cost, abs_tol=1e-14)
    assert r100.n_negative_uplift_targeted == 2


def test_very_small_datasets_and_non_integer_customer_counts():
    econ = CampaignEconomics(conversion_value=100.0, contact_cost=1.0, offer_cost=0.5)

    # Single-row dataset (n = 1)
    u1 = np.array([0.08])
    r1_0 = simulate_single_budget(u1, budget_pct=0.0, economics=econ)
    r1_50 = simulate_single_budget(u1, budget_pct=50.0, economics=econ)  # round(0.5) = 0
    r1_100 = simulate_single_budget(u1, budget_pct=100.0, economics=econ)
    assert r1_0.customers_targeted == 0
    assert r1_50.customers_targeted == 0
    assert r1_100.customers_targeted == 1
    assert math.isclose(r1_100.model_est_incr_conversions, 0.08)
    assert math.isclose(r1_100.estimated_campaign_cost, 1.5)

    # n = 3 dataset with fractional target counts
    u3 = np.array([0.10, 0.04, -0.02])
    r3_20 = simulate_single_budget(u3, budget_pct=20.0, economics=econ)  # round(0.6) = 1
    r3_50 = simulate_single_budget(u3, budget_pct=50.0, economics=econ)  # round(1.5) = 2
    assert r3_20.customers_targeted == 1
    assert math.isclose(r3_20.model_est_incr_conversions, 0.10)
    assert r3_50.customers_targeted == 2
    assert math.isclose(r3_50.model_est_incr_conversions, 0.14)

    # n = 7 dataset at 10% (round(0.7)=1), 25% (round(1.75)=2), 33.3% (round(2.331)=2)
    u7 = np.array([0.07, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01])
    assert simulate_single_budget(u7, budget_pct=10.0, economics=econ).customers_targeted == 1
    assert simulate_single_budget(u7, budget_pct=25.0, economics=econ).customers_targeted == 2
    assert simulate_single_budget(u7, budget_pct=33.3, economics=econ).customers_targeted == 2


def test_equal_uplift_tie_breaking_and_ranking_consistency():
    uplift = np.array([0.05, 0.05, 0.05, 0.05, 0.05])
    econ = CampaignEconomics(conversion_value=60.0, contact_cost=1.0, offer_cost=0.0)
    r1 = simulate_single_budget(uplift, budget_pct=40.0, economics=econ)
    r2 = simulate_single_budget(uplift, budget_pct=40.0, economics=econ)
    assert r1 == r2
    assert r1.customers_targeted == 2
    assert math.isclose(r1.model_est_incr_conversions, 0.10, abs_tol=1e-15)
    assert math.isclose(r1.random_est_incr_conversions, 0.10, abs_tol=1e-15)
    assert math.isclose(r1.model_est_lift_vs_random_conversions, 0.0, abs_tol=1e-15)

    # Verify top-k consistency between rank_customers and simulate_single_budget with ties
    mixed_ties = np.array([0.04, 0.10, 0.04, -0.02, 0.10, 0.0])
    ranked = rank_customers(mixed_ties, sort_by_rank=True)
    for k in range(1, len(mixed_ties) + 1):
        pct = 100.0 * k / len(mixed_ties)
        sim = simulate_single_budget(mixed_ties, budget_pct=pct, economics=econ)
        assert sim.customers_targeted == k
        assert math.isclose(sim.model_est_incr_conversions, float(ranked["predicted_uplift"].iloc[:k].sum()), abs_tol=1e-14)


def test_all_positive_all_negative_and_mixed_zero_uplift_regimes():
    econ = CampaignEconomics(conversion_value=50.0, contact_cost=1.0, offer_cost=0.0)  # breakeven = 0.02

    # All-positive uplift
    u_pos = np.array([0.12, 0.08, 0.03, 0.01])
    res_pos = simulate_single_budget(u_pos, budget_pct=100.0, economics=econ, exclude_negative_uplift=True)
    assert res_pos.customers_targeted == 4
    assert res_pos.n_negative_uplift_targeted == 0
    opt_pos = find_profit_maximising_policy(u_pos, economics=econ)
    assert opt_pos.customers_targeted == 3  # 0.12, 0.08, 0.03 > 0.02; 0.01 < 0.02

    # All-negative uplift
    u_neg = np.array([-0.01, -0.05, -0.10])
    res_neg_inc = simulate_single_budget(u_neg, budget_pct=100.0, economics=econ, exclude_negative_uplift=False)
    assert res_neg_inc.customers_targeted == 3
    assert res_neg_inc.n_negative_uplift_targeted == 3
    assert res_neg_inc.model_est_incr_conversions < 0.0
    assert res_neg_inc.model_est_net_return < 0.0

    res_neg_exc = simulate_single_budget(u_neg, budget_pct=100.0, economics=econ, exclude_negative_uplift=True)
    assert res_neg_exc.customers_targeted == 0
    assert res_neg_exc.model_est_net_return == 0.0
    assert find_profit_maximising_policy(u_neg, economics=econ).customers_targeted == 0

    # Mixed positive, exact zero, and negative uplift (regression test for zero-boundary consistency!)
    u_mix = np.array([0.05, 0.0, 0.0, -0.03, -0.08])
    res_mix_exc = simulate_single_budget(u_mix, budget_pct=100.0, economics=econ, exclude_negative_uplift=True)
    # Strictly excludes negative (< 0.0), retains 0.0 -> 3 customers (0.05, 0.0, 0.0)
    assert res_mix_exc.customers_targeted == 3
    assert res_mix_exc.n_negative_uplift_targeted == 0
    assert math.isclose(res_mix_exc.model_est_incr_conversions, 0.05, abs_tol=1e-15)
    # Profit-maximising policy strictly requires > breakeven (0.02) -> 1 customer (0.05)
    opt_mix = find_profit_maximising_policy(u_mix, economics=econ)
    assert opt_mix.customers_targeted == 1


def test_economic_zero_combinations_and_per_targeted_offer_cost_convention():
    uplift = np.array([0.10, 0.04, -0.02, 0.00])

    # 1. Zero contact cost, positive offer cost -> cost is strictly per targeted customer (k * offer_cost)
    econ_offer_only = CampaignEconomics(conversion_value=100.0, contact_cost=0.0, offer_cost=3.0)
    r = simulate_single_budget(uplift, budget_pct=50.0, economics=econ_offer_only)
    assert r.customers_targeted == 2
    assert math.isclose(r.estimated_campaign_cost, 6.0, abs_tol=1e-15)  # 2 targeted * $3, NOT conversion-contingent
    assert math.isclose(r.model_est_incr_revenue, 14.0, abs_tol=1e-15)
    assert math.isclose(r.model_est_net_return, 8.0, abs_tol=1e-15)
    assert math.isclose(r.model_est_roi, 8.0 / 6.0, abs_tol=1e-15)

    # 2. Zero offer cost, positive contact cost
    econ_contact_only = CampaignEconomics(conversion_value=100.0, contact_cost=2.5, offer_cost=0.0)
    r2 = simulate_single_budget(uplift, budget_pct=50.0, economics=econ_contact_only)
    assert math.isclose(r2.estimated_campaign_cost, 5.0, abs_tol=1e-15)
    assert math.isclose(r2.model_est_net_return, 9.0, abs_tol=1e-15)

    # 3. Zero conversion value, positive cost -> breakeven is +inf, ROI == -1.0 when k > 0
    econ_val0 = CampaignEconomics(conversion_value=0.0, contact_cost=1.0, offer_cost=1.0)
    assert math.isinf(econ_val0.breakeven_uplift) and econ_val0.breakeven_uplift > 0
    r3 = simulate_single_budget(uplift, budget_pct=50.0, economics=econ_val0)
    assert r3.model_est_incr_revenue == 0.0
    assert math.isclose(r3.estimated_campaign_cost, 4.0)
    assert math.isclose(r3.model_est_net_return, -4.0)
    assert math.isclose(r3.model_est_roi, -1.0)
    assert find_profit_maximising_policy(uplift, economics=econ_val0).customers_targeted == 0

    # 4. Zero total campaign cost, positive value -> ROI is NaN, breakeven = 0.0
    econ_cost0 = CampaignEconomics(conversion_value=50.0, contact_cost=0.0, offer_cost=0.0)
    assert econ_cost0.breakeven_uplift == 0.0
    r4 = simulate_single_budget(uplift, budget_pct=50.0, economics=econ_cost0)
    assert r4.estimated_campaign_cost == 0.0
    assert math.isnan(r4.model_est_roi)
    assert math.isclose(r4.model_est_net_return, 0.14 * 50.0)
    assert find_profit_maximising_policy(uplift, economics=econ_cost0).customers_targeted == 2

    # 5. Zero conversion value AND zero cost -> net return = 0, ROI = NaN
    econ_all0 = CampaignEconomics(conversion_value=0.0, contact_cost=0.0, offer_cost=0.0)
    r5 = simulate_single_budget(uplift, budget_pct=50.0, economics=econ_all0)
    assert r5.model_est_net_return == 0.0
    assert math.isnan(r5.model_est_roi)


def test_profit_maximising_policy_optimality_invariant():
    """Verify find_profit_maximising_policy achieves >= net return of EVERY discrete k in 0..n."""
    rng = np.random.default_rng(2026)
    uplift = rng.normal(0.015, 0.04, size=100)
    econ = CampaignEconomics(conversion_value=75.0, contact_cost=0.80, offer_cost=0.70)  # breakeven = 0.02

    opt = find_profit_maximising_policy(uplift, economics=econ)
    for k in range(len(uplift) + 1):
        pct = 100.0 * k / len(uplift)
        cand = simulate_single_budget(uplift, budget_pct=pct, economics=econ)
        assert opt.model_est_net_return >= cand.model_est_net_return - 1e-12


def test_invalid_economic_and_budget_inputs_rejected():
    # Negative and non-finite economic values
    for kwargs in (
        {"conversion_value": -0.01},
        {"contact_cost": -1.0},
        {"offer_cost": -0.5},
        {"conversion_value": float("nan")},
        {"contact_cost": float("inf")},
        {"offer_cost": float("-inf")},
    ):
        with pytest.raises(ValueError):
            CampaignEconomics(**kwargs)

    # Budget > 100% (exceeding available customer population), negative, NaN, Inf
    u = np.array([0.05, 0.02, -0.01])
    for bad_pct in (-0.1, 100.01, 150.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="budget_pct"):
            simulate_single_budget(u, budget_pct=bad_pct)

    # Empty or non-finite uplift arrays
    with pytest.raises(ValueError, match="empty"):
        simulate_single_budget(np.array([]), budget_pct=50.0)
    with pytest.raises(ValueError, match="empty"):
        find_profit_maximising_policy(np.array([]))
    with pytest.raises(ValueError, match="NaN or Inf"):
        simulate_single_budget(np.array([0.1, np.nan]), budget_pct=50.0)
    with pytest.raises(ValueError, match="NaN or Inf"):
        find_profit_maximising_policy(np.array([0.1, np.inf]))

    # Empty budget_pcts curve returns empty DataFrame cleanly
    assert len(simulate_policy_curve(u, budget_pcts=[])) == 0
