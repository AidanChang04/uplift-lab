"""Unit tests for src.app_core.policy."""

import math
import numpy as np
import pytest

from src.app_core.policy import (
    CampaignEconomics,
    find_profit_maximising_policy,
    simulate_policy_curve,
    simulate_single_budget,
)


def test_budget_allocation_and_financial_math():
    # 4 customers: uplifts [0.10, 0.04, 0.01, -0.05] -> mean = 0.025
    uplift = np.array([0.04, -0.05, 0.10, 0.01])
    econ = CampaignEconomics(conversion_value=100.0, contact_cost=1.0, offer_cost=1.0)
    # Unit targeting cost = 2.0, breakeven uplift = 0.02
    assert math.isclose(econ.unit_targeting_cost, 2.0)
    assert math.isclose(econ.breakeven_uplift, 0.02)

    # Top 50% = 2 customers (0.10 + 0.04 = 0.14 est conversions)
    res50 = simulate_single_budget(uplift, budget_pct=50.0, economics=econ)
    assert res50.outcome_basis == "MODEL_ESTIMATED_SIMULATION_NOT_OBSERVED"
    assert res50.customers_targeted == 2
    assert math.isclose(res50.model_est_incr_conversions, 0.14)
    assert math.isclose(res50.random_est_incr_conversions, 0.05)  # 2 * 0.025
    assert math.isclose(res50.model_est_incr_revenue, 14.0)
    assert math.isclose(res50.estimated_campaign_cost, 4.0)
    assert math.isclose(res50.model_est_net_return, 10.0)
    assert math.isclose(res50.model_est_roi, 2.5)
    assert res50.n_negative_uplift_targeted == 0

    # Profit-maximising policy selects the 2 customers above 0.02 breakeven
    opt = find_profit_maximising_policy(uplift, economics=econ)
    assert opt.customers_targeted == 2
    assert math.isclose(opt.model_est_net_return, 10.0)


def test_zero_budget_full_budget_and_negative_uplift_guard():
    uplift = np.array([0.08, 0.02, -0.03, -0.07])
    econ = CampaignEconomics(conversion_value=50.0, contact_cost=0.5, offer_cost=0.0)

    res0 = simulate_single_budget(uplift, budget_pct=0.0, economics=econ)
    assert res0.customers_targeted == 0
    assert res0.model_est_incr_conversions == 0.0
    assert res0.model_est_net_return == 0.0
    assert math.isnan(res0.model_est_roi)

    res100 = simulate_single_budget(uplift, budget_pct=100.0, economics=econ)
    assert res100.customers_targeted == 4
    assert res100.n_negative_uplift_targeted == 2
    assert math.isclose(res100.model_est_incr_conversions, 0.0, abs_tol=1e-12)
    assert res100.model_est_net_return < 0.0

    # Excluding negative uplift caps 100% budget to the 2 positive customers
    res100_pos = simulate_single_budget(uplift, budget_pct=100.0, economics=econ, exclude_negative_uplift=True)
    assert res100_pos.customers_targeted == 2
    assert res100_pos.n_negative_uplift_targeted == 0
    assert math.isclose(res100_pos.model_est_incr_conversions, 0.10)


def test_economic_edge_cases_and_invalid_inputs():
    # Zero cost -> ROI is NaN (never ZeroDivisionError)
    econ_zero = CampaignEconomics(conversion_value=50.0, contact_cost=0.0, offer_cost=0.0)
    res = simulate_single_budget(np.array([0.05, 0.02]), budget_pct=50.0, economics=econ_zero)
    assert res.estimated_campaign_cost == 0.0
    assert math.isnan(res.model_est_roi)

    # All negative uplift -> profit-maximising targets 0 customers
    opt_neg = find_profit_maximising_policy(np.array([-0.05, -0.01]), economics=CampaignEconomics(50.0, 1.0, 0.0))
    assert opt_neg.customers_targeted == 0
    assert opt_neg.model_est_net_return == 0.0

    # Zero conversion value with positive cost -> breakeven is +inf -> targets 0
    opt_val0 = find_profit_maximising_policy(np.array([0.10, 0.20]), economics=CampaignEconomics(0.0, 1.0, 0.0))
    assert opt_val0.customers_targeted == 0

    with pytest.raises(ValueError):
        CampaignEconomics(conversion_value=-10.0)
    with pytest.raises(ValueError):
        simulate_single_budget(np.array([0.1]), budget_pct=120.0)

    curve = simulate_policy_curve(np.array([0.10, 0.02, -0.04, 0.05]))
    assert len(curve) == 7
    assert list(curve["budget_pct"]) == [0.0, 10.0, 20.0, 30.0, 50.0, 75.0, 100.0]
