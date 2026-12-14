"""Phase 4D.3 regression tests for Campaign Simulator responsive Policy Curve legend placement."""

from __future__ import annotations

import numpy as np
import pytest

from app.components.charts import (
    build_policy_conversions_chart,
    build_policy_net_return_chart,
)
from app.services import build_fine_policy_curve, find_optimal_policy, simulate_budget
from app.theme import DARK_THEME, LIGHT_THEME, ThemeTokens
from src.app_core.policy import CampaignEconomics


@pytest.mark.parametrize("tokens", [DARK_THEME, LIGHT_THEME])
def test_policy_curve_legends_placed_below_xaxis_without_title_overlap(tokens: ThemeTokens):
    """Ensure Policy Curve legends sit below x-axis so 1024x768 wrapping never brushes chart title."""
    rng = np.random.default_rng(42)
    uplift = rng.normal(0.01, 0.04, size=200)
    econ = CampaignEconomics(conversion_value=50.0, contact_cost=0.50, offer_cost=0.0)

    curve_df = build_fine_policy_curve(uplift, economics=econ, step_pct=5.0)
    selected = simulate_budget(uplift, budget_pct=40.0, economics=econ)
    optimal = find_optimal_policy(uplift, economics=econ)

    fig_net = build_policy_net_return_chart(curve_df, selected, optimal, "x_learner", tokens)
    fig_conv = build_policy_conversions_chart(curve_df, selected, "x_learner", tokens)

    # All 4 traces preserved on Net Return curve (Random, Primary, Selected, Profit-Max)
    assert len(fig_net.data) == 4
    assert len(fig_conv.data) == 3

    for fig in (fig_net, fig_conv):
        assert fig.layout.showlegend is True
        assert fig.layout.legend.orientation == "h"
        assert fig.layout.legend.yanchor == "top"
        assert float(fig.layout.legend.y) < 0.0
        assert int(fig.layout.margin.b) >= 90
        assert fig.layout.font.color == tokens.text_primary
