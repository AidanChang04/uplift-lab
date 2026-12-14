"""Comprehensive Phase 4C Checkpoint 2 tests for Campaign Simulator."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.components.charts import (
    build_policy_conversions_chart,
    build_policy_net_return_chart,
)
from app.services import (
    build_fine_policy_curve,
    build_target_export_dataframe,
    find_optimal_policy,
    format_breakeven,
    format_roi,
    is_batch_valid_for_dataset_and_model,
    make_sample_csv_template,
    score_dataset,
    simulate_budget,
    simulate_curve,
    validate_uploaded_dataset,
)
from app.state import set_active_dataset
from app.theme import DARK_THEME, LIGHT_THEME
from src.app_core.config import CANONICAL_FEATURES, MODEL_SPECS, OperatingMode
from src.app_core.policy import CampaignEconomics

APP_MAIN_PATH = str(Path(__file__).resolve().parents[2] / "app" / "main.py")


def _validated_sample(n: int = 40, seed: int = 55, *, reverse_cols: bool = False):
    df, _ = make_sample_csv_template(n_rows=n, seed=seed)
    if reverse_cols:
        df = df[list(reversed(CANONICAL_FEATURES))].copy()
    df["customer_id"] = [f"SIM_CUST_{i:04d}" for i in range(n)]
    rep, ds, key = validate_uploaded_dataset(df, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep.is_valid and ds is not None
    return rep, ds, key, df


@pytest.mark.parametrize("model_id", list(MODEL_SPECS.keys()))
def test_all_five_models_policy_simulation_and_target_export(model_id: str):
    """Verify every registered CP10 model runs policy simulation, profit-max, and clean target export."""
    _, ds, _, df = _validated_sample(n=40, seed=77, reverse_cols=True)
    batch = score_dataset(ds, model_ids=[model_id])
    econ = CampaignEconomics(conversion_value=60.0, contact_cost=0.50, offer_cost=1.00)

    uplift = batch.results[model_id].uplift
    sim25, export_df = build_target_export_dataframe(
        batch=batch, model_id=model_id, budget_pct=25.0, economics=econ, exclude_negative_uplift=False
    )
    assert sim25.outcome_basis == "MODEL_ESTIMATED_SIMULATION_NOT_OBSERVED"
    assert sim25.customers_targeted == 10
    assert len(export_df) == 10
    assert list(export_df["uplift_rank"]) == list(range(1, 11))
    assert set(export_df["customer_id"]).issubset(set(df["customer_id"]))
    assert math.isclose(float(export_df["predicted_uplift"].sum()), sim25.model_est_incr_conversions, abs_tol=1e-13)
    assert (export_df["outcome_basis"] == "MODEL_ESTIMATED_SIMULATION_NOT_OBSERVED").all()

    # No internal provenance or private fields leaked into target CSV export
    forbidden = {
        "_benchmark_provenance",
        "_seal",
        "gt_digest",
        "dataset_sha256",
        "is_registry_verified_benchmark",
        "original_row_index",
        "true_uplift",
        "p_control",
        "p_treatment",
    }
    assert forbidden.isdisjoint(export_df.columns)

    # Profit-maximising policy >= every point on the fine curve
    fine = build_fine_policy_curve(uplift, economics=econ, step_pct=5.0)
    opt = find_optimal_policy(uplift, economics=econ)
    assert opt.model_est_net_return >= float(fine["model_est_net_return"].max()) - 1e-12


def test_budget_boundaries_zero_cost_roi_negative_exclusion_ties_and_baselines():
    """Verify 0%/100% budgets, zero cost ROI=='N/A', negative exclusion, ties, Treat-None & Random baselines."""
    uplift = np.array([0.08, 0.08, 0.0, -0.02, -0.06])
    econ_zero_cost = CampaignEconomics(conversion_value=50.0, contact_cost=0.0, offer_cost=0.0)
    econ_zero_val = CampaignEconomics(conversion_value=0.0, contact_cost=1.0, offer_cost=0.5)
    econ_std = CampaignEconomics(conversion_value=100.0, contact_cost=0.5, offer_cost=1.5)

    # 0% budget (Treat-None equivalence)
    r0 = simulate_budget(uplift, budget_pct=0.0, economics=econ_std)
    assert r0.customers_targeted == 0
    assert r0.model_est_incr_conversions == 0.0
    assert r0.model_est_net_return == 0.0
    assert format_roi(r0.model_est_roi) == "N/A"

    # Zero total cost -> ROI must be 'N/A', never 'inf'
    r_z = simulate_budget(uplift, budget_pct=40.0, economics=econ_zero_cost)
    assert r_z.estimated_campaign_cost == 0.0
    assert format_roi(r_z.model_est_roi) == "N/A"
    assert format_breakeven(econ_zero_cost.breakeven_uplift) == "0.0000"

    # Zero conversion value with positive cost -> breakeven +inf formatted safely, opt targets 0
    assert "∞" in format_breakeven(econ_zero_val.breakeven_uplift)
    assert find_optimal_policy(uplift, economics=econ_zero_val).customers_targeted == 0

    # 100% budget without exclusion matches Random baseline identically
    r100 = simulate_budget(uplift, budget_pct=100.0, economics=econ_std, exclude_negative_uplift=False)
    assert r100.customers_targeted == 5
    assert r100.n_negative_uplift_targeted == 2
    assert math.isclose(r100.model_est_lift_vs_random_conversions, 0.0, abs_tol=1e-14)
    assert math.isclose(r100.model_est_net_return, r100.random_est_net_return, abs_tol=1e-14)

    # Negative-uplift exclusion drops < 0.0 and retains exact 0.0
    r100_excl = simulate_budget(uplift, budget_pct=100.0, economics=econ_std, exclude_negative_uplift=True)
    assert r100_excl.customers_targeted == 3
    assert r100_excl.n_negative_uplift_targeted == 0
    assert math.isclose(r100_excl.model_est_incr_conversions, 0.16, abs_tol=1e-14)

    # Deterministic tie-breaking across repeated runs
    ties = np.array([0.05, 0.05, 0.05, 0.05])
    assert simulate_budget(ties, 50.0, econ_std) == simulate_budget(ties, 50.0, econ_std)

    # Invalid economics rejected cleanly
    for bad in (
        {"conversion_value": -1.0},
        {"contact_cost": -0.1},
        {"offer_cost": -0.5},
        {"offer_cost": float("nan")},
        {"conversion_value": float("inf")},
    ):
        with pytest.raises(ValueError):
            CampaignEconomics(**bad)

    # Standard curve length
    curve = simulate_curve(uplift, economics=econ_std)
    assert len(curve) == 7


def test_stale_batch_detection_and_cache_invalidation_guard():
    """Verify simulator never accepts stale predictions from a different dataset or unscored model."""
    rep1, ds1, key1, _ = _validated_sample(n=30, seed=1)
    rep2, ds2, key2, _ = _validated_sample(n=35, seed=2)
    batch1 = score_dataset(ds1, model_ids=["x_learner"])

    assert is_batch_valid_for_dataset_and_model(batch1, key1, key1, 30, "x_learner") is True
    # Wrong model -> rejected
    assert is_batch_valid_for_dataset_and_model(batch1, key1, key1, 30, "s_learner") is False
    # Wrong dataset key -> rejected
    assert is_batch_valid_for_dataset_and_model(batch1, key1, key2, 35, "x_learner") is False
    # Missing scored_dataset_key -> rejected
    assert is_batch_valid_for_dataset_and_model(batch1, None, key1, 30, "x_learner") is False

    # Session state atomic invalidation clears both scored_batch and scored_dataset_key
    store = {"scored_batch": batch1, "scored_dataset_key": key1}
    set_active_dataset(
        dataset_key=key2, label="ds2.csv", source="uploaded_file", report=rep2, validated=ds2, state=store
    )
    assert store["scored_batch"] is None
    assert store["scored_dataset_key"] is None


def test_policy_plotly_charts_in_dark_and_light_themes():
    _, ds, _, _ = _validated_sample(n=40, seed=12)
    batch = score_dataset(ds, model_ids=["x_learner", "s_learner"])
    econ = CampaignEconomics(conversion_value=50.0, contact_cost=0.50, offer_cost=0.25)

    u_x = batch.results["x_learner"].uplift
    curve_x = build_fine_policy_curve(u_x, economics=econ)
    curve_s = build_fine_policy_curve(batch.results["s_learner"].uplift, economics=econ)
    sel_x = simulate_budget(u_x, 20.0, economics=econ)
    opt_x = find_optimal_policy(u_x, economics=econ)

    for tokens in (DARK_THEME, LIGHT_THEME):
        fig_net = build_policy_net_return_chart(
            curve_x, sel_x, opt_x, "x_learner", tokens, overlay_curves={"x_learner": curve_x, "s_learner": curve_s}
        )
        assert len(fig_net.data) == 5  # overlay s_learner + random + primary + selected + optimal
        assert fig_net.layout.font.color == tokens.text_primary

        fig_conv = build_policy_conversions_chart(
            curve_x, sel_x, "x_learner", tokens, overlay_curves={"x_learner": curve_x, "s_learner": curve_s}
        )
        assert len(fig_conv.data) == 4  # overlay s_learner + random + primary + selected
        assert fig_conv.layout.font.color == tokens.text_primary


def test_apptest_campaign_simulator_end_to_end_zero_cost_exclusion_and_theme_switch():
    """End-to-end AppTest workflow for Campaign Simulator including MODEL_ESTIMATED notice, zero cost, and Dark/Light."""
    at = AppTest.from_file(APP_MAIN_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # Navigate to Campaign Simulator while empty
    at.button(key="overview_goto_simulator").click().run()
    assert not at.exception
    assert any("MODEL_ESTIMATED_SIMULATION_NOT_OBSERVED" in m.value for m in at.markdown)
    assert any("No Validated Dataset Loaded" in m.value for m in at.markdown)

    # Load synthetic demo benchmark (CP10 Test B)
    at.button(key="cs_empty_load_demo").click().run()
    assert not at.exception
    assert at.session_state["active_validated_dataset"] is not None

    # Score default X-Learner for simulation
    at.button(key="cs_score_model_btn").click().run()
    assert not at.exception
    assert at.session_state["scored_batch"] is not None
    assert at.session_state["scored_dataset_key"] == at.session_state["active_dataset_key"]

    # Set zero contact cost and zero offer cost -> ROI metric must show N/A (not inf or error)
    at.number_input(key="cs_contact_cost").set_value(0.0).run()
    at.number_input(key="cs_offer_cost").set_value(0.0).run()
    assert not at.exception
    roi_metrics = [m for m in at.metric if m.label == "Est. ROI"]
    assert len(roi_metrics) == 1 and roi_metrics[0].value == "N/A"

    # Restore positive cost and click Jump to Profit-Maximising Budget + toggle negative exclusion
    at.number_input(key="cs_contact_cost").set_value(0.50).run()
    at.number_input(key="cs_offer_cost").set_value(0.50).run()
    at.button(key="cs_jump_optimal_btn").click().run()
    assert not at.exception
    at.checkbox(key="cs_exclude_neg").check().run()
    assert not at.exception

    # Switch Dark -> Light -> Dark on Campaign Simulator cleanly
    at.sidebar.button_group(key="sidebar_theme_switch").select("Light").run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "light"
    at.sidebar.button_group(key="sidebar_theme_switch").select("Dark").run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "dark"


def test_apptest_model_lab_reuse_and_dataset_switch_invalidation():
    """Verify Campaign Simulator reuses matching Model Lab predictions and invalidates on dataset switch."""
    at = AppTest.from_file(APP_MAIN_PATH, default_timeout=20)
    at.run()

    # Load a validated uploaded dataset and score S-Learner in Model Lab
    rep1, ds1, key1, _ = _validated_sample(n=35, seed=91)
    set_active_dataset(
        dataset_key=key1, label="batch_one.csv", source="uploaded_file", report=rep1, validated=ds1, state=at.session_state
    )
    at.run()
    at.button(key="overview_goto_model_lab").click().run()
    at.selectbox(key="ml_primary_model_select").select("s_learner").run()
    at.button(key="ml_score_btn").click().run()
    assert not at.exception
    assert at.session_state["scored_dataset_key"] == key1

    # Switch to Campaign Simulator via overview (or nav) -> verify predictions reused immediately
    at.session_state["_nav_pages"]  # registered pages present
    # Navigate back to Overview -> Campaign Simulator via clean state/navigation
    at2 = AppTest.from_file(APP_MAIN_PATH, default_timeout=20)
    at2.run()
    set_active_dataset(
        dataset_key=key1, label="batch_one.csv", source="uploaded_file", report=rep1, validated=ds1, state=at2.session_state
    )
    at2.session_state["scored_batch"] = at.session_state["scored_batch"]
    at2.session_state["scored_dataset_key"] = key1
    at2.session_state["primary_model_id"] = "s_learner"
    at2.session_state["selected_model_ids"] = ["s_learner"]
    at2.run()
    at2.button(key="overview_goto_simulator").click().run()
    assert not at2.exception
    assert any("Reusing verified predictions for active dataset" in m.value for m in at2.markdown)

    # Now switch to a different dataset -> stale predictions MUST be cleared and NOT reused
    rep2, ds2, key2, _ = _validated_sample(n=45, seed=92)
    set_active_dataset(
        dataset_key=key2, label="batch_two.csv", source="uploaded_file", report=rep2, validated=ds2, state=at2.session_state
    )
    at2.run()
    assert not at2.exception
    assert at2.session_state["scored_batch"] is None
    assert any("Model Not Yet Scored on Active Dataset" in m.value for m in at2.markdown)
