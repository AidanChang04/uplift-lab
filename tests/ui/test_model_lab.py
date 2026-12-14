"""Comprehensive Phase 4C Checkpoint 1 tests for Model Lab (services, charts, export, and AppTest)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.components.charts import (
    build_customer_model_comparison_chart,
    build_decile_uplift_chart,
    build_uplift_distribution_chart,
)
from app.services import (
    build_model_comparison_summary,
    build_ranked_export_dataframe,
    build_ranked_outputs,
    extract_customer_profile,
    make_sample_csv_template,
    score_dataset,
    validate_uploaded_dataset,
)
from app.state import set_active_dataset
from app.theme import DARK_THEME, LIGHT_THEME
from src.app_core.config import CANONICAL_FEATURES, MODEL_SPECS, OperatingMode

APP_MAIN_PATH = str(Path(__file__).resolve().parents[2] / "app" / "main.py")


def _validated_sample(n: int = 40, *, with_string_ids: bool = True, reverse_cols: bool = False):
    df, _ = make_sample_csv_template(n_rows=n, seed=101)
    if reverse_cols:
        df = df[list(reversed(CANONICAL_FEATURES))].copy()
    if with_string_ids:
        df["customer_id"] = [f"CUST_ML_{i:04d}" for i in range(n)]
    rep, ds, key = validate_uploaded_dataset(df, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep.is_valid and ds is not None
    return rep, ds, key, df


@pytest.mark.parametrize("model_id", list(MODEL_SPECS.keys()))
def test_individual_scoring_and_capability_contracts_for_all_five_models(model_id: str):
    """Score each of the 5 registered CP10 models individually and verify capability contracts."""
    _, ds, _, df = _validated_sample(n=30, with_string_ids=True, reverse_cols=True)
    spec = MODEL_SPECS[model_id]

    batch = score_dataset(ds, model_ids=[model_id])
    assert list(batch.results.keys()) == [model_id]
    res = batch.results[model_id]
    assert len(res.uplift) == 30 and np.isfinite(res.uplift).all()

    # Customer ID & row alignment preserved verbatim
    assert list(batch.predictions_df["customer_id"]) == list(df["customer_id"])

    # Capability support strictly matches ModelSpec (never fabricated)
    if spec.supports_potential_proba:
        assert res.p_control is not None and res.p_treatment is not None
    else:
        assert res.p_control is None and res.p_treatment is None

    if spec.supports_propensity:
        assert res.propensity is not None
    else:
        assert res.propensity is None

    ranked, deciles = build_ranked_outputs(batch, model_id=model_id, n_deciles=10, sort_by_rank=True)
    assert len(ranked) == 30
    assert set(ranked["customer_id"]) == set(df["customer_id"])
    assert list(ranked["uplift_rank"]) == list(range(1, 31))
    assert int(deciles["customers"].sum()) == 30

    if spec.supports_potential_proba:
        assert "pred_p_control" in ranked.columns and "pred_p_treatment" in ranked.columns
    else:
        assert "pred_p_control" not in ranked.columns and "pred_p_treatment" not in ranked.columns

    if spec.supports_propensity:
        assert "pred_propensity" in ranked.columns
    else:
        assert "pred_propensity" not in ranked.columns


def test_multi_model_scoring_comparison_inspector_and_clean_csv_export():
    """Verify 5-model scoring, customer alignment, inspector capability reporting, and clean CSV export."""
    _, ds, _, df = _validated_sample(n=50, with_string_ids=True, reverse_cols=True)
    all_ids = list(MODEL_SPECS.keys())

    batch = score_dataset(ds, model_ids=all_ids)
    assert set(batch.results.keys()) == set(all_ids)
    assert list(batch.predictions_df["customer_id"]) == list(df["customer_id"])

    # Descriptive comparison summary
    comp_df = build_model_comparison_summary(batch)
    assert len(comp_df) == 5
    assert set(comp_df["model_id"]) == set(all_ids)
    for _, row in comp_df.iterrows():
        assert np.isclose(row["Pct_Positive"] + row["Pct_Near_Zero"] + row["Pct_Negative"], 100.0, atol=1e-9)

    # Customer profile checks unsupported capabilities cleanly
    prof = extract_customer_profile(batch, row_index=7)
    assert prof["customer_id"] == df["customer_id"].iloc[7]
    assert len(prof["features_df"]) == 10
    m_by_id = prof["models_df"].set_index("model_id")
    assert pd.isna(m_by_id.loc["x_learner", "Pred_P_Control"])
    assert pd.isna(m_by_id.loc["dr_learner", "Pred_P_Control"])
    assert pd.isna(m_by_id.loc["s_learner", "Pred_Propensity"])
    assert pd.isna(m_by_id.loc["t_learner", "Pred_Propensity"])
    assert pd.isna(m_by_id.loc["dr_learner", "Pred_Propensity"])
    assert pd.notna(m_by_id.loc["propensity_or_logit_boost", "Pred_P_Control"])
    assert pd.notna(m_by_id.loc["propensity_or_logit_boost", "Pred_Propensity"])

    # Ranked CSV export preserves customer IDs & scoring info without private/provenance metadata
    export_df = build_ranked_export_dataframe(batch, primary_model_id="x_learner")
    assert len(export_df) == 50
    assert list(export_df["uplift_rank"]) == list(range(1, 51))
    assert set(export_df["customer_id"]) == set(df["customer_id"])
    assert "pred_propensity" in export_df.columns
    assert "pred_p_control" not in export_df.columns
    assert "s_learner_uplift" in export_df.columns
    assert "propensity_or_logit_boost_uplift" in export_df.columns
    assert "ood_flag" in export_df.columns

    # Strict check: ZERO internal provenance or private implementation columns exported
    forbidden_cols = {
        "_benchmark_provenance",
        "_seal",
        "gt_digest",
        "dataset_sha256",
        "is_registry_verified_benchmark",
        "original_row_index",
        "benchmark_id",
        "true_uplift",
        "p_control",
        "p_treatment",
    }
    assert forbidden_cols.isdisjoint(export_df.columns)

    # Invalid model request raises KeyError cleanly
    with pytest.raises(KeyError):
        build_ranked_outputs(batch, model_id="nonexistent_model")
    with pytest.raises(IndexError):
        extract_customer_profile(batch, row_index=999)


def test_model_lab_plotly_charts_in_dark_and_light_themes():
    _, ds, _, _ = _validated_sample(n=40)
    batch = score_dataset(ds, model_ids=["x_learner", "s_learner", "propensity_or_logit_boost"])
    _, deciles = build_ranked_outputs(batch, model_id="x_learner")
    prof = extract_customer_profile(batch, row_index=0)

    for tokens in (DARK_THEME, LIGHT_THEME):
        fig_single = build_uplift_distribution_chart(batch, ["x_learner"], tokens)
        assert len(fig_single.data) == 1
        assert fig_single.layout.font.color == tokens.text_primary

        fig_multi = build_uplift_distribution_chart(
            batch, ["x_learner", "s_learner", "propensity_or_logit_boost"], tokens
        )
        assert len(fig_multi.data) == 3

        fig_dec = build_decile_uplift_chart(deciles, "x_learner", tokens)
        assert len(fig_dec.data) == 1

        fig_cust = build_customer_model_comparison_chart(prof["models_df"], tokens)
        assert len(fig_cust.data) == 1


def test_apptest_model_lab_empty_demo_scoring_multi_model_and_theme_switch():
    """End-to-end AppTest workflow for Model Lab: empty -> synthetic demo -> score -> 5-model compare -> Dark/Light."""
    at = AppTest.from_file(APP_MAIN_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # Navigate from Overview -> Model Lab while no dataset is loaded
    at.button(key="overview_goto_model_lab").click().run()
    assert not at.exception
    assert any("No Validated Dataset Loaded" in m.value for m in at.markdown)

    # Load Demo Benchmark (synthetic CP10 Test B) from Model Lab empty state
    at.button(key="ml_empty_load_demo").click().run()
    assert not at.exception
    assert at.session_state["active_validated_dataset"] is not None
    assert at.session_state["active_validated_dataset"].is_registry_verified_benchmark is True
    assert any("Synthetic Benchmark" in m.value for m in at.markdown)

    # Score default primary model (X-Learner)
    at.button(key="ml_score_btn").click().run()
    assert not at.exception
    batch = at.session_state["scored_batch"]
    assert batch is not None
    assert "x_learner" in batch.results
    assert len(at.tabs) == 3

    # Trigger 5-model comparison from Tab 3 button
    at.button(key="ml_score_all_five_btn").click().run()
    assert not at.exception
    batch_all = at.session_state["scored_batch"]
    assert set(batch_all.results.keys()) == set(MODEL_SPECS.keys())

    # Inspect Customer #5 in Customer Inspector
    at.number_input(key="ml_inspect_rank").set_value(5).run()
    assert not at.exception

    # Switch Dark -> Light -> Dark on Model Lab with all 5 models & charts rendered
    at.sidebar.button_group(key="sidebar_theme_switch").select("Light").run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "light"

    at.sidebar.button_group(key="sidebar_theme_switch").select("Dark").run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "dark"


def test_apptest_model_lab_with_uploaded_production_dataset_and_invalid_dataset_guard():
    """Verify Model Lab blocks invalid datasets and scores uploaded Production Scoring datasets cleanly."""
    at = AppTest.from_file(APP_MAIN_PATH, default_timeout=20)
    at.run()
    at.button(key="overview_goto_model_lab").click().run()

    # 1. Invalid dataset (missing feature) keeps Model Lab safely in empty/blocked state
    df_bad, _ = make_sample_csv_template(n_rows=10, seed=5)
    df_bad = df_bad.drop(columns=["monthly_spend"])
    rep_bad, val_bad, key_bad = validate_uploaded_dataset(df_bad, mode=OperatingMode.PRODUCTION_SCORING)
    set_active_dataset(
        dataset_key=key_bad,
        label="invalid.csv",
        source="uploaded_file",
        report=rep_bad,
        validated=val_bad,
        state=at.session_state,
    )
    at.run()
    assert not at.exception
    assert any("No Validated Dataset Loaded" in m.value for m in at.markdown)

    # 2. Valid Production Scoring upload scores cleanly across S-Learner & Propensity-OR-LogitBoost
    rep_ok, val_ok, key_ok, _ = _validated_sample(n=35, with_string_ids=True)
    set_active_dataset(
        dataset_key=key_ok,
        label="sample_prod.csv",
        source="uploaded_file",
        report=rep_ok,
        validated=val_ok,
        state=at.session_state,
    )
    at.run()
    assert not at.exception

    at.selectbox(key="ml_primary_model_select").select("s_learner").run()
    assert not at.exception
    at.button(key="ml_score_btn").click().run()
    assert not at.exception
    batch = at.session_state["scored_batch"]
    assert batch is not None and "s_learner" in batch.results
    assert len(batch.predictions_df) == 35
