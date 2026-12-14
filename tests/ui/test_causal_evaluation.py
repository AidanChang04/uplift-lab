"""Comprehensive Phase 4C Checkpoint 3 tests for Causal Evaluation (Regime A vs Regime B)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.components.charts import (
    build_gt_decile_calibration_chart,
    build_gt_ite_error_chart,
    build_gt_pehe_bias_chart,
    build_gt_policy_value_chart,
    build_obs_love_plot,
    build_obs_rloss_chart,
    build_obs_secondary_metric_chart,
)
from app.services import (
    DEMO_BENCHMARK_ID,
    check_ground_truth_eligibility,
    check_observational_eligibility,
    is_eval_fresh,
    load_registered_benchmark,
    make_gt_eval_signature,
    make_obs_eval_signature,
    make_sample_csv_template,
    run_ground_truth_evaluation,
    run_observational_evaluation,
    score_dataset,
    validate_uploaded_dataset,
)
from app.state import set_active_dataset, set_selected_models
from app.theme import DARK_THEME, LIGHT_THEME
from src.app_core.config import CP10_FRESH_TEST_PATH, CP10_RESULTS_DIR, MODEL_SPECS, OperatingMode
from src.app_core.evaluation import OBSERVATIONAL_CAUSAL_ASSUMPTIONS
from src.app_core.validation import UntrustedBenchmarkError, validate_dataset

APP_MAIN_PATH = str(Path(__file__).resolve().parents[2] / "app" / "main.py")


def _make_uploaded_observational_df(n: int = 450, *, include_fake_gt: bool = True) -> pd.DataFrame:
    raw = pd.read_parquet(CP10_FRESH_TEST_PATH).head(n).copy()
    if not include_fake_gt:
        raw = raw.drop(columns=["p_control", "p_treatment", "true_uplift", "true_propensity"], errors="ignore")
    return raw


@pytest.mark.parametrize(
    "benchmark_id,saved_csv",
    [
        ("cp9_paired_testA", "checkpoint10_testA_cp9_metrics.csv"),
        ("cp10_fresh_holdout_testB", "checkpoint10_testB_fresh_metrics.csv"),
    ],
)
def test_registered_testA_and_testB_ground_truth_evaluation_all_five_models(benchmark_id: str, saved_csv: str):
    """Test A and Test B ground-truth evaluation across all 5 frozen CP10 models matches saved metrics identically."""
    rep, ds, key, _ = load_registered_benchmark(benchmark_id)
    assert rep.is_valid and ds.is_registry_verified_benchmark is True

    elig, msg = check_ground_truth_eligibility(ds)
    assert elig is True and benchmark_id in msg

    batch = score_dataset(ds, model_ids=list(MODEL_SPECS.keys()))
    gt_res = run_ground_truth_evaluation(ds, batch.results, random_seed=42, n_random_draws=100)

    got = gt_res.metrics_df.set_index("Model")
    saved = pd.read_csv(CP10_RESULTS_DIR / saved_csv).set_index("Model")
    assert set(got.index) == set(saved.index)

    for model_name in saved.index:
        assert np.isclose(got.loc[model_name, "PEHE"], saved.loc[model_name, "PEHE"], atol=1e-12)
        assert np.isclose(got.loc[model_name, "MAE"], saved.loc[model_name, "MAE"], atol=1e-12)
        assert np.isclose(got.loc[model_name, "Mean_Bias"], saved.loc[model_name, "Mean_Bias"], atol=1e-12)
        assert np.isclose(got.loc[model_name, "Spearman"], saved.loc[model_name, "Spearman"], atol=1e-12)

    assert (gt_res.policy_df["Outcome_Basis"] == "GROUND_TRUTH_EXPECTED_POLICY_VALUE").all()
    assert "Oracle (true_uplift)" in set(gt_res.policy_df["Policy"])
    assert gt_res.baseline_treat_nobody_expected > 0.0


def test_observational_evaluation_all_five_models_and_zero_ground_truth_leakage():
    """Run CP10 observational evaluation on ground-truth-stripped observational data across all 5 models."""
    obs_df = _make_uploaded_observational_df(n=600, include_fake_gt=False)
    rep, ds, key = validate_uploaded_dataset(obs_df, mode=OperatingMode.OBSERVATIONAL_AUDIT)
    assert rep.is_valid and ds is not None
    assert ds.ground_truth_cols is None
    assert ds.is_registry_verified_benchmark is False

    # Observational eligible; Ground-Truth strictly ineligible
    obs_ok, _ = check_observational_eligibility(ds)
    gt_ok, _ = check_ground_truth_eligibility(ds)
    assert obs_ok is True
    assert gt_ok is False

    batch = score_dataset(ds, model_ids=list(MODEL_SPECS.keys()))
    obs_res = run_observational_evaluation(
        ds, batch.results, n_splits=3, propensity_clip=(0.02, 0.98), random_state=42
    )

    assert len(obs_res.summary_metrics_df) == 5
    assert list(obs_res.summary_metrics_df["R_Loss_Mean"]) == sorted(obs_res.summary_metrics_df["R_Loss_Mean"])
    assert len(obs_res.fold_metrics_df) == 15  # 5 models * 3 folds
    assert len(obs_res.covariate_balance_df) == 10
    assert obs_res.causal_assumptions == OBSERVATIONAL_CAUSAL_ASSUMPTIONS

    # Strictly ZERO ground-truth metric leakage into observational outputs
    all_obs_cols = set(obs_res.summary_metrics_df.columns) | set(obs_res.fold_metrics_df.columns)
    for forbidden in ("PEHE", "true_uplift", "Oracle", "Mean_True_Uplift", "True_ATE", "p_control", "p_treatment"):
        assert forbidden not in all_obs_cols
    assert "PEHE" not in obs_res.propensity_summary


def test_ground_truth_rejection_for_uploaded_data_forged_flags_and_mutated_provenance():
    """Prove arbitrary uploads, caller-forged is_validated_benchmark=True, and mutated benchmarks are rejected."""
    df_with_gt = _make_uploaded_observational_df(n=250, include_fake_gt=True)
    preds = {"X-Learner": np.zeros(len(df_with_gt))}

    # 1. Uploaded dataset in OBSERVATIONAL_AUDIT with fake GT columns -> rejected
    rep_obs, ds_obs, _ = validate_uploaded_dataset(df_with_gt, mode=OperatingMode.OBSERVATIONAL_AUDIT)
    assert rep_obs.is_valid and ds_obs is not None
    assert check_ground_truth_eligibility(ds_obs)[0] is False
    with pytest.raises(UntrustedBenchmarkError):
        run_ground_truth_evaluation(ds_obs, preds)

    # 2. Caller manually setting is_validated_benchmark=True on raw validate_dataset -> STILL rejected!
    rep_flag, ds_flag = validate_dataset(
        df_with_gt, mode=OperatingMode.GROUND_TRUTH_BENCHMARK, is_validated_benchmark=True
    )
    assert rep_flag.is_valid and ds_flag is not None
    assert check_ground_truth_eligibility(ds_flag)[0] is False
    with pytest.raises(UntrustedBenchmarkError):
        run_ground_truth_evaluation(ds_flag, preds)

    # 3. Mutated ground_truth_cols on a cloned registered benchmark -> rejected
    _, ds_reg, _, _ = load_registered_benchmark(DEMO_BENCHMARK_ID)
    assert ds_reg.ground_truth_cols is not None
    ds_reg.ground_truth_cols.loc[0, "true_uplift"] = 0.888
    assert check_ground_truth_eligibility(ds_reg)[0] is False
    with pytest.raises(UntrustedBenchmarkError):
        run_ground_truth_evaluation(ds_reg, {"X-Learner": np.zeros(len(ds_reg.features_raw))})


def test_eligibility_guards_error_handling_and_stale_result_invalidation():
    """Verify missing/ineligible data guards, error paths, and stale signature/state invalidation."""
    assert check_ground_truth_eligibility(None)[0] is False
    assert check_observational_eligibility(None)[0] is False

    # Production Scoring (no treatment/conversion) is ineligible for both GT and Observational
    df_prod, _ = make_sample_csv_template(n_rows=250, seed=1)
    rep_p, ds_p, key_p = validate_uploaded_dataset(df_prod, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep_p.is_valid and ds_p is not None
    assert check_observational_eligibility(ds_p)[0] is False
    assert check_ground_truth_eligibility(ds_p)[0] is False

    # Tiny observational dataset (< 200 rows) is ineligible
    df_tiny = _make_uploaded_observational_df(n=80, include_fake_gt=False)
    _, ds_tiny, _ = validate_uploaded_dataset(df_tiny, mode=OperatingMode.OBSERVATIONAL_AUDIT)
    assert ds_tiny is not None
    ok_tiny, msg_tiny = check_observational_eligibility(ds_tiny)
    assert ok_tiny is False and "at least 200 rows" in msg_tiny

    # Invalid propensity_clip & empty predictions raise ValueError
    df_obs = _make_uploaded_observational_df(n=250, include_fake_gt=False)
    _, ds_obs, key_obs = validate_uploaded_dataset(df_obs, mode=OperatingMode.OBSERVATIONAL_AUDIT)
    assert ds_obs is not None
    with pytest.raises(ValueError, match="propensity_clip"):
        run_observational_evaluation(ds_obs, {"X-Learner": np.zeros(250)}, propensity_clip=(0.0, 1.0))
    with pytest.raises(ValueError, match="At least one model prediction"):
        run_observational_evaluation(ds_obs, {})

    # Freshness signatures invalidate cleanly on dataset, model, or config change
    sig_gt_1 = make_gt_eval_signature("bench:A", ["x_learner", "s_learner"])
    sig_gt_2 = make_gt_eval_signature("bench:A", ["x_learner"])
    sig_gt_3 = make_gt_eval_signature("bench:B", ["x_learner", "s_learner"])
    assert is_eval_fresh("res", sig_gt_1, sig_gt_1) is True
    assert is_eval_fresh("res", sig_gt_1, sig_gt_2) is False
    assert is_eval_fresh("res", sig_gt_1, sig_gt_3) is False

    sig_obs_1 = make_obs_eval_signature(key_obs, ["x_learner"], n_splits=5, propensity_clip=(0.02, 0.98))
    sig_obs_2 = make_obs_eval_signature(key_obs, ["x_learner"], n_splits=3, propensity_clip=(0.02, 0.98))
    assert is_eval_fresh("res", sig_obs_1, sig_obs_2) is False

    # Session state clears both gt_eval and obs_eval (and signatures) on dataset/model change
    store = {
        "gt_eval_result": "stale_gt",
        "gt_eval_signature": sig_gt_1,
        "obs_eval_result": "stale_obs",
        "obs_eval_signature": sig_obs_1,
    }
    set_selected_models(["s_learner"], state=store)
    assert store["gt_eval_result"] is None and store["gt_eval_signature"] is None
    assert store["obs_eval_result"] is None and store["obs_eval_signature"] is None

    store["gt_eval_result"] = "stale_gt"
    store["obs_eval_result"] = "stale_obs"
    set_active_dataset(dataset_key=key_p, label="p.csv", source="uploaded_file", report=rep_p, validated=ds_p, state=store)
    assert store["gt_eval_result"] is None and store["obs_eval_result"] is None


def test_all_seven_causal_plotly_charts_in_dark_and_light_themes():
    """Verify all 4 Ground-Truth and 3 Observational Plotly builders synchronize Dark and Light themes."""
    _, ds_b, _, _ = load_registered_benchmark(DEMO_BENCHMARK_ID)
    batch_b = score_dataset(ds_b, model_ids=["x_learner", "s_learner"])
    gt_res = run_ground_truth_evaluation(ds_b, batch_b.results, random_seed=42, n_random_draws=50)

    obs_df = _make_uploaded_observational_df(n=400, include_fake_gt=False)
    _, ds_obs, _ = validate_uploaded_dataset(obs_df, mode=OperatingMode.OBSERVATIONAL_AUDIT)
    assert ds_obs is not None
    batch_o = score_dataset(ds_obs, model_ids=["x_learner", "s_learner"])
    obs_res = run_observational_evaluation(ds_obs, batch_o.results, n_splits=2, random_state=42)

    for tokens in (DARK_THEME, LIGHT_THEME):
        f1 = build_gt_pehe_bias_chart(gt_res.metrics_df, tokens)
        f2 = build_gt_policy_value_chart(gt_res.policy_df, tokens)
        f3 = build_gt_decile_calibration_chart(gt_res.decile_calibration_df, tokens)
        f4 = build_gt_ite_error_chart(
            batch_b.results["x_learner"].uplift,
            ds_b.ground_truth_cols["true_uplift"].to_numpy(),  # type: ignore[union-attr]
            "x_learner",
            tokens,
        )
        f5 = build_obs_rloss_chart(obs_res.summary_metrics_df, tokens)
        f6 = build_obs_secondary_metric_chart(
            obs_res.summary_metrics_df, "IPW_Qini_Hajek_Mean", "IPW_Qini_Hajek_Std", "IPW-Qini", tokens
        )
        f7 = build_obs_love_plot(obs_res.covariate_balance_df, tokens)

        for fig in (f1, f2, f3, f4, f5, f6, f7):
            assert fig.layout.font.color == tokens.text_primary
            assert len(fig.data) >= 1


def test_apptest_causal_evaluation_verified_benchmark_workflow_and_theme_switch():
    """AppTest Journey 1: Empty -> Load Test B -> Run GT Eval -> verify metrics & invalidation -> Dark/Light."""
    at = AppTest.from_file(APP_MAIN_PATH, default_timeout=25)
    at.run()
    assert not at.exception

    # Navigate from Overview -> Causal Evaluation
    at.button(key="overview_goto_causal_eval").click().run()
    assert not at.exception
    assert any("No Eligible Dataset Loaded" in m.value for m in at.markdown)

    # Load CP10 Test B synthetic benchmark directly from Causal Evaluation empty state
    at.button(key="ce_empty_load_testB").click().run()
    assert not at.exception
    assert at.session_state["active_validated_dataset"].is_registry_verified_benchmark is True
    assert any("Verified Synthetic Benchmark" in m.value for m in at.markdown)

    # Select 200 draws for speed and run Ground-Truth evaluation across all 5 CP10 models
    at.selectbox(key="ce_gt_random_draws").select(200).run()
    at.button(key="ce_run_gt_btn").click().run()
    assert not at.exception
    gt_res = at.session_state["gt_eval_result"]
    assert gt_res is not None
    assert len(gt_res.metrics_df) == 5

    # Changing model selection invalidates displayed result (falls back cleanly to "Ready")
    at.multiselect(key="ce_gt_models_select").select("x_learner").unselect("t_learner").run()
    assert not at.exception
    assert any("Ground-Truth Evaluation Ready" in m.value for m in at.markdown)

    # Switch Dark -> Light -> Dark cleanly
    at.sidebar.button_group(key="sidebar_theme_switch").select("Light").run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "light"
    at.sidebar.button_group(key="sidebar_theme_switch").select("Dark").run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "dark"


def test_apptest_observational_upload_locks_ground_truth_and_runs_observational_audit():
    """AppTest Journey 2: Observational upload (even with fake GT cols) locks Regime A and runs Regime B cleanly."""
    at = AppTest.from_file(APP_MAIN_PATH, default_timeout=25)
    at.run()
    at.button(key="overview_goto_causal_eval").click().run()

    obs_df = _make_uploaded_observational_df(n=400, include_fake_gt=True)
    rep, ds, key = validate_uploaded_dataset(obs_df, mode=OperatingMode.OBSERVATIONAL_AUDIT)
    assert rep.is_valid and ds is not None
    set_active_dataset(
        dataset_key=key,
        label="obs_campaign_upload.csv",
        source="uploaded_file",
        report=rep,
        validated=ds,
        state=at.session_state,
    )
    at.run()
    assert not at.exception

    # 1. Switch to Ground-Truth Synthetic Benchmark -> MUST BE HARD LOCKED!
    at.button_group(key="ce_regime_switch").select("Ground-Truth Synthetic Benchmark (Verified Only)").run()
    assert not at.exception
    assert any("Ground-Truth Evaluation Locked" in m.value for m in at.markdown)
    assert at.session_state["gt_eval_result"] is None

    # 2. Switch to Observational Causal Audit -> Run 3-fold cross-fitted audit on X-Learner & Prop-OR-LogitBoost
    at.button_group(key="ce_regime_switch").select("Observational Causal Audit (No Ground Truth)").run()
    assert not at.exception
    at.multiselect(key="ce_obs_models_select").unselect("s_learner").unselect("t_learner").unselect("dr_learner").run()
    at.selectbox(key="ce_obs_n_splits").select(3).run()
    at.button(key="ce_run_obs_btn").click().run()
    assert not at.exception

    obs_res = at.session_state["obs_eval_result"]
    assert obs_res is not None
    assert len(obs_res.summary_metrics_df) == 2
    assert "PEHE" not in obs_res.summary_metrics_df.columns
    assert any("Strong ignorability" in m.value for m in at.markdown)

    # Light mode renders Observational Audit charts & tables cleanly
    at.sidebar.button_group(key="sidebar_theme_switch").select("Light").run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "light"
