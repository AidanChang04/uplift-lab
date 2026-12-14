"""Unit tests for src.app_core.evaluation (ground-truth restrictions & observational path)."""

import numpy as np
import pandas as pd
import pytest

from src.app_core.config import (
    CP10_FRESH_TEST_PATH,
    CP10_RESULTS_DIR,
    OperatingMode,
)
from src.app_core.evaluation import evaluate_ground_truth, evaluate_observational
from src.app_core.inference import UpliftInferenceService
from src.app_core.validation import load_validated_benchmark, validate_dataset


def test_ground_truth_eval_blocked_in_production_and_observational_modes():
    sample = pd.read_parquet(CP10_FRESH_TEST_PATH).head(300)
    svc = UpliftInferenceService()

    # Production mode -> must refuse ground-truth evaluation
    batch_prod = svc.score(sample, model_ids=["x_learner"], mode=OperatingMode.PRODUCTION_SCORING)
    with pytest.raises(ValueError, match="restricted strictly"):
        evaluate_ground_truth(batch_prod.validated_dataset, batch_prod.results)

    # Observational mode -> must refuse ground-truth evaluation
    batch_obs = svc.score(sample, model_ids=["x_learner"], mode=OperatingMode.OBSERVATIONAL_AUDIT)
    with pytest.raises(ValueError, match="restricted strictly"):
        evaluate_ground_truth(batch_obs.validated_dataset, batch_obs.results)


def test_ground_truth_eval_matches_saved_cp10_testB_metrics():
    rep, validated_testB = load_validated_benchmark("cp10_fresh_holdout_testB")
    assert rep.is_valid and validated_testB.is_registry_verified_benchmark
    saved_metrics = pd.read_csv(CP10_RESULTS_DIR / "checkpoint10_testB_fresh_metrics.csv").set_index("Model")
    svc = UpliftInferenceService()
    batch = svc.score(validated_testB, model_ids=None)
    gt_res = evaluate_ground_truth(batch.validated_dataset, batch.results, random_seed=2035, n_random_draws=200)
    got = gt_res.metrics_df.set_index("Model")

    for model_name in saved_metrics.index:
        assert np.isclose(got.loc[model_name, "PEHE"], saved_metrics.loc[model_name, "PEHE"], atol=1e-12)
        assert np.isclose(got.loc[model_name, "MAE"], saved_metrics.loc[model_name, "MAE"], atol=1e-12)
        assert np.isclose(got.loc[model_name, "Spearman"], saved_metrics.loc[model_name, "Spearman"], atol=1e-12)

    assert "Oracle (true_uplift)" in set(gt_res.policy_df["Policy"])


def test_observational_eval_rejects_production_mode_and_tiny_samples():
    sample = pd.read_parquet(CP10_FRESH_TEST_PATH).head(50)
    svc = UpliftInferenceService()

    batch_prod = svc.score(sample, model_ids=["x_learner"], mode=OperatingMode.PRODUCTION_SCORING)
    with pytest.raises(ValueError, match="Observational evaluation requires"):
        evaluate_observational(batch_prod.validated_dataset, batch_prod.results)

    batch_tiny_obs = svc.score(sample, model_ids=["x_learner"], mode=OperatingMode.OBSERVATIONAL_AUDIT)
    with pytest.raises(ValueError, match="at least 200 rows"):
        evaluate_observational(batch_tiny_obs.validated_dataset, batch_tiny_obs.results)


def test_observational_eval_runs_cleanly_without_ground_truth_columns():
    # Strip all ground-truth columns so it represents authentic real-world observational data
    obs_df = pd.read_parquet(CP10_FRESH_TEST_PATH).head(1200).drop(
        columns=["p_control", "p_treatment", "true_uplift", "true_propensity"]
    )
    svc = UpliftInferenceService()
    batch = svc.score(
        obs_df,
        model_ids=["x_learner", "propensity_or_logit_boost"],
        mode=OperatingMode.OBSERVATIONAL_AUDIT,
    )
    obs_res = evaluate_observational(batch.validated_dataset, batch.results, n_splits=3, random_state=42)

    assert set(obs_res.summary_metrics_df["Model"]) == {"X-Learner", "Propensity-OR-LogitBoost"}
    assert "PEHE" not in obs_res.summary_metrics_df.columns
    assert "R_Loss_Mean" in obs_res.summary_metrics_df.columns
    assert "IPW_Qini_Hajek_Mean" in obs_res.summary_metrics_df.columns
    assert "DR_Qini_Mean" in obs_res.summary_metrics_df.columns
    assert obs_res.propensity_summary["max_abs_smd_after_ipw"] < obs_res.propensity_summary["max_abs_smd_before_ipw"]
    assert len(obs_res.causal_assumptions) >= 3
