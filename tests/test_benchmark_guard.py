"""Phase 3 security regression tests for trusted ground-truth benchmark provenance."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.app_core as app_core
import src.app_core.validation as val_mod
from src.app_core.config import (
    CP10_RESULTS_DIR,
    OperatingMode,
    VALIDATED_BENCHMARK_DATASETS,
)
from src.app_core.evaluation import evaluate_ground_truth
from src.app_core.inference import UpliftInferenceService
from src.app_core.validation import (
    UntrustedBenchmarkError,
    _BenchmarkProvenance,
    _build_synthetic_ground_truth_fixture,
    load_validated_benchmark,
    validate_dataset,
)


def _make_df_with_gt(n: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    p0 = rng.uniform(0.1, 0.4, size=n)
    p1 = np.clip(p0 + rng.uniform(-0.05, 0.10, size=n), 0.0, 1.0)
    return pd.DataFrame({
        "customer_id": np.arange(n),
        "tenure_months": rng.integers(1, 121, size=n),
        "monthly_spend": rng.uniform(30.0, 180.0, size=n),
        "data_usage_gb": rng.uniform(5.0, 45.0, size=n),
        "call_minutes": rng.uniform(100.0, 500.0, size=n),
        "complaint_count": rng.integers(0, 4, size=n),
        "contract_type": rng.binomial(1, 0.65, size=n),
        "payment_delay": rng.integers(0, 3, size=n),
        "engagement_score": rng.uniform(5.0, 95.0, size=n),
        "churn_risk": rng.uniform(0.05, 0.95, size=n),
        "campaign_eligible": rng.binomial(1, 0.85, size=n),
        "treatment": rng.binomial(1, 0.5, size=n),
        "conversion": rng.binomial(1, 0.3, size=n),
        "p_control": p0,
        "p_treatment": p1,
        "true_uplift": p1 - p0,
    })


def test_registered_cp10_testB_and_cp9_testA_benchmarks_accepted_and_numerically_identical():
    """Tests 1, 2, 7: Registered Test A and Test B benchmarks are accepted and match saved CP10 metrics identically."""
    svc = UpliftInferenceService()

    for benchmark_id, metrics_filename in (
        ("cp10_fresh_holdout_testB", "checkpoint10_testB_fresh_metrics.csv"),
        ("cp9_paired_testA", "checkpoint10_testA_cp9_metrics.csv"),
    ):
        rep, validated = load_validated_benchmark(benchmark_id)
        assert rep.is_valid
        assert len(validated.features_raw) == 20_000
        assert validated.mode == OperatingMode.GROUND_TRUTH_BENCHMARK
        assert validated.benchmark_id == benchmark_id
        assert validated.is_registry_verified_benchmark is True
        assert validated.ground_truth_cols is not None

        batch = svc.score(validated, model_ids=None)
        gt_res = evaluate_ground_truth(batch.validated_dataset, batch.results, random_seed=42, n_random_draws=50)
        got = gt_res.metrics_df.set_index("Model")
        saved = pd.read_csv(CP10_RESULTS_DIR / metrics_filename).set_index("Model")

        for model_name in saved.index:
            assert np.isclose(got.loc[model_name, "PEHE"], saved.loc[model_name, "PEHE"], atol=1e-12)
            assert np.isclose(got.loc[model_name, "MAE"], saved.loc[model_name, "MAE"], atol=1e-12)
            assert np.isclose(got.loc[model_name, "Spearman"], saved.loc[model_name, "Spearman"], atol=1e-12)


def test_arbitrary_dataframe_and_caller_flag_rejected_from_ground_truth_evaluation():
    """Tests 3 & 4: Arbitrary DataFrames (even with is_validated_benchmark=True) are rejected."""
    df = _make_df_with_gt(25)
    preds = {"Dummy": np.zeros(len(df))}

    # Default GROUND_TRUTH_BENCHMARK without flag fails validation directly
    rep_blk, ds_blk = validate_dataset(df, mode=OperatingMode.GROUND_TRUTH_BENCHMARK)
    assert not rep_blk.is_valid and ds_blk is None
    assert any(e.code == "UNVALIDATED_BENCHMARK" for e in rep_blk.errors)

    # Arbitrary DataFrame in PRODUCTION_SCORING with valid-looking GT columns is rejected
    rep_prod, ds_prod = validate_dataset(df, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep_prod.is_valid and ds_prod is not None
    with pytest.raises(UntrustedBenchmarkError, match="restricted strictly"):
        evaluate_ground_truth(ds_prod, preds)

    # Arbitrary DataFrame where caller explicitly passes is_validated_benchmark=True is STILL rejected!
    rep_flag, ds_flag = validate_dataset(
        df, mode=OperatingMode.GROUND_TRUTH_BENCHMARK, is_validated_benchmark=True
    )
    assert rep_flag.is_valid and ds_flag is not None
    assert ds_flag.is_registry_verified_benchmark is False
    assert any(n.code == "UNVERIFIED_BENCHMARK_PROVENANCE" for n in rep_flag.info_notes)
    with pytest.raises(UntrustedBenchmarkError, match="load_validated_benchmark"):
        evaluate_ground_truth(ds_flag, preds)

    # Same bypass attempt via UpliftInferenceService.score(..., is_validated_benchmark=True) is rejected!
    svc = UpliftInferenceService()
    batch_flag = svc.score(
        df, model_ids=["x_learner"], mode=OperatingMode.GROUND_TRUTH_BENCHMARK, is_validated_benchmark=True
    )
    with pytest.raises(UntrustedBenchmarkError, match="load_validated_benchmark"):
        evaluate_ground_truth(batch_flag.validated_dataset, batch_flag.results)


def test_observational_dataset_cannot_access_ground_truth_evaluation():
    """Test 5: Observational datasets are blocked from ground-truth evaluation."""
    df = _make_df_with_gt(25)
    rep_obs, ds_obs = validate_dataset(df, mode=OperatingMode.OBSERVATIONAL_AUDIT)
    assert rep_obs.is_valid and ds_obs is not None
    assert ds_obs.ground_truth_cols is None
    assert ds_obs.is_registry_verified_benchmark is False

    with pytest.raises(UntrustedBenchmarkError, match="restricted strictly"):
        evaluate_ground_truth(ds_obs, {"Dummy": np.zeros(len(df))})


def test_forged_or_modified_provenance_and_tampered_files_rejected(tmp_path: Path, monkeypatch):
    """Test 6: Forged tokens, read-only property bypass, post-load mutations, and tampered files all fail."""
    # Unknown benchmark ID rejected
    with pytest.raises(KeyError, match="Unknown benchmark_id"):
        load_validated_benchmark("nonexistent_benchmark")

    # Tampered benchmark parquet on disk rejected via SHA-256 mismatch
    fake_file = tmp_path / "tampered.parquet"
    fake_file.write_bytes(b"not-the-real-benchmark")
    patched = dict(VALIDATED_BENCHMARK_DATASETS)
    patched["cp10_fresh_holdout_testB"] = {
        **VALIDATED_BENCHMARK_DATASETS["cp10_fresh_holdout_testB"],
        "path": fake_file,
    }
    monkeypatch.setattr(val_mod, "VALIDATED_BENCHMARK_DATASETS", patched)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        load_validated_benchmark("cp10_fresh_holdout_testB")
    monkeypatch.undo()

    # Read-only property cannot be freely assigned
    df = _make_df_with_gt(15)
    _, ds_flag = validate_dataset(df, mode=OperatingMode.GROUND_TRUTH_BENCHMARK, is_validated_benchmark=True)
    assert ds_flag is not None
    with pytest.raises(AttributeError):
        ds_flag.is_registry_verified_benchmark = True  # type: ignore[misc]

    # Forged _BenchmarkProvenance token with wrong seal is rejected
    ds_flag.benchmark_id = "cp10_fresh_holdout_testB"
    ds_flag._benchmark_provenance = _BenchmarkProvenance(
        benchmark_id="cp10_fresh_holdout_testB",
        source="registered_benchmark",
        dataset_sha256=str(VALIDATED_BENCHMARK_DATASETS["cp10_fresh_holdout_testB"]["dataset_sha256"]),
        n_rows=len(df),
        gt_digest="fake",
        _seal=object(),
    )
    assert ds_flag.is_registry_verified_benchmark is False
    with pytest.raises(UntrustedBenchmarkError, match="registry-verified"):
        evaluate_ground_truth(ds_flag, {"Dummy": np.zeros(len(df))})

    # Post-load mutation of benchmark_id on a legitimately loaded benchmark is rejected
    _, ds_real = load_validated_benchmark("cp10_fresh_holdout_testB")
    ds_real.benchmark_id = "cp9_paired_testA"
    assert ds_real.is_registry_verified_benchmark is False
    with pytest.raises(UntrustedBenchmarkError, match="Benchmark ID mismatch"):
        evaluate_ground_truth(ds_real, {"Dummy": np.zeros(len(ds_real.features_raw))})

    # Post-load mutation of ground_truth_cols on a legitimately loaded benchmark is rejected
    _, ds_mut = load_validated_benchmark("cp10_fresh_holdout_testB")
    assert ds_mut.ground_truth_cols is not None
    ds_mut.ground_truth_cols.loc[0, "true_uplift"] = 0.999
    assert ds_mut.is_registry_verified_benchmark is False
    with pytest.raises(UntrustedBenchmarkError, match="modified after provenance verification"):
        evaluate_ground_truth(ds_mut, {"Dummy": np.zeros(len(ds_mut.features_raw))})


def test_controlled_synthetic_test_fixture_mechanism_only():
    """Test 8: Synthetic fixtures work ONLY via the non-public test helper and remain strictly isolated."""
    # Must NOT be exposed in public __all__ or as a user-facing OperatingMode
    assert "_build_synthetic_ground_truth_fixture" not in app_core.__all__
    assert all("fixture" not in m.value for m in OperatingMode)

    df = _make_df_with_gt(10)
    # Set deterministic ground truth for exact hand-computed verification
    p0 = np.full(10, 0.20)
    tau = np.array([0.10, 0.08, 0.06, 0.04, 0.02, 0.00, -0.02, -0.04, -0.06, -0.08])
    df["p_control"] = p0
    df["p_treatment"] = p0 + tau
    df["true_uplift"] = tau

    # 1. Default public path with is_validated_benchmark=True MUST reject this synthetic DataFrame
    _, ds_unverified = validate_dataset(
        df, mode=OperatingMode.GROUND_TRUTH_BENCHMARK, is_validated_benchmark=True
    )
    assert ds_unverified is not None
    with pytest.raises(UntrustedBenchmarkError):
        evaluate_ground_truth(ds_unverified, {"Perfect": tau})

    # 2. Controlled test-only fixture helper enables exact metric unit testing
    rep, ds_fix = _build_synthetic_ground_truth_fixture(df, fixture_name="unit_metric_check")
    assert rep.is_valid
    # Crucially, a test fixture is NOT reported as a registry-verified benchmark!
    assert ds_fix.is_registry_verified_benchmark is False
    assert ds_fix.benchmark_id == "test_fixture:unit_metric_check"

    res = evaluate_ground_truth(ds_fix, {"Perfect": tau, "Shifted": tau + 0.02}, budget_pcts=(20.0, 100.0))
    m = res.metrics_df.set_index("Model")
    assert math.isclose(m.loc["Perfect", "PEHE"], 0.0, abs_tol=1e-15)
    assert math.isclose(m.loc["Perfect", "MAE"], 0.0, abs_tol=1e-15)
    assert math.isclose(m.loc["Shifted", "PEHE"], 0.02, abs_tol=1e-15)
    assert math.isclose(m.loc["Shifted", "Mean_Bias"], 0.02, abs_tol=1e-15)

    # Empty predictions still rejected cleanly on trusted fixture
    with pytest.raises(ValueError, match="At least one model prediction"):
        evaluate_ground_truth(ds_fix, {})

    # Even a test fixture detects post-creation ground-truth mutation
    assert ds_fix.ground_truth_cols is not None
    ds_fix.ground_truth_cols.loc[0, "true_uplift"] = 0.5
    with pytest.raises(UntrustedBenchmarkError, match="modified after provenance verification"):
        evaluate_ground_truth(ds_fix, {"Perfect": tau})


def test_ground_truth_schema_invariants_still_enforced():
    """Verify inconsistent true_uplift or out-of-bounds probabilities are still rejected."""
    df = _make_df_with_gt(15)

    df_bad = df.copy()
    df_bad.loc[0, "true_uplift"] = df_bad.loc[0, "true_uplift"] + 0.05
    with pytest.raises(ValueError, match="INCONSISTENT_GROUND_TRUTH"):
        _build_synthetic_ground_truth_fixture(df_bad, fixture_name="bad_consistency")

    df_oob = df.copy()
    df_oob.loc[0, "p_treatment"] = 1.2
    df_oob.loc[0, "true_uplift"] = df_oob.loc[0, "p_treatment"] - df_oob.loc[0, "p_control"]
    with pytest.raises(ValueError, match="INVALID_PROBABILITY_BOUNDS"):
        _build_synthetic_ground_truth_fixture(df_oob, fixture_name="bad_bounds")
