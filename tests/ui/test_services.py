"""Unit & integration tests for thin application services and cached benchmark immutability."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services import (
    DEMO_BENCHMARK_ID,
    build_ranked_outputs,
    build_target_audience_dataframe,
    check_observational_eligibility,
    extract_customer_profile,
    find_optimal_policy,
    get_benchmark_integrity_table,
    get_frozen_manifest,
    get_model_integrity_table,
    get_runtime_environment_table,
    load_registered_benchmark,
    make_sample_csv_template,
    parse_uploaded_file,
    run_ground_truth_evaluation,
    run_parity_audit,
    score_dataset,
    simulate_budget,
    simulate_curve,
    validate_uploaded_dataset,
)
from src.app_core.config import (
    CANONICAL_FEATURES,
    GROUND_TRUTH_COLS,
    MODEL_SPECS,
    OBSERVATIONAL_COLS,
    OPTIONAL_TRUE_PROPENSITY_COL,
    OperatingMode,
)
from src.app_core.policy import CampaignEconomics
from src.app_core.validation import UntrustedBenchmarkError


def test_cached_benchmark_immutability_and_provenance_isolation():
    """Regression test: mutating a returned benchmark copy must NEVER mutate the cached resource
    and must immediately invalidate provenance on the mutated copy only."""
    rep1, ds1, key1, label1 = load_registered_benchmark(DEMO_BENCHMARK_ID)
    assert rep1.is_valid
    assert ds1.is_registry_verified_benchmark is True
    assert ds1.benchmark_id == DEMO_BENCHMARK_ID
    assert "Test B" in label1 and key1.startswith("benchmark:cp10_fresh_holdout_testB:")

    orig_spend_0 = float(ds1.features_raw.loc[0, "monthly_spend"])
    orig_gt_0 = float(ds1.ground_truth_cols.loc[0, "true_uplift"])  # type: ignore[union-attr]
    orig_cid_0 = ds1.customer_ids.iloc[0]

    # Aggressively mutate every mutable container on the returned copy
    ds1.features_raw.loc[0, "monthly_spend"] = 9999.0
    ds1.ground_truth_cols.loc[0, "true_uplift"] = 0.777  # type: ignore[union-attr]
    ds1.customer_ids.iloc[0] = -999
    if rep1.ood_row_mask is not None:
        rep1.ood_row_mask[0] = True
    ds1.benchmark_id = "tampered_id"

    # 1. Mutated copy immediately loses provenance and is rejected by evaluate_ground_truth
    assert ds1.is_registry_verified_benchmark is False
    with pytest.raises(UntrustedBenchmarkError):
        run_ground_truth_evaluation(ds1, {"X-Learner": np.zeros(len(ds1.features_raw))})

    # 2. Subsequent load from @st.cache_resource is 100% unmutated and passes provenance + evaluation!
    rep2, ds2, key2, _ = load_registered_benchmark(DEMO_BENCHMARK_ID)
    assert key2 == key1
    assert ds2.is_registry_verified_benchmark is True
    assert ds2.benchmark_id == DEMO_BENCHMARK_ID
    assert float(ds2.features_raw.loc[0, "monthly_spend"]) == orig_spend_0
    assert float(ds2.ground_truth_cols.loc[0, "true_uplift"]) == orig_gt_0  # type: ignore[union-attr]
    assert ds2.customer_ids.iloc[0] == orig_cid_0
    assert ds2 is not ds1
    assert ds2.features_raw is not ds1.features_raw
    assert ds2.ground_truth_cols is not ds1.ground_truth_cols


def test_sample_csv_template_contains_only_10_canonical_features_and_validates_cleanly():
    df_sample, csv_bytes = make_sample_csv_template(n_rows=25, seed=42)
    assert len(df_sample) == 25
    assert list(df_sample.columns) == list(CANONICAL_FEATURES)

    # Must contain ZERO label or ground-truth columns
    forbidden = set(OBSERVATIONAL_COLS) | set(GROUND_TRUTH_COLS) | {OPTIONAL_TRUE_PROPENSITY_COL}
    assert forbidden.isdisjoint(df_sample.columns)

    # Round-trip through upload parser and validator in PRODUCTION_SCORING mode
    parsed = parse_uploaded_file(csv_bytes, "uplift_lab_sample_25.csv")
    rep, ds, key = validate_uploaded_dataset(parsed, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep.is_valid and ds is not None
    assert len(rep.errors) == 0
    assert len(rep.ood_warnings) == 0
    assert rep.n_ood_rows == 0
    assert key.startswith("upload:production_scoring:")


def test_upload_service_blocks_ground_truth_mode_and_bad_formats():
    df_sample, _ = make_sample_csv_template(n_rows=10, seed=7)
    with pytest.raises(ValueError, match="cannot use GROUND_TRUTH_BENCHMARK"):
        validate_uploaded_dataset(df_sample, mode=OperatingMode.GROUND_TRUTH_BENCHMARK)

    with pytest.raises(ValueError, match="empty"):
        parse_uploaded_file(b"", "empty.csv")
    with pytest.raises(ValueError, match="Unsupported file format"):
        parse_uploaded_file(b"abc", "data.xlsx")


def test_scoring_ranking_policy_and_profile_services_end_to_end():
    df_sample, _ = make_sample_csv_template(n_rows=25, seed=42)
    rep, ds, _ = validate_uploaded_dataset(df_sample, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep.is_valid and ds is not None

    batch = score_dataset(ds, model_ids=["x_learner", "propensity_or_logit_boost"])
    assert set(batch.results.keys()) == {"x_learner", "propensity_or_logit_boost"}

    ranked, deciles = build_ranked_outputs(batch, "x_learner")
    assert len(ranked) == 25
    assert "pred_propensity" in ranked.columns
    assert "pred_p_control" not in ranked.columns  # X-Learner does not emit potential probabilities
    assert int(deciles["customers"].sum()) == 25

    prof = extract_customer_profile(batch, row_index=0)
    assert len(prof["features_df"]) == 10
    m_df = prof["models_df"].set_index("model_id")
    assert pd.isna(m_df.loc["x_learner", "Pred_P_Control"])
    assert pd.notna(m_df.loc["propensity_or_logit_boost", "Pred_P_Control"])

    econ = CampaignEconomics(conversion_value=50.0, contact_cost=0.50, offer_cost=0.25)
    sim, target_df = build_target_audience_dataframe(batch, "x_learner", budget_pct=20.0, economics=econ)
    assert len(target_df) == sim.customers_targeted == 5
    curve = simulate_curve(batch.results["x_learner"].uplift, economics=econ)
    assert len(curve) == 7
    opt = find_optimal_policy(batch.results["x_learner"].uplift, economics=econ)
    assert opt.model_est_net_return >= simulate_budget(batch.results["x_learner"].uplift, 20.0, econ).model_est_net_return - 1e-12

    eligible, msg = check_observational_eligibility(ds)
    assert not eligible
    assert "treatment" in msg


def test_system_service_integrity_manifest_and_exact_zero_parity():
    manifest = get_frozen_manifest()
    assert manifest["freeze_status"] == "FROZEN_BEFORE_TEST_EVALUATION"
    # Mutating returned manifest copy does not mutate registry manifest
    manifest["freeze_status"] = "MUTATED"
    assert get_frozen_manifest()["freeze_status"] == "FROZEN_BEFORE_TEST_EVALUATION"

    mod_df = get_model_integrity_table()
    assert len(mod_df) == len(MODEL_SPECS)
    assert (mod_df["Status"] == "PASS").all()

    bench_df = get_benchmark_integrity_table()
    assert len(bench_df) == 2
    assert (bench_df["Status"] == "PASS").all()

    parity_df = run_parity_audit()
    assert len(parity_df) == len(MODEL_SPECS)
    assert (parity_df["Status"] == "PASS").all()
    assert (parity_df["TestA_Max_Abs_Diff"] == 0.0).all()
    assert (parity_df["TestB_Max_Abs_Diff"] == 0.0).all()

    env_df = get_runtime_environment_table()
    assert "streamlit" in set(env_df["Package"])
