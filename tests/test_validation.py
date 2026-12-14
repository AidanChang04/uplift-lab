"""Unit tests for src.app_core.validation."""

import numpy as np
import pandas as pd

from src.app_core.config import CANONICAL_FEATURES, OperatingMode
from src.app_core.validation import validate_dataset


def _make_valid_df(n: int = 50) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "customer_id": np.arange(1000, 1000 + n),
        "tenure_months": rng.integers(1, 121, size=n),
        "monthly_spend": rng.uniform(30.0, 180.0, size=n),
        "data_usage_gb": rng.uniform(8.0, 45.0, size=n),
        "call_minutes": rng.uniform(100.0, 550.0, size=n),
        "complaint_count": rng.integers(0, 4, size=n),
        "contract_type": rng.binomial(1, 0.65, size=n),
        "payment_delay": rng.integers(0, 3, size=n),
        "engagement_score": rng.uniform(5.0, 95.0, size=n),
        "churn_risk": rng.uniform(0.05, 0.95, size=n),
        "campaign_eligible": rng.binomial(1, 0.85, size=n),
    })


def test_valid_production_dataset_passes_with_zero_errors():
    df = _make_valid_df(50)
    rep, ds = validate_dataset(df, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep.is_valid
    assert ds is not None
    assert list(ds.features_raw.columns) == list(CANONICAL_FEATURES)
    assert ds.has_original_customer_id
    assert len(rep.errors) == 0


def test_missing_column_rejected():
    df = _make_valid_df(10).drop(columns=["monthly_spend"])
    rep, ds = validate_dataset(df, mode=OperatingMode.PRODUCTION_SCORING)
    assert not rep.is_valid
    assert ds is None
    assert any(e.code == "MISSING_FEATURES" for e in rep.errors)


def test_nan_inf_and_invalid_domain_rejected_with_row_indices():
    df = _make_valid_df(10)
    df.loc[2, "monthly_spend"] = np.nan
    df.loc[4, "data_usage_gb"] = np.inf
    df.loc[5, "churn_risk"] = 1.5
    df.loc[6, "contract_type"] = 2
    df["tenure_months"] = df["tenure_months"].astype(float)
    df.loc[7, "tenure_months"] = 12.5  # non-integer
    rep, ds = validate_dataset(df, mode=OperatingMode.PRODUCTION_SCORING)
    assert not rep.is_valid
    assert ds is None
    codes = {e.column: e.code for e in rep.errors}
    assert codes["monthly_spend"] == "MISSING_VALUE"
    assert codes["data_usage_gb"] == "INFINITE_VALUE"
    assert codes["churn_risk"] == "ABOVE_DOMAIN_MAX"
    assert codes["contract_type"] == "INVALID_BINARY_DOMAIN"
    assert codes["tenure_months"] == "NON_INTEGER_VALUE"
    # Verify row-level index capture
    by_col = {e.column: e for e in rep.errors}
    assert 2 in by_col["monthly_spend"].sample_row_indices
    assert 4 in by_col["data_usage_gb"].sample_row_indices


def test_ood_values_emit_soft_warnings_without_rejecting():
    df = _make_valid_df(40)
    # Valid domain values outside observed CP9 training range & shifted batch mean
    df.loc[0, "monthly_spend"] = 600.0  # > train_max 467.59 and > 4 SD
    df["data_usage_gb"] = df["data_usage_gb"] + 40.0  # strong batch mean shift
    rep, ds = validate_dataset(df, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep.is_valid  # MUST NOT reject valid domain observations!
    assert ds is not None
    assert rep.n_ood_rows >= 1
    warn_codes = {w.code for w in rep.ood_warnings}
    assert "OOD_RANGE_WARNING" in warn_codes
    assert "OOD_EXTREME_Z_WARNING" in warn_codes
    assert "OOD_DISTRIBUTION_SHIFT_WARNING" in warn_codes


def test_ground_truth_mode_requires_validated_benchmark_flag():
    df = _make_valid_df(20)
    df["p_control"] = 0.20
    df["p_treatment"] = 0.25
    df["true_uplift"] = 0.05
    # Without explicit validated benchmark confirmation, must fail
    rep_fail, ds_fail = validate_dataset(df, mode=OperatingMode.GROUND_TRUTH_BENCHMARK, is_validated_benchmark=False)
    assert not rep_fail.is_valid
    assert any(e.code == "UNVALIDATED_BENCHMARK" for e in rep_fail.errors)
    # With explicit confirmation, must pass and verify p1 - p0 == true_uplift
    rep_ok, ds_ok = validate_dataset(df, mode=OperatingMode.GROUND_TRUTH_BENCHMARK, is_validated_benchmark=True)
    assert rep_ok.is_valid and ds_ok is not None and ds_ok.ground_truth_cols is not None


def test_observational_mode_requires_both_arms():
    df = _make_valid_df(20)
    df["treatment"] = 1
    df["conversion"] = 0
    rep, ds = validate_dataset(df, mode=OperatingMode.OBSERVATIONAL_AUDIT)
    assert not rep.is_valid
    assert any(e.code == "SINGLE_TREATMENT_ARM" for e in rep.errors)
