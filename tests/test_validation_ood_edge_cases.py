"""Phase 3 edge-case tests for config reference stats, data validation, and OOD monitoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.app_core.config import (
    CANONICAL_FEATURES,
    CP9_DATASET_PATH,
    CP10_FRESH_TEST_PATH,
    FEATURE_SPECS,
    OperatingMode,
)
from src.app_core.preprocessing import prepare_canonical_dataframe, prepare_numpy_matrix
from src.app_core.validation import validate_dataset


def _make_base_df(n: int = 40, seed: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "customer_id": [f"CUST_{i:04d}" for i in range(n)],
        "tenure_months": rng.integers(1, 121, size=n),
        "monthly_spend": rng.uniform(35.0, 175.0, size=n),
        "data_usage_gb": rng.uniform(8.0, 42.0, size=n),
        "call_minutes": rng.uniform(90.0, 520.0, size=n),
        "complaint_count": rng.integers(0, 4, size=n),
        "contract_type": rng.binomial(1, 0.65, size=n),
        "payment_delay": rng.integers(0, 3, size=n),
        "engagement_score": rng.uniform(10.0, 90.0, size=n),
        "churn_risk": rng.uniform(0.05, 0.95, size=n),
        "campaign_eligible": rng.binomial(1, 0.85, size=n),
    })


def test_empty_dataset_and_single_row_dataset():
    # Empty DataFrame -> rejected with EMPTY_DATASET
    empty_df = _make_base_df(5).iloc[:0].copy()
    rep_e, ds_e = validate_dataset(empty_df, mode=OperatingMode.PRODUCTION_SCORING)
    assert not rep_e.is_valid
    assert ds_e is None
    assert any(e.code == "EMPTY_DATASET" for e in rep_e.errors)

    # Single-row in-distribution dataset -> valid, finite summary, no batch-shift false alarms
    one_df = _make_base_df(1)
    rep_1, ds_1 = validate_dataset(one_df, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep_1.is_valid and ds_1 is not None
    assert len(ds_1.features_raw) == 1
    assert rep_1.ood_feature_summary is not None and len(rep_1.ood_feature_summary) == 10
    assert not any(w.code == "OOD_DISTRIBUTION_SHIFT_WARNING" for w in rep_1.ood_warnings)

    # Single-row extreme outlier -> still valid (soft warning only!)
    one_ood = one_df.copy()
    one_ood.loc[0, "monthly_spend"] = 700.0
    rep_1o, ds_1o = validate_dataset(one_ood, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep_1o.is_valid and ds_1o is not None
    assert rep_1o.n_ood_rows == 1
    warn_codes = {w.code for w in rep_1o.ood_warnings}
    assert "OOD_RANGE_WARNING" in warn_codes
    assert "OOD_EXTREME_Z_WARNING" in warn_codes


def test_extra_columns_duplicate_columns_and_duplicate_customer_ids():
    df = _make_base_df(20)
    df["crm_region"] = "North"
    df["legacy_score"] = 123.45

    rep, ds = validate_dataset(df, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep.is_valid and ds is not None
    assert list(ds.features_raw.columns) == list(CANONICAL_FEATURES)
    assert any(n.code == "EXTRA_COLUMNS_IGNORED" for n in rep.info_notes)

    # Duplicate column names rejected
    df_dup_col = pd.concat([df, df[["monthly_spend"]]], axis=1)
    rep_dc, ds_dc = validate_dataset(df_dup_col, mode=OperatingMode.PRODUCTION_SCORING)
    assert not rep_dc.is_valid and ds_dc is None
    assert any(e.code == "DUPLICATE_COLUMNS" for e in rep_dc.errors)

    # Duplicate customer IDs produce soft warning while preserving row order & IDs
    df_dup_id = _make_base_df(10)
    df_dup_id.loc[3, "customer_id"] = df_dup_id.loc[0, "customer_id"]
    rep_di, ds_di = validate_dataset(df_dup_id, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep_di.is_valid and ds_di is not None
    assert any(w.code == "DUPLICATE_CUSTOMER_ID" for w in rep_di.ood_warnings)
    assert list(ds_di.customer_ids) == list(df_dup_id["customer_id"])


def test_non_numeric_strings_booleans_and_domain_violations():
    # Non-numeric string in continuous column
    df_str = _make_base_df(10)
    df_str["monthly_spend"] = df_str["monthly_spend"].astype(object)
    df_str.loc[1, "monthly_spend"] = "not_a_number"
    rep_s, _ = validate_dataset(df_str, mode=OperatingMode.PRODUCTION_SCORING)
    assert not rep_s.is_valid
    assert any(e.code == "NON_NUMERIC_VALUE" and e.column == "monthly_spend" for e in rep_s.errors)

    # Boolean dtype masquerading as continuous/integer column -> rejected
    df_bool_bad = _make_base_df(10)
    df_bool_bad["tenure_months"] = [True, False] * 5
    rep_b, _ = validate_dataset(df_bool_bad, mode=OperatingMode.PRODUCTION_SCORING)
    assert not rep_b.is_valid
    assert any(e.code == "NON_NUMERIC_VALUE" and e.column == "tenure_months" for e in rep_b.errors)

    # Boolean dtype in binary column -> allowed and cleanly coerced to int64 0/1
    df_bool_ok = _make_base_df(10)
    df_bool_ok["campaign_eligible"] = [True, False] * 5
    rep_bo, ds_bo = validate_dataset(df_bool_ok, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep_bo.is_valid and ds_bo is not None
    assert set(ds_bo.features_raw["campaign_eligible"].unique()) == {0, 1}
    assert ds_bo.features_raw["campaign_eligible"].dtype == np.int64

    # Negative count & below domain min
    df_neg = _make_base_df(10)
    df_neg.loc[0, "complaint_count"] = -1
    df_neg.loc[1, "engagement_score"] = 100.5
    rep_n, _ = validate_dataset(df_neg, mode=OperatingMode.PRODUCTION_SCORING)
    assert not rep_n.is_valid
    codes = {e.column: e.code for e in rep_n.errors}
    assert codes["complaint_count"] == "BELOW_DOMAIN_MIN"
    assert codes["engagement_score"] == "ABOVE_DOMAIN_MAX"


def test_empirical_reference_stats_exact_and_no_false_ood_alarms_on_in_distribution_data():
    """Verify FEATURE_SPECS match CP9 80k train exactly and produce zero false alarms on train / minimal on Test B."""
    cp9 = pd.read_parquet(CP9_DATASET_PATH)
    tr = cp9[cp9["split"] == "train"].reset_index(drop=True)

    for col in CANONICAL_FEATURES:
        s = tr[col].to_numpy(dtype=np.float64)
        sp = FEATURE_SPECS[col]
        assert np.isclose(s.min(), sp.train_min, rtol=0.0, atol=1e-12)
        assert np.isclose(s.max(), sp.train_max, rtol=0.0, atol=1e-12)
        assert np.isclose(s.mean(), sp.train_mean, rtol=0.0, atol=1e-12)
        assert np.isclose(s.std(ddof=1), sp.train_std, rtol=0.0, atol=1e-12)
        assert np.isclose(np.quantile(s, 0.01), sp.train_q01, rtol=0.0, atol=1e-12)
        assert np.isclose(np.quantile(s, 0.99), sp.train_q99, rtol=0.0, atol=1e-12)

    # CP9 training data itself must emit 0 OOD warnings and 0 OOD rows
    rep_tr, _ = validate_dataset(tr, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep_tr.is_valid
    assert len(rep_tr.ood_warnings) == 0
    assert rep_tr.n_ood_rows == 0

    # Fresh 20,000-row in-distribution Test B must not trigger distribution shift or excessive false alarms
    testB = pd.read_parquet(CP10_FRESH_TEST_PATH)
    rep_b, _ = validate_dataset(testB, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep_b.is_valid
    warn_codes = [w.code for w in rep_b.ood_warnings]
    assert "OOD_DISTRIBUTION_SHIFT_WARNING" not in warn_codes
    assert "OOD_TAIL_CONCENTRATION_WARNING" not in warn_codes
    assert rep_b.n_ood_rows < 20  # < 0.1% of 20k


def test_shifted_customer_segment_remains_valid_with_interpretable_warnings():
    """A shifted VIP customer segment must NOT be rejected; it must remain valid with clear OOD shift warnings."""
    rng = np.random.default_rng(77)
    n = 120
    vip_df = pd.DataFrame({
        "customer_id": np.arange(9000, 9000 + n),
        "tenure_months": rng.integers(85, 121, size=n),        # long-tenure VIPs (> +1.0 SD)
        "monthly_spend": rng.uniform(180.0, 320.0, size=n),    # high spend (> +2.5 SD)
        "data_usage_gb": rng.uniform(40.0, 90.0, size=n),      # heavy data users
        "call_minutes": rng.uniform(450.0, 900.0, size=n),
        "complaint_count": np.zeros(n, dtype=np.int64),
        "contract_type": np.ones(n, dtype=np.int64),
        "payment_delay": np.zeros(n, dtype=np.int64),
        "engagement_score": rng.uniform(75.0, 99.0, size=n),
        "churn_risk": rng.uniform(0.01, 0.20, size=n),
        "campaign_eligible": np.ones(n, dtype=np.int64),
    })

    rep, ds = validate_dataset(vip_df, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep.is_valid, "Shifted but domain-valid segment must NOT be rejected."
    assert ds is not None
    shift_cols = {w.column for w in rep.ood_warnings if w.code == "OOD_DISTRIBUTION_SHIFT_WARNING"}
    assert "monthly_spend" in shift_cols
    assert "tenure_months" in shift_cols


def test_column_order_invariance_in_validation_and_preprocessing():
    df = _make_base_df(25)
    df_rev = df[list(reversed(df.columns))].copy()

    rep1, ds1 = validate_dataset(df, mode=OperatingMode.PRODUCTION_SCORING)
    rep2, ds2 = validate_dataset(df_rev, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep1.is_valid and rep2.is_valid and ds1 is not None and ds2 is not None

    X1 = prepare_canonical_dataframe(ds1)
    X2 = prepare_canonical_dataframe(ds2)
    pd.testing.assert_frame_equal(X1, X2)
    assert np.array_equal(prepare_numpy_matrix(X1), prepare_numpy_matrix(X2))
