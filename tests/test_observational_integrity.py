"""Phase 3 tests auditing observational evaluation integrity, OOF isolation, and causal metrics."""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

import src.app_core.evaluation as eval_mod
from src.app_core.config import CANONICAL_FEATURES, CP10_FRESH_TEST_PATH, OperatingMode
from src.app_core.evaluation import (
    OBSERVATIONAL_CAUSAL_ASSUMPTIONS,
    evaluate_observational,
)
from src.app_core.validation import validate_dataset
from src.evaluation.causal_selection import (
    compute_dr_criteria,
    compute_ipw_qini,
    compute_r_loss,
    fit_fold_causal_nuisances,
    verify_causal_selection_criteria,
)


def _make_obs_df(n: int = 360, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "customer_id": np.arange(5000, 5000 + n),
        "tenure_months": rng.integers(1, 121, size=n),
        "monthly_spend": rng.uniform(25.0, 220.0, size=n),
        "data_usage_gb": rng.uniform(5.0, 55.0, size=n),
        "call_minutes": rng.uniform(60.0, 650.0, size=n),
        "complaint_count": rng.integers(0, 5, size=n),
        "contract_type": rng.binomial(1, 0.65, size=n),
        "payment_delay": rng.integers(0, 4, size=n),
        "engagement_score": rng.uniform(5.0, 95.0, size=n),
        "churn_risk": rng.uniform(0.05, 0.95, size=n),
        "campaign_eligible": rng.binomial(1, 0.85, size=n),
    })
    # Confounded treatment assignment depending on monthly_spend and churn_risk
    logits_t = -0.3 + 0.008 * (df["monthly_spend"] - 100.0) - 0.8 * (df["churn_risk"] - 0.5)
    e_true = 1.0 / (1.0 + np.exp(-logits_t))
    t = rng.binomial(1, np.clip(e_true, 0.15, 0.85))
    p0 = 1.0 / (1.0 + np.exp(-(-1.2 + 0.005 * df["monthly_spend"] + 0.4 * df["churn_risk"])))
    tau = 0.05 + 0.08 * (df["engagement_score"] / 100.0 - 0.5)
    p1 = np.clip(p0 + tau, 0.01, 0.99)
    y = np.where(t == 1, rng.binomial(1, p1), rng.binomial(1, p0))
    df["treatment"] = t.astype(np.int64)
    df["conversion"] = y.astype(np.int64)
    return df


def test_oof_nuisance_fitting_is_strictly_fold_isolated_and_outcome_leakage_free(monkeypatch):
    """Prove validation outcomes never enter their own nuisance predictions during cross-fitting."""
    df = _make_obs_df(n=300, seed=7)
    rep, ds = validate_dataset(df, mode=OperatingMode.OBSERVATIONAL_AUDIT)
    assert rep.is_valid and ds is not None

    rng = np.random.default_rng(7)
    preds = {"DummyModel": rng.uniform(-0.05, 0.12, size=len(df))}

    recorded_folds: List[Dict[str, Any]] = []
    orig_fit = fit_fold_causal_nuisances

    def spy_fit(*args, **kwargs):
        out = orig_fit(*args, **kwargs)
        recorded_folds.append({
            "train_ids": np.asarray(kwargs["train_ids"]).copy(),
            "val_ids": np.asarray(kwargs["val_ids"]).copy(),
            "e_va": out["e_va"].copy(),
            "m_va": out["m_va"].copy(),
            "mu0_va": out["mu0_va"].copy(),
            "mu1_va": out["mu1_va"].copy(),
        })
        return out

    monkeypatch.setattr(eval_mod, "fit_fold_causal_nuisances", spy_fit)
    res = evaluate_observational(ds, preds, n_splits=3, random_state=42)

    assert len(recorded_folds) == 3
    all_val_ids = []
    for f in recorded_folds:
        # Strict disjointness in every fold
        assert np.intersect1d(f["train_ids"], f["val_ids"]).size == 0
        assert len(f["train_ids"]) + len(f["val_ids"]) == len(df)
        all_val_ids.append(f["val_ids"])
    # Every customer evaluated out-of-fold exactly once
    concat_val = np.sort(np.concatenate(all_val_ids))
    assert np.array_equal(concat_val, np.arange(len(df)))

    # Perturbation test on Fold 1: flip ALL validation y and t on Fold 1; refitting Fold 1
    # nuisances on Fold 1 training rows MUST produce bit-for-bit identical validation nuisances!
    f1 = recorded_folds[0]
    tr_idx, va_idx = f1["train_ids"], f1["val_ids"]
    X_full = ds.features_raw.reset_index(drop=True)
    t_orig = ds.observational_cols["treatment"].to_numpy().copy()
    y_orig = ds.observational_cols["conversion"].to_numpy().copy()

    # Flip validation outcomes & treatments completely
    t_perturbed = t_orig.copy()
    y_perturbed = y_orig.copy()
    t_perturbed[va_idx] = 1 - t_perturbed[va_idx]
    y_perturbed[va_idx] = 1 - y_perturbed[va_idx]

    nuis_perturbed = orig_fit(
        X_full.iloc[tr_idx].reset_index(drop=True),
        t_perturbed[tr_idx],
        y_perturbed[tr_idx],
        X_full.iloc[va_idx].reset_index(drop=True),
        propensity_clip=(0.02, 0.98),
        random_state=42 + 1000 + 1 * 10,
        train_ids=tr_idx,
        val_ids=va_idx,
    )
    assert np.array_equal(nuis_perturbed["e_va"], f1["e_va"])
    assert np.array_equal(nuis_perturbed["m_va"], f1["m_va"])
    assert np.array_equal(nuis_perturbed["mu0_va"], f1["mu0_va"])
    assert np.array_equal(nuis_perturbed["mu1_va"], f1["mu1_va"])
    assert res.propensity_summary["oof_propensity_min"] >= 0.02
    assert res.propensity_summary["oof_propensity_max"] <= 0.98


def test_hand_computed_r_loss_ipw_qini_and_dr_criteria_identities():
    """Verify exact closed-form definitions of R-Loss, IPW-Qini (HT/Hajek), and DR criteria."""
    y = np.array([1, 0, 1, 0], dtype=np.float64)
    t = np.array([1, 0, 1, 0], dtype=np.float64)
    tau = np.array([0.40, 0.30, 0.20, 0.10], dtype=np.float64)  # already strictly descending
    e = np.array([0.50, 0.50, 0.25, 0.75], dtype=np.float64)
    m = np.array([0.60, 0.40, 0.50, 0.30], dtype=np.float64)
    mu0 = np.array([0.40, 0.40, 0.30, 0.30], dtype=np.float64)
    mu1 = np.array([0.80, 0.70, 0.50, 0.40], dtype=np.float64)

    # 1. R-Loss exact formula: mean(((y - m) - (t - e) * tau)^2)
    expected_r_loss = float(np.mean(((y - m) - (t - e) * tau) ** 2))
    assert math.isclose(compute_r_loss(y, t, tau, m, e), expected_r_loss, rel_tol=0.0, abs_tol=1e-15)

    # 2. IPW-Qini HT exact formula
    w1 = t / e  # [2, 0, 4, 0]
    w0 = (1.0 - t) / (1.0 - e)  # [0, 2, 0, 4]
    g_ht = np.cumsum(w1 * y - w0 * y) / 4.0  # [2, 2, 6, 6] / 4 = [0.5, 0.5, 1.5, 1.5]
    frac = np.array([0.25, 0.50, 0.75, 1.00])
    expected_ht_qini = float(np.trapezoid(g_ht - frac * g_ht[-1], frac))
    ipw = compute_ipw_qini(y, t, tau, e, min_prefix_frac=0.01)
    assert math.isclose(ipw["IPW_Qini_HT"], expected_ht_qini, abs_tol=1e-15)
    assert math.isclose(ipw["IPW_ATE_HT"], g_ht[-1], abs_tol=1e-15)

    # 3. DR criteria exact formulas
    psi = (mu1 - mu0) + (t * (y - mu1)) / e - ((1.0 - t) * (y - mu0)) / (1.0 - e)
    g_dr = np.cumsum(psi) / 4.0
    expected_dr_qini = float(np.trapezoid(g_dr - frac * g_dr[-1], frac))
    expected_dr_pol_pos = float(np.mean((tau > 0.0) * psi))
    expected_dr_pol_50 = float(np.sum(psi[:2]) / 4.0)
    expected_dr_mse = float(np.mean((psi - tau) ** 2))

    dr = compute_dr_criteria(y, t, tau, mu0, mu1, e)
    assert math.isclose(dr["DR_Qini"], expected_dr_qini, abs_tol=1e-15)
    assert math.isclose(dr["DR_Policy_Pos"], expected_dr_pol_pos, abs_tol=1e-15)
    assert math.isclose(dr["DR_Policy_50pct"], expected_dr_pol_50, abs_tol=1e-15)
    assert math.isclose(dr["DR_Pseudo_MSE"], expected_dr_mse, abs_tol=1e-15)
    assert math.isclose(dr["DR_ATE_Val"], float(np.mean(psi)), abs_tol=1e-15)


def test_causal_selection_unit_verification_under_confounding():
    """Verify CP10's built-in confounded-DGP mathematical sanity assertions pass."""
    df_res = verify_causal_selection_criteria(n=40_000, seed=2026)
    by_name = df_res.set_index("Candidate")
    assert by_name.loc["Oracle_True_Uplift", "R_Loss"] == df_res["R_Loss"].min()


def test_exact_ess_smd_and_overlap_warning_triggers(monkeypatch):
    """Verify Kish ESS, raw/IPW SMD formulas to 1e-12, and overlap warning thresholds."""
    df = _make_obs_df(n=240, seed=99)
    # Induce severe propensity imbalance so ESS < 0.50 and >20% extreme propensities fire
    rep, ds = validate_dataset(df, mode=OperatingMode.OBSERVATIONAL_AUDIT)
    assert rep.is_valid and ds is not None

    n = len(df)
    t_arr = ds.observational_cols["treatment"].to_numpy(dtype=np.int64)
    # Deterministic skewed extreme e_hat: 10% at 0.04, 90% at 0.95 -> severe IPW weight variance (ESS << 0.50)
    fixed_e = np.where(np.arange(n) % 10 == 0, 0.04, 0.95)
    fixed_m = np.full(n, 0.30, dtype=np.float64)
    fixed_mu0 = np.full(n, 0.25, dtype=np.float64)
    fixed_mu1 = np.full(n, 0.35, dtype=np.float64)

    def mock_fit(X_tr, t_tr, y_tr, X_va, propensity_clip=(0.02, 0.98), random_state=1000, train_ids=None, val_ids=None):
        lo, hi = propensity_clip
        return {
            "e_va": np.clip(fixed_e[val_ids], lo, hi),
            "m_va": fixed_m[val_ids],
            "mu0_va": fixed_mu0[val_ids],
            "mu1_va": fixed_mu1[val_ids],
        }

    monkeypatch.setattr(eval_mod, "fit_fold_causal_nuisances", mock_fit)

    preds = {"ModelA": np.full(n, 0.05)}
    res = evaluate_observational(ds, preds, n_splits=3, propensity_clip=(0.04, 0.96), random_state=42)

    # Hand-compute exact Kish ESS ratios
    e_clipped = np.clip(fixed_e, 0.04, 0.96)
    w1 = 1.0 / e_clipped[t_arr == 1]
    w0 = 1.0 / (1.0 - e_clipped[t_arr == 0])
    expected_ess1 = float(((w1.sum() ** 2) / np.sum(w1 ** 2)) / np.sum(t_arr == 1))
    expected_ess0 = float(((w0.sum() ** 2) / np.sum(w0 ** 2)) / np.sum(t_arr == 0))
    assert math.isclose(res.propensity_summary["ess_treated_ratio"], expected_ess1, abs_tol=1e-12)
    assert math.isclose(res.propensity_summary["ess_control_ratio"], expected_ess0, abs_tol=1e-12)
    assert math.isclose(res.propensity_summary["pct_extreme_propensity_lt10_gt90"], 100.0, abs_tol=1e-12)

    # Hand-compute exact raw & IPW SMD for monthly_spend
    x = ds.features_raw["monthly_spend"].to_numpy(dtype=np.float64)
    x1, x0 = x[t_arr == 1], x[t_arr == 0]
    psd = math.sqrt(0.5 * (float(x1.var(ddof=1)) + float(x0.var(ddof=1))))
    expected_smd_raw = (float(x1.mean()) - float(x0.mean())) / psd
    wm1 = float(np.average(x1, weights=w1))
    wm0 = float(np.average(x0, weights=w0))
    wv1 = float(np.average((x1 - wm1) ** 2, weights=w1))
    wv0 = float(np.average((x0 - wm0) ** 2, weights=w0))
    expected_smd_ipw = (wm1 - wm0) / math.sqrt(0.5 * (wv1 + wv0))

    bal_row = res.covariate_balance_df.set_index("Feature").loc["monthly_spend"]
    assert math.isclose(bal_row["SMD_Before_IPW"], expected_smd_raw, abs_tol=1e-12)
    assert math.isclose(bal_row["SMD_After_IPW"], expected_smd_ipw, abs_tol=1e-12)

    # Verify overlap and extreme propensity warnings fired explicitly
    joined_warns = " ".join(res.overlap_warnings)
    assert "Weak IPW overlap" in joined_warns
    assert "extreme estimated propensity" in joined_warns
    # Verify methodological honesty: no PEHE/Oracle, causal assumptions attached
    assert "PEHE" not in res.summary_metrics_df.columns
    assert "Oracle" not in " ".join(res.summary_metrics_df.columns)
    assert res.causal_assumptions == OBSERVATIONAL_CAUSAL_ASSUMPTIONS


def test_observational_eval_input_guards():
    """Verify invalid propensity_clip, empty predictions, and degenerate outcomes raise ValueError."""
    df = _make_obs_df(n=240, seed=11)
    rep, ds = validate_dataset(df, mode=OperatingMode.OBSERVATIONAL_AUDIT)
    assert rep.is_valid and ds is not None
    preds = {"M": np.zeros(len(df))}

    with pytest.raises(ValueError, match="propensity_clip"):
        evaluate_observational(ds, preds, propensity_clip=(0.0, 1.0))
    with pytest.raises(ValueError, match="propensity_clip"):
        evaluate_observational(ds, preds, propensity_clip=(0.7, 0.3))
    with pytest.raises(ValueError, match="At least one model prediction"):
        evaluate_observational(ds, {})
    with pytest.raises(ValueError, match="invalid length or non-finite"):
        evaluate_observational(ds, {"M": np.array([0.1, 0.2])})
    with pytest.raises(ValueError, match="invalid length or non-finite"):
        bad = np.zeros(len(df))
        bad[0] = np.nan
        evaluate_observational(ds, {"M": bad})

    # Degenerate all-zero conversion in treated arm
    df_deg = df.copy()
    df_deg.loc[df_deg["treatment"] == 1, "conversion"] = 0
    rep_d, ds_d = validate_dataset(df_deg, mode=OperatingMode.OBSERVATIONAL_AUDIT)
    assert rep_d.is_valid and ds_d is not None
    with pytest.raises(ValueError, match="both conversion outcomes"):
        evaluate_observational(ds_d, preds)
