"""Strictly separated Ground-Truth Benchmark and Observational Causal evaluation paths."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import brier_score_loss, mean_squared_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.evaluation.causal_selection import (
    compute_dr_criteria,
    compute_ipw_qini,
    compute_r_loss,
    fit_fold_causal_nuisances,
)

from .config import CANONICAL_FEATURES, MODEL_SPECS, OperatingMode
from .preprocessing import prepare_canonical_dataframe
from .registry import PredictionResult
from .validation import UntrustedBenchmarkError, ValidatedDataset, verify_ground_truth_provenance


OBSERVATIONAL_CAUSAL_ASSUMPTIONS: Tuple[str, ...] = (
    "Strong ignorability (unconfoundedness): assumes no unmeasured confounders influence both treatment assignment and conversion.",
    "Positivity (overlap): assumes 0 < P(T=1 | X=x) < 1 across the customer population; weak overlap inflates IPW/DR variance.",
    "Nuisance specification: R-Loss is overlap-weighted E[e*(1-e*)(tau* - tau_hat)^2] and places less weight on weak-overlap tails; "
    "IPW-Qini requires accurate propensity; DR criteria are doubly robust when either propensity or outcome nuisances are consistent.",
    "Observational metrics (R-Loss, IPW-Qini, DR-Qini, DR-Policy-Pos) are NOT ground-truth PEHE and cannot rule out hidden confounding.",
)


@dataclass
class GroundTruthEvaluationResult:
    """Validated synthetic benchmark evaluation outputs (known p_control, p_treatment, true_uplift)."""

    metrics_df: pd.DataFrame
    policy_df: pd.DataFrame
    decile_calibration_df: pd.DataFrame
    baseline_treat_nobody_expected: float


@dataclass
class ObservationalEvaluationResult:
    """Propensity-adjusted observational evaluation outputs (no counterfactual ground truth)."""

    summary_metrics_df: pd.DataFrame
    fold_metrics_df: pd.DataFrame
    covariate_balance_df: pd.DataFrame
    propensity_summary: Dict[str, float]
    overlap_warnings: List[str] = field(default_factory=list)
    causal_assumptions: Tuple[str, ...] = OBSERVATIONAL_CAUSAL_ASSUMPTIONS


def _extract_uplift_map(predictions: Dict[str, PredictionResult | np.ndarray]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for key, val in predictions.items():
        if isinstance(val, PredictionResult):
            label = val.display_name
            arr = val.uplift
        else:
            label = MODEL_SPECS[key].display_name if key in MODEL_SPECS else key
            arr = np.asarray(val, dtype=np.float64).ravel()
        out[label] = arr
    return out


def evaluate_ground_truth(
    validated: ValidatedDataset,
    predictions: Dict[str, PredictionResult | np.ndarray],
    budget_pcts: Sequence[float] = (10.0, 20.0, 30.0, 50.0, 75.0, 100.0),
    random_seed: int = 42,
    n_random_draws: int = 1000,
) -> GroundTruthEvaluationResult:
    """Evaluate uplift predictions against registry-verified ground-truth potential outcomes.

    Refuses to run unless `validated` carries an intact, sealed provenance token issued by
    `load_validated_benchmark(benchmark_id)` (or the internal non-public test fixture helper).
    Caller-supplied `is_validated_benchmark=True` on an arbitrary DataFrame is rejected.
    """
    verify_ground_truth_provenance(validated)
    assert validated.ground_truth_cols is not None

    gt = validated.ground_truth_cols
    p0 = gt["p_control"].to_numpy(dtype=np.float64)
    p1 = gt["p_treatment"].to_numpy(dtype=np.float64)
    tau_true = gt["true_uplift"].to_numpy(dtype=np.float64)
    diff_prob = p1 - p0
    n = len(tau_true)
    baseline_nobody = float(p0.sum())

    uplift_map = _extract_uplift_map(predictions)
    if not uplift_map:
        raise ValueError("At least one model prediction must be provided for ground-truth evaluation.")
    metric_rows = []
    decile_frames = []

    for label, pred in uplift_map.items():
        if len(pred) != n or not np.isfinite(pred).all():
            raise ValueError(f"Prediction array for '{label}' has invalid length or non-finite values.")

        # Calibration by decile (deterministic sort)
        orig_idx = np.arange(n, dtype=np.int64)
        asc_order = np.lexsort((orig_idx, pred))
        dec_idx = (np.floor(np.arange(n, dtype=np.float64) * 10.0 / float(n)).astype(np.int64) + 1)
        dec_df = pd.DataFrame({
            "decile": dec_idx,
            "pred": pred[asc_order],
            "true": tau_true[asc_order],
            "p0": p0[asc_order],
            "p1": p1[asc_order],
        }).groupby("decile", as_index=False).agg(
            customers=("pred", "count"),
            mean_predicted_uplift=("pred", "mean"),
            mean_true_uplift=("true", "mean"),
            mean_p_control=("p0", "mean"),
            mean_p_treatment=("p1", "mean"),
        )
        dec_df.insert(0, "Model", label)
        dec_df["calibration_error"] = dec_df["mean_predicted_uplift"] - dec_df["mean_true_uplift"]
        dec_df["abs_calibration_error"] = dec_df["calibration_error"].abs()
        decile_frames.append(dec_df)

        if np.std(pred) > 1e-12:
            slope, intercept = np.polyfit(pred, tau_true, 1)
            p_corr = float(pearsonr(tau_true, pred)[0])
            s_corr = float(spearmanr(tau_true, pred)[0])
        else:
            slope, intercept, p_corr, s_corr = float("nan"), float("nan"), float("nan"), float("nan")

        metric_rows.append({
            "Model": label,
            "PEHE": float(np.sqrt(mean_squared_error(tau_true, pred))),
            "MAE": float(np.mean(np.abs(tau_true - pred))),
            "Mean_Bias": float(np.mean(pred - tau_true)),
            "Pearson": p_corr,
            "Spearman": s_corr,
            "Calibration_Slope": float(slope),
            "Calibration_Intercept": float(intercept),
            "Decile_Calibration_MAE": float(dec_df["abs_calibration_error"].mean()),
            "Mean_Pred_Uplift": float(pred.mean()),
            "Std_Pred_Uplift": float(pred.std()),
            "Mean_True_Uplift": float(tau_true.mean()),
            "Std_True_Uplift": float(tau_true.std()),
            "Pct_Positive_Pred": float(100.0 * np.mean(pred > 0.0)),
            "Pct_Positive_True": float(100.0 * np.mean(tau_true > 0.0)),
        })

    # Exact expected policy value using known p_control & p_treatment
    def _exact_exp_incr(score: np.ndarray, b_pct: float) -> float:
        k = int(round(n * (b_pct / 100.0)))
        if k <= 0:
            return 0.0
        order = np.lexsort((np.arange(n, dtype=np.int64), -score))
        return float(diff_prob[order[:k]].sum())

    rng = np.random.default_rng(random_seed)
    pol_rows = []
    for b_pct in budget_pcts:
        k = int(round(n * (b_pct / 100.0)))
        ora = _exact_exp_incr(tau_true, b_pct)
        rnd = (
            float(np.mean([diff_prob[rng.choice(n, size=k, replace=False)].sum() for _ in range(n_random_draws)]))
            if k > 0
            else 0.0
        )
        for label, pred in uplift_map.items():
            inc = _exact_exp_incr(pred, b_pct)
            pol_rows.append({
                "Policy": label,
                "Budget_Pct": float(b_pct),
                "Customers_Targeted": k,
                "Expected_Policy_Value": baseline_nobody + inc,
                "Expected_Incremental_Conversions": inc,
                "Oracle_Capture_Pct": float(100.0 * inc / ora) if ora != 0.0 else float("nan"),
                "Diff_vs_Random": inc - rnd,
                "Diff_vs_Oracle": inc - ora,
                "Outcome_Basis": "GROUND_TRUTH_EXPECTED_POLICY_VALUE",
            })
        pol_rows.append({
            "Policy": f"Random (seed={random_seed}, {n_random_draws}-draw mean)",
            "Budget_Pct": float(b_pct),
            "Customers_Targeted": k,
            "Expected_Policy_Value": baseline_nobody + rnd,
            "Expected_Incremental_Conversions": rnd,
            "Oracle_Capture_Pct": float(100.0 * rnd / ora) if ora != 0.0 else float("nan"),
            "Diff_vs_Random": 0.0,
            "Diff_vs_Oracle": rnd - ora,
            "Outcome_Basis": "GROUND_TRUTH_EXPECTED_POLICY_VALUE",
        })
        pol_rows.append({
            "Policy": "Oracle (true_uplift)",
            "Budget_Pct": float(b_pct),
            "Customers_Targeted": k,
            "Expected_Policy_Value": baseline_nobody + ora,
            "Expected_Incremental_Conversions": ora,
            "Oracle_Capture_Pct": 100.0,
            "Diff_vs_Random": ora - rnd,
            "Diff_vs_Oracle": 0.0,
            "Outcome_Basis": "GROUND_TRUTH_EXPECTED_POLICY_VALUE",
        })

    return GroundTruthEvaluationResult(
        metrics_df=pd.DataFrame(metric_rows),
        policy_df=pd.DataFrame(pol_rows),
        decile_calibration_df=pd.concat(decile_frames, ignore_index=True),
        baseline_treat_nobody_expected=baseline_nobody,
    )


def evaluate_observational(
    validated: ValidatedDataset,
    predictions: Dict[str, PredictionResult | np.ndarray],
    n_splits: int = 5,
    propensity_clip: Tuple[float, float] = (0.02, 0.98),
    random_state: int = 42,
    min_rows_required: int = 200,
    min_arm_rows_required: int = 25,
) -> ObservationalEvaluationResult:
    """Evaluate uplift models under observational treatment assignment without ground truth.

    Strictly cross-fits evaluator nuisances (e_hat, m_hat, mu0_hat, mu1_hat) via
    `src.evaluation.causal_selection.fit_fold_causal_nuisances` so no row's outcome
    ever enters its own nuisance estimate. Never computes PEHE or Oracle policy value.
    """
    if validated.mode == OperatingMode.PRODUCTION_SCORING or validated.observational_cols is None:
        raise ValueError(
            "Observational evaluation requires OperatingMode.OBSERVATIONAL_AUDIT (or benchmark with observed "
            "treatment/conversion columns) and valid binary 'treatment' and 'conversion' columns."
        )

    if not (
        len(propensity_clip) == 2
        and np.isfinite(propensity_clip[0])
        and np.isfinite(propensity_clip[1])
        and 0.0 < propensity_clip[0] < propensity_clip[1] < 1.0
    ):
        raise ValueError(
            f"propensity_clip must be a (low, high) pair satisfying 0 < low < high < 1 (got {propensity_clip})."
        )

    obs = validated.observational_cols
    t_arr = obs["treatment"].to_numpy(dtype=np.int64)
    y_arr = obs["conversion"].to_numpy(dtype=np.int64)
    n = len(t_arr)
    n1 = int(np.sum(t_arr == 1))
    n0 = int(np.sum(t_arr == 0))

    if n < min_rows_required:
        raise ValueError(f"Observational cross-fitted evaluation requires at least {min_rows_required} rows (got {n}).")
    if n1 < min_arm_rows_required or n0 < min_arm_rows_required:
        raise ValueError(
            f"Each treatment arm requires at least {min_arm_rows_required} rows for cross-fitted nuisances "
            f"(got treated={n1}, control={n0})."
        )

    X = prepare_canonical_dataframe(validated)
    uplift_map = _extract_uplift_map(predictions)
    if not uplift_map:
        raise ValueError("At least one model prediction must be provided for observational evaluation.")
    for label, pred in uplift_map.items():
        if len(pred) != n or not np.isfinite(pred).all():
            raise ValueError(f"Prediction array for '{label}' has invalid length or non-finite values.")

    if len(np.unique(y_arr[t_arr == 1])) < 2 or len(np.unique(y_arr[t_arr == 0])) < 2:
        raise ValueError(
            "Observational cross-fitted evaluation requires both conversion outcomes (0 and 1) "
            "in both treated and control arms."
        )

    strata = pd.Series(t_arr).astype(str) + "_" + pd.Series(y_arr).astype(str)
    min_stratum = int(strata.value_counts().min())
    eff_splits = min(n_splits, min_stratum)
    if eff_splits < 2:
        raise ValueError("Insufficient observations per treatment-outcome stratum for cross-fitting.")

    skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=random_state)
    row_ids = np.arange(n, dtype=np.int64)

    e_oof = np.zeros(n, dtype=np.float64)
    m_oof = np.zeros(n, dtype=np.float64)
    fold_rows = []

    for fold_num, (tr_i, va_i) in enumerate(skf.split(X, strata), start=1):
        nuis = fit_fold_causal_nuisances(
            X.iloc[tr_i].reset_index(drop=True),
            t_arr[tr_i],
            y_arr[tr_i],
            X.iloc[va_i].reset_index(drop=True),
            propensity_clip=propensity_clip,
            random_state=random_state + 1000 + fold_num * 10,
            train_ids=row_ids[tr_i],
            val_ids=row_ids[va_i],
        )
        e_va, m_va, mu0_va, mu1_va = nuis["e_va"], nuis["m_va"], nuis["mu0_va"], nuis["mu1_va"]
        e_oof[va_i] = e_va
        m_oof[va_i] = m_va

        for label, pred in uplift_map.items():
            p_va = pred[va_i]
            rl = compute_r_loss(y_arr[va_i], t_arr[va_i], p_va, m_va, e_va)
            ipw = compute_ipw_qini(y_arr[va_i], t_arr[va_i], p_va, e_va)
            dr = compute_dr_criteria(y_arr[va_i], t_arr[va_i], p_va, mu0_va, mu1_va, e_va)
            fold_rows.append({
                "Model": label,
                "Fold": fold_num,
                "R_Loss": rl,
                "IPW_Qini_Hajek": ipw["IPW_Qini_Hajek"],
                "IPW_Qini_HT": ipw["IPW_Qini_HT"],
                "DR_Qini": dr["DR_Qini"],
                "DR_Policy_Pos": dr["DR_Policy_Pos"],
                "DR_Policy_20pct": dr["DR_Policy_20pct"],
                "DR_Policy_50pct": dr["DR_Policy_50pct"],
            })

    fold_df = pd.DataFrame(fold_rows)
    summary_df = (
        fold_df.groupby("Model", as_index=False)
        .agg(
            R_Loss_Mean=("R_Loss", "mean"),
            R_Loss_Std=("R_Loss", "std"),
            IPW_Qini_Hajek_Mean=("IPW_Qini_Hajek", "mean"),
            IPW_Qini_Hajek_Std=("IPW_Qini_Hajek", "std"),
            DR_Qini_Mean=("DR_Qini", "mean"),
            DR_Qini_Std=("DR_Qini", "std"),
            DR_Policy_Pos_Mean=("DR_Policy_Pos", "mean"),
            DR_Policy_Pos_Std=("DR_Policy_Pos", "std"),
            DR_Policy_20pct_Mean=("DR_Policy_20pct", "mean"),
            DR_Policy_50pct_Mean=("DR_Policy_50pct", "mean"),
        )
        .sort_values("R_Loss_Mean", ascending=True)
        .reset_index(drop=True)
    )

    # Propensity overlap & IPW covariate balance diagnostics
    w1 = 1.0 / e_oof[t_arr == 1]
    w0 = 1.0 / (1.0 - e_oof[t_arr == 0])
    ess1_ratio = float(((w1.sum() ** 2) / np.sum(w1 ** 2)) / n1)
    ess0_ratio = float(((w0.sum() ** 2) / np.sum(w0 ** 2)) / n0)
    pct_extreme = float(100.0 * np.mean((e_oof < 0.10) | (e_oof > 0.90)))

    w_ipw = np.where(t_arr == 1, 1.0 / e_oof, 1.0 / (1.0 - e_oof))
    bal_rows = []
    for col in CANONICAL_FEATURES:
        x = X[col].to_numpy(dtype=np.float64)
        x1, x0 = x[t_arr == 1], x[t_arr == 0]
        psd = np.sqrt(0.5 * (x1.var(ddof=1) + x0.var(ddof=1)))
        smd_raw = float((x1.mean() - x0.mean()) / psd) if psd > 0 else 0.0
        wm1, wm0 = np.average(x1, weights=w_ipw[t_arr == 1]), np.average(x0, weights=w_ipw[t_arr == 0])
        wv1 = np.average((x1 - wm1) ** 2, weights=w_ipw[t_arr == 1])
        wv0 = np.average((x0 - wm0) ** 2, weights=w_ipw[t_arr == 0])
        wpsd = np.sqrt(0.5 * (wv1 + wv0))
        smd_ipw = float((wm1 - wm0) / wpsd) if wpsd > 0 else 0.0
        bal_rows.append({
            "Feature": col,
            "SMD_Before_IPW": smd_raw,
            "Abs_SMD_Before_IPW": abs(smd_raw),
            "SMD_After_IPW": smd_ipw,
            "Abs_SMD_After_IPW": abs(smd_ipw),
        })
    balance_df = pd.DataFrame(bal_rows)
    max_smd_after = float(balance_df["Abs_SMD_After_IPW"].max())

    prop_summary = {
        "n_rows": float(n),
        "treatment_prevalence": float(n1 / n),
        "oof_propensity_min": float(e_oof.min()),
        "oof_propensity_max": float(e_oof.max()),
        "oof_propensity_mean": float(e_oof.mean()),
        "oof_propensity_roc_auc": float(roc_auc_score(t_arr, e_oof)),
        "oof_propensity_brier": float(brier_score_loss(t_arr, e_oof)),
        "oof_marginal_m_brier": float(brier_score_loss(y_arr, m_oof)),
        "pct_extreme_propensity_lt10_gt90": pct_extreme,
        "ess_treated_ratio": ess1_ratio,
        "ess_control_ratio": ess0_ratio,
        "max_abs_smd_before_ipw": float(balance_df["Abs_SMD_Before_IPW"].max()),
        "max_abs_smd_after_ipw": max_smd_after,
    }

    warnings_list: List[str] = []
    if ess1_ratio < 0.50 or ess0_ratio < 0.50:
        warnings_list.append(
            f"Weak IPW overlap detected (ESS ratios: treated={100*ess1_ratio:.1f}%, control={100*ess0_ratio:.1f}%). "
            "IPW-Qini and DR estimates may exhibit elevated variance."
        )
    if pct_extreme > 20.0:
        warnings_list.append(
            f"{pct_extreme:.1f}% of customers have extreme estimated propensity (<0.10 or >0.90). "
            "R-Loss places reduced weight on these weak-overlap regions."
        )
    if max_smd_after > 0.10:
        warnings_list.append(
            f"Residual covariate imbalance remains after IPW (max |SMD|={max_smd_after:.3f} > 0.10); "
            "observational causal metrics should be interpreted with caution."
        )

    return ObservationalEvaluationResult(
        summary_metrics_df=summary_df,
        fold_metrics_df=fold_df,
        covariate_balance_df=balance_df,
        propensity_summary=prop_summary,
        overlap_warnings=warnings_list,
    )
