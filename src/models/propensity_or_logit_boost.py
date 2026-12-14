"""Experimental Propensity-Aware OR-LogitBoost for Observational Binary Uplift.

IMPORTANT THEORETICAL SCOPE (Checkpoint 9):
-------------------------------------------
This module is an EXPERIMENTAL propensity-aware extension of OR-LogitBoost and
does NOT alter the original randomized-treatment implementation in
`src/models/or_logit_boost.py`.

Model parameterization for conditional propensity e(x) = P(T = 1 | X = x):
    P(Y = 1 | X = x, T = t) = sigmoid(alpha(x) + (t - e(x)) * delta(x))

Exact identification of baseline and treatment log-odds:
    delta*(x) = logit(p1*(x)) - logit(p0*(x))
    alpha*(x) = e(x) * logit(p1*(x)) + (1 - e(x)) * logit(p0*(x))

Exact Bernoulli NLL derivatives w.r.t. delta_i (holding alpha_i, e_i fixed):
    g_i = (T_i - e_i) * (p_i - Y_i)
    h_i = (T_i - e_i)^2 * p_i * (1 - p_i)
    where p_i = sigmoid(alpha_i + (T_i - e_i) * delta_i).

Theoretical limitations (derived in checkpoint9_objective_derivation.md):
1. NOT doubly robust: Consistency under misspecified Stage-1 outcome nuisances
   is NOT guaranteed even when e(x) is exact, except at the null boundary
   tau*(x) = 0 (or p1*(x) + p0*(x) = 1).
2. NOT globally Neyman-orthogonal: The Gateaux derivative of E[g_i | X=x]
   with respect to alpha at truth equals e*(1 - e*) * tau* * (1 - p1* - p0*),
   which vanishes only when tau*(x) = 0 or p1*(x) + p0*(x) = 1.
3. Strictly convex in delta(x) and Fisher-consistent when both alpha(x) and e(x)
   are consistently estimated under strong ignorability and positivity.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.special import expit, logit
from sklearn.base import BaseEstimator
from sklearn.model_selection import StratifiedKFold

PROB_CLIP_EPS: float = 1e-5
LOGIT_CLIP: float = 30.0
HESS_MIN: float = 1e-12


def safe_logit(
    p: np.ndarray,
    eps: float = PROB_CLIP_EPS,
    logit_clip: float = LOGIT_CLIP,
) -> np.ndarray:
    """Compute numerically stable logit with probability and logit clipping."""
    p_clipped = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.clip(logit(p_clipped), -logit_clip, logit_clip)


def safe_expit(
    z: np.ndarray,
    logit_clip: float = LOGIT_CLIP,
) -> np.ndarray:
    """Compute numerically stable sigmoid with logit clipping."""
    z_clipped = np.clip(np.asarray(z, dtype=np.float64), -logit_clip, logit_clip)
    return expit(z_clipped)


def clip_propensity(
    propensity: np.ndarray,
    bounds: Tuple[float, float] = (0.01, 0.99),
) -> np.ndarray:
    """Clip per-sample propensity scores to a strictly interior overlap interval."""
    lo, hi = bounds
    if not (0.0 < lo < hi < 1.0):
        raise ValueError(f"Invalid propensity clipping bounds: {bounds}")
    return np.clip(np.asarray(propensity, dtype=np.float64), lo, hi)


def bernoulli_causal_loss_var_e(
    delta: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    alpha: np.ndarray,
    propensity: np.ndarray,
    logit_clip: float = LOGIT_CLIP,
) -> np.ndarray:
    """Per-sample exact Bernoulli NLL for propensity-centred causal logit."""
    delta_arr = np.asarray(delta, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)
    alpha_arr = np.asarray(alpha, dtype=np.float64)
    e_arr = np.asarray(propensity, dtype=np.float64)

    w = t_arr - e_arr
    z = np.clip(alpha_arr + w * delta_arr, -logit_clip, logit_clip)
    return np.logaddexp(0.0, z) - y_arr * z


def bernoulli_causal_grad_hess_var_e(
    delta: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    alpha: np.ndarray,
    propensity: np.ndarray,
    logit_clip: float = LOGIT_CLIP,
    hess_min: float = HESS_MIN,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact first and second derivatives of Bernoulli causal NLL w.r.t. delta under variable e(x)."""
    delta_arr = np.asarray(delta, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)
    alpha_arr = np.asarray(alpha, dtype=np.float64)
    e_arr = np.asarray(propensity, dtype=np.float64)

    w = t_arr - e_arr
    z = np.clip(alpha_arr + w * delta_arr, -logit_clip, logit_clip)
    p = expit(z)

    grad = w * (p - y_arr)
    hess = np.maximum((w ** 2) * p * (1.0 - p), hess_min)
    return grad, hess


def verify_var_e_grad_hess_finite_diff(
    n: int = 1000,
    eps_grad: float = 1e-6,
    eps_hess: float = 1e-4,
    seed: int = 42,
) -> pd.DataFrame:
    """Validate analytical gradient, Hessian, identity recovery, and boundary stability.

    Tests:
    - Random variable propensity across [0.10, 0.90] and [0.05, 0.95]
    - Fixed boundary propensities: 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99
    - Extreme logits (+/- 50) for finite, non-NaN numerical stability
    - Exact potential-outcome recovery via propensity-weighted alpha(e)
    """
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []

    scenarios: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = [
        (
            "variable_e_0.10_0.90_moderate_logits",
            rng.uniform(0.10, 0.90, size=n),
            rng.normal(-1.0, 1.5, size=n),
            rng.normal(0.0, 1.5, size=n),
        ),
        (
            "variable_e_0.05_0.95_moderate_logits",
            rng.uniform(0.05, 0.95, size=n),
            rng.normal(-1.0, 2.0, size=n),
            rng.normal(0.0, 2.0, size=n),
        ),
        (
            "variable_e_0.01_0.99_wide_logits",
            rng.uniform(0.01, 0.99, size=n),
            rng.normal(0.0, 4.0, size=n),
            rng.normal(0.0, 3.0, size=n),
        ),
    ]
    for e_val in [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]:
        scenarios.append(
            (
                f"fixed_boundary_e_{e_val:.2f}",
                np.full(n, e_val, dtype=np.float64),
                rng.normal(-1.0, 1.5, size=n),
                rng.normal(0.0, 1.5, size=n),
            )
        )

    for name, e_arr, alpha, delta in scenarios:
        t = rng.binomial(1, e_arr).astype(np.float64)
        p_true = safe_expit(alpha + (t - e_arr) * delta)
        y = rng.binomial(1, p_true).astype(np.float64)

        grad_ana, hess_ana = bernoulli_causal_grad_hess_var_e(delta, y, t, alpha, e_arr)

        loss_pg = bernoulli_causal_loss_var_e(delta + eps_grad, y, t, alpha, e_arr)
        loss_mg = bernoulli_causal_loss_var_e(delta - eps_grad, y, t, alpha, e_arr)
        grad_fd = (loss_pg - loss_mg) / (2.0 * eps_grad)

        loss_ph = bernoulli_causal_loss_var_e(delta + eps_hess, y, t, alpha, e_arr)
        loss_mid = bernoulli_causal_loss_var_e(delta, y, t, alpha, e_arr)
        loss_mh = bernoulli_causal_loss_var_e(delta - eps_hess, y, t, alpha, e_arr)
        hess_fd_loss = (loss_ph - 2.0 * loss_mid + loss_mh) / (eps_hess ** 2)

        grad_p, _ = bernoulli_causal_grad_hess_var_e(delta + eps_grad, y, t, alpha, e_arr)
        grad_m, _ = bernoulli_causal_grad_hess_var_e(delta - eps_grad, y, t, alpha, e_arr)
        hess_fd_grad = (grad_p - grad_m) / (2.0 * eps_grad)

        # Verify exact potential probability identity for alpha(e) = e*logit(p1) + (1-e)*logit(p0)
        p0_rec = safe_expit(alpha - e_arr * delta)
        p1_rec = safe_expit(alpha + (1.0 - e_arr) * delta)
        alpha_rebuilt = e_arr * safe_logit(p1_rec) + (1.0 - e_arr) * safe_logit(p0_rec)
        delta_rebuilt = safe_logit(p1_rec) - safe_logit(p0_rec)
        # Check on interior probabilities away from prob_clip_eps
        interior = (p0_rec > 1e-4) & (p0_rec < 1 - 1e-4) & (p1_rec > 1e-4) & (p1_rec < 1 - 1e-4)
        id_err = (
            float(np.max(np.abs((alpha_rebuilt - alpha)[interior])) + np.max(np.abs((delta_rebuilt - delta)[interior])))
            if np.any(interior)
            else 0.0
        )

        max_grad_err = float(np.max(np.abs(grad_ana - grad_fd)))
        max_hess_loss_err = float(np.max(np.abs(hess_ana - hess_fd_loss)))
        max_hess_grad_err = float(np.max(np.abs(hess_ana - hess_fd_grad)))
        all_finite = bool(np.isfinite(grad_ana).all() and np.isfinite(hess_ana).all() and np.all(hess_ana >= HESS_MIN))

        rows.append(
            {
                "Scenario": name,
                "N_Samples": n,
                "Propensity_Min": float(e_arr.min()),
                "Propensity_Max": float(e_arr.max()),
                "Max_Grad_Abs_Err": max_grad_err,
                "Max_Hess_FD_Loss_Abs_Err": max_hess_loss_err,
                "Max_Hess_FD_Grad_Abs_Err": max_hess_grad_err,
                "Identity_Max_Err": id_err,
                "All_Finite_And_Pos_Hess": all_finite,
                "Grad_Pass": bool(max_grad_err < 1e-7),
                "Hess_Pass": bool((max_hess_loss_err < 1e-6) and (max_hess_grad_err < 1e-9)),
            }
        )

    # Extreme logit stability test (+/- 50) across extreme boundary propensities
    ext_e = np.array([0.01, 0.05, 0.10, 0.50, 0.90, 0.95, 0.99])
    ext_alpha = np.array([-50.0, -30.0, -20.0, 0.0, 20.0, 30.0, 50.0])
    ext_delta = np.array([-40.0, 40.0, -30.0, 50.0, -50.0, 40.0, -40.0])
    ext_t = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    ext_y = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    ext_loss = bernoulli_causal_loss_var_e(ext_delta, ext_y, ext_t, ext_alpha, ext_e)
    ext_g, ext_h = bernoulli_causal_grad_hess_var_e(ext_delta, ext_y, ext_t, ext_alpha, ext_e)
    ext_ok = bool(np.isfinite(ext_loss).all() and np.isfinite(ext_g).all() and np.isfinite(ext_h).all() and np.all(ext_h >= HESS_MIN))

    rows.append(
        {
            "Scenario": "extreme_logits_pm50_boundary_propensities",
            "N_Samples": len(ext_e),
            "Propensity_Min": float(ext_e.min()),
            "Propensity_Max": float(ext_e.max()),
            "Max_Grad_Abs_Err": np.nan,
            "Max_Hess_FD_Loss_Abs_Err": np.nan,
            "Max_Hess_FD_Grad_Abs_Err": np.nan,
            "Identity_Max_Err": np.nan,
            "All_Finite_And_Pos_Hess": ext_ok,
            "Grad_Pass": ext_ok,
            "Hess_Pass": ext_ok,
        }
    )

    return pd.DataFrame(rows)


def _default_nuisance_params(random_state: int, n_jobs: int) -> Dict[str, Any]:
    return {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "random_state": random_state,
        "verbosity": -1,
        "n_jobs": n_jobs,
    }


def _default_propensity_params(random_state: int, n_jobs: int) -> Dict[str, Any]:
    return {
        "n_estimators": 200,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "random_state": random_state,
        "verbosity": -1,
        "n_jobs": n_jobs,
    }


def _default_effect_params(random_state: int, n_jobs: int) -> Dict[str, Any]:
    return {
        "n_estimators": 300,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "random_state": random_state,
        "verbosity": -1,
        "n_jobs": n_jobs,
    }


def _to_numpy_2d(X: Any) -> Tuple[np.ndarray, Optional[List[str]]]:
    if isinstance(X, pd.DataFrame):
        return X.to_numpy(dtype=np.float64, copy=False), list(X.columns)
    arr = np.asarray(X, dtype=np.float64)
    return arr, None


class PropensityAwareORLogitBoost(BaseEstimator):
    """Experimental Propensity-Aware OR-LogitBoost for Observational Treatment Assignment.

    Stage 1 (K-fold cross-fitting strictly within training data):
      - Fits K propensity models e^{(-k)}(X) -> out-of-fold e_oof(X) clipped to propensity_clip
        (unless externally supplied cross-fitted or oracle propensity_oof is provided).
      - Fits K control outcome models mu0^{(-k)}(X) on T=0 and K treated outcome models
        mu1^{(-k)}(X) on T=1 -> out-of-fold mu0_oof, mu1_oof.
      - Constructs exact propensity-weighted baseline log-odds:
            alpha_oof = e_oof * logit(mu1_oof) + (1 - e_oof) * logit(mu0_oof)

    Stage 2 (Custom second-order causal Bernoulli boosting):
      - Minimizes exact Bernoulli NLL of sigmoid(alpha_i + (T_i - e_i) * delta(X_i))
        with exact gradient g_i = (T_i - e_i) * (p_i - Y_i) and Hessian
        h_i = (T_i - e_i)^2 * p_i * (1 - p_i).

    Prediction:
      - Computes e_hat(X) (mean of K fold propensity models, or external propensity),
        alpha_hat(X) = e_hat(X) * logit(mu1_hat(X)) + (1 - e_hat(X)) * logit(mu0_hat(X)),
        and delta_hat(X) from Stage 2 booster.
      - Returns tau_hat(X) = sigmoid(alpha_hat + (1 - e_hat)*delta_hat) - sigmoid(alpha_hat - e_hat*delta_hat).
    """

    def __init__(
        self,
        n_splits: int = 5,
        propensity_clip: Tuple[float, float] = (0.02, 0.98),
        nuisance_params: Optional[Dict[str, Any]] = None,
        propensity_params: Optional[Dict[str, Any]] = None,
        effect_params: Optional[Dict[str, Any]] = None,
        num_boost_round: int = 300,
        early_stopping_rounds: Optional[int] = None,
        prob_clip_eps: float = PROB_CLIP_EPS,
        logit_clip: float = LOGIT_CLIP,
        hess_min: float = HESS_MIN,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.n_splits = n_splits
        self.propensity_clip = propensity_clip
        self.nuisance_params = nuisance_params
        self.propensity_params = propensity_params
        self.effect_params = effect_params
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.prob_clip_eps = prob_clip_eps
        self.logit_clip = logit_clip
        self.hess_min = hess_min
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _build_lgb_effect_params(
        self,
        objective_fn: Callable[[np.ndarray, lgb.Dataset], Tuple[np.ndarray, np.ndarray]],
    ) -> Tuple[Dict[str, Any], int]:
        eff_cfg = _default_effect_params(self.random_state, self.n_jobs)
        if self.effect_params:
            eff_cfg.update(self.effect_params)
        n_rounds = int(eff_cfg.pop("n_estimators", self.num_boost_round))
        seed_val = int(eff_cfg.get("random_state", self.random_state))
        params: Dict[str, Any] = {
            "objective": objective_fn,
            "metric": "None",
            "learning_rate": eff_cfg.get("learning_rate", 0.03),
            "num_leaves": eff_cfg.get("num_leaves", 31),
            "max_depth": eff_cfg.get("max_depth", -1),
            "min_child_samples": eff_cfg.get("min_child_samples", 100),
            "subsample": eff_cfg.get("subsample", 0.8),
            "subsample_freq": eff_cfg.get("subsample_freq", 1),
            "colsample_bytree": eff_cfg.get("colsample_bytree", 0.8),
            "reg_lambda": eff_cfg.get("reg_lambda", 1.0),
            "reg_alpha": eff_cfg.get("reg_alpha", 0.0),
            "min_child_weight": eff_cfg.get("min_child_weight", 1e-3),
            "seed": seed_val,
            "feature_fraction_seed": seed_val,
            "bagging_seed": seed_val,
            "verbosity": eff_cfg.get("verbosity", -1),
            "n_jobs": eff_cfg.get("n_jobs", self.n_jobs),
        }
        return params, n_rounds

    def fit(
        self,
        X: Any,
        t: Any,
        y: Any,
        eval_set: Optional[Tuple[Any, Any, Any]] = None,
        propensity_oof: Optional[np.ndarray] = None,
        eval_propensity: Optional[np.ndarray] = None,
        cv_folds: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> "PropensityAwareORLogitBoost":
        X_arr, feature_names = _to_numpy_2d(X)
        t_arr = np.asarray(t, dtype=np.int64).ravel()
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        n = len(y_arr)
        if not (len(X_arr) == len(t_arr) == n):
            raise ValueError("X, t, and y must have identical lengths.")

        if cv_folds is None:
            strata = t_arr.astype(str) + "_" + y_arr.astype(str)
            skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
            folds = list(skf.split(X_arr, strata))
        else:
            folds = cv_folds

        nuis_cfg = _default_nuisance_params(self.random_state, self.n_jobs)
        if self.nuisance_params:
            nuis_cfg.update(self.nuisance_params)

        prop_cfg = _default_propensity_params(self.random_state, self.n_jobs)
        if self.propensity_params:
            prop_cfg.update(self.propensity_params)

        mu0_oof = np.zeros(n, dtype=np.float64)
        mu1_oof = np.zeros(n, dtype=np.float64)
        e_oof_est = np.zeros(n, dtype=np.float64)
        oof_fold_ids = np.full(n, -1, dtype=np.int64)

        self.mu0_models_: List[LGBMClassifier] = []
        self.mu1_models_: List[LGBMClassifier] = []
        self.e_models_: List[LGBMClassifier] = []
        self.uses_external_propensity_: bool = propensity_oof is not None

        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            if np.intersect1d(tr_idx, va_idx).size != 0:
                raise RuntimeError(f"Cross-fitting overlap detected in fold {fold_idx}.")

            X_tr, t_tr, y_tr = X_arr[tr_idx], t_arr[tr_idx], y_arr[tr_idx]
            X_va = X_arr[va_idx]

            n_params = dict(nuis_cfg)
            n_params["random_state"] = self.random_state + fold_idx

            mu0_m = LGBMClassifier(**n_params).fit(X_tr[t_tr == 0], y_tr[t_tr == 0])
            mu1_m = LGBMClassifier(**n_params).fit(X_tr[t_tr == 1], y_tr[t_tr == 1])
            mu0_oof[va_idx] = mu0_m.predict_proba(X_va)[:, 1]
            mu1_oof[va_idx] = mu1_m.predict_proba(X_va)[:, 1]
            self.mu0_models_.append(mu0_m)
            self.mu1_models_.append(mu1_m)

            if propensity_oof is None:
                p_params = dict(prop_cfg)
                p_params["random_state"] = self.random_state + fold_idx
                e_m = LGBMClassifier(**p_params).fit(X_tr, t_tr)
                e_oof_est[va_idx] = e_m.predict_proba(X_va)[:, 1]
                self.e_models_.append(e_m)

            oof_fold_ids[va_idx] = fold_idx

        assert np.all(oof_fold_ids >= 0), "Cross-fitting failed to assign all rows."

        if propensity_oof is None:
            e_oof = clip_propensity(e_oof_est, self.propensity_clip)
        else:
            if len(propensity_oof) != n:
                raise ValueError("propensity_oof length must match X.")
            e_oof = clip_propensity(propensity_oof, self.propensity_clip)

        # Exact propensity-weighted baseline log-odds: alpha*(x) = e(x)*logit(p1) + (1-e(x))*logit(p0)
        alpha_oof = (
            e_oof * safe_logit(mu1_oof, self.prob_clip_eps, self.logit_clip)
            + (1.0 - e_oof) * safe_logit(mu0_oof, self.prob_clip_eps, self.logit_clip)
        )

        self.mu0_oof_ = mu0_oof
        self.mu1_oof_ = mu1_oof
        self.e_oof_ = e_oof
        self.alpha_oof_ = alpha_oof
        self.oof_fold_ids_ = oof_fold_ids
        self.feature_names_ = feature_names

        t_float = t_arr.astype(np.float64)
        y_float = y_arr.astype(np.float64)

        dtrain = lgb.Dataset(
            X_arr,
            label=y_float,
            feature_name=feature_names if feature_names is not None else "auto",
            free_raw_data=False,
        )
        dataset_meta: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {
            id(dtrain): (t_float, alpha_oof, e_oof)
        }
        valid_sets = [dtrain]
        valid_names = ["train"]

        if eval_set is not None:
            X_va_raw, t_va_raw, y_va_raw = eval_set
            X_va_arr, _ = _to_numpy_2d(X_va_raw)
            t_va_float = np.asarray(t_va_raw, dtype=np.float64).ravel()
            y_va_float = np.asarray(y_va_raw, dtype=np.float64).ravel()
            e_va = self.predict_propensity(X_va_arr, propensity=eval_propensity)
            alpha_va = self.predict_baseline_logit(X_va_arr, propensity=e_va)
            dvalid = lgb.Dataset(
                X_va_arr,
                label=y_va_float,
                reference=dtrain,
                feature_name=feature_names if feature_names is not None else "auto",
                free_raw_data=False,
            )
            dataset_meta[id(dvalid)] = (t_va_float, alpha_va, e_va)
            valid_sets.append(dvalid)
            valid_names.append("valid")

        logit_clip = self.logit_clip
        hess_min = self.hess_min

        def causal_bernoulli_var_e_obj(
            preds: np.ndarray,
            dataset: lgb.Dataset,
        ) -> Tuple[np.ndarray, np.ndarray]:
            labels = dataset.get_label()
            t_cur, alpha_cur, e_cur = dataset_meta[id(dataset)]
            return bernoulli_causal_grad_hess_var_e(
                delta=preds,
                y=labels,
                t=t_cur,
                alpha=alpha_cur,
                propensity=e_cur,
                logit_clip=logit_clip,
                hess_min=hess_min,
            )

        def causal_bernoulli_var_e_feval(
            preds: np.ndarray,
            dataset: lgb.Dataset,
        ) -> Tuple[str, float, bool]:
            labels = dataset.get_label()
            t_cur, alpha_cur, e_cur = dataset_meta[id(dataset)]
            nll = float(
                np.mean(
                    bernoulli_causal_loss_var_e(
                        delta=preds,
                        y=labels,
                        t=t_cur,
                        alpha=alpha_cur,
                        propensity=e_cur,
                        logit_clip=logit_clip,
                    )
                )
            )
            return "causal_bernoulli_nll", nll, False

        params, n_rounds = self._build_lgb_effect_params(causal_bernoulli_var_e_obj)
        evals_result: Dict[str, Dict[str, List[float]]] = {}
        callbacks: List[Callable[..., Any]] = [lgb.record_evaluation(evals_result)]
        if eval_set is not None and self.early_stopping_rounds is not None:
            callbacks.append(
                lgb.early_stopping(
                    stopping_rounds=self.early_stopping_rounds,
                    first_metric_only=True,
                    verbose=False,
                )
            )

        self.delta_booster_ = lgb.train(
            params=params,
            train_set=dtrain,
            num_boost_round=n_rounds,
            valid_sets=valid_sets,
            valid_names=valid_names,
            feval=causal_bernoulli_var_e_feval,
            callbacks=callbacks,
        )
        self.evals_result_ = evals_result
        self.best_iteration_ = (
            int(self.delta_booster_.best_iteration)
            if self.delta_booster_.best_iteration and self.delta_booster_.best_iteration > 0
            else n_rounds
        )
        return self

    def predict_propensity(
        self,
        X: Any,
        propensity: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict clipped conditional propensity e_hat(X) using training-fold models only."""
        if propensity is not None:
            return clip_propensity(propensity, self.propensity_clip)
        if not self.e_models_:
            raise RuntimeError(
                "Model was fitted with external propensity_oof; you must supply `propensity` at predict time."
            )
        X_arr, _ = _to_numpy_2d(X)
        e_mean = np.mean([m.predict_proba(X_arr)[:, 1] for m in self.e_models_], axis=0)
        return clip_propensity(e_mean, self.propensity_clip)

    def predict_baseline_logit(
        self,
        X: Any,
        propensity: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict exact propensity-weighted baseline log-odds alpha_hat(X)."""
        X_arr, _ = _to_numpy_2d(X)
        e_hat = self.predict_propensity(X_arr, propensity=propensity)
        mu0 = np.mean([m.predict_proba(X_arr)[:, 1] for m in self.mu0_models_], axis=0)
        mu1 = np.mean([m.predict_proba(X_arr)[:, 1] for m in self.mu1_models_], axis=0)
        return (
            e_hat * safe_logit(mu1, self.prob_clip_eps, self.logit_clip)
            + (1.0 - e_hat) * safe_logit(mu0, self.prob_clip_eps, self.logit_clip)
        )

    def predict_log_odds_effect(self, X: Any, num_iteration: Optional[int] = None) -> np.ndarray:
        """Predict conditional log-odds treatment effect delta_hat(X)."""
        X_arr, _ = _to_numpy_2d(X)
        use_iter = self.best_iteration_ if num_iteration is None else num_iteration
        return self.delta_booster_.predict(X_arr, num_iteration=use_iter).astype(np.float64)

    def predict_proba_potential(
        self,
        X: Any,
        num_iteration: Optional[int] = None,
        propensity: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict potential conversion probabilities (p0(x), p1(x))."""
        X_arr, _ = _to_numpy_2d(X)
        e_hat = self.predict_propensity(X_arr, propensity=propensity)
        alpha = self.predict_baseline_logit(X_arr, propensity=e_hat)
        delta = self.predict_log_odds_effect(X_arr, num_iteration=num_iteration)
        p0 = safe_expit(alpha - e_hat * delta, self.logit_clip)
        p1 = safe_expit(alpha + (1.0 - e_hat) * delta, self.logit_clip)
        return p0, p1

    def predict(
        self,
        X: Any,
        num_iteration: Optional[int] = None,
        propensity: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict individual treatment effect tau_hat(x) = p1(x) - p0(x)."""
        p0, p1 = self.predict_proba_potential(X, num_iteration=num_iteration, propensity=propensity)
        return (p1 - p0).astype(np.float64)
