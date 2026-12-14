"""OR-LogitBoost (Orthogonalized Residual-Offset Logit-Scale Causal Boosting)
and Baseline R-Learner implementations for randomized binary uplift modelling.

Mathematical scope and honesty notes (v1, v2, v3):
--------------------------------------------------
Under binary outcome Y in {0, 1} and randomized treatment T in {0, 1} with
known propensity e = P(T = 1 | X) = 0.5, OR-LogitBoost models:

    P(Y = 1 | X = x, T = t) = sigmoid(alpha(x) + (t - e) * delta(x))

where:
    alpha(x) = 0.5 * (logit(p1(x)) + logit(p0(x)))   [midpoint baseline log-odds]
    delta(x) = logit(p1(x)) - logit(p0(x))           [conditional log-odds ratio]

The per-sample Bernoulli negative log-likelihood is:
    l_i(delta_i; alpha_i) = log(1 + exp(z_i)) - Y_i * z_i,   z_i = alpha_i + (T_i - e) * delta_i

Its exact gradient and Hessian with respect to delta_i are:
    g_i = (T_i - e) * (sigmoid(z_i) - Y_i)
    h_i = (T_i - e)^2 * sigmoid(z_i) * (1 - sigmoid(z_i))

Important theoretical limitations:
1. Orthogonality scope:
   - At (alpha*, delta*), E[g_i | X = x] = 0 exactly.
   - Differentiating E[g_i | X = x] with respect to alpha at alpha = alpha* gives:
         d/d(alpha) E[g_i | X = x] = 0.25 * tau*(x) * (1 - p1*(x) - p0*(x))
     Under the nonlinear logit link, this Gateaux derivative is strictly zero at
     tau*(x) = 0 or p1*(x) + p0*(x) = 1, and non-zero otherwise. Fixed-(T - 0.5)
     Bernoulli boosting is locally orthogonal at the null boundary and strictly
     convex in delta, NOT globally Neyman-orthogonal across arbitrary non-zero effects.
2. Not doubly robust:
   - OR-LogitBoost does NOT include an AIPW/DR augmentation term and is NOT claimed
     to be doubly robust. Consistency relies on accurate estimation of both alpha(x)
     and delta(x) under the randomized treatment design.
3. Alternating refinement (v2) cross-fitting:
   - Uses shared K-fold stratification on the training fold so that for every training
     observation i in fold k, neither alpha^(0)_oof[i], delta^(1)_oof[i], nor
     alpha^(1)_oof[i] is predicted by a model trained on observation i's own label Y_i
     (zero direct in-sample CATE leakage into the baseline update). Second-order
     shared-fold coupling between alpha^(0)_oof and delta^(1)_oof is explicitly noted.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

PROB_CLIP_EPS: float = 1e-5
LOGIT_CLIP: float = 30.0
HESS_MIN: float = 1e-12


def safe_logit(
    p: np.ndarray,
    eps: float = PROB_CLIP_EPS,
    logit_clip: float = LOGIT_CLIP,
) -> np.ndarray:
    """Compute numerically stable logit with probability clipping."""
    p_clipped = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.clip(logit(p_clipped), -logit_clip, logit_clip)


def safe_expit(
    z: np.ndarray,
    logit_clip: float = LOGIT_CLIP,
) -> np.ndarray:
    """Compute numerically stable sigmoid with logit clipping."""
    z_clipped = np.clip(np.asarray(z, dtype=np.float64), -logit_clip, logit_clip)
    return expit(z_clipped)


def bernoulli_causal_loss(
    delta: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    alpha: np.ndarray,
    propensity: float = 0.5,
    logit_clip: float = LOGIT_CLIP,
) -> np.ndarray:
    """Per-sample exact Bernoulli negative log-likelihood for centered causal logit.

    Uses logaddexp(0, z) - y * z to avoid overflow/underflow for extreme logits.
    """
    delta_arr = np.asarray(delta, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)
    alpha_arr = np.asarray(alpha, dtype=np.float64)

    w = t_arr - propensity
    z = np.clip(alpha_arr + w * delta_arr, -logit_clip, logit_clip)
    return np.logaddexp(0.0, z) - y_arr * z


def bernoulli_causal_grad_hess(
    delta: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    alpha: np.ndarray,
    propensity: float = 0.5,
    logit_clip: float = LOGIT_CLIP,
    hess_min: float = HESS_MIN,
) -> Tuple[np.ndarray, np.ndarray]:
    """Analytical first and second derivatives of Bernoulli causal NLL w.r.t. delta."""
    delta_arr = np.asarray(delta, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)
    alpha_arr = np.asarray(alpha, dtype=np.float64)

    w = t_arr - propensity
    z = np.clip(alpha_arr + w * delta_arr, -logit_clip, logit_clip)
    p = expit(z)

    grad = w * (p - y_arr)
    hess = np.maximum((w ** 2) * p * (1.0 - p), hess_min)
    return grad, hess


def verify_grad_hess_finite_diff(
    n: int = 1000,
    eps_grad: float = 1e-6,
    eps_hess: float = 1e-4,
    propensity: float = 0.5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Numerically verify analytical gradient and Hessian against central finite differences.

    Uses eps_grad=1e-6 for 1st-order finite differences on loss (and grad->hess check),
    and eps_hess=1e-4 for 2nd-order finite differences on loss to avoid float64
    catastrophic cancellation (optimal h ~ eps_mach^(1/4) ~ 1e-4).
    Also tests numerical stability under extreme logits (+/- 50).
    """
    rng = np.random.default_rng(seed)
    alpha = rng.normal(loc=-1.0, scale=1.5, size=n)
    delta = rng.normal(loc=0.0, scale=1.5, size=n)
    t = rng.binomial(1, propensity, size=n).astype(np.float64)
    y = rng.binomial(1, 0.25, size=n).astype(np.float64)

    grad_ana, hess_ana = bernoulli_causal_grad_hess(delta, y, t, alpha, propensity=propensity)

    # Central finite difference for gradient on loss (h = 1e-6)
    loss_plus_g = bernoulli_causal_loss(delta + eps_grad, y, t, alpha, propensity=propensity)
    loss_minus_g = bernoulli_causal_loss(delta - eps_grad, y, t, alpha, propensity=propensity)
    grad_fd = (loss_plus_g - loss_minus_g) / (2.0 * eps_grad)

    # Central 2nd finite difference for Hessian on loss (h = 1e-4)
    loss_plus_h = bernoulli_causal_loss(delta + eps_hess, y, t, alpha, propensity=propensity)
    loss_mid = bernoulli_causal_loss(delta, y, t, alpha, propensity=propensity)
    loss_minus_h = bernoulli_causal_loss(delta - eps_hess, y, t, alpha, propensity=propensity)
    hess_fd_loss = (loss_plus_h - 2.0 * loss_mid + loss_minus_h) / (eps_hess ** 2)

    # Central 1st finite difference of analytical gradient for Hessian (h = 1e-6)
    grad_plus, _ = bernoulli_causal_grad_hess(delta + eps_grad, y, t, alpha, propensity=propensity)
    grad_minus, _ = bernoulli_causal_grad_hess(delta - eps_grad, y, t, alpha, propensity=propensity)
    hess_fd_grad = (grad_plus - grad_minus) / (2.0 * eps_grad)

    max_grad_abs_err = float(np.max(np.abs(grad_ana - grad_fd)))
    max_grad_rel_err = float(np.max(np.abs(grad_ana - grad_fd) / np.maximum(np.abs(grad_fd), 1e-12)))
    max_hess_loss_abs_err = float(np.max(np.abs(hess_ana - hess_fd_loss)))
    max_hess_grad_abs_err = float(np.max(np.abs(hess_ana - hess_fd_grad)))

    # Extreme logit stability check
    ext_alpha = np.array([-50.0, -30.0, 0.0, 30.0, 50.0])
    ext_delta = np.array([-40.0, 40.0, -50.0, 50.0, 40.0])
    ext_t = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
    ext_y = np.array([0.0, 1.0, 1.0, 0.0, 1.0])

    ext_loss = bernoulli_causal_loss(ext_delta, ext_y, ext_t, ext_alpha, propensity=propensity)
    ext_g, ext_h = bernoulli_causal_grad_hess(ext_delta, ext_y, ext_t, ext_alpha, propensity=propensity)

    extreme_finite = bool(
        np.isfinite(ext_loss).all()
        and np.isfinite(ext_g).all()
        and np.isfinite(ext_h).all()
        and np.all(ext_h >= HESS_MIN)
    )

    return {
        "max_grad_abs_err": max_grad_abs_err,
        "max_grad_rel_err": max_grad_rel_err,
        "max_hess_loss_abs_err": max_hess_loss_abs_err,
        "max_hess_grad_abs_err": max_hess_grad_abs_err,
        "extreme_logits_finite": extreme_finite,
        "grad_pass": max_grad_abs_err < 1e-7,
        "hess_pass": (max_hess_loss_abs_err < 1e-6) and (max_hess_grad_abs_err < 1e-9),
    }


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


def _default_effect_params(random_state: int, n_jobs: int) -> Dict[str, Any]:
    return {
        "n_estimators": 500,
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


class MegaFonGeometryTransformer(BaseEstimator, TransformerMixin):
    """Fold-safe feature geometry transformer for Checkpoint 2 v3 ablations.

    All statistics (correlation duplicates, scaling means/stds, PCA eigenvectors
    and variances) are fitted exclusively on the training fold passed to fit().

    Supported modes:
    - "raw":                Pass-through of all raw features (no modification).
    - "dedup":              Removes exact linear duplicate features (|r| > dup_corr_threshold).
    - "whitened_pca_only":  Deduplicated -> StandardScaler -> Whitened PCA (active rank only).
    - "whitened_pca":       Concatenates [dedup_raw, whitened_pca] so trees retain axis-aligned
                            splits while also gaining rotated orthogonal directions.
    - "pca_quad_radial":    Concatenates [dedup_raw, whitened_pca, whitened_pca**2, ||U||_2^2]
                            to expose smooth quadratic and radial surfaces directly to splits.
    """

    VALID_MODES = ("raw", "dedup", "whitened_pca_only", "whitened_pca", "pca_quad_radial")

    def __init__(
        self,
        mode: str = "raw",
        dup_corr_threshold: float = 0.99999,
        pca_var_tol: float = 1e-8,
        random_state: int = 42,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported geometry mode '{mode}'. Choose from {self.VALID_MODES}.")
        self.mode = mode
        self.dup_corr_threshold = dup_corr_threshold
        self.pca_var_tol = pca_var_tol
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None) -> "MegaFonGeometryTransformer":
        X_arr, col_names = _to_numpy_2d(X)
        n_features = X_arr.shape[1]
        in_names = col_names if col_names is not None else [f"f_{i}" for i in range(n_features)]
        self.input_feature_names_ = in_names

        if self.mode == "raw":
            self.keep_indices_ = list(range(n_features))
            self.dropped_features_: List[str] = []
            self.output_feature_names_ = list(in_names)
            self.n_pca_components_ = 0
            return self

        # 1. Exact duplicate detection strictly on training fold
        corr = np.abs(np.corrcoef(X_arr, rowvar=False))
        keep_mask = np.ones(n_features, dtype=bool)
        for i in range(n_features):
            if not keep_mask[i]:
                continue
            for j in range(i + 1, n_features):
                if keep_mask[j] and corr[i, j] > self.dup_corr_threshold:
                    keep_mask[j] = False

        self.keep_indices_ = [i for i in range(n_features) if keep_mask[i]]
        self.dropped_features_ = [in_names[i] for i in range(n_features) if not keep_mask[i]]
        dedup_names = [in_names[i] for i in self.keep_indices_]

        if self.mode == "dedup":
            self.output_feature_names_ = dedup_names
            self.n_pca_components_ = 0
            return self

        # 2. Fold-fitted StandardScaler + Whitened PCA keeping active non-zero variance components
        X_dedup = X_arr[:, self.keep_indices_]
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_dedup)

        pca_full = PCA(n_components=None, whiten=False, svd_solver="full", random_state=self.random_state)
        pca_full.fit(X_scaled)
        active_k = int(np.sum(pca_full.explained_variance_ratio_ > self.pca_var_tol))
        active_k = max(active_k, 1)

        self.pca_ = PCA(n_components=active_k, whiten=True, svd_solver="full", random_state=self.random_state)
        self.pca_.fit(X_scaled)
        self.n_pca_components_ = active_k

        pca_names = [f"wpc_{k + 1}" for k in range(active_k)]
        if self.mode == "whitened_pca_only":
            self.output_feature_names_ = pca_names
        elif self.mode == "whitened_pca":
            self.output_feature_names_ = dedup_names + pca_names
        elif self.mode == "pca_quad_radial":
            quad_names = [f"wpc_{k + 1}_sq" for k in range(active_k)] + ["wpc_radial_sq_norm"]
            self.output_feature_names_ = dedup_names + pca_names + quad_names

        return self

    def transform(self, X: Any) -> np.ndarray:
        X_arr, _ = _to_numpy_2d(X)
        if self.mode == "raw":
            return X_arr

        X_dedup = X_arr[:, self.keep_indices_]
        if self.mode == "dedup":
            return X_dedup

        X_scaled = self.scaler_.transform(X_dedup)
        U = self.pca_.transform(X_scaled)

        if self.mode == "whitened_pca_only":
            return U.astype(np.float64, copy=False)
        if self.mode == "whitened_pca":
            return np.hstack([X_dedup, U]).astype(np.float64, copy=False)
        if self.mode == "pca_quad_radial":
            U_sq = U ** 2
            radial_norm_sq = np.sum(U_sq, axis=1, keepdims=True)
            return np.hstack([X_dedup, U, U_sq, radial_norm_sq]).astype(np.float64, copy=False)

        raise RuntimeError(f"Unexpected mode: {self.mode}")


class BaselineRLearner(BaseEstimator):
    """Cross-fitted L2 R-Learner (Nie & Wager, 2021) for randomized binary treatment.

    Stage 1: K-fold cross-fitted outcome nuisance m_hat(x) = P(Y = 1 | X = x).
    Stage 2: Weighted L2 regression minimizing sum_i [(Y_i - m_hat(X_i)) - (T_i - e) * tau(X_i)]^2,
             implemented as regressing Z_i = (Y_i - m_hat(X_i)) / (T_i - e) with weights (T_i - e)^2.
    """

    def __init__(
        self,
        propensity: float = 0.5,
        n_splits: int = 5,
        nuisance_params: Optional[Dict[str, Any]] = None,
        effect_params: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.propensity = propensity
        self.n_splits = n_splits
        self.nuisance_params = nuisance_params
        self.effect_params = effect_params
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: Any, t: Any, y: Any) -> "BaselineRLearner":
        X_arr, feature_names = _to_numpy_2d(X)
        t_arr = np.asarray(t, dtype=np.int64).ravel()
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        n = len(y_arr)

        if not (len(X_arr) == len(t_arr) == n):
            raise ValueError("X, t, and y must have identical lengths.")

        nuis_cfg = _default_nuisance_params(self.random_state, self.n_jobs)
        if self.nuisance_params:
            nuis_cfg.update(self.nuisance_params)

        eff_cfg = _default_effect_params(self.random_state, self.n_jobs)
        if self.effect_params:
            eff_cfg.update(self.effect_params)

        strata = t_arr.astype(str) + "_" + y_arr.astype(str)
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)

        m_oof = np.zeros(n, dtype=np.float64)
        oof_fold_ids = np.full(n, -1, dtype=np.int64)
        self.m_models_: List[LGBMClassifier] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_arr, strata)):
            fold_params = dict(nuis_cfg)
            fold_params["random_state"] = self.random_state + fold_idx
            m_model = LGBMClassifier(**fold_params)
            m_model.fit(X_arr[tr_idx], y_arr[tr_idx])
            m_oof[va_idx] = m_model.predict_proba(X_arr[va_idx])[:, 1]
            oof_fold_ids[va_idx] = fold_idx
            self.m_models_.append(m_model)

        assert np.all(oof_fold_ids >= 0), "Cross-fitting failed to assign all rows."

        w = t_arr.astype(np.float64) - self.propensity
        y_tilde = y_arr.astype(np.float64) - m_oof
        pseudo_target = y_tilde / w
        sample_weight = w ** 2

        self.effect_model_ = LGBMRegressor(**eff_cfg)
        self.effect_model_.fit(X_arr, pseudo_target, sample_weight=sample_weight)

        self.m_oof_ = m_oof
        self.oof_fold_ids_ = oof_fold_ids
        self.feature_names_ = feature_names
        return self

    def predict(self, X: Any) -> np.ndarray:
        X_arr, _ = _to_numpy_2d(X)
        return self.effect_model_.predict(X_arr).astype(np.float64)


class ORLogitBoost(BaseEstimator):
    """Orthogonalized Residual-Offset Logit-Scale Causal Boosting (v1 / v2 / v3).

    Versions (controlled cleanly via explicit flags; defaults preserve exact v1 behavior):
    - v1 (alternating_refinement=False, geometry_mode="raw"):
        Stage 1: K-fold cross-fitted control and treatment outcome classifiers
                 (mu0_hat, mu1_hat) producing out-of-fold midpoint baseline log-odds:
                     alpha^(0)_oof = 0.5 * (logit(mu1_oof) + logit(mu0_oof))
        Stage 2: Custom second-order LightGBM Booster minimizing exact Bernoulli
                 negative log-likelihood for delta(x).
    - v2 (alternating_refinement=True):
        Adds strictly out-of-fold alternating baseline refinement before Stage 2:
        Step 2a: Fit K fold causal boosters delta^(1,-k) on fold training indices
                 to generate out-of-fold CATE log-odds margins delta^(1)_oof.
        Step 2b: Fit K fold offset binary LightGBM boosters alpha^(1,-k) with fixed
                 offset o_i = (T_i - e) * delta^(1)_oof[i] to generate refined
                 out-of-fold baseline log-odds alpha^(1)_oof.
        Stage 2: Fit final causal booster delta^(2) using alpha^(1)_oof.
                 Test/validation baseline log-odds average the K alpha^(1,-k) models
                 trained exclusively on training folds.
    - v3 (geometry_mode in {"dedup", "whitened_pca_only", "whitened_pca", "pca_quad_radial"}):
        Fits MegaFonGeometryTransformer strictly inside fit() on training data only
        and applies the learned transform to validation/test inputs at predict time.
    """

    def __init__(
        self,
        propensity: float = 0.5,
        n_splits: int = 5,
        nuisance_params: Optional[Dict[str, Any]] = None,
        effect_params: Optional[Dict[str, Any]] = None,
        num_boost_round: int = 500,
        early_stopping_rounds: Optional[int] = None,
        alternating_refinement: bool = False,
        stage1_delta_rounds: int = 500,
        baseline_refine_params: Optional[Dict[str, Any]] = None,
        geometry_mode: str = "raw",
        prob_clip_eps: float = PROB_CLIP_EPS,
        logit_clip: float = LOGIT_CLIP,
        hess_min: float = HESS_MIN,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.propensity = propensity
        self.n_splits = n_splits
        self.nuisance_params = nuisance_params
        self.effect_params = effect_params
        self.num_boost_round = num_boost_round
        self.early_stopping_rounds = early_stopping_rounds
        self.alternating_refinement = alternating_refinement
        self.stage1_delta_rounds = stage1_delta_rounds
        self.baseline_refine_params = baseline_refine_params
        self.geometry_mode = geometry_mode
        self.prob_clip_eps = prob_clip_eps
        self.logit_clip = logit_clip
        self.hess_min = hess_min
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _fit_stage1_nuisance(
        self,
        X_arr: np.ndarray,
        t_arr: np.ndarray,
        y_arr: np.ndarray,
        folds: List[Tuple[np.ndarray, np.ndarray]],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(y_arr)
        nuis_cfg = _default_nuisance_params(self.random_state, self.n_jobs)
        if self.nuisance_params:
            nuis_cfg.update(self.nuisance_params)

        mu0_oof = np.zeros(n, dtype=np.float64)
        mu1_oof = np.zeros(n, dtype=np.float64)
        oof_fold_ids = np.full(n, -1, dtype=np.int64)

        self.mu0_models_: List[LGBMClassifier] = []
        self.mu1_models_: List[LGBMClassifier] = []
        self._fold_split_checksums_: List[Tuple[int, int]] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            if np.intersect1d(tr_idx, va_idx).size != 0:
                raise RuntimeError(f"Cross-fitting overlap detected in fold {fold_idx}.")

            X_tr, t_tr, y_tr = X_arr[tr_idx], t_arr[tr_idx], y_arr[tr_idx]
            X_va = X_arr[va_idx]

            fold_params = dict(nuis_cfg)
            fold_params["random_state"] = self.random_state + fold_idx

            mu0_model = LGBMClassifier(**fold_params)
            mu0_model.fit(X_tr[t_tr == 0], y_tr[t_tr == 0])

            mu1_model = LGBMClassifier(**fold_params)
            mu1_model.fit(X_tr[t_tr == 1], y_tr[t_tr == 1])

            mu0_oof[va_idx] = mu0_model.predict_proba(X_va)[:, 1]
            mu1_oof[va_idx] = mu1_model.predict_proba(X_va)[:, 1]
            oof_fold_ids[va_idx] = fold_idx

            self.mu0_models_.append(mu0_model)
            self.mu1_models_.append(mu1_model)
            self._fold_split_checksums_.append((int(len(tr_idx)), int(len(va_idx))))

        assert np.all(oof_fold_ids >= 0), "Cross-fitting failed to assign all rows."
        alpha_oof = 0.5 * (
            safe_logit(mu1_oof, self.prob_clip_eps, self.logit_clip)
            + safe_logit(mu0_oof, self.prob_clip_eps, self.logit_clip)
        )
        return mu0_oof, mu1_oof, alpha_oof, oof_fold_ids

    def _fit_causal_booster(
        self,
        X_arr: np.ndarray,
        t_float: np.ndarray,
        y_float: np.ndarray,
        alpha_offset: np.ndarray,
        feature_names: Optional[List[str]],
        n_rounds_override: Optional[int] = None,
        seed_offset: int = 0,
        eval_bundle: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
        early_stopping_rounds: Optional[int] = None,
    ) -> Tuple[lgb.Booster, Dict[str, Dict[str, List[float]]], int]:
        dtrain = lgb.Dataset(
            X_arr,
            label=y_float,
            feature_name=feature_names if feature_names is not None else "auto",
            free_raw_data=False,
        )
        dataset_meta: Dict[int, Tuple[np.ndarray, np.ndarray]] = {
            id(dtrain): (t_float, alpha_offset)
        }
        valid_sets = [dtrain]
        valid_names = ["train"]

        if eval_bundle is not None:
            X_va_arr, t_va_float, y_va_float, alpha_va = eval_bundle
            dvalid = lgb.Dataset(
                X_va_arr,
                label=y_va_float,
                reference=dtrain,
                feature_name=feature_names if feature_names is not None else "auto",
                free_raw_data=False,
            )
            dataset_meta[id(dvalid)] = (t_va_float, alpha_va)
            valid_sets.append(dvalid)
            valid_names.append("valid")

        propensity = self.propensity
        logit_clip = self.logit_clip
        hess_min = self.hess_min

        def causal_bernoulli_obj(
            preds: np.ndarray,
            dataset: lgb.Dataset,
        ) -> Tuple[np.ndarray, np.ndarray]:
            labels = dataset.get_label()
            t_cur, alpha_cur = dataset_meta[id(dataset)]
            return bernoulli_causal_grad_hess(
                delta=preds,
                y=labels,
                t=t_cur,
                alpha=alpha_cur,
                propensity=propensity,
                logit_clip=logit_clip,
                hess_min=hess_min,
            )

        def causal_bernoulli_feval(
            preds: np.ndarray,
            dataset: lgb.Dataset,
        ) -> Tuple[str, float, bool]:
            labels = dataset.get_label()
            t_cur, alpha_cur = dataset_meta[id(dataset)]
            nll = float(
                np.mean(
                    bernoulli_causal_loss(
                        delta=preds,
                        y=labels,
                        t=t_cur,
                        alpha=alpha_cur,
                        propensity=propensity,
                        logit_clip=logit_clip,
                    )
                )
            )
            return "causal_bernoulli_nll", nll, False

        params, default_rounds = self._build_lgb_effect_params(
            causal_bernoulli_obj, seed_offset=seed_offset
        )
        n_rounds = int(default_rounds if n_rounds_override is None else n_rounds_override)

        evals_result: Dict[str, Dict[str, List[float]]] = {}
        callbacks: List[Callable[..., Any]] = [lgb.record_evaluation(evals_result)]
        if eval_bundle is not None and early_stopping_rounds is not None:
            callbacks.append(
                lgb.early_stopping(
                    stopping_rounds=early_stopping_rounds,
                    first_metric_only=True,
                    verbose=False,
                )
            )

        booster = lgb.train(
            params=params,
            train_set=dtrain,
            num_boost_round=n_rounds,
            valid_sets=valid_sets,
            valid_names=valid_names,
            feval=causal_bernoulli_feval,
            callbacks=callbacks,
        )
        best_iter = (
            int(booster.best_iteration)
            if booster.best_iteration and booster.best_iteration > 0
            else n_rounds
        )
        return booster, evals_result, best_iter

    def _fit_v2_alternating_baseline(
        self,
        X_arr: np.ndarray,
        t_float: np.ndarray,
        y_float: np.ndarray,
        alpha0_oof: np.ndarray,
        folds: List[Tuple[np.ndarray, np.ndarray]],
        feature_names: Optional[List[str]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Strictly out-of-fold alternating baseline update (v2).

        Step 2a: Fit K fold causal boosters delta^(1,-k) on fold training rows only
                 and predict delta^(1)_oof on held-out fold rows.
        Step 2b: Construct fixed causal offsets o_i = (T_i - e) * delta^(1)_oof[i].
                 Fit K fold offset binary boosters alpha^(1,-k) minimizing exact
                 Bernoulli NLL of sigmoid(alpha(x) + o_i) on fold training rows only,
                 and predict refined baseline alpha^(1)_oof strictly out-of-fold.
        """
        n = len(y_float)
        delta_stage1_oof = np.zeros(n, dtype=np.float64)
        alpha_refined_oof = np.zeros(n, dtype=np.float64)

        self.stage1_delta_boosters_: List[lgb.Booster] = []
        self.alpha_refined_models_: List[Tuple[float, lgb.Booster]] = []

        # Step 2a: Strictly out-of-fold Stage-1 CATE margin delta^(1)_oof
        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            if np.intersect1d(tr_idx, va_idx).size != 0:
                raise RuntimeError(f"v2 Stage-2a overlap in fold {fold_idx}.")
            booster_k, _, best_k = self._fit_causal_booster(
                X_arr=X_arr[tr_idx],
                t_float=t_float[tr_idx],
                y_float=y_float[tr_idx],
                alpha_offset=alpha0_oof[tr_idx],
                feature_names=feature_names,
                n_rounds_override=self.stage1_delta_rounds,
                seed_offset=100 + fold_idx,
                eval_bundle=None,
                early_stopping_rounds=None,
            )
            delta_stage1_oof[va_idx] = booster_k.predict(X_arr[va_idx], num_iteration=best_k)
            self.stage1_delta_boosters_.append(booster_k)

        # Step 2b: Strictly out-of-fold baseline offset update alpha^(1)_oof
        # Using init_score = base_intercept + (T_i - e) * delta^(1)_oof[i] with exact binary log-loss
        # Centering at base_intercept = logit(y_tr.mean()) prevents L2 leaf regularization
        # from pulling the baseline toward 0 (p=0.5) when init_score disables boost_from_average.
        fixed_causal_offset = (t_float - self.propensity) * delta_stage1_oof

        ref_cfg = _default_nuisance_params(self.random_state, self.n_jobs)
        if self.baseline_refine_params:
            ref_cfg.update(self.baseline_refine_params)
        n_ref_rounds = int(ref_cfg.pop("n_estimators", 300))

        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            if np.intersect1d(tr_idx, va_idx).size != 0:
                raise RuntimeError(f"v2 Stage-2b overlap in fold {fold_idx}.")
            base_intercept = float(
                safe_logit(np.array([y_float[tr_idx].mean()]), self.prob_clip_eps, self.logit_clip)[0]
            )
            dtr_base = lgb.Dataset(
                X_arr[tr_idx],
                label=y_float[tr_idx],
                init_score=base_intercept + fixed_causal_offset[tr_idx],
                feature_name=feature_names if feature_names is not None else "auto",
                free_raw_data=False,
            )
            base_params: Dict[str, Any] = {
                "objective": "binary",
                "metric": "binary_logloss",
                "learning_rate": ref_cfg.get("learning_rate", 0.05),
                "num_leaves": ref_cfg.get("num_leaves", 31),
                "max_depth": ref_cfg.get("max_depth", -1),
                "min_child_samples": ref_cfg.get("min_child_samples", 100),
                "subsample": ref_cfg.get("subsample", 0.8),
                "subsample_freq": ref_cfg.get("subsample_freq", 1),
                "colsample_bytree": ref_cfg.get("colsample_bytree", 0.8),
                "reg_lambda": ref_cfg.get("reg_lambda", 1.0),
                "reg_alpha": ref_cfg.get("reg_alpha", 0.0),
                "seed": self.random_state + 200 + fold_idx,
                "feature_fraction_seed": self.random_state + 200 + fold_idx,
                "bagging_seed": self.random_state + 200 + fold_idx,
                "verbosity": -1,
                "n_jobs": self.n_jobs,
            }
            alpha_booster = lgb.train(
                params=base_params,
                train_set=dtr_base,
                num_boost_round=n_ref_rounds,
            )
            alpha_pred_va = base_intercept + alpha_booster.predict(X_arr[va_idx], raw_score=True)
            alpha_refined_oof[va_idx] = np.clip(alpha_pred_va, -self.logit_clip, self.logit_clip)
            self.alpha_refined_models_.append((base_intercept, alpha_booster))

        return delta_stage1_oof, alpha_refined_oof

    def _transform_X(self, X: Any) -> np.ndarray:
        if hasattr(self, "geometry_transformer_") and self.geometry_transformer_ is not None:
            return self.geometry_transformer_.transform(X)
        arr, _ = _to_numpy_2d(X)
        return arr

    def predict_baseline_logit(self, X: Any) -> np.ndarray:
        """Predict baseline log-odds alpha(x) using only training-fold nuisance models."""
        X_arr = self._transform_X(X)
        if self.alternating_refinement and hasattr(self, "alpha_refined_models_"):
            preds = np.mean(
                [b0 + m.predict(X_arr, raw_score=True) for b0, m in self.alpha_refined_models_],
                axis=0,
            )
            return np.clip(preds, -self.logit_clip, self.logit_clip)

        mu0_preds = np.mean(
            [m.predict_proba(X_arr)[:, 1] for m in self.mu0_models_],
            axis=0,
        )
        mu1_preds = np.mean(
            [m.predict_proba(X_arr)[:, 1] for m in self.mu1_models_],
            axis=0,
        )
        return 0.5 * (
            safe_logit(mu1_preds, self.prob_clip_eps, self.logit_clip)
            + safe_logit(mu0_preds, self.prob_clip_eps, self.logit_clip)
        )

    def _build_lgb_effect_params(
        self,
        objective_fn: Callable[[np.ndarray, lgb.Dataset], Tuple[np.ndarray, np.ndarray]],
        seed_offset: int = 0,
    ) -> Tuple[Dict[str, Any], int]:
        eff_cfg = _default_effect_params(self.random_state, self.n_jobs)
        if self.effect_params:
            eff_cfg.update(self.effect_params)

        n_rounds = int(eff_cfg.pop("n_estimators", self.num_boost_round))
        seed_val = int(eff_cfg.get("random_state", self.random_state)) + seed_offset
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
    ) -> "ORLogitBoost":
        """Fit OR-LogitBoost (v1, v2, or v3).

        All feature transformations, nuisance models, and (for v2) alternating
        refinement models are fitted strictly on (X, t, y) without touching eval_set.
        """
        _, raw_feature_names = _to_numpy_2d(X)
        t_arr = np.asarray(t, dtype=np.int64).ravel()
        y_arr = np.asarray(y, dtype=np.int64).ravel()
        n = len(y_arr)

        # Fit geometry transform strictly on training data X
        self.geometry_transformer_ = MegaFonGeometryTransformer(
            mode=self.geometry_mode,
            random_state=self.random_state,
        )
        X_arr = self.geometry_transformer_.fit_transform(X)
        feature_names = (
            raw_feature_names
            if self.geometry_mode == "raw"
            else self.geometry_transformer_.output_feature_names_
        )

        if not (len(X_arr) == len(t_arr) == n):
            raise ValueError("X, t, and y must have identical lengths.")

        strata = t_arr.astype(str) + "_" + y_arr.astype(str)
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        folds = list(skf.split(X_arr, strata))

        # Stage 1: Cross-fitted initial nuisance baseline log-odds alpha^(0)_oof
        mu0_oof, mu1_oof, alpha0_oof, oof_fold_ids = self._fit_stage1_nuisance(
            X_arr, t_arr, y_arr, folds
        )

        self.mu0_oof_ = mu0_oof
        self.mu1_oof_ = mu1_oof
        self.alpha0_oof_ = alpha0_oof
        self.oof_fold_ids_ = oof_fold_ids
        self.feature_names_ = feature_names

        t_float = t_arr.astype(np.float64)
        y_float = y_arr.astype(np.float64)

        # Optional Stage 1.5 (v2): Strictly out-of-fold alternating baseline refinement
        if self.alternating_refinement:
            delta_stage1_oof, alpha_refined_oof = self._fit_v2_alternating_baseline(
                X_arr=X_arr,
                t_float=t_float,
                y_float=y_float,
                alpha0_oof=alpha0_oof,
                folds=folds,
                feature_names=feature_names,
            )
            self.delta_stage1_oof_ = delta_stage1_oof
            self.alpha_oof_ = alpha_refined_oof
        else:
            self.alpha_oof_ = alpha0_oof

        eval_bundle = None
        if eval_set is not None:
            X_va_raw, t_va_raw, y_va_raw = eval_set
            X_va_arr = self._transform_X(X_va_raw)
            t_va_float = np.asarray(t_va_raw, dtype=np.float64).ravel()
            y_va_float = np.asarray(y_va_raw, dtype=np.float64).ravel()
            alpha_va = self.predict_baseline_logit(X_va_raw)
            eval_bundle = (X_va_arr, t_va_float, y_va_float, alpha_va)

        # Final Stage 2: Custom Bernoulli causal boosting for delta(x)
        self.delta_booster_, self.evals_result_, self.best_iteration_ = self._fit_causal_booster(
            X_arr=X_arr,
            t_float=t_float,
            y_float=y_float,
            alpha_offset=self.alpha_oof_,
            feature_names=feature_names,
            n_rounds_override=None,
            seed_offset=0,
            eval_bundle=eval_bundle,
            early_stopping_rounds=self.early_stopping_rounds,
        )
        return self

    def predict_log_odds_effect(self, X: Any, num_iteration: Optional[int] = None) -> np.ndarray:
        """Predict conditional log-odds treatment effect delta(x)."""
        X_arr = self._transform_X(X)
        use_iter = self.best_iteration_ if num_iteration is None else num_iteration
        return self.delta_booster_.predict(X_arr, num_iteration=use_iter).astype(np.float64)

    def predict_proba_potential(
        self,
        X: Any,
        num_iteration: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict potential conversion probabilities (p0(x), p1(x))."""
        alpha = self.predict_baseline_logit(X)
        delta = self.predict_log_odds_effect(X, num_iteration=num_iteration)
        p0 = safe_expit(alpha - self.propensity * delta, self.logit_clip)
        p1 = safe_expit(alpha + (1.0 - self.propensity) * delta, self.logit_clip)
        return p0, p1

    def predict(self, X: Any, num_iteration: Optional[int] = None) -> np.ndarray:
        """Predict individual treatment effect tau(x) = p1(x) - p0(x)."""
        p0, p1 = self.predict_proba_potential(X, num_iteration=num_iteration)
        return (p1 - p0).astype(np.float64)
