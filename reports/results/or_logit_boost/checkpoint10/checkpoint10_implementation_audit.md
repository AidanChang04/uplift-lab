# Checkpoint 10 — Implementation Audit of Checkpoint 9 Validation Pipeline

This audit documents the Checkpoint 9 observational validation pipeline prior to executing Checkpoint 10. All Checkpoints 1–9 artifacts and `src/models/or_logit_boost.py` remain unmodified.

---

## 1. Audit of Checkpoint 9 Components

| Pipeline Stage | Audited Source | Findings | Action for Checkpoint 10 |
|---|---|---|---|
| **Cross-fitting & fold separation** | `notebooks/04_custom_or_logit_boost.ipynb` (`orlb-cp9-cv`) | Outer 5-fold stratified CV (`random_state=42`, `treatment_conversion` strata) over the 80,000-row CP9 training set (`64,000` train / `16,000` val per fold). Inner 5-fold cross-fitting for DR-Learner and Propensity-OR-LogitBoost ran strictly inside each 64,000-row outer training fold. Zero overlap with locked test IDs. | Preserve identical 80,000 training rows and exact 5 outer folds (`random_state=42`) so Checkpoint 10 isolates *only* the change in model-selection criterion. |
| **Propensity estimation** | `fit_crossfitted_propensity` (`orlb-cp9-cv`) | 5-fold cross-fitted `LGBMClassifier` (`200` rounds, `lr=0.05`, `num_leaves=31`, `min_child_samples=100`, clipped `[0.02, 0.98]`). Test quality: `RMSE=0.0285`, `Pearson=0.9924`, `Calib Slope=0.9918`, `ROC-AUC=0.7656`. | Retain identical training-fold propensity estimation for X-Learner, DR-Learner, and Propensity-OR-LogitBoost. For **causal validation scoring**, fit an independent evaluator nuisance suite (`seed = 1000 + fold`) strictly on each outer training fold. |
| **Validation outcome nuisances** | `orlb-cp9-cv` | Checkpoint 9 did not fit or store dedicated validation outcome nuisances $(\hat{m}^{(-k)}, \hat{\mu}_0^{(-k)}, \hat{\mu}_1^{(-k)})$ for causal selection criteria. | Implemented `fit_fold_causal_nuisances` in `src/evaluation/causal_selection.py`, which takes only `(X_tr, t_tr, y_tr, X_va)` — making validation outcome leakage structurally impossible. |
| **Unweighted Qini selection** | `checkpoint9_cv_metrics.csv`, `checkpoint9_selected_configurations.csv` | Unweighted observed `Val_Qini` rewarded selection bias (`+0.0917` confounding bias in DGP), picking under-deconfounded `S-Learner (R=25, Val_PEHE=0.0401 vs 0.0263 at R=300)`, severely biased `T-Learner (R=25, Val_PEHE=0.0585 vs 0.0395 at R=75)`, overfit `X-Learner (R=200, Val_PEHE=0.0351 vs 0.0256 at R=75)`, and slightly under-grown `Propensity-OR-LogitBoost (R=25, Val_PEHE=0.0316 vs 0.0298 at R=50)`. | Replace unweighted Qini with pre-specified **`R-Loss`** as sole primary selection criterion, while reporting `IPW-Qini`, `DR-Qini`, `DR-Policy-Pos`, and unweighted `Qini` as secondary CV diagnostics. |
| **Learner tuning-budget parity** | `orlb-cp9-cv`, `propensity_or_logit_boost.py` | All 5 learners sweep identical grid `R in [25, 50, 75, 100, 150, 200, 300]`, with documented architectural differences: S-Learner (`n_estimators=R` single model), T-Learner (`n_estimators=R` on both arms), X-Learner (coupled `R` on Stage-1 outcome models and Stage-2 effect models), DR-Learner & Propensity-OR-LogitBoost (fixed 300-round Stage-1 cross-fitted outcome nuisances + 200-round propensity, `R` on Stage-2 effect model). | Preserve exact symmetric round grid and document architectural differences transparently; no broad hyperparameter search or learner-specific overrides. |

---

## 2. Distinction Between Training Objectives, Selection Criteria, and Ground-Truth Evaluation

| Layer | Purpose | Used in Checkpoint 10 |
|---|---|---|
| **Model training objective** | Optimizes each learner's internal parameters on training data | S/T: binary logloss; X/DR: L2 regression on imputed/AIPW pseudo-outcomes; Propensity-OR-LogitBoost: custom propensity-centred Bernoulli causal NLL (strictly convex, NOT doubly robust, NOT globally Neyman-orthogonal). |
| **Model-selection criterion (CV)** | Selects boosting rounds `R` strictly on validation folds using observed `(X_va, T_va, Y_va)` and outer-train-only nuisances | **Primary (pre-specified):** `R-Loss` (minimize mean 5-fold validation R-Loss). **Secondary diagnostics:** `IPW-Qini` (Hájek & HT), `DR-Qini`, `DR-Policy-Pos`, unweighted `Qini` (CP9 reference). Validation `true_uplift` is NEVER used for selection. |
| **Final test evaluation** | Evaluates frozen models once on Test A (CP9 paired comparison) and Test B (fresh unseen 20k holdout) | Ground-truth `PEHE`, `MAE`, `Bias`, `Pearson`, `Spearman`, calibration slope/intercept, decile calibration MAE, exact expected policy value (`p_treatment - p_control`) at 10%–100%, and 1,000 paired bootstrap CIs (customer-sampling uncertainty only). |
