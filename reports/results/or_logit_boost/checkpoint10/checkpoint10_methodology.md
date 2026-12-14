# Checkpoint 10 — Finalized Propensity-Adjusted Model-Selection Methodology

This methodology is frozen **prior** to running Checkpoint 10 cross-validation or touching either test partition.

---

## 1. Pre-Specified Primary Selection Criterion: Validation `R-Loss`

For each outer fold $k \in \{1, \dots, 5\}$ of the exact Checkpoint 9 training partition (`80,000` rows: `64,000` train / `16,000` val, stratified on `treatment_conversion`, `random_state=42`):

1. **Fold-isolated evaluator nuisances:** Fit $(\hat{e}_{\text{eval}}^{(-k)}, \hat{m}_{\text{eval}}^{(-k)}, \hat{\mu}_{0,\text{eval}}^{(-k)}, \hat{\mu}_{1,\text{eval}}^{(-k)})$ exclusively on the 64,000-row outer training fold (`seed = 1000 + k`) via `src/evaluation/causal_selection.py::fit_fold_causal_nuisances`, which does not accept validation outcomes or treatments. Propensities are clipped to `[0.02, 0.98]`.
2. **Primary selection objective (all 5 learners):**
   $$\mathcal{L}_R^{(k)}(\hat{\tau}) = \frac{1}{|\mathcal{I}_{\text{va}}^{(k)}|} \sum_{i \in \mathcal{I}_{\text{va}}^{(k)}} \Big[\big(Y_i - \hat{m}_{\text{eval}}^{(-k)}(X_i)\big) - \big(T_i - \hat{e}_{\text{eval}}^{(-k)}(X_i)\big)\,\hat{\tau}(X_i)\Big]^2$$
   Select the boosting-round budget $R^* \in \{25, 50, 75, 100, 150, 200, 300\}$ minimizing the mean 5-fold validation `R-Loss`.
3. **Explicit scope and weighting caveat of `R-Loss`:**
   Under strong ignorability, positivity, and well-specified nuisances $(m^*, e^*)$:
   $$\mathbb{E}[\mathcal{L}_R(\hat{\tau})] = \text{const} + \mathbb{E}\Big[e^*(X)(1 - e^*(X))\,\big(\tau^*(X) - \hat{\tau}(X)\big)^2\Big]$$
   Thus `R-Loss` targets **overlap-weighted squared ITE error** and inherently places **less weight on weak-overlap regions** where $e^*(X)(1 - e^*(X))$ is small. In exchange, it avoids inverse-propensity variance explosion ($1/\hat{e}$, $1/(1-\hat{e})$), is second-order Neyman-orthogonal in $(\hat{m}, \hat{e})$, penalizes both confounding bias and poor ranking, and uses a marginal outcome nuisance $\hat{m}(x)$ not shared with any candidate learner.
4. **Secondary CV diagnostics (computed on identical folds, never used to override `R-Loss`):**
   - `IPW-Qini` (Hájek-stabilized and Horvitz–Thompson IPW gain area above random targeting).
   - `DR-Qini` and `DR-Policy-Pos` (AIPW pseudo-outcome gain area and positive-uplift targeting value).
   - Unweighted observed `Qini` (historical Checkpoint 9 reference; explicitly recognized as confounded under observational assignment).
   - `Propensity-OR-LogitBoost` validation causal Bernoulli NLL (model-specific diagnostic).
   - Post-selection ground-truth validation `PEHE` / `Spearman` (computed strictly *after* freezing `R-Loss` selections).

---

## 2. Configuration Freeze & Dual Test Evaluation Protocol

Before either test partition is loaded into memory:
- Freeze `SELECTED_ROUNDS_CP10` for all 5 learners, refit on all 80,000 CP9 training customers, persist all 5 model bundles under `reports/results/or_logit_boost/checkpoint10/models/`, and record a deterministic SHA-256 manifest of selected configurations (`checkpoint10_frozen_manifest.json`).

Evaluate all 5 frozen Checkpoint 10 models **once** on two explicitly distinguished test partitions:

- **Test Partition A — Existing Checkpoint 9 Test Partition (`20,000` rows, `telecom_uplift_cp9_obs.parquet`, `split == "test"`):**
  - Used exclusively for a **controlled paired comparison of Checkpoint 9 (unweighted Qini selection) vs Checkpoint 10 (`R-Loss` selection)** on identical customers.
  - Explicitly documented as **previously evaluated in Checkpoint 9** (not an untouched holdout).
- **Test Partition B — Fresh Observational Holdout (`20,000` rows, `data/synthetic/checkpoint10/telecom_uplift_cp10_fresh_test.parquet`):**
  - Generated from the exact same observational DGP (`prop_clip=[0.10, 0.90]`, `prop_logit_scale=1.0`) using a brand-new seed (`FRESH_TEST_SEED = 20261225`) and strictly disjoint `customer_id`s (`600,000..619,999`).
  - Completely unseen during all Checkpoints 1–10 decisions; evaluated **once** as an independent holdout check.

On both test partitions, report: `PEHE`, `MAE`, `Mean_Bias`, `Pearson`, `Spearman`, calibration slope/intercept, decile calibration MAE, expected policy value (`p_treatment - p_control`) at `10%, 20%, 30%, 50%, 75%, 100%` (vs Oracle and reproducible Random), and 1,000 treatment-stratified paired bootstrap 95% CIs (explicitly caveated as test customer-sampling uncertainty conditional on fixed fitted models).
