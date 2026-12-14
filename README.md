# Uplift Lab — Telecom Uplift Modelling & Causal Targeting Workbench

**Uplift Lab** is a local, research-oriented Python library and interactive Streamlit application for estimating heterogeneous treatment effects (uplift), auditing causal estimators under observational treatment assignment, and simulating budget-constrained telecom marketing campaigns.

The repository combines two parts:

1. **Research Benchmarks (Checkpoints 1–10):** Comparative experiments across established uplift meta-learners (`S-Learner`, `T-Learner`, `X-Learner`, `DR-Learner`) and a custom Bernoulli causal boosting architecture (`OR-LogitBoost` / `Propensity-OR-LogitBoost`) on both the 600,000-row randomized MegaFon dataset and synthetic telecom datasets with known potential outcomes.
2. **Reproducible Serving Core & Interactive Workbench (`src/app_core/` + `app/`):** A Streamlit-independent Python backend and six-page dual-theme (Dark/Light) application serving the five frozen Checkpoint 10 models with SHA-256 artifact verification, sealed benchmark provenance, deterministic customer ranking, policy economics simulation, and strictly separated causal evaluation regimes.

---

## Key Capabilities

- **Six-Page Interactive Workbench (`app/main.py`):** Overview, Data Explorer, Model Lab, Campaign Simulator, Causal Evaluation, and Model & System Governance, with Dark (default) and Light themes synchronized across UI surfaces, compact tables, and Plotly charts.
- **Explicit Operating Modes & Schema Validation:** Strict canonical 10-feature validation rejecting missing, infinite, or out-of-domain inputs while retaining domain-valid rows with soft out-of-distribution (OOD) shift warnings against the 80,000-row training reference.
- **Multi-Model Uplift Scoring & Customer Inspection:** Score one or all five frozen Checkpoint 10 learners, inspect deterministic uplift rankings and deciles, examine individual customer feature profiles and supported auxiliary outputs (`p_control`, `p_treatment`, propensity `e_hat(x)`), and export clean CSVs without private provenance fields.
- **Model-Estimated Campaign Policy Simulator:** Explore targeting budgets (0%–100%), optional negative-uplift exclusion, and user-supplied unit economics (conversion value, contact cost, offer cost per targeted customer) against Treat-None, Random Targeting, and Profit-Maximising baselines.
- **Strictly Separated Causal Evaluation Regimes:**
  - *Regime A (Ground-Truth Synthetic Benchmark):* Locked to SHA-256-verified synthetic benchmarks with sealed provenance (`Test A` and `Test B`).
  - *Regime B (Observational Causal Audit):* Cross-fitted propensity-adjusted evaluation (`R-Loss` primary criterion; `IPW-Qini`, `DR-Qini`, `DR-Policy-Pos` secondary diagnostics; Kish ESS and covariate `|SMD|` balance checks) using observed `(treatment, conversion)` only.
- **Cryptographic Governance & Parity Auditing:** On-demand SHA-256 digest verification for all five frozen model artifacts and both registered benchmarks, plus a 40,000-row (`Test A` + `Test B`) prediction parity audit confirming exact `max_abs_diff == 0.0` reproduction against persisted Checkpoint 10 predictions.

---

## Application Screenshots

Captured live in Mozilla Firefox 162.0 from the feature-frozen application:

| Overview (Dark Theme) | Model Lab — 5-Model Comparison (Light Theme) |
|---|---|
| ![Overview Dark](docs/screenshots/overview_dark.png) | ![Model Lab Light](docs/screenshots/model_lab_light.png) |

| Campaign Simulator (Dark Theme) | Causal Evaluation — Regime A (Dark Theme) |
|---|---|
| ![Campaign Simulator Dark](docs/screenshots/campaign_simulator_dark.png) | ![Causal Evaluation Dark](docs/screenshots/causal_evaluation_dark.png) |

---

## Technical Stack

All core versions are pinned in `pyproject.toml` and `requirements.txt` to ensure exact reproduction of the frozen Checkpoint 10 `joblib` artifacts:

- **Runtime:** Python `>= 3.11` (verified on Python `3.11.9`)
- **Modelling & Numerical Core:** `lightgbm==4.7.0`, `scikit-learn==1.9.1`, `numpy==2.4.6`, `pandas==3.1.1`, `scipy==1.17.1`, `pyarrow==26.0.1`, `joblib==1.6.0`, `scikit-uplift==0.5.1`
- **Application & Visualisation:** `streamlit==1.68.0`, `plotly==7.2.0`, `matplotlib==3.11.2`, `seaborn==0.13.2`
- **Testing & Notebooks:** `pytest==9.2.0`, `jupyter>=1.0.0`

---

## Architecture Overview

Uplift Lab separates domain and statistical logic from presentation:

```text
app/views/ (6 Streamlit pages) + app/components/ + app/theme/ + app/state/
        │  UI orchestration & session-state invalidation
        ▼
app/services/ (thin orchestration & cached defensive-copy benchmark loading)
        │  delegates all domain logic
        ▼
src/app_core/ (authoritative, Streamlit-independent Python backend)
  ├── config.py        Canonical 10-feature schema, OOD stats, frozen CP10 paths & digests
  ├── validation.py    Hard schema/domain checks, soft OOD audit, sealed _BenchmarkProvenance
  ├── preprocessing.py Exact 10-feature ordering & int64/float64 dtypes (no scaling/PCA)
  ├── registry.py      SHA-256 verification before joblib load + unified 5-model adapters
  ├── inference.py     Multi-model batch scoring & output integrity validation
  ├── ranking.py       Deterministic ranking (-predicted_uplift, row_index) & deciles
  ├── policy.py        Budget simulation, profit-max policy, Treat-None & Random baselines
  └── evaluation.py    Ground-truth benchmark evaluator + cross-fitted observational audit
        │
        ▼
src/models/ + src/evaluation/ + reports/results/or_logit_boost/checkpoint10/models/
```

Key architectural safeguards:

- **Authoritative Backend (`src/app_core/`):** All validation, preprocessing, inference, ranking, policy simulation, and evaluation live strictly inside `src/app_core/` and `src/evaluation/`. The Streamlit UI and `app/services/` layer orchestrate calls and never duplicate causal or policy math.
- **Cryptographic Artifact Integrity:** `ModelRegistry` verifies every model file's SHA-256 digest against `checkpoint10_frozen_manifest.json` before `joblib.load`. Failed model loading or malformed predictions raise explicit exceptions (`ArtifactIntegrityError`, `PredictionIntegrityError`) and **never silently fall back** to another model.
- **Sealed Benchmark Provenance:** `evaluate_ground_truth()` requires an internal, registry-verified `_BenchmarkProvenance` seal issued exclusively by `load_validated_benchmark()` after SHA-256 verification. Arbitrary uploaded CSV/Parquet files—even if they contain columns named `p_control`, `p_treatment`, and `true_uplift`, or if a caller sets `is_validated_benchmark=True`—are rejected with `UntrustedBenchmarkError`.
- **Immutable Cached Benchmarks & Stale-State Invalidation:** Cached registered benchmarks return defensive copies so UI operations cannot mutate shared state or compromise provenance. Changing the active dataset or model selection atomically clears downstream predictions and evaluation results.

---

## Supported Uplift Modelling Approaches

The interactive application serves five frozen Checkpoint 10 LightGBM-based learners trained on the 80,000-row Checkpoint 9 observational training split, with boosting rounds pre-selected strictly by 5-fold cross-fitted validation R-Loss:

| Model | Selected Rounds (R-Loss) | Outputs `p_control` / `p_treatment` | Outputs Propensity `e_hat(x)` | Summary |
|---|---:|:---:|:---:|---|
| **S-Learner** | 300 | Yes | No | Single `LGBMClassifier` with treatment indicator; estimates `p(Y=1\|X, T=1) - p(Y=1\|X, T=0)`. |
| **T-Learner** | 75 | Yes | No | Separate `LGBMClassifier` models for treated and control arms; sensitive to regularisation bias under confounding. |
| **X-Learner** | 75 | No | Yes | Two-stage imputed treatment-effect learner combining stage-2 effect regressors via 5-fold cross-fitted propensity `e_hat(x)` clipped to `[0.02, 0.98]`. |
| **DR-Learner** | 25 | No | No | Stage-2 `LGBMRegressor` trained on cross-fitted AIPW doubly robust pseudo-outcomes; higher variance in weak-overlap tails. |
| **Propensity-OR-LogitBoost (P-OR-LogitBoost)** | 50 | Yes | Yes | Experimental propensity-centred Bernoulli causal boosting extension (`src/models/propensity_or_logit_boost.py`). |

### Custom P-OR-LogitBoost Formulation

`OR-LogitBoost` (`src/models/or_logit_boost.py`, randomized assignment with `e = 0.5`) and its observational extension `Propensity-OR-LogitBoost` (`src/models/propensity_or_logit_boost.py`, cross-fitted variable propensity `e(x)`) model conversion probability via a treatment-centred logit parameterization:

```text
p(x, t) = σ(α(x) + (t − e) · δ(x))
```

where `σ(z) = 1 / (1 + exp(-z))`, `α(x)` is a cross-fitted baseline log-odds nuisance function, `e` is either `0.5` (randomized) or estimated conditional propensity `e(x) = P(T=1 | X=x)` clipped to `[0.02, 0.98]`, and `δ(x)` is a boosted log-odds treatment-effect function trained by minimizing exact Bernoulli negative log-likelihood with gradient `g_i = (T_i − e_i)(p_i − Y_i)` and Hessian `h_i = (T_i − e_i)^2 · p_i(1 − p_i)`. Individual treatment effects are estimated on the probability scale as:

```text
tau_hat(x) = σ(α(x) + (1 − e(x)) · δ(x)) − σ(α(x) − e(x) · δ(x))
```

**Important methodological qualifications:**

- `P-OR-LogitBoost` is **not** doubly robust and **not** globally Neyman-orthogonal under nonlinear logit link / heterogeneous treatment effects (its centred Bernoulli score is only locally orthogonal near `δ(x) = 0` or `p_1(x) + p_0(x) = 1`).
- It does **not** universally outperform established uplift learners; relative performance varies by data-generating process, feature representation, dimensionality, and evaluation regime.

*(Earlier research artifacts from `notebooks/02_modelling.ipynb` and `notebooks/03_synthetic_telecom_data.ipynb`, including MegaFon Class Transformation, Rank Ensemble, and `OR-LogitBoost v3c`, remain persisted under `models/` and `data/predictions/`.)*

---

## Dataset and Benchmark Information

### Canonical 10-Feature Telecom Input Schema (`src/app_core/config.py`)

All five Checkpoint 10 models consume the following 10 customer features in fixed canonical order with zero external scaling or PCA:

| # | Feature | Type | Allowed Domain | CP9 Train Observed Range |
|---:|---|---|---|---|
| 1 | `tenure_months` | integer | `>= 0` | `[1, 120]` |
| 2 | `monthly_spend` | continuous | `>= 0` | `[2.87, 467.59]` |
| 3 | `data_usage_gb` | continuous | `>= 0` | `[0.46, 120.77]` |
| 4 | `call_minutes` | continuous | `>= 0` | `[0.86, 1773.68]` |
| 5 | `complaint_count` | integer | `>= 0` | `[0, 8]` |
| 6 | `contract_type` | binary | `{0, 1}` | `{0, 1}` |
| 7 | `payment_delay` | integer | `>= 0` | `[0, 7]` |
| 8 | `engagement_score` | continuous | `[0, 100]` | `[0.00, 100.00]` |
| 9 | `churn_risk` | continuous | `[0, 1]` | `[0.00, 1.00]` |
| 10 | `campaign_eligible` | binary | `{0, 1}` | `{0, 1}` |

### Registered Synthetic Benchmarks

| Benchmark ID | Rows | Role | Status |
|---|---:|---|---|
| `cp10_fresh_holdout_testB` | 20,000 | Fresh synthetic observational holdout (default one-click Demo Benchmark) | Untouched holdout (SHA-256 verified) |
| `cp9_paired_testA` | 20,000 | Existing Checkpoint 9 observational synthetic test partition | Previously evaluated (paired CP9-vs-CP10 comparison only; not untouched) |

### Custom Uploaded Datasets (CSV / Parquet)

Uploaded customer tables require explicit operating-mode selection in Data Explorer:

- **Production Scoring (Unlabeled):** Requires the 10 canonical input features (optional `customer_id`). Ignores extra CRM columns and strips any ground-truth-named columns.
- **Observational Audit:** Requires the 10 canonical features plus observed binary `treatment` and `conversion` columns (minimum 200 rows with sufficient treated/control counts for cross-fitting).

*(Data Explorer also provides a 25-row synthetic sample CSV template containing only the 10 canonical input features for quick upload testing. In addition, the repository contains research notebooks and persisted predictions for the 600,000-row randomized MegaFon dataset under `data/predictions/megafon/`.)*

---

## Evaluation Methodology

Uplift Lab enforces a strict separation between two non-interchangeable evaluation regimes:

### 1. Ground-Truth Synthetic Benchmark Evaluation (`evaluate_ground_truth`)

- Accessible **only** for SHA-256-verified registered synthetic benchmarks (`cp10_fresh_holdout_testB` and `cp9_paired_testA`).
- Ground-truth potential outcomes (`p_control`, `p_treatment`, `true_uplift = p_treatment - p_control`) are available **only because the benchmark is synthetically generated from a known DGP**—not because treatment assignment is randomized (both CP9 Test A and CP10 Test B use confounded observational treatment assignment).
- Implemented metrics: `PEHE` (ITE RMSE), `MAE`, `Mean_Pred_Uplift` (Pred ATE), `Mean_True_Uplift` (True ATE), `Mean_Bias` (ATE Error), `Pearson` and `Spearman` rank correlations, linear `Calibration_Slope` and `Calibration_Intercept`, `Decile_Calibration_MAE`, and exact expected policy value (`Expected_Incremental_Conversions`, `Oracle_Capture_Pct`, `Diff_vs_Random`, `Diff_vs_Oracle`) at 10%, 20%, 30%, 50%, 75%, and 100% budgets. Unweighted observed Qini/AUUC (confounded under observational assignment) are intentionally excluded from the live ground-truth leaderboard.

### 2. Observational Causal Audit (`evaluate_observational`)

- Operates exclusively on observed binary `(treatment, conversion)` outcomes—ground-truth columns are never accessed, even when auditing a synthetic benchmark in Regime B.
- Fits four independent LightGBM nuisance models (`e_hat`, `m_hat`, `mu0_hat`, `mu1_hat`) strictly out-of-fold across stratified cross-fitting folds (3 or 5 folds) with symmetric propensity clipping (default `[0.02, 0.98]`).
- **Primary Model-Selection Criterion (CP10):** Mean cross-fitted **R-Loss** (lower is better), which targets overlap-weighted squared ITE error and naturally down-weights weak-overlap tails.
- **Secondary Diagnostics:** Hajek-stabilized `IPW-Qini`, doubly robust `DR-Qini`, and `DR-Policy-Pos` (`tau_hat > 0`), alongside Kish IPW effective sample size (ESS) ratios, propensity ROC AUC / Brier diagnostics, and before/after IPW covariate `|SMD|` balance checks.
- **Causal Caveat:** Observational diagnostics rely on strong ignorability (no unmeasured confounders), positivity/overlap, SUTVA, and nuisance consistency. They **cannot rule out unmeasured confounding** and must not be interpreted as proof of causal correctness.

---

## Selected Research Findings

### 1. Checkpoint 10 — Fresh Observational Synthetic Holdout (`Test B`, 20,000 rows)

All five learners had their boosting rounds selected strictly by minimum mean 5-fold cross-fitted validation R-Loss on the 80,000-row observational training split before single-pass holdout evaluation (`reports/results/or_logit_boost/checkpoint10/checkpoint10_testB_fresh_metrics.csv` and `checkpoint10_testB_fresh_policy.csv`):

| Model | Selected Rounds | PEHE ↓ | MAE ↓ | ATE Bias | Spearman ↑ | Exp. Incr. Conv. @ 20% | Exp. Incr. Conv. @ 50% |
|---|---:|---:|---:|---:|---:|---:|---:|
| **X-Learner** | 75 | `0.02440` | `0.01879` | `+0.00203` | `0.8742` | `266.37` (88.5% Oracle) | `409.48` (89.0% Oracle) |
| **S-Learner** | 300 | `0.02520` | `0.01877` | `+0.00102` | `0.8661` | `269.07` (89.4% Oracle) | `403.80` (87.8% Oracle) |
| **Propensity-OR-LogitBoost** | 50 | `0.02812` | `0.02186` | `-0.00311` | `0.8292` | `255.05` (84.7% Oracle) | `399.76` (86.9% Oracle) |
| **DR-Learner** | 25 | `0.03321` | `0.02561` | `-0.00408` | `0.7987` | `240.35` (79.8% Oracle) | `383.36` (83.3% Oracle) |
| **T-Learner** | 75 | `0.03666` | `0.02906` | `+0.01650` | `0.7861` | `253.43` (84.2% Oracle) | `379.59` (82.5% Oracle) |
| *Oracle (`true_uplift`)* | — | — | — | — | — | `301.10` (100.0%) | `460.09` (100.0%) |

Key observations on this synthetic observational DGP:

- **X-Learner** (`0.02440`) and **S-Learner** (`0.02520`) achieved the lowest reported PEHE and strongest overall targeting value on `Test B` (matching the ordering on paired `Test A`, where X-Learner achieved `0.02416` and S-Learner `0.02532`).
- **Propensity-OR-LogitBoost** (`0.02812`) was a credible third performer on PEHE and delivered modest policy advantages over **DR-Learner** (`+14.70` expected incremental conversions at 20% targeting and `+16.40` at 50% targeting on `Test B`).
- **DR-Learner** (`0.03321`) and **T-Learner** (`0.03666`) recorded higher PEHE under confounded assignment.
- These results hold on this specific synthetic telecom DGP with bounded overlap and observed confounding; they do **not** establish universal model rankings or real-world deployment generalization.

### 2. Earlier Randomized MegaFon Benchmark & Representation-Fairness Caveat (Checkpoints 3–4)

On the locked 120,000-row randomized MegaFon benchmark (`checkpoint3/benchmark_model_comparison.csv`), `OR-LogitBoost v3c` (84 deduplicated + whitened PCA features, 900 rounds) achieved Qini `0.2552` / AUUC `0.1762` compared with `0.2343` / `0.1618` for `X-Learner` and `0.2333` / `0.1612` for `DR-Learner` trained on the raw 50 features.

However, the controlled 5-fold cross-validation factorial ablation in Checkpoint 4 (`checkpoint4/factorial_cv_summary.csv`, 480,000-row training partition) showed that giving `X-Learner` and `DR-Learner` the **same** 84-feature deduplicated + whitened PCA representation (900 rounds) raised their 5-fold CV Qini from `0.2340` to `0.2460` (`X-Learner`) and `0.2347` to `0.2449` (`DR-Learner`), compared with `0.2468` for `OR-LogitBoost` (versus `0.2395` for `OR-LogitBoost` on raw 50 features). Most of the headline MegaFon lift therefore came from the whitened PCA representation rather than the custom objective alone, illustrating why representation fairness must be controlled in uplift benchmarks.

---

## Installation and Setup

Use Python 3.11+ inside a virtual environment from the repository root (`Telecom Uplift Modelling/`):

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Alternatively, install the package in editable mode with development/test dependencies from `pyproject.toml`:

```bash
pip install -e ".[dev]"
```

---

## Running the Application

Run Streamlit from the repository root so `.streamlit/config.toml` and frozen artifact paths resolve cleanly:

```bash
streamlit run app/main.py
```

The application opens locally at `http://localhost:8501` in Dark mode with no dataset loaded. Click **Load Demo Benchmark** on Overview to load the SHA-256-verified synthetic `Test B` benchmark (20,000 rows), or upload a CSV/Parquet file in **Data Explorer**.

---

## Running Tests

Execute the full automated regression suite (backend core, provenance guards, policy edge cases, observational cross-fitting integrity, services, session state, theme contrast, and Streamlit AppTest workflows):

```bash
pytest -v tests/
```

Verified baseline: **`123 passed, 0 failed, 0 skipped`** (`5` upstream `scikit-learn 1.8` `FutureWarning` notices for `sklearn.utils.extmath.stable_cumsum` inside `tests/test_observational_integrity.py`; zero warnings from `app/` or `src/app_core/`).

---

## Project Structure

```text
Telecom Uplift Modelling/
├── .streamlit/
│   └── config.toml                        # Streamlit theme base, toolbar, and sidebar nav config
├── app/
│   ├── main.py                            # Shared Streamlit 1.68 entrypoint (st.Page + st.navigation)
│   ├── components/                        # Badges, safe callouts, Plotly builders, metrics, compact tables, chrome
│   ├── services/                          # Thin orchestration layer & immutable cached benchmark loaders
│   ├── state/                             # Session state schema & atomic stale-output invalidation
│   ├── theme/                             # Dark/Light design tokens (WCAG AA), scoped CSS, Plotly sync
│   └── views/                             # 6 application pages (overview, data_explorer, model_lab,
│                                          #   campaign_simulator, causal_evaluation, model_system)
├── src/
│   ├── app_core/                          # Authoritative Streamlit-independent ML serving & causal backend
│   ├── evaluation/                        # Cross-fitted observational selection criteria (R-Loss, IPW/DR)
│   ├── models/                            # OR-LogitBoost and experimental Propensity-OR-LogitBoost estimators
│   └── 01_load_data.py                    # MegaFon data loading utility
├── tests/
│   ├── test_*.py                          # Backend, provenance security, policy, OOD, & parity tests
│   └── ui/                                # Service, session state, theme token, AppTest, & polish tests
├── notebooks/                             # Research notebooks (01_eda through 04_custom_or_logit_boost)
├── data/
│   ├── synthetic/                         # Synthetic telecom partitions (including CP9 Test A & CP10 Test B)
│   └── predictions/                       # Persisted MegaFon & synthetic test predictions
├── models/                                # Persisted MegaFon & earlier synthetic joblib model bundles
├── reports/
│   ├── figures/                           # Research experiment plots
│   └── results/or_logit_boost/checkpoint10/ # Frozen CP10 models, manifest, metrics, policy & parity files
├── docs/
│   └── screenshots/                       # Verified Firefox 162.0 screenshots of the application
├── APP_ARCHITECTURE.md                    # Application architecture specification
├── DESIGN.md                              # Design system & visual language specification
├── USER_FLOWS.md                          # End-to-end user journey specifications
├── PAGE_SPECIFICATIONS.md                 # Per-page component & state contracts
├── TESTING_STRATEGY.md                    # Automated and live QA verification plan
├── IMPLEMENTATION_ROADMAP.md              # Phased delivery roadmap
├── pyproject.toml                         # Package metadata, pinned dependencies, pytest config
└── requirements.txt                       # Pinned environment requirements
```

---

## Limitations and Responsible Interpretation

- **Synthetic Benchmarks Do Not Prove Real-World Generalization:** Known potential outcomes exist only in the synthetic telecom datasets. Real telecom campaigns involve unmeasured selection bias, non-stationarity, interference, and changing offer economics; validate candidate targeting policies with randomized holdouts before real deployment.
- **Observational Audits Cannot Rule Out Unmeasured Confounding:** Cross-fitted `R-Loss`, `IPW-Qini`, `DR-Qini`, and `DR-Policy-Pos` adjust only for the 10 observed covariates. Strong observational diagnostics cannot detect hidden confounders.
- **Predictions and Simulations Are Model Estimates, Not Realised Outcomes:** Predicted uplift (`p(Y=1|X, T=1) - p(Y=1|X, T=0)`), expected incremental conversions, estimated revenue, net return, and ROI in Model Lab and Campaign Simulator depend on model accuracy and user-supplied economic assumptions—never treat simulated figures as guaranteed campaign performance.
- **P-OR-LogitBoost Scope:** `Propensity-OR-LogitBoost` is an experimental custom causal boosting estimator; it is not doubly robust, not globally Neyman-orthogonal, and not universally superior to established meta-learners.
- **Local Batch Research Application:** Uplift Lab runs locally in-process on static `joblib` models and CSV/Parquet files. It is not a production campaign orchestration service, database-backed API, or real-time serving cluster.
- **Light-Mode Interactive DataFrame Canvas:** In `Streamlit 1.68.0`, large interactive `st.dataframe` tables (`100–2,000` customer rows) retain the static dark Glide Data Grid canvas configured in `.streamlit/config.toml` even when switching the in-app `Appearance` toggle to Light mode, because Streamlit does not expose a runtime Python API to switch Glide canvas base themes. All compact summary, policy, governance, schema, leaderboard, and integrity tables synchronize cleanly across Dark and Light themes.

---

## Future Development (Not Currently Implemented)

The following items are potential future extensions and are **not** part of the current release:

- Sensitivity analysis for unmeasured confounding (e.g., Rosenbaum bounds or marginal sensitivity models) in the observational audit workflow.
- Conversion-contingent offer cost modelling alongside the current per-targeted-customer offer-cost convention.
- Live bootstrap uncertainty intervals for uploaded observational audits and campaign policy curves.
- Batch CLI entrypoint and containerised packaging for scheduled offline scoring pipelines.
