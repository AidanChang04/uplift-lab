# USER_FLOWS.md — Uplift Lab Core Workflows

> **Scope:** Five primary analytical workflows covering data validation, scoring/ranking, campaign simulation, multi-model comparison, and propensity-adjusted observational causal evaluation.  
> **Backend Alignment:** Every decision point and failure path maps directly to `src/app_core/` contracts.

---

## Workflow A — Dataset Exploration, Mode Selection & Validation

### Goal
Load a customer dataset (either a user-uploaded CSV/Parquet or a SHA-256-verified registered synthetic benchmark), validate its schema and domain rules under an explicitly chosen `OperatingMode`, inspect soft OOD warnings without dropping valid customers, and set it as the active workspace dataset.

```mermaid
flowchart TD
    A1["User opens Data Explorer"] --> A2{"Select Data Source"}
    A2 -- "Registered Benchmark" --> A3["Select cp10_fresh_holdout_testB or cp9_paired_testA"]
    A3 --> A4["Call load_validated_benchmark(benchmark_id)"]
    A4 --> A5{"SHA-256 & Schema Valid?"}
    A5 -- "Fail (RuntimeError / FileNotFoundError)" --> A6["Display Hard Error Banner; keep previous state cleared"]
    A5 -- "Pass" --> A7["Active Mode = GROUND_TRUTH_BENCHMARK (is_registry_verified_benchmark=True)"]

    A2 -- "Upload CSV / Parquet" --> A8["User explicitly selects Operating Mode: Production Scoring OR Observational Audit"]
    A8 --> A9["Parse file into DataFrame"]
    A9 --> A10{"Parse OK?"}
    A10 -- "Fail" --> A11["Show File Parse Error (encoding/delimiter/corrupt parquet)"]
    A10 -- "Pass" --> A12["Call validate_dataset(df, mode=selected_mode, is_validated_benchmark=False)"]
    A12 --> A13{"report.is_valid?"}
    A13 -- "False (Hard Errors)" --> A14["Render Structured Error Table (code, column, affected_rows, sample_row_indices); Block downstream scoring"]
    A13 -- "True" --> A15["Commit active ValidatedDataset; atomically clear stale scores & eval results"]

    A7 --> A16["Inspect Info Notes & Soft OOD Warnings"]
    A15 --> A16
    A16 --> A17{"Any OOD Warnings?"}
    A17 -- "Yes" --> A18["Show Amber Soft-Warning Panel + 10-feature OOD table (Batch vs CP9 Train); emphasize rows RETAINED for scoring"]
    A17 -- "No" --> A19["Show Clean In-Distribution Status Badge"]
    A18 --> A20["Explore feature distributions vs CP9 training reference; proceed to Model Lab"]
    A19 --> A20
```

### Decision Points & Guardrails
- **Uploaded files can NEVER select `GROUND_TRUTH_BENCHMARK`:** The upload mode selector offers only `Production Scoring` and `Observational Audit`. Even if an uploaded file contains columns named `p_control`, `p_treatment`, or `true_uplift`, they are ignored (`GROUND_TRUTH_IGNORED_IN_PROD` info note) and can never unlock PEHE or Oracle policy value.
- **Hard Errors (Reject):** `EMPTY_DATASET`, `DUPLICATE_COLUMNS`, `MISSING_FEATURES`, `MISSING_OBSERVATIONAL_COLS`, `NON_NUMERIC_VALUE` (including booleans in non-binary columns), `MISSING_VALUE`, `INFINITE_VALUE`, `INVALID_BINARY_DOMAIN`, `NON_INTEGER_VALUE`, `BELOW_DOMAIN_MIN`, `ABOVE_DOMAIN_MAX`, `INVALID_OBSERVATIONAL_VALUE`, `SINGLE_TREATMENT_ARM`.
- **Soft Warnings (Retain all valid rows):** `OOD_RANGE_WARNING`, `OOD_EXTREME_Z_WARNING`, `OOD_DISTRIBUTION_SHIFT_WARNING`, `OOD_TAIL_CONCENTRATION_WARNING`, `DUPLICATE_CUSTOMER_ID`.
- **Expected Outputs:** Active `ValidatedDataset`, `ValidationReport`, `ood_feature_summary` DataFrame, feature distribution charts overlaid with CP9 training reference (`train_mean`, `train_q05`, `train_q95`), and confirmation of `EXTRA_COLUMNS_IGNORED` if CRM metadata columns were present.

---

## Workflow B — Customer Scoring, Uplift Ranking & Customer-Level Inspection

### Goal
Score the active validated dataset with one or more frozen Checkpoint 10 models, inspect predicted uplift distributions and decile segmentation, and drill into individual customer profiles (including potential probabilities and estimated propensity where supported by the model).

```mermaid
flowchart TD
    B1["User opens Model Lab"] --> B2{"Active ValidatedDataset present?"}
    B2 -- "No" --> B3["Show Empty State with 1-click actions: Load Test B Benchmark OR Go to Data Explorer"]
    B2 -- "Yes" --> B4["Select Primary Model (default: X-Learner) + optional Comparison Models (up to all 5)"]
    B4 --> B5["Click Score Active Dataset (or auto-load from cache if already scored)"]
    B5 --> B6["UpliftInferenceService.score(validated, model_ids=...) with SHA-256 verified registry"]
    B6 --> B7{"ArtifactIntegrityError or PredictionIntegrityError?"}
    B7 -- "Error" --> B8["Show Hard Integrity Error; never silently fall back to another model"]
    B7 -- "Success" --> B9["Run rank_customers(primary_uplift, customer_ids) + summarize_uplift_deciles(ranked_df)"]
    B9 --> B10["Display Summary Strip (Mean Uplift, % Positive, % Negative Do-Not-Disturb, OOD Count, Inference ms)"]
    B10 --> B11["Inspect Uplift Distribution Histogram + Decile Bar Chart + Cumulative Model-Est Gain"]
    B11 --> B12["Filter & Sort Customer Table (by segment, decile, OOD flag, customer_id search)"]
    B12 --> B13["Select Customer Row -> Customer Inspector Panel"]
    B13 --> B14["Show 10 canonical features vs CP9 train quantiles, predicted uplift across scored models, plus p_control/p_treatment (S, T, Prop-OR) & propensity (X, Prop-OR) when available"]
    B12 --> B15["Export Ranked Customer CSV (original customer_id, rank, decile, segment, uplift, ood_flag)"]
```

### Decision Points & Guardrails
- **Auxiliary output honesty:** Not all 5 models output counterfactual probabilities or propensities (`ModelSpec.supports_potential_proba`, `ModelSpec.supports_propensity`). Customer Inspector explicitly labels `Not output by model architecture` for `p_control`/`p_treatment` on X-Learner & DR-Learner, and for `propensity` on S/T/DR-Learner — never fabricating missing probabilities.
- **Deterministic tie-breaking:** Rankings follow `(-predicted_uplift, original_row_index)` identically to `rank_customers()`.
- **Expected Outputs:** `MultiModelScoredBatch`, ranked customer table (`uplift_rank`, `top_targeting_pct`, `uplift_decile`, `uplift_segment`), decile summary table, single-customer profile drawer/panel, and downloadable CSV.

---

## Workflow C — Campaign Budget Simulation & Financial Return Estimation

### Goal
Translate predicted uplift rankings into actionable targeting budget decisions by modeling **model-estimated** expected incremental conversions, incremental revenue, campaign cost, net return, and ROI across targeting budgets and unit economics.

```mermaid
flowchart TD
    C1["User opens Campaign Simulator"] --> C2{"Scored Predictions Available?"}
    C2 -- "No" --> C3["Prompt to score active dataset (1-click Score Primary Model button if dataset loaded, else link to Data Explorer)"]
    C2 -- "Yes" --> C4["Display Persistent Epistemic Banner: MODEL_ESTIMATED_SIMULATION_NOT_OBSERVED"]
    C4 --> C5["Configure Unit Economics: conversion_value ($), contact_cost ($), offer_cost ($ per targeted customer)"]
    C5 --> C6{"CampaignEconomics valid (>= 0, finite)?"}
    C6 -- "Invalid" --> C7["Inline Validation Error from CampaignEconomics"]
    C6 -- "Valid" --> C8["Display derived Unit Targeting Cost & Breakeven Uplift"]
    C8 --> C9["Configure Budget % Slider (0–100%) + Toggle exclude_negative_uplift"]
    C9 --> C10["Compute simulate_single_budget(), simulate_policy_curve(), find_profit_maximising_policy()"]
    C10 --> C11["Render KPI Strip: Customers Targeted, Model-Est Incr Conversions (+Lift vs Random), Est Net Return, Est ROI (or N/A if cost=0)"]
    C11 --> C12["Render Interactive Curves: (1) Expected Incr Conversions vs Random, (2) Net Return vs Budget with Profit-Max Marker"]
    C12 --> C13{"Compare multiple models?"}
    C13 -- "Yes (if >=2 models scored)" --> C14["Overlay multi-model net return & incremental conversion curves"]
    C13 -- "No" --> C15["Inspect Policy Table across standard budgets (0, 10, 20, 30, 50, 75, 100%)"]
    C15 --> C16["Export Target Customer List at Selected Budget (or Profit-Maximising Budget) as CSV"]
```

### Decision Points & Guardrails
- **Explicit offer-cost convention:** UI help text states plainly: *"Offer cost is incurred per targeted customer (`contact_cost + offer_cost`), not conditioned on conversion."*
- **Zero-cost & zero-value edge cases:** When `estimated_campaign_cost == 0.0`, display `ROI: N/A (zero cost)` rather than `NaN` or `∞`. When `breakeven_uplift == +inf` (`conversion_value == 0` with positive cost), show `Profit-Maximising Policy: Target 0 customers (0.0%)`.
- **Negative uplift guard clarity:** When `exclude_negative_uplift=True`, show both the requested budget cap and actual customers targeted after excluding `predicted_uplift < 0.0` (exact `0.0` uplift customers are retained per `policy.py` contract, while `find_profit_maximising_policy` requires strictly `> breakeven_uplift`).
- **Expected Outputs:** Single-budget `PolicySimulationResult`, multi-budget curve table, profit-maximising threshold summary, comparison curves, and exportable target list CSV.

---

## Workflow D — Multi-Model Comparison & Ground-Truth Benchmark Evaluation

### Goal
Compare all five frozen Checkpoint 10 learners side-by-side on a **registry-verified** synthetic benchmark (`cp10_fresh_holdout_testB` untouched holdout, or `cp9_paired_testA` paired non-untouched benchmark) where true potential outcomes `(p_control, p_treatment, true_uplift)` are known.

```mermaid
flowchart TD
    D1["User opens Causal Evaluation -> Ground-Truth Benchmark Section"] --> D2{"Active dataset has is_registry_verified_benchmark == True?"}
    D2 -- "No (Production or Uploaded Observational)" --> D3["Lock Ground-Truth Panel; explain why PEHE & Oracle require genuine counterfactual ground truth; offer 1-click Load Registered Benchmark button"]
    D2 -- "Yes" --> D4["Display Verified SHA-256 Benchmark Pill (+ explicit 'Previously Evaluated / Not Untouched' notice if Test A)"]
    D4 --> D5["Ensure selected models (default: all 5) are scored via UpliftInferenceService"]
    D5 --> D6["Call evaluate_ground_truth(validated, results, budget_pcts, random_seed, n_random_draws)"]
    D6 --> D7{"UntrustedBenchmarkError?"}
    D7 -- "Error" --> D8["Display Provenance Integrity Error"]
    D7 -- "Success" --> D9["Render Model Accuracy Leaderboard: PEHE, MAE, Mean Bias, Pearson, Spearman, Calibration Slope/Intercept, Decile Calib MAE"]
    D9 --> D10["Render Ground-Truth Expected Policy Value Chart (Models vs Random vs Oracle true_uplift at 10–100% budgets)"]
    D10 --> D11["Render Uplift Decile Calibration Plot (Mean Predicted vs Mean True Uplift across Deciles 1–10)"]
    D11 --> D12["Render Predicted vs True Uplift Distribution Comparison (% positive, mean, SD)"]
```

### Decision Points & Guardrails
- **Strict non-interchangeability:** Ground-truth evaluation is visually tagged `GROUND_TRUTH_EXPECTED_POLICY_VALUE` (computed from exact `p_treatment - p_control`) and separated from both campaign simulations (`MODEL_ESTIMATED_SIMULATION_NOT_OBSERVED`) and observational metrics (`R-Loss`, `IPW-Qini`, `DR-Qini`).
- **Test A vs Test B provenance honesty:** If `cp9_paired_testA` is active, display a clear note: *"Test A was previously evaluated during Checkpoint 9 and is used for paired CP9-vs-CP10 comparison — not an untouched holdout."*
- **Expected Outputs:** `GroundTruthEvaluationResult` (`metrics_df`, `policy_df`, `decile_calibration_df`, `baseline_treat_nobody_expected`), interactive comparison plots, and downloadable CSVs.

---

## Workflow E — Observational Causal Evaluation (No Ground Truth)

### Goal
Audit one or more models on observational data containing observed binary `treatment` and `conversion` (without counterfactual ground truth) using strictly cross-fitted propensity and outcome nuisances, while inspecting overlap, effective sample size, IPW covariate balance, and causal assumptions.

```mermaid
flowchart TD
    E1["User opens Causal Evaluation -> Observational Causal Audit Section"] --> E2{"Active dataset has valid binary (treatment, conversion)?"}
    E2 -- "No (Production Scoring mode)" --> E3["Show Blocked State: requires binary treatment & conversion columns in Observational Audit mode"]
    E2 -- "Yes" --> E4{"Sufficient rows? (n >= 200, >= 25 per arm, both y in 0/1 in each arm)"}
    E4 -- "No" --> E5["Show Pre-Flight Eligibility Error explaining exact sample/stratum shortfall"]
    E4 -- "Yes" --> E6["Configure Cross-Fitting: n_splits (default 5), propensity_clip (default 0.02–0.98), random_state (42)"]
    E6 --> E7["User clicks explicit 'Run Cross-Fitted Observational Audit' button"]
    E7 --> E8["st.spinner: Call evaluate_observational(validated, results, ...)"]
    E8 --> E9{"ValueError?"}
    E9 -- "Error" --> E10["Show Actionable Error Banner"]
    E9 -- "Success" --> E11["Inspect Overlap Warnings FIRST (ESS < 50%, >20% extreme propensity, residual max |SMD| > 0.10)"]
    E11 --> E12["Render Propensity Diagnostics Strip (Treatment Prev, OOF ROC-AUC, Brier, Min/Max Propensity, Treated/Control ESS Ratios)"]
    E12 --> E13["Render IPW Covariate Balance Love Plot (Abs SMD Before vs After IPW with 0.10 threshold line)"]
    E13 --> E14["Render Cross-Fitted Causal Leaderboard (Sorted by Primary R-Loss asc, plus Secondary IPW-Qini Hajek, DR-Qini, DR-Policy-Pos, DR-Policy 20%/50%)"]
    E14 --> E15["Expand Per-Fold Breakdown (Fold 1..K metrics & mean ± SD) to expose fold variance"]
    E15 --> E16["Display Permanent OBSERVATIONAL_CAUSAL_ASSUMPTIONS Block (Unconfoundedness, Positivity, R-Loss overlap weighting, Not PEHE)"]
```

### Decision Points & Guardrails
- **Explicit run button (never auto-run on mount):** Cross-fitting 20 LightGBM nuisance models takes several seconds; requiring an explicit click prevents UI lag during navigation while caching the result once computed.
- **No ground-truth leakage or confusion:** Even if the user runs Observational Audit on a registered benchmark dataset (to inspect how observational criteria behave on the same customers), the view explicitly labels itself *"Observational View (Ground-Truth Columns Unused)"* and displays **only** observational metrics — never mixing PEHE into the same table.
- **Overlap-first hierarchy:** Overlap warnings, ESS ratios, and covariate balance (`SMD`) appear **above or alongside** the R-Loss / IPW-Qini / DR-Qini leaderboard so users cannot interpret observational scores without seeing overlap quality first.
- **Expected Outputs:** `ObservationalEvaluationResult` (`summary_metrics_df`, `fold_metrics_df`, `covariate_balance_df`, `propensity_summary`, `overlap_warnings`, `causal_assumptions`).
