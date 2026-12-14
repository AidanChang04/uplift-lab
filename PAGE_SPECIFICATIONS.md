# PAGE_SPECIFICATIONS.md — Detailed Page Specifications (6 Pages)

> **Navigation Groupings:**
> - **Workspace:** `1. Overview`, `2. Data Explorer`
> - **Modelling & Decisions:** `3. Model Lab`, `4. Campaign Simulator`
> - **Verification & Governance:** `5. Causal Evaluation`, `6. Model & System`

Every page inherits the shared `app/main.py` chrome: persistent left sidebar (brand wordmark, navigation, active dataset & epistemic mode badge, Dark/Light theme switcher) and top page header (H1 title, 1-line subtitle, active epistemic mode pill).

---

## Page 1 — Overview (`app/pages/overview.py`)

### Purpose
Serve as the calm, informative home workspace orienting the user to the frozen Checkpoint 10 uplift platform, current active dataset/model state, and direct entry points into the four core analytical workflows.

### Primary User Tasks
1. Understand what Uplift Lab evaluates (5 frozen CP10 R-Loss-selected uplift models on the 10-feature telecom schema).
2. See immediately whether a dataset is loaded, which operating mode is active, and whether all 5 frozen model artifacts pass SHA-256 verification.
3. Launch a workflow in one click (Load untouched CP10 Test B benchmark, Upload custom dataset, Jump to Model Lab / Simulator / Causal Evaluation).

### Information Hierarchy & Layout
1. **Header Strip:** Page title `Uplift Lab` + concise 1-sentence positioning copy + System Integrity badge (`5/5 CP10 Models SHA-256 Verified`).
2. **Workspace Status Strip (4-metric row):**
   - `Active Dataset` (label or `None loaded`)
   - `Operating Mode` (`Production`, `Observational Audit`, or `Verified Benchmark`)
   - `Registered Models` (`5 Frozen CP10 Learners`, default `X-Learner`)
   - `Active Rows / OOD Flagged` (or `—` if unloaded)
3. **Quick-Start Action Row (2 balanced bordered panels):**
   - **Left Panel — Load Registered Synthetic Benchmark:** 1-click buttons for `Checkpoint 10 Fresh Holdout (Test B, 20k)` (recommended untouched holdout) and `Checkpoint 9 Paired Test (Test A, 20k)` with clear provenance note.
   - **Right Panel — Score or Audit Custom Data:** Direct navigation button to `Data Explorer` explaining supported CSV/Parquet upload modes (`Production Scoring` and `Observational Audit`).
4. **Frozen Benchmark Snapshot (Compact Reference Table):** Read-only summary of the 5 frozen CP10 learners (Display Name, R-Loss Selected Rounds, Supports Counterfactual Proba, Supports Propensity, Key Methodological Note from `MODEL_SPECS`) so reviewers immediately see architectural differences — including the explicit note that `Propensity-OR-LogitBoost` is an experimental propensity-centred learner, *not* doubly robust and *not* globally Neyman-orthogonal.

### Charts & Tables
- Compact 5-row Model Capabilities Table (`MODEL_SPECS`). No decorative charts on Overview.

### User Interactions
- 1-click benchmark loader buttons (triggers `load_validated_benchmark` + sets active session state + toast confirmation).
- Navigation buttons (`st.switch_page`) to `Data Explorer`, `Model Lab`, `Campaign Simulator`, and `Causal Evaluation`.

### States
- **Empty (initial launch):** Clean empty workspace status (`No dataset loaded`) with prominent Quick-Start panels.
- **Loading:** Brief `st.spinner("Verifying SHA-256 and loading benchmark...")` during 1-click benchmark load.
- **Error:** If any frozen model artifact fails SHA-256 on startup, surface a prominent red `ArtifactIntegrityError` banner blocking downstream scoring.

### `src/app_core` Dependencies
- `MODEL_SPECS`, `DEFAULT_MODEL_ID`, `VALIDATED_BENCHMARK_DATASETS`, `OperatingMode`
- `ModelRegistry.verify_artifact_hash`
- `load_validated_benchmark`

---

## Page 2 — Data Explorer (`app/pages/data_explorer.py`)

### Purpose
Ingest, validate, screen for out-of-distribution (OOD) shift, and explore customer feature distributions before scoring or evaluation.

### Primary User Tasks
1. Load a registered benchmark OR upload a CSV/Parquet dataset under an explicitly selected mode (`Production Scoring` or `Observational Audit`).
2. Inspect hard validation errors (with exact column names, error codes, and failing row indices) or soft OOD warnings (without losing valid customers).
3. Compare uploaded batch feature distributions against the CP9 80,000-row training reference statistics (`FEATURE_SPECS`).

### Information Hierarchy & Layout
1. **Data Source & Mode Selector Panel (2-column bordered panel):**
   - **Left:** Source toggle (`Registered Benchmark` vs `Upload CSV / Parquet`).
   - **Right:**
     - If `Registered Benchmark`: selector for `cp10_fresh_holdout_testB` / `cp9_paired_testA` + `Load & Verify SHA-256` button.
     - If `Upload`: file uploader (`.csv`, `.parquet`) + explicit `st.segmented_control` for `Production Scoring` vs `Observational Audit` (never exposes `GROUND_TRUTH_BENCHMARK`) + `Validate & Activate` button.
2. **Validation Outcome Banner & Summary Strip (4 metrics):**
   - `Validation Status` (`PASS` / `FAILED`), `Rows`, `OOD-Range Flagged Rows (% of batch)`, `Soft Warnings / Info Notes`.
   - Inline info notes (`EXTRA_COLUMNS_IGNORED`, `GROUND_TRUTH_IGNORED_IN_PROD`, `DUPLICATE_CUSTOMER_ID`).
3. **Tabbed Analytical Workspace (3 tabs):**
   - **Tab 1 — Schema & OOD Audit:**
     - If invalid: structured Hard Errors table (`code`, `column`, `affected_rows`, `sample_row_indices`, `message`).
     - If valid: Soft OOD Warnings list (clearly noting all valid rows are retained) + full 10-feature `ood_feature_summary` table (`Batch_Min/Mean/Max`, `Train_Min/Mean/Max`, `Rows_Outside_Train_Range`, `Rows_Extreme_Z`, `Pct_Outside_Q01_Q99`, `Batch_Mean_Shift_SD`).
   - **Tab 2 — Feature Distributions vs CP9 Train:**
     - Interactive feature selector (all 10 canonical features) + horizontal `Batch Mean Shift (SD)` bar chart across all 10 features (with `±0.50 SD` threshold markers) + selected feature histogram/bar plot overlaid with CP9 training `q05`, `q50`, `q95` reference lines.
   - **Tab 3 — Data Preview & Schema Contract:**
     - First 100 rows of validated canonical features (`st.dataframe`), plus collapsible 10-feature contract reference (`FEATURE_SPECS`: kind, domain min/max, CP9 train min/mean/max).

### Charts & Tables
- **Chart 1:** Horizontal Bar Chart — Feature Mean Shift in CP9 Training SDs (`Batch_Mean_Shift_SD`, threshold marker at `0.50 SD`).
- **Chart 2:** Feature Histogram (continuous/integer) or Proportion Bar (binary) for selected feature with CP9 `q05`/`q50`/`q95` reference vertical lines.
- **Tables:** Validation errors table (on failure), `ood_feature_summary` table, 100-row sample preview, canonical schema contract table.

### User Interactions
- Source switch, file upload, explicit operating-mode selection, feature dropdown, sample-size download of validation OOD summary CSV.

### States
- **Empty:** Clean instructions explaining the 10 canonical features + downloadable 20-row sample CSV template (generated from CP9 schema bounds) or 1-click load Test B.
- **Validation Error:** Keeps `active_validated_dataset` unset (or preserves error report cleanly), highlights exact failing columns & sample row indices, provides clear remediation hints.
- **Loading:** Spinner while parsing large CSV/Parquet files and running validation.

### `src/app_core` Dependencies
- `CANONICAL_FEATURES`, `FEATURE_SPECS`, `OperatingMode`, `VALIDATED_BENCHMARK_DATASETS`
- `validate_dataset`, `load_validated_benchmark`

---

## Page 3 — Model Lab (`app/pages/model_lab.py`)

### Purpose
Score the active validated dataset with one or more frozen Checkpoint 10 models, rank customers deterministically by predicted uplift, examine decile segmentation, and inspect individual customer-level predictions.

### Primary User Tasks
1. Select a primary model (default `X-Learner`) and optional comparison models (up to all 5 frozen CP10 learners) and run inference.
2. Inspect predicted uplift distribution, persuadable vs neutral vs do-not-disturb segments, and decile cumulative model-estimated gain.
3. Filter, sort, search, and export ranked customers; inspect any individual customer's 10 features alongside multi-model predictions.

### Information Hierarchy & Layout
1. **Scoring Control Bar (bordered top bar):**
   - Primary Model selector (`st.selectbox` over `MODEL_SPECS`)
   - Comparison Models multi-select (`st.pills` / `st.multiselect`)
   - `Score Models` primary button + inline inference latency badges (`e.g., 142 ms`).
2. **Prediction Summary Strip (4 metrics for primary model):**
   - `Mean Predicted Uplift`
   - `Positive Uplift Share (> +1e-4)`
   - `Negative / Do-Not-Disturb Share (< -1e-4)`
   - `OOD-Flagged Customers`
3. **Primary Analytical Row (2 columns, `[1.1, 1]`):**
   - **Left:** Predicted Uplift Distribution Histogram (with vertical `0.0` line and segment shading; overlay toggle if multiple models scored).
   - **Right:** Decile Mean Predicted Uplift Bar Chart (`Decile 10` highest → `Decile 1` lowest) with cumulative model-estimated incremental conversions line option (`summarize_uplift_deciles`).
4. **Tabbed Customer Exploration (2 tabs):**
   - **Tab 1 — Ranked Customer Table & Export:**
     - Filters: `Uplift Segment`, `Decile` range, `OOD Only` toggle, `Customer ID` search box.
     - Paginated/scrollable `st.dataframe` (`customer_id`, `uplift_rank`, `top_targeting_pct`, `uplift_decile`, `uplift_segment`, `predicted_uplift`, optional `pred_p_control`, `pred_p_treatment`, `pred_propensity`, `ood_flag`).
     - `Download Ranked Customers (CSV)` button preserving original `customer_id` and deterministic rank.
   - **Tab 2 — Individual Customer Inspector:**
     - Select by `customer_id` or rank (`1..N`).
     - Left panel: Customer's 10 feature values with percentile position relative to CP9 training `[q01..q99]` and OOD flag indicator.
     - Right panel: Horizontal bar chart comparing predicted uplift across all scored models for this customer + table of auxiliary outputs (`p_control`, `p_treatment`, `propensity`, explicitly showing `N/A — not produced by architecture` where unsupported).

### Charts & Tables
- **Chart 1:** Uplift Distribution Histogram (single or multi-model overlay).
- **Chart 2:** Decile Mean Uplift Bar Chart (`Decile 10 → 1`).
- **Chart 3 (Inspector):** Single-customer Multi-Model Uplift Comparison horizontal bar chart.
- **Tables:** Decile Summary Table (`summarize_uplift_deciles`), Ranked Customer Table (`rank_customers`), Single-Customer Feature & Model Output Table.

### User Interactions
- Model selection, scoring trigger, filter controls, customer search/selection, CSV export.

### States
- **Empty (no dataset):** Prompts user to load a benchmark or upload data on `Data Explorer`.
- **Unscored (dataset loaded, not scored yet):** Shows dataset readiness banner + prominent `Score Selected Models` CTA.
- **Error:** Surfaces `ArtifactIntegrityError` or `PredictionIntegrityError` cleanly without fallback.

### `src/app_core` Dependencies
- `MODEL_SPECS`, `DEFAULT_MODEL_ID`, `FEATURE_SPECS`
- `UpliftInferenceService.score`, `ModelRegistry`
- `rank_customers`, `summarize_uplift_deciles`

---

## Page 4 — Campaign Simulator (`app/pages/campaign_simulator.py`)

### Purpose
Simulate targeting budgets and campaign economics using predicted uplift rankings to help marketing/analytics teams size budgets, avoid negative-uplift targeting, and quantify **model-estimated** financial trade-offs.

### Primary User Tasks
1. Configure unit campaign economics (`conversion_value`, `contact_cost`, `offer_cost` per targeted customer) and inspect the derived breakeven uplift threshold.
2. Sweep targeting budgets (`0%` to `100%`) with optional negative-uplift exclusion (`exclude_negative_uplift`) and compare model targeting against random targeting.
3. Inspect the model-estimated profit-maximising targeting threshold (`find_profit_maximising_policy`), compare multiple scored models, and export the selected target audience list.

### Information Hierarchy & Layout
1. **Persistent Epistemic Notice (thin left-accent `--ul-info` callout):**
   - Explicitly states: *"All incremental conversions, revenue, net return, and ROI figures below are **model-estimated expectations** (`MODEL_ESTIMATED_SIMULATION_NOT_OBSERVED`), not realised observed campaign outcomes. Offer cost is modelled per targeted customer (`contact_cost + offer_cost`)."*
2. **2-Column Simulator Layout (`[0.34, 0.66]` wrapped in `@st.fragment` for instant slider responsiveness):**
   - **Left Control Rail (bordered panel):**
     - Active Model selector (from scored models) + optional `Overlay all scored models` checkbox.
     - `Targeting Budget (%)` slider (`0.0%`–`100.0%`, step `1.0%`) + quick preset pills (`10%`, `20%`, `30%`, `50%`, `Profit-Max`).
     - `Exclude negative predicted uplift (< 0)` toggle.
     - Economics section: `Conversion Value ($)`, `Contact Cost ($ / targeted)`, `Offer Cost ($ / targeted)` with clear `help=` tooltips.
     - Read-only derived readout: `Unit Targeting Cost` & `Breakeven Uplift` (showing `∞` cleanly when `conversion_value == 0` and cost `> 0`).
   - **Right Analytical Canvas:**
     - **4-Metric Simulation Strip:**
       1. `Customers Targeted` (`k / N`, `% of base`, plus `n_negative_uplift_targeted` warning delta if `> 0`)
       2. `Model-Est Incr. Conversions` (delta: `+X vs Random`)
       3. `Model-Est Net Return` (delta: `vs $Y Random`)
       4. `Model-Est ROI` (`%` or `N/A — zero cost`)
     - **Primary Chart Row (2 stacked or tabbed high-clarity charts):**
       - **Chart 1 — Expected Net Return Curve (`0%–100%`):** Primary model solid curve, Random targeting dotted line, vertical dashed cursor at active `budget_pct`, diamond marker at `find_profit_maximising_policy` optimum, `$0` zero-baseline rule. (Multi-model overlay when toggled.)
       - **Chart 2 — Model-Estimated Incremental Conversions vs Budget (`0%–100%`):** Model gain curve vs random diagonal (`k * mean_uplift`).
3. **Bottom Section — Standard Budget Breakdown & Target Audience Export:**
   - Clean table from `simulate_policy_curve` at `(0, 10, 20, 30, 50, 75, 100%)` plus the Profit-Maximising row.
   - `Download Target Audience CSV` at the currently selected `budget_pct` (containing `customer_id`, `uplift_rank`, `predicted_uplift`, `ood_flag`, and clear metadata header/filename indicating model & budget).

### Charts & Tables
- **Chart 1:** Net Return vs Targeting Budget (%) (with active budget cursor + profit-maximising marker + Random baseline).
- **Chart 2:** Model-Estimated Incremental Conversions vs Targeting Budget (%) (vs Random baseline).
- **Table:** Policy Simulation Table across budget milestones (`simulate_policy_curve`).

### User Interactions
- Live slider/preset changes, economics inputs, negative-uplift exclusion toggle, 1-click "Jump to Profit-Maximising Budget" button, multi-model overlay toggle, CSV target export.

### States
- **Empty / Unscored:** Clear CTA to load dataset or score primary model in 1 click.
- **Edge cases handled visibly:** `0%` budget (displays `$0` / `N/A` ROI calmly), zero total cost (`ROI: N/A`), zero conversion value (`Breakeven: ∞`, profit-max targets `0`), all-negative uplift (amber callout recommending `0%` targeting).

### `src/app_core` Dependencies
- `CampaignEconomics`, `PolicySimulationResult`, `simulate_single_budget`, `simulate_policy_curve`, `find_profit_maximising_policy`, `rank_customers`

---

## Page 5 — Causal Evaluation (`app/pages/causal_evaluation.py`)

### Purpose
Provide rigorous, methodologically honest model evaluation while **strictly separating** observational propensity-adjusted causal diagnostics from registry-verified synthetic ground-truth benchmark evaluation.

### Primary User Tasks
1. **Path A — Observational Causal Audit (Real/Observational Data without Ground Truth):** Run cross-fitted nuisance evaluation (`R-Loss`, `IPW-Qini`, `DR-Qini`, `DR-Policy-Pos`), verify propensity overlap/ESS and IPW covariate balance (Love plot), inspect per-fold stability, and review causal assumptions.
2. **Path B — Ground-Truth Benchmark Evaluation (Registered SHA-256 Benchmarks Only):** Compare models against verified `p_control`, `p_treatment`, and `true_uplift` via PEHE, MAE, Bias, Pearson/Spearman, decile calibration, and exact ground-truth expected policy value vs Oracle and Random.

### Information Hierarchy & Layout
**Top-Level Mode Separation:** Uses an unmistakable two-section segmented switcher (`Observational Causal Audit` | `Ground-Truth Benchmark [Verified Only]`) with distinct epistemic badges. The two metric families **never share a table or chart**.

#### View 5A — Observational Causal Audit
1. **Epistemic Header Notice:** Explains that observational metrics use strictly out-of-fold cross-fitted LightGBM nuisances (`e_hat`, `m_hat`, `mu0_hat`, `mu1_hat`), evaluate frozen model predictions without refitting learners, and are **not** ground-truth PEHE.
2. **Configuration & Execution Bar:** `n_splits` (3–5, default 5), `propensity_clip` bounds (default `0.02–0.98`), `random_state` (default `42`), explicit `Run Cross-Fitted Observational Audit` button.
3. **Overlap Warnings Banner (shown FIRST when triggered):** Surfaces every entry in `obs_res.overlap_warnings` (ESS `< 50%`, `> 20%` extreme propensity, residual `max |SMD| > 0.10`) in amber callouts.
4. **Propensity & Overlap Summary Strip (5 metrics):**
   - `Treatment Prevalence`, `OOF Propensity ROC-AUC`, `Treated ESS Ratio`, `Control ESS Ratio`, `Max |SMD| Before → After IPW`.
5. **Diagnostics & Leaderboard Row (2 columns / stacked):**
   - **Chart 1 — Covariate Balance Love Plot:** Dot/dumbbell chart of `Abs_SMD_Before_IPW` vs `Abs_SMD_After_IPW` across all 10 canonical features with a vertical `0.10` balance threshold line.
   - **Chart 2 — Cross-Fitted Causal Comparison:** Grouped bar/dot chart of `R_Loss_Mean ± Std` (primary, lower is better) alongside toggleable secondary criteria (`IPW_Qini_Hajek_Mean`, `DR_Qini_Mean`, `DR_Policy_Pos_Mean`).
   - **Table 1 — Observational Summary Leaderboard (`summary_metrics_df`):** Sorted by `R_Loss_Mean` ascending.
   - **Expander — Per-Fold Results (`fold_metrics_df`):** Full Fold `1..K` scores exposing cross-fold variance.
6. **Mandatory Causal Assumptions Card:** Renders all four `OBSERVATIONAL_CAUSAL_ASSUMPTIONS` cleanly.

#### View 5B — Ground-Truth Benchmark Evaluation (Registry-Verified Only)
1. **Strict Provenance Gate:** If `not validated.is_registry_verified_benchmark`, **locks View 5B completely** and displays a clear explanation (*"Ground-truth evaluation requires a SHA-256-verified synthetic benchmark with known potential outcomes; uploaded datasets cannot unlock PEHE or Oracle metrics"*) plus a 1-click button to load `cp10_fresh_holdout_testB`.
2. **Benchmark Provenance Pill:** Shows `benchmark_id`, verified SHA-256 prefix, and explicit `Untouched Holdout` (`Test B`) vs `Previously Evaluated — Paired Comparison Only` (`Test A`) badge.
3. **Ground-Truth Accuracy Leaderboard (`metrics_df`):** PEHE, MAE, Mean Bias, Pearson, Spearman, Calibration Slope, Calibration Intercept, Decile Calibration MAE — highlighting lowest PEHE and highest Spearman.
4. **Analytical Chart Grid (2 columns):**
   - **Chart 1 — Ground-Truth Expected Policy Value (`policy_df`):** Incremental conversions from exact `p_treatment - p_control` across `10%–100%` budgets for all scored models vs `Random` and `Oracle (true_uplift)` (labeled `GROUND_TRUTH_EXPECTED_POLICY_VALUE`).
   - **Chart 2 — Uplift Decile Calibration (`decile_calibration_df`):** Mean Predicted Uplift vs Mean True Uplift across Deciles `1..10` with `y = x` perfect-calibration reference line.
5. **Policy Value Table & Distribution Comparison:** Full `policy_df` (`Oracle_Capture_Pct`, `Diff_vs_Random`, `Diff_vs_Oracle`) + Predicted vs True Uplift Mean/SD/`% Positive` table.

### User Interactions
- Switch between Observational Audit and Ground-Truth Benchmark views, adjust CV folds / propensity clip, trigger cross-fitted observational audit, filter models in calibration/policy charts, download metrics CSVs.

### States
- **Empty / Ineligible:** Explicit pre-flight checks (`>= 200` rows, `>= 25` per arm, both `0/1` outcomes in each arm) before running observational audit; hard provenance lock on Ground-Truth view for unverified data.
- **Loading:** `st.spinner("Cross-fitting 5-fold observational nuisance models (e_hat, m_hat, mu0, mu1)...")`.
- **Error:** Cleanly surfaces `UntrustedBenchmarkError` or `ValueError` without stack traces.

### `src/app_core` Dependencies
- `evaluate_observational`, `evaluate_ground_truth`, `OBSERVATIONAL_CAUSAL_ASSUMPTIONS`, `UntrustedBenchmarkError`
- `load_validated_benchmark`, `UpliftInferenceService`

---

## Page 6 — Model & System (`app/pages/model_system.py`)

### Purpose
Provide transparent engineering governance: frozen Checkpoint 10 manifest inspection, cryptographic SHA-256 verification for all 5 models and 2 registered benchmarks, architectural adapter documentation, runtime environment details, and an on-demand exact parity audit against persisted CP10 Test A & Test B predictions.

### Primary User Tasks
1. Verify cryptographic integrity (SHA-256) of all 5 frozen CP10 model files and 2 registered benchmark parquet files.
2. Inspect the frozen CP10 manifest (`freeze_status`, `primary_selection_criterion`, `selected_rounds`, `config_sha256`, `train_ids_sha256`) and exact model theoretical disclaimers.
3. Run an on-demand read-only Test A & Test B prediction parity verification confirming `max_abs_diff == 0.0` across all 5 learners.

### Information Hierarchy & Layout
1. **System Governance Summary Strip (4 metrics):**
   - `Freeze Status` (`FROZEN_BEFORE_TEST_EVALUATION`)
   - `Model Artifact Integrity` (`5/5 PASS`)
   - `Benchmark Dataset Integrity` (`2/2 PASS`)
   - `Selection Criterion` (`Min 5-Fold Val R-Loss`)
2. **Model Registry & Adapter Specification Table:**
   - Columns: `Model`, `Artifact File`, `Selected Rounds`, `Potential Proba`, `Propensity`, `SHA-256 Status`, `Truncated SHA-256`, `Theoretical Notes`.
   - Expandable full manifest JSON viewer (`checkpoint10_frozen_manifest.json`).
3. **On-Demand Prediction Parity Audit Panel:**
   - Button: `Run Frozen Test A & Test B Parity Check` (read-only; loads both benchmarks via `load_validated_benchmark`, scores all 5 models, compares against `checkpoint10_testA_predictions.parquet` and `checkpoint10_testB_predictions.parquet`).
   - Output table: `Model`, `Test A max_abs_diff`, `Test B max_abs_diff`, `Row Alignment`, `Status (PASS iff == 0.0)`.
4. **Canonical Schema & Environment Diagnostics (2 columns):**
   - **Left:** 10-feature canonical schema & CP9 training reference summary (`FEATURE_SPECS`).
   - **Right:** Pinned runtime versions (`Python`, `Streamlit`, `Plotly`, `NumPy`, `Pandas`, `LightGBM`, `scikit-learn`, `joblib`) + provenance boundary summary (read-only explanation of `_BenchmarkProvenance` token enforcement).

### Charts & Tables
- Tables only (Model Integrity Table, Benchmark Integrity Table, Parity Verification Table, Runtime Environment Table). Clean, engineering-first layout with zero decorative charts.

### User Interactions
- `Re-Verify All SHA-256 Digests` button, `Run Frozen Test A & Test B Parity Check` button, collapsible raw manifest JSON viewer.

### States
- **Loading:** Spinner during on-demand 40,000-row parity verification (~1–2s).
- **Error:** Immediate red `FAIL` status badge with exact expected vs actual SHA-256 or non-zero `max_abs_diff` if any artifact is tampered with.

### `src/app_core` Dependencies
- `MODEL_SPECS`, `FEATURE_SPECS`, `VALIDATED_BENCHMARK_DATASETS`, `CP10_MANIFEST_PATH`, `CP10_TESTA_PREDS_PATH`, `CP10_TESTB_PREDS_PATH`
- `ModelRegistry.manifest`, `ModelRegistry.verify_artifact_hash`, `UpliftInferenceService`, `load_validated_benchmark`
