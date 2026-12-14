# IMPLEMENTATION_ROADMAP.md — Uplift Lab Phased Rollout (Phases 4B–4D)

> **Current State:** Phases 1–3 (+ Final Provenance Hardening) complete — `src/app_core/` has 65 passing tests, SHA-256 verified frozen CP10 artifacts, sealed `_BenchmarkProvenance` enforcement, and exact `0.0` parity on Test A & Test B. Phase 4A planning approved with finalized decisions:
> 1. **Startup state:** Starts with no dataset loaded; Overview offers a prominent one-click `Load Demo Benchmark` (registered CP10 Test B, explicitly labeled synthetic/verified — never real production data).
> 2. **Browser testing:** No Playwright/Node dependencies in Phases 4B–4C (`pytest` + Streamlit `AppTest` only); optional Python Playwright reassessed in Phase 4D.
> 3. **Sample CSV template:** Data Explorer includes `Download 25-row Sample CSV Template` synthesized from `FEATURE_SPECS` bounds with ONLY the 10 canonical input features (zero label/ground-truth columns).
> 4. **Cached benchmark immutability:** `@st.cache_resource` benchmark entries are treated as immutable and defensively copied before exposure to pages.
> **Guiding Rule:** Sequential, review-gated delivery. Do not proceed to the next sub-phase until every acceptance gate passes and the user approves.

---

## Phase Overview

```mermaid
flowchart LR
    P4A["Phase 4A (Complete)\nDesign & Architecture Docs"] --> P4B["Phase 4B\nShell, Dual Theme, State,\nServices & Pages 1–2"]
    P4B --> P4C["Phase 4C\nModel Lab, Campaign Simulator,\nCausal Evaluation & System (Pages 3–6)"]
    P4C --> P4D["Phase 4D\nAppTest Suite, Dual-Theme Visual QA,\nPerf/A11y Audit & Final README"]
```

---

## Phase 4B — Application Foundation, Theme System, Services & Workspace Pages (Pages 1–2)

### Objective
Establish the complete structural skeleton of Uplift Lab: shared entrypoint, dual Dark/Light token & Plotly theme system, typed session state with atomic invalidation, all five `app/services/` adapters wrapping `src/app_core/`, reusable chrome/badge/table components, and the first two pages (`Overview` and `Data Explorer`).

### Exact Deliverables
1. **Configuration & Theme:**
   - `.streamlit/config.toml` (Dark default, minimal toolbar, Linear/Vercel base colors)
   - `app/__init__.py`
   - `app/theme/tokens.py` (`ThemeTokens`, `DARK_THEME`, `LIGHT_THEME`, `MODEL_COLORS`)
   - `app/theme/styles.py` (scoped CSS custom properties, typography, `:focus-visible`, `prefers-reduced-motion`)
   - `app/theme/plotly_theme.py` (shared Dark/Light Plotly template builder)
2. **State & Service Layer:**
   - `app/state/session.py` (`init_session_state()`, `set_active_dataset()` atomic invalidation, typed accessors)
   - `app/services/dataset_service.py` (cached `@st.cache_resource` benchmark loader preserving `_PROVENANCE_SEAL`, CSV/Parquet upload parser, `validate_dataset` wrapper forbidding `GROUND_TRUTH_BENCHMARK` on uploads)
   - `app/services/scoring_service.py` (cached `@st.cache_resource` `ModelRegistry` & `UpliftInferenceService`, content-hashed scoring cache, `rank_customers`, `summarize_uplift_deciles`)
   - `app/services/policy_service.py` (wraps `CampaignEconomics`, `simulate_single_budget`, `simulate_policy_curve`, `find_profit_maximising_policy`, target CSV export)
   - `app/services/evaluation_service.py` (strictly separated `run_ground_truth_evaluation` and `run_observational_evaluation` with pre-flight eligibility checks)
   - `app/services/system_service.py` (manifest reader, SHA-256 verification status, on-demand Test A/B parity checker)
3. **Core Shared Components & Entrypoint:**
   - `app/components/chrome.py`, `app/components/badges.py`, `app/components/metrics.py`, `app/components/tables.py`, `app/components/charts.py` (initial Data Explorer charts)
   - `app/main.py` (`st.Page` + `st.navigation`, persistent sidebar with Dark/Light switcher & active dataset status card)
4. **Initial Pages:**
   - `app/pages/overview.py` (Page 1)
   - `app/pages/data_explorer.py` (Page 2)
   - Clean stub placeholders for Pages 3–6 so navigation routes cleanly end-to-end
5. **Phase 4B Tests:**
   - `tests/app/test_theme_tokens.py` (incl. automated WCAG AA contrast checks)
   - `tests/app/test_session_state.py`
   - `tests/app/test_services.py`
   - `tests/app/test_apptest_shell_and_data.py`

### Exit Criteria (Gate 4B)
- All 65 existing `src/app_core/` tests + all new Phase 4B tests pass.
- Dark and Light themes switch cleanly via sidebar control with WCAG AA contrast verified.
- Registered `cp10_fresh_holdout_testB` loads via `@st.cache_resource` with `is_registry_verified_benchmark is True` across reruns.
- Uploading valid, invalid, and shifted-segment CSV/Parquet files behaves identically to `USER_FLOWS.md` Workflow A.
- `README.md` still untouched; frozen CP1–CP10 artifacts untouched.

---

## Phase 4C — Analytical & Governance Pages (Pages 3–6)

### Objective
Implement the four core analytical and governance pages using the services and components built in Phase 4B, keeping every epistemic boundary and methodological safeguard intact.

### Exact Deliverables
1. **Additional Reusable Plotly Builders (`app/components/charts.py`):**
   - Uplift distribution histogram (single & multi-model overlay)
   - Decile mean uplift & cumulative model-estimated gain chart
   - Single-customer multi-model comparison bar chart
   - Campaign net-return & incremental-conversions budget curves (with active cursor + profit-maximising marker + Random baseline)
   - Observational IPW Covariate Balance Love Plot (`Abs_SMD_Before_IPW` vs `Abs_SMD_After_IPW` + `0.10` rule)
   - Observational Cross-Fitted Causal Leaderboard chart (`R_Loss ± Std`, `IPW-Qini`, `DR-Qini`, `DR-Policy-Pos`)
   - Ground-Truth Expected Policy Value curve (Models vs Random vs Oracle) & Uplift Decile Calibration plot (`y = x`)
2. **Pages 3–6:**
   - `app/pages/model_lab.py` (Page 3 — Scoring, ranking, deciles, customer inspector, CSV export)
   - `app/pages/campaign_simulator.py` (Page 4 — `@st.fragment`-isolated budget & economics simulator, profit-max policy, persistent simulation notice, target audience export)
   - `app/pages/causal_evaluation.py` (Page 5 — Explicitly separated **Observational Causal Audit** vs **Registry-Verified Ground-Truth Benchmark** views; overlap warnings first; mandatory `OBSERVATIONAL_CAUSAL_ASSUMPTIONS`; hard provenance lock on Ground-Truth view for non-registered data)
   - `app/pages/model_system.py` (Page 6 — Frozen CP10 manifest, 5/5 model & 2/2 benchmark SHA-256 verification, on-demand Test A/B exact `0.0` parity audit, runtime diagnostics)
3. **Phase 4C Integration Tests:**
   - `tests/app/test_apptest_workflows.py` (Model Lab + Campaign Simulator edge cases)
   - `tests/app/test_apptest_causal_eval.py` (strict observational vs ground-truth separation & provenance lock)
   - `tests/app/test_apptest_model_system.py` (manifest + SHA-256 + parity UI flow)

### Exit Criteria (Gate 4C)
- Complete `pytest -v tests/` suite passes (65 core + all service + all AppTest integration tests).
- Every chart responds seamlessly to Dark/Light theme switching with consistent model color identities.
- Ground-Truth Benchmark tab is provably locked for uploaded CSVs (including CSVs containing `p_control`/`p_treatment`/`true_uplift`) and unlocked only for SHA-256-verified registered benchmarks.
- Observational Audit displays overlap warnings, ESS, Love plot, and causal assumptions without ever displaying PEHE or Oracle.
- Campaign Simulator clearly marks every output as model-estimated and handles `0%` budget, zero cost (`ROI: N/A`), zero value, and all-negative uplift cleanly.

---

## Phase 4D — Visual QA, Polish, Accessibility/Performance Audit & Final Documentation

### Objective
Verify the live running Streamlit application visually across both themes and multiple viewports, refine spacing/typography/micro-copy polish, validate performance budgets, and finalize repository documentation (`README.md`).

### Exact Deliverables
1. **Live Visual & Responsive QA:**
   - Run `streamlit run app/main.py` outside sandbox (so browser can render live UI) and inspect all 6 pages in both **Dark** and **Light** themes at `1440×900`, `1024×768`, and `768×1024`.
   - Verify keyboard focus rings, contrast, chart legend alignment, zero horizontal overflow, and clean empty/loading/error states.
   - *(Optional, only if approved by user):* Add headless Python `playwright` E2E screenshot tests under `tests/e2e/`.
2. **Performance & Integrity Audit:**
   - Confirm cold start, scoring latency, `@st.fragment` simulator responsiveness, and cross-fitted observational audit runtime meet `TESTING_STRATEGY.md` budgets.
   - Re-verify exact `max_abs_diff == 0.0` parity on CP10 Test A & Test B and all 5 model + 2 benchmark SHA-256 hashes.
3. **Final Documentation Update (Only After All Checks Pass):**
   - Update `README.md` with clear project overview (Checkpoints 1–10 research summary + Uplift Lab application), installation & launch instructions (`streamlit run app/main.py`), operating-mode & causal-honesty guide, and test commands (`pytest -v tests/`).

### Exit Criteria (Gate 4D — Release Ready)
- 100% of `tests/` passing (`pytest -v tests/`).
- All 6 pages visually verified in Dark and Light themes with zero visual defects or contrast issues.
- Zero modifications to frozen CP1–CP10 research artifacts, notebooks, datasets, or original `src/models/` implementations.
- `README.md` accurate, reproducible, and concise.

---

## Key Risks & Mitigations Across Phases 4B–4D

| Risk | Impact | Mitigation |
|---|---|---|
| `@st.cache_data` pickling `_BenchmarkProvenance._seal` (`object()`) would break `is` identity check on cache hit | Registered benchmarks would falsely fail `verify_ground_truth_provenance()` on cached reloads | Cache `load_validated_benchmark()` with `@st.cache_resource(max_entries=2)` (in-process singleton preserving exact `_PROVENANCE_SEAL` identity) and treat returned `ValidatedDataset` as strictly read-only. |
| Fragile CSS selectors breaking on Streamlit updates or corrupting Light mode widgets | Unreadable dropdowns/tables when toggling Dark ↔ Light | Scope CSS strictly to root variables + documented `data-testid` containers; keep `.streamlit/config.toml` clean; visually inspect every widget in both themes in Phase 4D. |
| Cross-fitted observational audit (`evaluate_observational`) causing UI lag on rerun | Sluggish page interactions | Gate execution behind an explicit `Run Cross-Fitted Observational Audit` button and cache results keyed by `(dataset_sha256, model_ids, n_splits, propensity_clip, random_state)`. |
| Large DataFrame rendering lag in `Model Lab` (`20,000` rows) | Slow browser DOM rendering | Use native `st.dataframe` (virtualized canvas table in Streamlit 1.68) with clean client-side filtering and direct CSV download via `st.download_button`. |
| Unintentional conflation of simulated vs observed vs ground-truth metrics | Misleading causal interpretation | Enforce distinct color-coded epistemic badges on every page header, persistent simulation callout on Page 4, and separate views + hard provenance lock on Page 5. |
