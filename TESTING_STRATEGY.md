# TESTING_STRATEGY.md — Uplift Lab Testing, Visual QA & Verification Strategy

> **Baseline:** `src/app_core/` already has **65 passing `pytest` tests** (`9.04s`) covering validation, OOD monitoring, sealed benchmark provenance (`UntrustedBenchmarkError`), observational out-of-fold integrity, campaign policy edge cases, artifact SHA-256 verification, and exact `0.0` parity on Test A & Test B.  
> **Installed Test Tooling (Verified):** Python `3.11.9`, `pytest 9.2.0`, `streamlit 1.68.0` (includes `streamlit.testing.v1.AppTest`).  
> **Not Installed (Verified):** Node.js, npm, `@playwright/cli`, and Python `playwright`.

---

## 1. Layered Testing Pyramid

```mermaid
flowchart TB
    L4["Layer 4: Visual, Dual-Theme, Responsive & A11y Inspection (Browser / Screenshots)"]
    L3["Layer 3: Streamlit AppTest Page & Workflow Integration Tests (tests/app/test_pages_*.py)"]
    L2["Layer 2: App Service, State & Theme Unit Tests (tests/app/test_services_*.py)"]
    L1["Layer 1: Core ML Backend Suite (existing 65 tests in tests/test_*.py — UNMODIFIED)"]
    L4 --> L3 --> L2 --> L1
```

Every layer must pass before advancing phases; Layer 1 (`src/app_core/`) remains an invariant regression gate on every commit.

---

## 2. Layer-by-Layer Test Plan

### Layer 1 — Authoritative Backend (`tests/test_*.py`, 65 tests)
- **Scope:** Unchanged; executed on every phase gate via `pytest -v tests/`.
- **Acceptance Criteria:**
  - `65 passed, 0 failed` (zero regressions).
  - Exact `max_abs_diff == 0.0` on CP10 Test A & Test B for all 5 frozen models.
  - Zero modifications to frozen CP1–CP10 files or `src/models/`.

### Layer 2 — Application Services, Session State & Theme Unit Tests (`tests/app/`)
Pure Python unit tests (fast, deterministic, zero browser overhead):
- **`tests/app/test_theme_tokens.py`**
  - Verify `DARK_THEME` and `LIGHT_THEME` define identical token keys (`ThemeTokens` fields) with valid hex/rgba values.
  - Verify WCAG AA contrast ratios mathematically (`>= 4.5:1` for `text_primary` and `text_secondary` against `bg_canvas` and `bg_surface` in both Dark and Light themes).
  - Verify `build_plotly_layout(tokens)` returns valid Plotly layout dicts with zero hardcoded opposite-theme colors and consistent model color mapping across all 5 `MODEL_SPECS`.
- **`tests/app/test_session_state.py`**
  - Verify `init_session_state()` sets Dark mode default (`theme_mode == "dark"`), `primary_model_id == "x_learner"`, default `CampaignEconomics(50.0, 0.50, 0.0)`.
  - Verify `set_active_dataset()` **atomically clears** `scored_batch`, `gt_eval_result`, and `obs_eval_result` whenever the dataset changes (preventing cross-dataset state leakage).
- **`tests/app/test_services.py`**
  - `DatasetService`: CSV and Parquet byte-buffer parsing, hard rejection of `GROUND_TRUTH_BENCHMARK` on uploaded files (only `PRODUCTION_SCORING` and `OBSERVATIONAL_AUDIT` permitted), SHA-256-verified loading of `cp10_fresh_holdout_testB` and `cp9_paired_testA`, preservation of `_PROVENANCE_SEAL` across cached calls (`is_registry_verified_benchmark is True` on cache hit!).
  - `ScoringService`: scoring all 5 models, customer ranking & decile summary alignment, single-customer profile lookup honoring `supports_potential_proba` / `supports_propensity`.
  - `PolicyService`: budget curve generation, zero-cost ROI formatting (`N/A`), target audience CSV export matching top-`k` ranked customers.
  - `EvaluationService`: strict separation of `run_ground_truth_evaluation` (rejects unverified data with `UntrustedBenchmarkError`) vs `run_observational_evaluation` (validates `n >= 200`, `>= 25` per arm, both classes per arm before running).
  - `SystemService`: manifest summary, 5/5 model SHA-256 verification, 2/2 benchmark SHA-256 verification, Test A/B `max_abs_diff == 0.0` parity report.

### Layer 3 — Streamlit `AppTest` Integration Tests (`tests/app/test_apptest_*.py`)
Using `streamlit.testing.v1.AppTest` (natively bundled with `streamlit==1.68.0`, requiring **zero** new packages):
- **Startup & Navigation (`test_apptest_navigation.py`):**
  - App launches cleanly with zero uncaught exceptions (`not at.exception`).
  - Default theme is `"dark"`; toggling the sidebar theme control switches `at.session_state["theme_mode"]` to `"light"` and back cleanly with zero exceptions.
  - All 6 pages (`Overview`, `Data Explorer`, `Model Lab`, `Campaign Simulator`, `Causal Evaluation`, `Model & System`) render cleanly in empty state.
- **Data Validation & Upload Rejection (`test_apptest_data_explorer.py`):**
  - Loading `cp10_fresh_holdout_testB` activates `GROUND_TRUTH_BENCHMARK` with `is_registry_verified_benchmark == True`.
  - Uploading an invalid CSV (missing column / NaN) displays structured validation errors and keeps `active_validated_dataset is None`.
  - Uploading a shifted-segment CSV remains valid with amber OOD warnings and retains all rows.
- **Model Lab & Campaign Simulator Workflows (`test_apptest_workflows.py`):**
  - Scoring active dataset produces ranked customers and deciles.
  - Adjusting `budget_pct`, `offer_cost`, and `exclude_negative_uplift` updates simulation metrics cleanly without errors, including `0%` budget and zero-cost `ROI: N/A`.
  - Simulation epistemic banner (`MODEL_ESTIMATED_SIMULATION_NOT_OBSERVED` notice) is present.
- **Causal Evaluation Provenance Lock (`test_apptest_causal_eval.py`):**
  - When an uploaded observational CSV (even containing `p_control`, `p_treatment`, `true_uplift` columns) is active, the Ground-Truth Benchmark view stays **locked** and never displays PEHE or Oracle policy value.
  - When `cp10_fresh_holdout_testB` is active, Ground-Truth Benchmark evaluation renders all 5 models matching saved CP10 Test B metrics.
  - Observational Audit runs on eligible observational data, renders `OBSERVATIONAL_CAUSAL_ASSUMPTIONS`, overlap metrics, and covariate balance without PEHE.

### Layer 4 — Browser-Level Visual, Dual-Theme, Responsive & A11y Verification

#### Playwright & `playwright-cli` Environment Compatibility Assessment
We audited the local Windows environment (without installing anything):
- **`@playwright/cli` (`playwright.dev/agent-cli`):** Requires **Node.js >= 20** + npm + Chromium download. **Node.js is not installed** on this machine.
- **Python `playwright` (`pip install playwright` + `playwright install chromium`):** Compatible with Python 3.11 without Node.js, **not currently installed** (would add dev-only package + ~150 MB Chromium binary).
- **Available Today With Zero Installs:**
  1. `streamlit.testing.v1.AppTest` (headless functional/state verification of every Streamlit page in Python).
  2. Live Chrome DevTools inspection via the local browser against `streamlit run app/main.py` (supports live DOM inspection, viewport resizing, accessibility checks, and Dark/Light screenshot capture without modifying `requirements.txt`).

#### Trade-Off & Recommendation for Browser Testing (Phase 4D)
| Approach | Pros | Cons | Recommendation |
|---|---|---|---|
| **Option A (Zero New Dependencies):** `AppTest` automated suite + Chrome DevTools visual inspection & Dark/Light multi-viewport screenshots during Phase 4D. | Preserves exact pinned `requirements.txt` and `pyproject.toml`; no Node.js or Chromium binary install required; full visual verification. | Visual screenshot checks are triggered during QA sessions rather than headless CI. | **Recommended baseline** for Phase 4B–4D unless CI browser tests are explicitly desired. |
| **Option B (Optional Dev Extra):** Add Python `playwright` under `[project.optional-dependencies] e2e` in Phase 4D (only if user approves installing Chromium). | Enables automated headless `pytest` Playwright E2E + screenshot regression scripts (`pytest tests/e2e/`). | Adds ~150 MB Chromium download and external binary dependency. | Optional add-on only upon explicit user approval. |
| **Option C (`@playwright/cli`):** Install Node.js 20+ and `@playwright/cli`. | Token-efficient agent CLI workflow. | Requires installing a full Node.js runtime into a pure-Python repository. | **Not recommended** for this Python-only repo unless Node.js is already desired for other work. |

---

## 3. Visual, Responsive, Accessibility & Performance Acceptance Criteria

### 3.1 Dual-Theme Screenshot Inspection Matrix (Phase 4D)
Capture and visually inspect screenshots for **all 6 pages** in:
- **Dark Theme (default):** `1440×900` (desktop) and `1024×768` (laptop)
- **Light Theme:** `1440×900` (desktop) and `1024×768` (laptop)
- **Narrow / Tablet spot-check:** `768×1024` (Overview, Campaign Simulator, Causal Evaluation)

Check on every screenshot:
- Zero white-on-white or dark-on-dark unreadable text in inputs, dropdowns, tables, tooltips, or Plotly legends/axes.
- Zero overlapping chart legends or truncated axis labels.
- Single clear `H1` per page, consistent spacing rhythm, crisp 1px borders, zero horizontal page overflow.

### 3.2 Accessibility Checklist (Adapted from Vercel Web Design Guidelines)
- [ ] WCAG AA contrast verified mathematically for all text/surface pairs in both Dark and Light themes (`>= 4.5:1` body, `>= 3:1` UI/borders).
- [ ] Visible `:focus-visible` ring (`2px solid var(--ul-focus-ring)`) on all buttons, inputs, tabs, and navigation items.
- [ ] Full keyboard navigation (Tab / Shift+Tab / Enter / Arrow keys) works across sidebar, theme switch, tabs, and forms.
- [ ] Status never conveyed by color alone (every status carries explicit text badge: `PASS`, `WARN`, `ERROR`, `OOD`, `VERIFIED`, `NOT UNTOUCHED`).
- [ ] `@media (prefers-reduced-motion: reduce)` honored in injected CSS.
- [ ] All numerical tables and KPIs use `tabular-nums` alignment.

### 3.3 Performance Budgets (Measured on Local Machine, 20,000-Row Test B)
| Operation | Target Budget | Verification Method |
|---|---:|---|
| Cold app launch to Overview render | `< 2.5s` | Timed launch + `AppTest` |
| Theme switch (`Dark` ↔ `Light`) | `< 250ms` (zero model reload / zero rescoring) | Cached registry + cached scoring |
| Load & SHA-256 verify registered Test B (20k rows) | `< 1.0s` (first load), `< 50ms` (cached) | Timed service test |
| Score all 5 frozen CP10 models on 20k rows | `< 2.5s` (first run), `< 50ms` (cached) | `batch.inference_seconds` |
| Campaign Simulator slider adjustment (`@st.fragment`) | `< 150ms` | Fragment-isolated NumPy simulation |
| Cross-fitted 5-fold Observational Audit (20k rows) | `< 15s` with explicit spinner + cached thereafter | Explicit button trigger + timing check |
| Peak memory footprint | `< 1.0 GB` RSS | `tracemalloc` / process check |
