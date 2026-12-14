# APP_ARCHITECTURE.md — Uplift Lab Streamlit Application Architecture

> **Runtime:** Python `3.11.9`, Streamlit `1.68.0`, Plotly `7.2.0`  
> **Authoritative Backend:** `src/app_core/` (65 passing unit/integration/security tests, exact `0.0` parity on CP10 Test A & Test B)  
> **Non-Goal:** Zero databases, zero authentication servers, zero duplicate ML/causal math in `app/`.

---

## 1. Architectural Principles & Dependency Direction

Uplift Lab uses a strict **3-layer unidirectional architecture** so that UI presentation, stateful orchestration, and mathematical/causal logic remain cleanly decoupled:

```mermaid
flowchart TD
    subgraph UI["Presentation Layer (app/pages/ + app/components/ + app/theme/)"]
        P1["6 Streamlit Pages (st.Page)"]
        C1["Reusable UI Components & Plotly Builders"]
        T1["Theme Tokens (Dark / Light)"]
    end

    subgraph ORCH["Application Service & State Layer (app/services/ + app/state/)"]
        S1["DatasetService (upload, benchmark loader, validation)"]
        S2["ScoringService (cached scoring, ranking, deciles)"]
        S3["PolicyService (curve, single budget, optimal threshold)"]
        S4["EvaluationService (strictly split GT vs Observational)"]
        S5["SystemService (manifest, SHA-256, parity audit)"]
        ST["SessionState Manager (typed keys, invalidation rules)"]
    end

    subgraph CORE["Authoritative ML Backend (src/app_core/ — Read-Only)"]
        AC1["config.py / validation.py / preprocessing.py"]
        AC2["registry.py / inference.py"]
        AC3["ranking.py / policy.py"]
        AC4["evaluation.py -> src/evaluation/causal_selection.py"]
    end

    subgraph ART["Frozen Artifacts (Read-Only on Disk)"]
        F1["reports/results/or_logit_boost/checkpoint10/models/*.joblib"]
        F2["checkpoint10_frozen_manifest.json"]
        F3["data/synthetic/checkpoint{9,10}/*.parquet"]
    end

    P1 --> C1
    P1 --> T1
    P1 --> ST
    P1 --> ORCH
    ORCH --> CORE
    CORE --> ART
```

### Hard Architectural Invariants
1. **Zero ML or causal math in `app/pages/` or `app/components/`.** Pages never call `joblib.load`, LightGBM, `StratifiedKFold`, R-Loss, PEHE, or financial formulas directly; they call `app/services/`, which delegates strictly to `src/app_core/`.
2. **Backend remains Streamlit-free.** Nothing under `src/` ever imports `streamlit` or `app/`.
3. **Provenance boundary enforced in UI and backend.** The UI **never** exposes `is_validated_benchmark=True` on uploaded CSV/Parquet files. Ground-truth benchmark datasets enter *only* through `load_validated_benchmark(benchmark_id)` (SHA-256 verified + sealed `_BenchmarkProvenance` token).
4. **No frozen artifact mutation.** All files in `reports/`, `data/`, `models/`, `notebooks/`, and `src/models/` are opened read-only.

---

## 2. Multipage Navigation & Entrypoint (`st.Page` + `st.navigation`)

Streamlit `1.68.0` natively supports `st.Page` and `st.navigation`, which is **strictly preferred** over the legacy `pages/01_*.py` filename convention because:
- A single shared entrypoint (`app/main.py`) executes **before every page**, guaranteeing:
  - `st.set_page_config(...)` runs once cleanly,
  - Session state is initialized before any page reads it,
  - The active theme CSS (`Dark` or `Light`) is injected consistently on every page,
  - The persistent sidebar (brand header, active dataset status badge, global theme switcher) is rendered once without code duplication across 6 pages.
- Page titles, URL slugs (`url_path`), and logical navigation groups are centrally declared in Python rather than encoded in numeric filenames.

### Navigation Structure in `app/main.py`
- **Workspace**
  - `Overview` (`url_path="overview"`, default)
  - `Data Explorer` (`url_path="data-explorer"`)
- **Modelling & Decisions**
  - `Model Lab` (`url_path="model-lab"`)
  - `Campaign Simulator` (`url_path="campaign-simulator"`)
- **Verification & Governance**
  - `Causal Evaluation` (`url_path="causal-evaluation"`)
  - `Model & System` (`url_path="model-system"`)

---

## 3. Proposed Directory Structure

```text
app/
├── __init__.py
├── main.py                         # Shared entrypoint: page_config, state init, theme CSS, sidebar, st.navigation
├── theme/
│   ├── __init__.py
│   ├── tokens.py                   # Frozen ThemeTokens dataclass + DARK_THEME / LIGHT_THEME palettes
│   ├── styles.py                   # Minimal scoped CSS injection mapping ThemeTokens -> --ul-* vars & native widgets
│   └── plotly_theme.py             # Shared Plotly layout & categorical model color template builder (dark & light)
├── state/
│   ├── __init__.py
│   └── session.py                  # Typed AppState dataclass, init_session_state(), dataset-change cache invalidation
├── services/
│   ├── __init__.py
│   ├── dataset_service.py          # Wraps load_validated_benchmark(), CSV/Parquet upload parsing, validate_dataset()
│   ├── scoring_service.py          # Cached ModelRegistry/UpliftInferenceService, score_active_dataset(), rank_customers()
│   ├── policy_service.py           # Wraps CampaignEconomics, simulate_single_budget(), simulate_policy_curve(), optimal policy
│   ├── evaluation_service.py       # Strictly separated run_ground_truth_eval() & run_observational_eval()
│   └── system_service.py           # Manifest inspection, SHA-256 verification, read-only Test A/B parity verifier
├── components/
│   ├── __init__.py
│   ├── chrome.py                   # Page header with epistemic mode badge, sidebar status card, theme switcher
│   ├── badges.py                   # Semantic badges (mode, SHA-256 verified, OOD soft warning, simulation notice)
│   ├── metrics.py                  # Restrained 3-5 metric strip renderer with consistent numeric formatting
│   ├── charts.py                   # Reusable Plotly chart builders (uplift hist, decile lift, policy curves, love plot, propensity overlap, calibration)
│   └── tables.py                   # Standardized st.dataframe column configs & CSV export download buttons
└── pages/
    ├── __init__.py
    ├── overview.py                 # Page 1: Executive workspace summary, active dataset/model status, quick actions
    ├── data_explorer.py            # Page 2: Upload / registered benchmark loader, schema & OOD audit, feature distributions
    ├── model_lab.py                # Page 3: Single/multi-model scoring, customer uplift ranking, deciles, individual customer inspector
    ├── campaign_simulator.py       # Page 4: Budget curve, financial economics, break-even threshold, model comparison, export target list
    ├── causal_evaluation.py        # Page 5: Explicitly split tabs/modes: Observational Causal Audit vs Registry-Verified Ground-Truth Benchmark
    └── model_system.py             # Page 6: Frozen CP10 manifest, SHA-256 integrity audit, adapter specs, on-demand Test A/B parity check
```

Also add a minimal `.streamlit/config.toml` (only in Phase 4B, not now) setting `base = "dark"`, `primaryColor = "#5E6AD2"`, `backgroundColor = "#0B0C0E"`, `secondaryBackgroundColor = "#121417"`, `textColor = "#EDEDEF"`, `toolbarMode = "minimal"`, and `client.showErrorDetails = false` (or configurable for dev) so the initial load renders natively in Dark mode with zero white flash!

---

## 4. Dual-Theme Architecture Trade-Off & Recommendation

Streamlit's `.streamlit/config.toml` sets a single static startup theme (`base = "dark"`), and Streamlit does not provide a single-click Python API to rewrite `config.toml` per browser session. Three architectural alternatives exist:

| Option | How It Works | Trade-Offs | Recommendation |
|---|---|---|---|
| **A. Streamlit native settings menu only** | Rely on Streamlit's hidden hamburger menu → Settings → Theme. | Not obvious, cannot synchronize custom Plotly templates cleanly with our semantic token palette, and defaults depend on OS preference rather than guaranteed Dark default. | Reject as sole mechanism. |
| **B. Config.toml Dark default + Runtime Scoped CSS Variables + Synchronized Plotly Theme** | `.streamlit/config.toml` sets Dark default (eliminating flash of light content). Sidebar `st.segmented_control("Theme", ["Dark", "Light"])` updates `st.session_state["theme_mode"]`. `apply_theme(tokens)` injects a small, clean `<style>` block binding `--ul-*` CSS custom properties to Streamlit's root/app/sidebar/widget tokens, and every Plotly chart reads the exact same `ThemeTokens`. | Requires ~120 lines of well-scoped, maintainable CSS overriding root surface/text/border variables (avoiding fragile deep DOM selectors), and achieves instant single-click Dark/Light switching with 100% chart + UI token parity. | **Recommended.** |
| **C. Full custom React/HTML components** | Rebuild UI components via `streamlit.components.v1`. | High maintenance burden, breaks native Streamlit state/accessibility/AppTest, violates technical constraints. | Reject. |

**Key implementation safeguard for Option B:** Restrict CSS overrides strictly to semantic root tokens and documented Streamlit `data-testid` containers (`stApp`, `stSidebar`, `stHeader`, `stMetric`, `stDataFrame` wrapper borders) — never target obfuscated emotion class hashes (`css-1a2b3c`), which break across Streamlit upgrades.

---

## 5. Session State Contract & Invalidation Rules

All session state keys are managed through `app/state/session.py` (`init_session_state()`, typed getters/setters) so pages never scatter raw string keys or stale references:

| Session Key | Type | Default | Invalidated When |
|---|---|---|---|
| `theme_mode` | `Literal["dark", "light"]` | `"dark"` | Never (user preference across session) |
| `active_dataset_key` | `Optional[str]` | `None` (or auto-load option on Overview/Data Explorer) | Dataset source or mode changes |
| `active_dataset_label` | `str` | `"No dataset loaded"` | Dataset source changes |
| `active_operating_mode` | `OperatingMode` | `OperatingMode.PRODUCTION_SCORING` | User changes mode or loads registered benchmark |
| `active_validation_report` | `Optional[ValidationReport]` | `None` | Dataset source or mode changes |
| `active_validated_dataset` | `Optional[ValidatedDataset]` | `None` | Dataset source or mode changes |
| `selected_model_ids` | `List[str]` | `["x_learner"]` (or all 5 on comparison views) | User updates selection |
| `primary_model_id` | `str` | `"x_learner"` (`DEFAULT_MODEL_ID`) | User updates primary model |
| `scored_batch` | `Optional[MultiModelScoredBatch]` | `None` | **Cleared** whenever `active_dataset_key` or `selected_model_ids` changes |
| `economics` | `CampaignEconomics` | `CampaignEconomics(50.0, 0.50, 0.0)` | User edits economics controls |
| `budget_pct` | `float` | `20.0` | User adjusts budget slider |
| `exclude_negative_uplift` | `bool` | `False` | User toggles guard |
| `gt_eval_result` | `Optional[GroundTruthEvaluationResult]` | `None` | **Cleared** whenever `active_dataset_key` or `scored_batch` changes |
| `obs_eval_result` | `Optional[ObservationalEvaluationResult]` | `None` | **Cleared** whenever `active_dataset_key` or `scored_batch` changes |
| `obs_eval_config` | `Dict[str, Any]` | `{"n_splits": 5, "propensity_clip": (0.02, 0.98), "random_state": 42}` | User updates observational audit parameters |

**Critical state invariant:** Switching the active dataset (e.g., from `cp10_fresh_holdout_testB` to an uploaded CSV) **atomically clears** `scored_batch`, `gt_eval_result`, and `obs_eval_result` inside `set_active_dataset()`, preventing stale ground-truth or observational results from ever displaying alongside a different dataset.

---

## 6. Caching Strategy

| Operation | Decorator | Cache Key | Rationale & Memory Impact |
|---|---|---|---|
| `ModelRegistry` & `UpliftInferenceService` instantiation + loading all 5 frozen CP10 `.joblib` models | `@st.cache_resource` | None (singleton per server process) | Models are immutable, SHA-256 verified once at load, ~5–15 MB RAM total, shared safely read-only across sessions. |
| Registered benchmark loading (`load_validated_benchmark(benchmark_id)`) | `@st.cache_data(max_entries=4)` | `benchmark_id: str` | Avoids re-reading 20k Parquet + SHA-256 hashing on every widget rerun; returns deterministic `(ValidationReport, ValidatedDataset)`. |
| Model scoring (`score_dataset`) | `@st.cache_data(max_entries=8)` | `(dataset_content_sha256, tuple(sorted_model_ids))` | Scoring 20k rows across all 5 models takes ~0.5–1.5s; keying on content digest + model list guarantees instant reruns when tuning budget sliders or switching pages. |
| Ground-truth evaluation (`evaluate_ground_truth`) | `@st.cache_data(max_entries=4)` | `(benchmark_id, tuple(model_ids), budget_pcts, random_seed, n_random_draws)` | 1,000-draw random baseline + decile calibration stays instantaneous after first compute. |
| Observational cross-fitted evaluation (`evaluate_observational`) | `@st.cache_data(max_entries=4)` | `(dataset_content_sha256, tuple(model_ids), n_splits, propensity_clip, random_state)` | **Most expensive operation** (fits `4 * n_splits` LightGBM nuisance models = 20 models for 5-fold CV, ~3–8s on 20k rows). Must be explicitly triggered by a user button (`Run Cross-Fitted Observational Audit`) + cached cleanly so theme switches or tab clicks never retrain nuisances! |
| Campaign policy simulation (`simulate_policy_curve` / `simulate_single_budget`) | **Uncached** (or `st.fragment` isolated) | — | Pure NumPy `<5ms` on 20k rows; running inside `@st.fragment` keeps slider interactions ultra-responsive without rerunning the entire page. |

**Important caching & immutability safeguard for `ValidatedDataset`:** Because `_BenchmarkProvenance` contains a runtime-unique `_seal = object()`, `load_validated_benchmark` is cached via `@st.cache_resource(max_entries=2)` (preserving exact in-process `_PROVENANCE_SEAL` identity without pickle serialization). Because `@st.cache_resource` is shared across sessions, `dataset_service.load_registered_benchmark()` treats the cached `(ValidationReport, ValidatedDataset)` strictly as **immutable** and returns a fresh defensive deep-copy of every DataFrame/Series/array while preserving the frozen `_BenchmarkProvenance` token. Any mutation to a returned copy cannot corrupt the shared cache and immediately triggers `UntrustedBenchmarkError` if `ground_truth_cols` or `benchmark_id` are altered.

---

## 7. Explicit Separation of Ground-Truth vs Observational Evaluation in Architecture

`app/services/evaluation_service.py` enforces two physically separate functions mirroring `src/app_core/evaluation.py`:
1. `run_ground_truth_evaluation(validated, results, ...)`:
   - UI only enables this path when `validated.is_registry_verified_benchmark is True`.
   - Calls `src.app_core.evaluation.evaluate_ground_truth(...)` (which enforces `UntrustedBenchmarkError` as defense-in-depth).
   - Never exposed for uploaded CSV/Parquet datasets.
2. `run_observational_evaluation(validated, results, n_splits, propensity_clip, random_state)`:
   - Available when `validated.observational_cols is not None` (`OBSERVATIONAL_AUDIT` or registered benchmark viewed through its observed `(treatment, conversion)` columns only — explicitly labeled as *Observational View Ignoring Ground Truth*).
   - Calls `src.app_core.evaluation.evaluate_observational(...)`.
   - Always returns `OBSERVATIONAL_CAUSAL_ASSUMPTIONS`, `propensity_summary`, `covariate_balance_df`, and `overlap_warnings` alongside `summary_metrics_df` and `fold_metrics_df`.
   - Never computes or displays PEHE, MAE against true uplift, or Oracle policy value.
