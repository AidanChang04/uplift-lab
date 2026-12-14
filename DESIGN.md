# DESIGN.md — Uplift Lab Design System

> **Product:** Uplift Lab — Causal Uplift Modelling & Campaign Targeting Platform  
> **Repository:** `Telecom Uplift Modelling` (`src/app_core/`, Streamlit `1.68.0`, Plotly `7.2.0`)  
> **Aesthetic Direction:** Linear-inspired software craft + Vercel-inspired technical monochrome precision  
> **Themes:** Dual-theme from day one — **Dark (default)** and **Light**, sharing a single semantic token architecture.

---

## 1. Design Philosophy & Reference Synthesis

### 1.1 Product Tone
Uplift Lab is a research-grade ML engineering and causal decision platform, not a marketing landing page or an executive BI wallboard. Every surface exists to answer a concrete analytical question with zero decorative noise:
- **Linear-inspired restraint:** Low-glare canvas, subtle 1px structural borders over drop shadows, muted secondary text, restrained violet-indigo primary accent, calm surface elevation steps, and tight typographic rhythm.
- **Vercel-inspired technical clarity:** High-contrast monochrome primary typography, crisp tabular figures (`font-variant-numeric: tabular-nums`), monospace identifiers for SHA-256 hashes, model IDs, and column names, disciplined horizontal rules, and sharp data-first layouts.
- **Causal-honesty visual language:** Visual hierarchy explicitly distinguishes **(a) Model-Estimated Simulations**, **(b) Observational Causal Diagnostics** (R-Loss, IPW-Qini, DR-Qini, overlap/ESS), and **(c) Registry-Verified Ground-Truth Benchmarks** (PEHE, MAE, Oracle policy value). Never collapse these three epistemic categories into identical styling.

### 1.2 Explicit Anti-Patterns (Banned)
- No neon gradients, glassmorphism blur cards, animated hero banners, or glowing drop shadows.
- No decorative "vanity KPI walls" (limit top summary strips to 3–5 decision-critical metrics per view).
- No oversized border radii (`> 10px` on panels or `> 6px` on inputs/buttons).
- No dual-axis charts, 3D plots, pie/donut charts, or uncalibrated rainbow colormaps.
- No meaningless motion or continuous pulse animations.

### 1.3 Research Synthesis of External Design References

| Reference | What We Adopt | What We Reject / Adapt for Uplift Lab | Installation / Tooling Note |
|---|---|---|---|
| **1. `Leonxlnx/taste-skill`** (`design-taste-frontend`) | Anti-slop discipline; deliberate pre-code design choices; plain, single-voice technical copy (no marketing buzzwords); visual browser verification across desktop/mobile viewports. | Rejects its landing-page focus ("one section per screen", editorial serif hero lockups, scroll-driven choreography). The skill itself notes heavy analytical tables/dashboards are outside its landing-page engine. | Optional agent skill (`npx skills add Leonxlnx/taste-skill`); **not needed** to install because Node.js is absent and its relevant principles are codified directly here. |
| **2. `agenticskills.io/skills/web-design-guidelines`** (Vercel Labs) | Concrete UI/a11y audit rules: keyboard navigability, visible focus rings, WCAG AA contrast (`>= 4.5:1` body, `>= 3:1` UI controls), tabular numerals for changing/aligned numbers, reduced-motion respect, semantic headings, clear empty/loading/error states. | Adapt React/Next.js-specific rules (e.g., `next/image`, arbitrary DOM primitives) to native Streamlit `1.68` widgets + scoped CSS custom properties. | Optional agent skill (`vercel-labs/agent-skills@web-design-guidelines`); **not installed** in Phase 4A; audit checklist is embedded in `TESTING_STRATEGY.md`. |
| **3. `VoltAgent/awesome-design-md`** (`linear.app/DESIGN.md`, `vercel/DESIGN.md`) | Plain-text `DESIGN.md` contract specifying exact dark/light surface tiers, 1px hairline borders, Linear's indigo-slate accent (`#5E6AD2`), Vercel's monochrome precision, Geist/Inter + monospace numeric pairing, and explicit component state rules. | Do **not** copy Linear's dark-only palette verbatim; construct a first-class paired **Light** theme using the exact same semantic token names so every component and Plotly chart switches cleanly. | Pure Markdown reference pattern — **zero installation required**; directly adopted via this `DESIGN.md`. |
| **4. `playwright.dev/agent-cli/introduction`** (`@playwright/cli`) | Token-efficient browser verification, accessibility-tree snapshots, and multi-viewport dark/light screenshot capture as a quality gate. | Requires **Node.js >= 20** (not currently installed in this environment). Recommend Python `playwright` (or Node 20 + `@playwright/cli`) only as an optional Phase 4D dev verification step after user approval, while making `streamlit.testing.v1.AppTest` + `pytest` the mandatory zero-new-dependency baseline. | **Not installed** in Phase 4A; exact compatibility and trade-offs documented in `TESTING_STRATEGY.md`. |

---

## 2. Dual-Theme Semantic Color System

Both themes expose the exact same CSS custom property names (`--ul-*`) and Python `ThemeTokens` dataclass fields. Switching themes flips a single active token set across both Streamlit CSS overrides and Plotly chart templates.

### 2.1 Surface, Border & Text Tokens

| Token | Role | Dark Theme (Default) | Light Theme | Contrast / Usage Notes |
|---|---|---|---|---|
| `--ul-bg-canvas` | Main page background | `#0B0C0E` | `#FAFAFA` | Low-glare Linear-style near-black / Vercel off-white |
| `--ul-bg-sidebar` | Navigation rail background | `#0E1013` | `#F4F4F5` | Subtle 1-step separation from canvas |
| `--ul-bg-surface` | Primary cards, containers, tables | `#121417` | `#FFFFFF` | Flat surface; separated via 1px border, not heavy shadow |
| `--ul-bg-surface-elevated` | Hover states, nested panels, popovers | `#181B20` | `#F4F4F6` | Used for selected rows, active controls, code blocks |
| `--ul-border-subtle` | Hairline dividers, table gridlines | `#22262D` | `#E4E4E7` | Primary structural separator (`1px solid`) |
| `--ul-border-strong` | Input borders, focused/active edges | `#323842` | `#D4D4D8` | Used on interactive controls and active tabs |
| `--ul-text-primary` | Headings, metric values, body copy | `#EDEDEF` | `#09090B` | Contrast vs surface: Dark `15.9:1`, Light `19.6:1` (WCAG AAA) |
| `--ul-text-secondary` | Labels, descriptions, table headers | `#9BA1A6` | `#52525B` | Contrast vs surface: Dark `7.1:1`, Light `7.4:1` (WCAG AA+) |
| `--ul-text-muted` | Captions, footnotes, disabled text | `#6E7681` | `#71717A` | Contrast vs surface: Dark `4.5:1`, Light `4.6:1` (WCAG AA) |
| `--ul-accent` | Primary action, active nav, primary series | `#5E6AD2` | `#4F46E5` | Linear indigo (dark) / slightly deeper indigo for crisp light contrast |
| `--ul-accent-hover` | Primary button hover | `#6E7AE2` | `#4338CA` | Subtle brightness step |
| `--ul-accent-subtle` | Active pill / callout tint background | `rgba(94, 106, 210, 0.14)` | `rgba(79, 70, 229, 0.08)` | Restrained translucent fill |
| `--ul-focus-ring` | Keyboard focus outline | `#818CF8` | `#4F46E5` | `2px solid`, `2px` offset; always visible on `:focus-visible` |

### 2.2 Semantic Status & Epistemic Provenance Colors

| Token | Meaning | Dark Theme | Light Theme | Usage in Uplift Lab |
|---|---|---|---|---|
| `--ul-positive` | Positive uplift / gain / verified pass | `#22C55E` (fg) / `rgba(34,197,94,0.12)` (bg) | `#15803D` (fg) / `#F0FDF4` (bg) | SHA-256 verified badge, persuadable uplift, net positive return |
| `--ul-warning` | Soft OOD warning / overlap caution | `#F59E0B` (fg) / `rgba(245,158,11,0.12)` (bg) | `#B45309` (fg) / `#FFFBEB` (bg) | Soft OOD warnings (rows retained), ESS `< 0.50`, `max |SMD| > 0.10` |
| `--ul-danger` | Hard validation error / negative uplift | `#EF4444` (fg) / `rgba(239,68,68,0.12)` (bg) | `#B91C1C` (fg) / `#FEF2F2` (bg) | Schema errors, SHA-256 mismatch, do-not-disturb negative uplift |
| `--ul-info` | Methodological / simulation notice | `#38BDF8` (fg) / `rgba(56,189,248,0.12)` (bg) | `#0369A1` (fg) / `#F0F9FF` (bg) | `MODEL_ESTIMATED_SIMULATION_NOT_OBSERVED` banner, ignored extra columns |
| `--ul-benchmark` | Registry-verified ground-truth tag | `#A78BFA` (fg) / `rgba(167,139,250,0.14)` (bg) | `#6D28D9` (fg) / `#F5F3FF` (bg) | Exclusively for `is_registry_verified_benchmark == True` datasets |

### 2.3 Epistemic Mode Badges (Mandatory Visual Distinction)
Every page header displays an unmistakable status pill reflecting the active dataset's exact `OperatingMode` and provenance:
1. **`PRODUCTION SCORING`** (Neutral / Info): No labels used; outputs are model-predicted uplift only.
2. **`OBSERVATIONAL AUDIT`** (Amber / Warning-tinted): Observed `(treatment, conversion)` only; metrics are propensity-adjusted estimates (`R-Loss`, `IPW-Qini`, `DR-Qini`) under unconfoundedness + overlap assumptions — **never** PEHE or Oracle.
3. **`VERIFIED BENCHMARK (SHA-256)`** (Violet / Benchmark): Loaded exclusively via `load_validated_benchmark(benchmark_id)`; ground-truth potential outcomes (`p_control`, `p_treatment`, `true_uplift`) verified; `Test A` carries an additional `NOT UNTOUCHED` sub-tag vs `Test B` `UNTOUCHED HOLDOUT`.

---

## 3. Typography & Numeric Discipline

### 3.1 Font Stack
Avoid fragile external font-blocking failures while preserving Linear/Vercel crispness:
- **UI Sans (`--ul-font-sans`):** `'Inter', 'Geist', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif` (loaded cleanly with `display=swap` fallback to system UI sans).
- **Technical Monospace (`--ul-font-mono`):** `'JetBrains Mono', 'Geist Mono', 'SFMono-Regular', Consolas, 'Liberation Mono', monospace`.

### 3.2 Type Scale

| Level | Size | Weight | Line Height | Tracking | Usage |
|---|---|---|---|---|---|
| Page Title (`H1`) | `1.5rem` (`24px`) | `600` | `1.25` | `-0.02em` | Single page header per view |
| Section Header (`H2`) | `1.0625rem` (`17px`) | `600` | `1.35` | `-0.015em` | Major analytical block titles |
| Subsection / Card Title (`H3`) | `0.875rem` (`14px`) | `600` | `1.4` | `-0.005em` | Panel titles, chart titles |
| Body Text | `0.875rem` (`14px`) | `400` | `1.55` | `0` | Explanations, causal assumptions |
| Secondary / Control Label | `0.8125rem` (`13px`) | `500` | `1.4` | `0` | Form labels, table cells, tabs |
| Micro / Caption / Badge | `0.75rem` (`12px`) | `500` | `1.35` | `+0.02em` | Epistemic tags, footnotes, axis ticks |
| Metric Value (KPI) | `1.375rem` (`22px`) | `600` | `1.2` | `-0.02em` | Primary metric numbers (tabular) |

### 3.3 Numeric Formatting Rules
- **All numeric tables, metrics, and chart hover templates** enforce `font-variant-numeric: tabular-nums`.
- **Precision conventions (consistent across all 6 pages):**
  - Uplift / PEHE / MAE / Bias / R-Loss: `4–6` decimal places (`0.0244`, `+0.0020`, `0.154231`).
  - Correlations (Pearson, Spearman) & ROC-AUC: `4` decimal places (`0.8742`).
  - Percentages (budget, share positive, ESS ratio, Oracle capture): `1` decimal place (`20.0%`, `85.2%`).
  - Currency (revenue, cost, net return): `$` with thousands separators (`$12,450.00`); ROI as `125.4%` or `N/A (zero cost)` when `math.isnan(model_est_roi)`.
  - Counts (`n_rows`, `customers_targeted`): integer with thousands separator (`20,000`).
  - SHA-256 digests: truncated monospace `12`–`16` hex chars inline (`2f436ac98ab53305…`) with full 64-char hash in expandable detail / copyable code block.

---

## 4. Layout, Spacing, Borders & Surface Hierarchy

### 4.1 Spacing Scale (4px Base Grid)
- `4px` (`0.25rem`): micro gap between badge icon and text
- `8px` (`0.5rem`): label-to-input gap, compact inline pill spacing
- `12px` (`0.75rem`): internal padding for dense status banners and compact cards
- `16px` (`1rem`): standard gap between sibling panels/columns
- `24px` (`1.5rem`): vertical gap between major analytical sections
- `32px` (`2rem`): page header bottom margin and top-level breathing room

### 4.2 Border & Radius Scale
- **Borders:** `1px solid var(--ul-border-subtle)` on all structural panels; `1px solid var(--ul-border-strong)` on inputs and active states. Zero heavy drop shadows (`box-shadow: none` on dark; at most `0 1px 2px rgba(0,0,0,0.04)` on light popovers).
- **Border Radius:**
  - Inline badges / tags: `4px`
  - Buttons / inputs / segmented controls: `6px`
  - Panels / metric strips / chart frames (`st.container(border=True)`): `8px`
  - Never use pill-shaped (`9999px`) cards or oversized (`16px+`) containers.

### 4.3 Surface Hierarchy (3 Tiers Only)
1. **Tier 0 (Canvas):** `#0B0C0E` (Dark) / `#FAFAFA` (Light) — page backdrop.
2. **Tier 1 (Primary Panel):** `#121417` (Dark) / `#FFFFFF` (Light) with `1px` border — charts, tables, controls, summary strips.
3. **Tier 2 (Inset / Interactive):** `#181B20` (Dark) / `#F4F4F6` (Light) — code blocks, active tabs, selected rows, callout notices.

### 4.4 Page Grid & Container Discipline
- Streamlit layout: `layout="wide"`, with a max readable content container width of `1440px` centered inside the main pane (`padding: 1.5rem 2rem`) so ultrawide monitors do not stretch prose or scatter metrics.
- Persistent left sidebar (`248px`–`272px` width) holding:
  1. Brand wordmark (`Uplift Lab` + concise `CP10 Frozen` tag)
  2. Native `st.navigation` page links (6 pages grouped cleanly)
  3. Compact **Active Dataset & Mode** status summary (dataset name, row count, operating mode badge)
  4. **Theme Switch** (`Dark` / `Light` via `st.segmented_control`, always visible without scrolling)

---

## 5. Component Conventions (Native-First Streamlit)

Prefer native Streamlit `1.68.0` widgets styled cleanly through scoped CSS custom properties rather than custom HTML/JS widgets:

| Component | Native Streamlit Primitive | Styling & Interaction Rules |
|---|---|---|
| Primary & Secondary Buttons | `st.button(type="primary" / "secondary")` | `6px` radius, `36px` height, `13px` weight-500; primary uses `--ul-accent`, secondary uses transparent/surface fill + `--ul-border-strong`. |
| Mode / Theme / Preset Switchers | `st.segmented_control` / `st.pills` | Preferred over radio buttons for 2–5 mutually exclusive choices (Theme, Operating Mode, Benchmark selector, Budget presets). |
| Numeric Economics Inputs | `st.number_input`, `st.slider` | Pair sliders with exact numeric inputs for `budget_pct`, `conversion_value`, `contact_cost`, `offer_cost`; show derived `breakeven_uplift` immediately below. |
| Metric Strips | `st.columns` + `st.metric` inside bordered container | Maximum 4–5 metrics per strip; concise label + tabular value + neutral delta/sublabel; never stack 12 KPI cards. |
| Interactive Data Tables | `st.dataframe(..., column_config=..., hide_index=True)` | Fixed column alignment (right-aligned numbers), formatted percentages/decimals via `st.column_config.NumberColumn`, progress bars only for bounded `[0, 1]` probabilities or `%` capture. |
| Tabs | `st.tabs` | Underline-style minimal indicator (`2px` `--ul-accent`), max 4 tabs per page; never nest tabs inside tabs. |
| Warnings / Epistemic Banners | `st.info` / `st.warning` / `st.error` or thin left-accent bordered callout | Concise, factual copy; every campaign simulation page carries a calm persistent simulation notice; every observational view lists `OBSERVATIONAL_CAUSAL_ASSUMPTIONS` in a clean expandable/inline block. |
| Heavy / Secondary Detail | `st.expander` / `st.dialog` | Used for full 64-char SHA-256 hashes, per-fold CV tables, row-level validation error indices, and causal assumption proofs. |
| Tooltips / Help | Native `help=` parameter on widgets + `st.column_config` `help=` | Use for statistical definitions (e.g., PEHE, R-Loss overlap weighting, Kish ESS, SMD, per-targeted-customer offer cost). |

---

## 6. Data Visualization & Chart Color System (Plotly `7.2.0`)

Every chart is built through a single shared Plotly template helper (`app/theme/plotly_theme.py`) that consumes the active `ThemeTokens` (Dark or Light) so zero hardcoded hex colors appear inside page modules.

### 6.1 Categorical Model Palette (Colorblind-Safe, Consistent Across All Pages)
Each of the 5 frozen Checkpoint 10 models keeps one **permanent color identity** across every chart in the application:

| Model / Reference Series | Dark Theme Hex | Light Theme Hex | Line Style |
|---|---|---|---|
| **X-Learner** (`x_learner`, default) | `#6366F1` (Indigo) | `#4F46E5` | Solid `2.2px` |
| **S-Learner** (`s_learner`) | `#2DD4BF` (Teal) | `#0D9488` | Solid `2.0px` |
| **Propensity-OR-LogitBoost** (`propensity_or_logit_boost`) | `#F59E0B` (Amber) | `#D97706` | Solid `2.2px` |
| **DR-Learner** (`dr_learner`) | `#38BDF8` (Sky) | `#0284C7` | Solid `2.0px` |
| **T-Learner** (`t_learner`) | `#FB7185` (Rose) | `#E11D48` | Solid `2.0px` |
| **Oracle (`true_uplift`)** *(verified benchmarks only)* | `#A78BFA` (Soft Violet) | `#7C3AED` | Dashed `1.8px` |
| **Random Targeting Baseline** | `#6E7681` (Muted Slate) | `#71717A` | Dotted `1.5px` |

### 6.2 Chart Styling Rules
- Transparent plot background (`rgba(0,0,0,0)`) seated inside a `1px`-bordered surface container.
- Horizontal gridlines only (`--ul-border-subtle`, `1px`); zero vertical gridlines unless scatter/calibration plot.
- Zero-baseline reference line (`y=0` or `x=0`) rendered in `--ul-border-strong` for uplift distributions, net return curves, and bias plots.
- Legend placed horizontally above the plot area (`orientation="h"`, `y=1.08`) to avoid stealing horizontal data width.
- Hover mode `x unified` for multi-model budget/decile curves with tabular formatted hover numbers.
- Chart height standardized: `320px` (compact distribution), `380px` (primary analytical curve), `420px` (multi-model comparison / love plot).
- Never display chart modebars except minimal `toImage` and `resetScale2d` (`displaylogo: False`).

---

## 7. Responsive Behavior, Accessibility & Reduced Motion

### 7.1 Responsive Breakpoints
- **Wide Desktop (`>= 1280px`):** Full 2-column analytical layouts (`[1.2, 1]` or `[1, 1]`), 4-column metric strips, persistent sidebar.
- **Standard Laptop (`1024px – 1279px`):** Sidebar collapsible; metric strips stay 4-across with compact padding; multi-column chart rows keep 2 columns.
- **Tablet / Narrow (`< 1024px`):** Streamlit naturally collapses `st.columns` vertically; charts retain full container width (`use_container_width=True`); tables scroll horizontally inside `st.dataframe` without clipping page layout.

### 7.2 Keyboard Accessibility & Focus States
- Every interactive control uses native Streamlit widgets (preserving semantic HTML roles and tab order).
- Global CSS enforces `:focus-visible { outline: 2px solid var(--ul-focus-ring); outline-offset: 2px; }` on buttons, inputs, tabs, and sidebar links.
- Never convey status solely by color: pair colors with explicit text badges (`PASS`, `WARN`, `ERROR`, `OOD`, `VERIFIED`) and line dashes on charts.
- Every page uses a strict single `<h1>` -> `<h2>` -> `<h3>` heading hierarchy.

### 7.3 Reduced Motion
- Default CSS transitions are strictly functional and subtle (`120ms ease-out` on border/background hover only).
- Include `@media (prefers-reduced-motion: reduce) { *, *::before, *::after { transition-duration: 0.01ms !important; animation-duration: 0.01ms !important; } }`.
- Zero auto-playing animations, confetti (`st.balloons`), or pulsing loaders; use native `st.spinner` with clear factual progress labels for cross-fitted observational evaluation (`>1s`).
