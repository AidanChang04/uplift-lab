"""Scoped CSS custom property injection binding ThemeTokens to native Streamlit 1.68 containers."""

from __future__ import annotations

import streamlit as st

from .tokens import ThemeTokens


def build_theme_css(tokens: ThemeTokens) -> str:
    """Generate clean, scoped CSS using semantic --ul-* tokens and stable Streamlit data-testids."""
    button_text_on_accent = "#FFFFFF"
    color_scheme = "dark" if tokens.mode == "dark" else "light"

    return f"""
<style>
:root {{
    color-scheme: {color_scheme};
    --ul-bg-canvas: {tokens.bg_canvas};
    --ul-bg-sidebar: {tokens.bg_sidebar};
    --ul-bg-surface: {tokens.bg_surface};
    --ul-bg-surface-elevated: {tokens.bg_surface_elevated};
    --ul-border-subtle: {tokens.border_subtle};
    --ul-border-strong: {tokens.border_strong};
    --ul-text-primary: {tokens.text_primary};
    --ul-text-secondary: {tokens.text_secondary};
    --ul-text-muted: {tokens.text_muted};
    --ul-accent: {tokens.accent};
    --ul-accent-hover: {tokens.accent_hover};
    --ul-accent-subtle: {tokens.accent_subtle};
    --ul-focus-ring: {tokens.focus_ring};
    --ul-positive-fg: {tokens.positive_fg};
    --ul-positive-bg: {tokens.positive_bg};
    --ul-warning-fg: {tokens.warning_fg};
    --ul-warning-bg: {tokens.warning_bg};
    --ul-danger-fg: {tokens.danger_fg};
    --ul-danger-bg: {tokens.danger_bg};
    --ul-info-fg: {tokens.info_fg};
    --ul-info-bg: {tokens.info_bg};
    --ul-benchmark-fg: {tokens.benchmark_fg};
    --ul-benchmark-bg: {tokens.benchmark_bg};
    --ul-font-sans: {tokens.font_sans};
    --ul-font-mono: {tokens.font_mono};
}}

/* Canvas & Sidebar surfaces */
[data-testid="stAppViewContainer"],
[data-testid="stApp"] {{
    background-color: var(--ul-bg-canvas) !important;
    color: var(--ul-text-primary) !important;
    font-family: var(--ul-font-sans) !important;
}}

[data-testid="stHeader"] {{
    background-color: var(--ul-bg-canvas) !important;
    border-bottom: 1px solid var(--ul-border-subtle);
}}

/* Hide local-app Deploy button while preserving the Streamlit menu & accessibility controls (QA-15) */
[data-testid="stAppDeployButton"] {{
    display: none !important;
}}

[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {{
    background-color: var(--ul-bg-sidebar) !important;
    border-right: 1px solid var(--ul-border-subtle) !important;
    color: var(--ul-text-primary) !important;
}}

/* Sidebar navigation readability across Dark & Light themes */
[data-testid="stSidebarNav"] span,
[data-testid="stSidebarNavLink"] span,
[data-testid="stSidebarNavSeparator"] {{
    color: var(--ul-text-secondary) !important;
}}

[data-testid="stSidebarNavLink"] {{
    border-radius: 6px !important;
    transition: background-color 120ms ease-out, color 120ms ease-out;
}}

[data-testid="stSidebarNavLink"]:hover {{
    background-color: var(--ul-bg-surface-elevated) !important;
}}

[data-testid="stSidebarNavLink"]:hover span {{
    color: var(--ul-text-primary) !important;
}}

[data-testid="stSidebarNavLink"][aria-current="page"] {{
    background-color: var(--ul-accent-subtle) !important;
    border: 1px solid var(--ul-border-subtle);
}}

[data-testid="stSidebarNavLink"][aria-current="page"] span {{
    color: var(--ul-accent) !important;
    font-weight: 600 !important;
}}

/* Readable centered container inside wide mode with header clearance (QA-11) */
[data-testid="stMainBlockContainer"] {{
    max-width: 1440px;
    padding-top: 3.1rem;
    padding-bottom: 2.75rem;
}}

/* Typography & tabular numbers */
h1, h2, h3, h4, p, li, label, span {{
    color: var(--ul-text-primary);
}}

[data-testid="stAppViewContainer"] h1 {{
    font-size: 1.5rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.02em !important;
    line-height: 1.25 !important;
    margin-bottom: 0.25rem !important;
}}

[data-testid="stAppViewContainer"] h2 {{
    font-size: 1.0625rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.015em !important;
    line-height: 1.35 !important;
    margin-top: 1.25rem !important;
    margin-bottom: 0.5rem !important;
}}

[data-testid="stAppViewContainer"] h3 {{
    font-size: 0.875rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.005em !important;
    line-height: 1.4 !important;
}}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {{
    color: var(--ul-text-secondary) !important;
    font-size: 0.8125rem !important;
}}

code, pre {{
    font-family: var(--ul-font-mono) !important;
    font-size: 0.8125rem !important;
    background-color: var(--ul-bg-surface-elevated) !important;
    color: var(--ul-text-primary) !important;
    border: 1px solid var(--ul-border-subtle);
    border-radius: 4px;
}}

/* Hairline bordered panels */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: var(--ul-bg-surface) !important;
    border: 1px solid var(--ul-border-subtle) !important;
    border-radius: 8px !important;
    box-shadow: none !important;
}}

/* Metrics with strict tabular numerals, uniform card heights & Light-mode delta legibility (QA-01, QA-13) */
[data-testid="stMetric"] {{
    background-color: var(--ul-bg-surface);
    border: 1px solid var(--ul-border-subtle);
    border-radius: 8px;
    padding: 0.75rem 0.9rem;
    min-height: 112px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}}

[data-testid="stMetricLabel"] p {{
    color: var(--ul-text-secondary) !important;
    font-size: 0.72rem !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}}

[data-testid="stMetricValue"] {{
    color: var(--ul-text-primary) !important;
    font-size: 1.375rem !important;
    font-weight: 600 !important;
    font-variant-numeric: tabular-nums !important;
    letter-spacing: -0.02em;
}}

[data-testid="stMetricDelta"] {{
    font-size: 0.74rem !important;
    font-variant-numeric: tabular-nums !important;
    background-color: var(--ul-bg-surface-elevated) !important;
    color: var(--ul-text-secondary) !important;
    border: 1px solid var(--ul-border-subtle) !important;
    border-radius: 999px !important;
    padding: 0.14rem 0.52rem !important;
    width: fit-content !important;
    max-width: 100% !important;
}}

[data-testid="stMetricDelta"] > div,
[data-testid="stMetricDelta"] span {{
    color: var(--ul-text-secondary) !important;
    background-color: transparent !important;
}}

[data-testid="stMetricDelta"] svg {{
    fill: var(--ul-text-secondary) !important;
    color: var(--ul-text-secondary) !important;
}}

/* Buttons */
[data-testid="stBaseButton-primary"] {{
    background-color: var(--ul-accent) !important;
    color: {button_text_on_accent} !important;
    border: 1px solid var(--ul-accent) !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
    font-size: 0.8125rem !important;
    transition: background-color 120ms ease-out, border-color 120ms ease-out;
}}

[data-testid="stBaseButton-primary"]:hover {{
    background-color: var(--ul-accent-hover) !important;
    border-color: var(--ul-accent-hover) !important;
}}

[data-testid="stBaseButton-primary"] p,
[data-testid="stBaseButton-primary"] span {{
    color: {button_text_on_accent} !important;
}}

[data-testid="stBaseButton-secondary"],
[data-testid="stDownloadButton"] button {{
    background-color: var(--ul-bg-surface) !important;
    color: var(--ul-text-primary) !important;
    border: 1px solid var(--ul-border-strong) !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
    font-size: 0.8125rem !important;
    transition: background-color 120ms ease-out, border-color 120ms ease-out;
}}

[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stDownloadButton"] button:hover {{
    background-color: var(--ul-bg-surface-elevated) !important;
    border-color: var(--ul-accent) !important;
}}

[data-testid="stBaseButton-secondary"]:disabled,
[data-testid="stBaseButton-primary"]:disabled {{
    opacity: 0.5 !important;
    cursor: not-allowed !important;
}}

/* Segmented Control (Appearance switcher, Evaluation Regime, Source selector) (QA-04, QA-06) */
[data-testid="stButtonGroup"] button,
[data-testid="stButtonGroup"] button[aria-checked="false"],
[data-testid="stButtonGroup"] [data-testid="stBaseButton-segmented_control"],
[data-testid="stButtonGroup"] button[kind="segmented_control"] {{
    background-color: var(--ul-bg-surface) !important;
    color: var(--ul-text-secondary) !important;
    border: 1px solid var(--ul-border-strong) !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    transition: background-color 120ms ease-out, border-color 120ms ease-out, color 120ms ease-out;
}}

[data-testid="stButtonGroup"] button p,
[data-testid="stButtonGroup"] button span,
[data-testid="stButtonGroup"] button[aria-checked="false"] p,
[data-testid="stButtonGroup"] button[aria-checked="false"] span {{
    color: var(--ul-text-secondary) !important;
}}

[data-testid="stButtonGroup"] button:hover,
[data-testid="stButtonGroup"] button[aria-checked="false"]:hover {{
    background-color: var(--ul-bg-surface-elevated) !important;
    color: var(--ul-text-primary) !important;
}}

[data-testid="stButtonGroup"] button:hover p,
[data-testid="stButtonGroup"] button:hover span {{
    color: var(--ul-text-primary) !important;
}}

[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] [data-testid="stBaseButton-segmented_controlActive"],
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"],
[data-testid="stButtonGroup"] button[aria-pressed="true"] {{
    background-color: var(--ul-accent-subtle) !important;
    color: var(--ul-accent) !important;
    border: 1px solid var(--ul-accent) !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
}}

[data-testid="stButtonGroup"] button[aria-checked="true"] p,
[data-testid="stButtonGroup"] button[aria-checked="true"] span,
[data-testid="stButtonGroup"] [data-testid="stBaseButton-segmented_controlActive"] p,
[data-testid="stButtonGroup"] [data-testid="stBaseButton-segmented_controlActive"] span,
[data-testid="stButtonGroup"] button[aria-pressed="true"] p,
[data-testid="stButtonGroup"] button[aria-pressed="true"] span {{
    color: var(--ul-accent) !important;
}}

/* Inputs, selectboxes, multiselect (React Aria + BaseWeb), popovers, steppers, checkboxes (QA-02, QA-06) */
[data-testid="stSelectbox"] [role="group"],
[data-testid="stMultiSelect"] [role="group"],
[data-testid="stSelectbox"] .react-aria-ComboBox > div,
[data-testid="stMultiSelect"] .react-aria-ComboBox > div,
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div,
[data-testid="stNumberInput"] [data-baseweb="input"],
[data-testid="stNumberInputContainer"],
[data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stTextInput"] [data-testid="stTextInputRootElement"],
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {{
    background-color: var(--ul-bg-surface) !important;
    color: var(--ul-text-primary) !important;
    border-color: var(--ul-border-strong) !important;
    border-radius: 6px !important;
}}

[data-testid="stSelectbox"] input,
[data-testid="stMultiSelect"] input,
[data-testid="stSelectbox"] [role="group"] button,
[data-testid="stMultiSelect"] [role="group"] button,
[data-testid="stSelectbox"] [data-baseweb="select"] div,
[data-testid="stSelectbox"] [data-baseweb="select"] span,
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {{
    background-color: transparent !important;
    color: var(--ul-text-primary) !important;
    -webkit-text-fill-color: var(--ul-text-primary) !important;
}}

[data-testid="stTextInput"] input::placeholder,
[data-testid="stSelectbox"] input::placeholder,
[data-testid="stMultiSelect"] input::placeholder {{
    color: var(--ul-text-muted) !important;
    -webkit-text-fill-color: var(--ul-text-muted) !important;
}}

[data-testid="stSelectbox"] svg,
[data-testid="stMultiSelect"] svg {{
    fill: var(--ul-text-secondary) !important;
    color: var(--ul-text-secondary) !important;
}}

/* Dropdown menu popover surface & option hover (React Aria + BaseWeb) */
.react-aria-Popover,
.react-aria-ListBox,
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[role="listbox"] {{
    background-color: var(--ul-bg-surface) !important;
    color: var(--ul-text-primary) !important;
    border-color: var(--ul-border-strong) !important;
}}

.react-aria-ListBoxItem,
[data-baseweb="menu"] li,
[role="option"] {{
    background-color: var(--ul-bg-surface) !important;
    color: var(--ul-text-primary) !important;
}}

.react-aria-ListBoxItem[data-focused="true"],
.react-aria-ListBoxItem[data-hovered="true"],
.react-aria-ListBoxItem[aria-selected="true"],
[data-baseweb="menu"] li:hover,
[role="option"]:hover,
[role="option"][aria-selected="true"] {{
    background-color: var(--ul-accent-subtle) !important;
    color: var(--ul-text-primary) !important;
}}

/* MultiSelect chips — replace coral-red #FF4B4B with restrained Linear indigo (QA-06) */
[data-testid="stMultiSelect"] [data-baseweb="tag"],
[data-testid="stMultiSelect"] [role="gridcell"],
[data-testid="stMultiSelect"] .react-aria-Tag {{
    background-color: var(--ul-accent-subtle) !important;
    border: 1px solid var(--ul-accent) !important;
    border-radius: 5px !important;
    color: var(--ul-text-primary) !important;
}}

[data-testid="stMultiSelect"] [data-baseweb="tag"] span,
[data-testid="stMultiSelect"] .react-aria-Tag span {{
    color: var(--ul-text-primary) !important;
    font-size: 0.76rem !important;
    font-weight: 500 !important;
}}

[data-testid="stMultiSelect"] [data-baseweb="tag"] svg,
[data-testid="stMultiSelect"] .react-aria-Tag svg {{
    fill: var(--ul-accent) !important;
    color: var(--ul-accent) !important;
}}

/* Number-input stepper buttons (- / +) (QA-02) */
[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"] {{
    background-color: var(--ul-bg-surface-elevated) !important;
    color: var(--ul-text-primary) !important;
    border-left: 1px solid var(--ul-border-subtle) !important;
}}

[data-testid="stNumberInputStepDown"] svg,
[data-testid="stNumberInputStepUp"] svg {{
    fill: var(--ul-text-primary) !important;
    color: var(--ul-text-primary) !important;
}}

[data-testid="stNumberInputStepDown"]:hover,
[data-testid="stNumberInputStepUp"]:hover {{
    background-color: var(--ul-accent-subtle) !important;
    color: var(--ul-accent) !important;
}}

/* Checkboxes — React Aria + BaseWeb clean unchecked surface vs indigo checked state (QA-02, QA-06) */
[data-testid="stCheckbox"] label > div:not([data-testid="stWidgetLabel"]),
[data-testid="stCheckbox"] [data-baseweb="checkbox"] > span:first-of-type {{
    background-color: var(--ul-bg-surface) !important;
    border: 1.5px solid var(--ul-border-strong) !important;
    border-radius: 4px !important;
}}

[data-testid="stCheckbox"] label:has(input:checked) > div:not([data-testid="stWidgetLabel"]),
[data-testid="stCheckbox"] [data-baseweb="checkbox"]:has(input:checked) > span:first-of-type {{
    background-color: var(--ul-accent) !important;
    border-color: var(--ul-accent) !important;
}}

[data-testid="stCheckbox"] label:hover > div:not([data-testid="stWidgetLabel"]),
[data-testid="stCheckbox"] [data-baseweb="checkbox"]:hover > span:first-of-type {{
    border-color: var(--ul-accent) !important;
}}

/* Slider accent synchronization (QA-06) */
[data-testid="stSlider"] [role="slider"] {{
    background-color: var(--ul-accent) !important;
    border: 2px solid var(--ul-bg-surface) !important;
    box-shadow: 0 0 0 1px var(--ul-accent) !important;
}}

[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {{
    color: var(--ul-accent) !important;
    font-family: var(--ul-font-mono) !important;
    font-weight: 600 !important;
}}

/* File uploader dropzone & helper text (QA-02) */
[data-testid="stFileUploaderDropzone"] {{
    background-color: var(--ul-bg-surface) !important;
    border: 1px dashed var(--ul-border-strong) !important;
    border-radius: 8px !important;
    color: var(--ul-text-primary) !important;
}}

[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small,
[data-testid="stFileUploaderDropzone"] small {{
    color: var(--ul-text-secondary) !important;
}}

[data-testid="stFileUploaderDropzone"] svg {{
    fill: var(--ul-text-secondary) !important;
    color: var(--ul-text-secondary) !important;
}}

[data-testid="stFileUploaderDropzone"] button {{
    background-color: var(--ul-bg-surface-elevated) !important;
    color: var(--ul-text-primary) !important;
    border: 1px solid var(--ul-border-strong) !important;
}}

/* Tooltip / help (?) icons (QA-02) */
[data-testid="stTooltipIcon"] svg,
[data-testid="stTooltipHoverTarget"] svg {{
    stroke: var(--ul-text-muted) !important;
    color: var(--ul-text-muted) !important;
}}

[data-testid="stTooltipIcon"]:hover svg,
[data-testid="stTooltipHoverTarget"]:hover svg {{
    stroke: var(--ul-text-primary) !important;
    color: var(--ul-text-primary) !important;
}}

/* Tabs — replace coral-red highlight with Linear indigo (QA-06) */
[data-testid="stTabs"] [role="tablist"] {{
    border-bottom: 1px solid var(--ul-border-subtle);
    gap: 0.5rem;
}}

[data-testid="stTabs"] [role="tab"] {{
    color: var(--ul-text-secondary) !important;
    font-size: 0.8125rem !important;
    font-weight: 500 !important;
    border-radius: 0 !important;
}}

[data-testid="stTabs"] [role="tab"]:hover {{
    color: var(--ul-text-primary) !important;
}}

[data-testid="stTabs"] [role="tab"][aria-selected="true"] {{
    color: var(--ul-accent) !important;
    font-weight: 600 !important;
}}

[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
    background-color: var(--ul-accent) !important;
}}

[data-testid="stDataFrame"] {{
    border: 1px solid var(--ul-border-subtle);
    border-radius: 8px;
    font-variant-numeric: tabular-nums;
}}

[data-testid="stExpander"] {{
    background-color: var(--ul-bg-surface) !important;
    border: 1px solid var(--ul-border-subtle) !important;
    border-radius: 8px !important;
    overflow: hidden !important;
}}

[data-testid="stExpander"] details,
[data-testid="stExpander"] [data-testid="stExpanderDetails"] {{
    background-color: var(--ul-bg-surface) !important;
    border: none !important;
}}

[data-testid="stExpander"] summary {{
    background-color: var(--ul-bg-surface) !important;
    color: var(--ul-text-primary) !important;
}}

[data-testid="stExpander"] summary:hover {{
    background-color: var(--ul-bg-surface-elevated) !important;
}}

[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span {{
    color: var(--ul-text-primary) !important;
}}

[data-testid="stExpander"] summary svg {{
    fill: var(--ul-text-secondary) !important;
    color: var(--ul-text-secondary) !important;
}}

hr {{
    border-color: var(--ul-border-subtle) !important;
}}

/* Custom minimal utility classes for semantic pills & notices */
.ul-badge {{
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.18rem 0.55rem;
    border-radius: 4px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    line-height: 1.35;
    border: 1px solid transparent;
    font-family: var(--ul-font-sans);
}}

.ul-badge-positive {{ color: var(--ul-positive-fg); background: var(--ul-positive-bg); border-color: var(--ul-positive-fg); }}
.ul-badge-warning  {{ color: var(--ul-warning-fg);  background: var(--ul-warning-bg);  border-color: var(--ul-warning-fg); }}
.ul-badge-danger   {{ color: var(--ul-danger-fg);   background: var(--ul-danger-bg);   border-color: var(--ul-danger-fg); }}
.ul-badge-info     {{ color: var(--ul-info-fg);     background: var(--ul-info-bg);     border-color: var(--ul-info-fg); }}
.ul-badge-benchmark {{ color: var(--ul-benchmark-fg); background: var(--ul-benchmark-bg); border-color: var(--ul-benchmark-fg); }}
.ul-badge-neutral  {{ color: var(--ul-text-secondary); background: var(--ul-bg-surface-elevated); border-color: var(--ul-border-strong); }}

.ul-callout {{
    padding: 0.75rem 1rem;
    border-radius: 6px;
    border: 1px solid var(--ul-border-subtle);
    border-left-width: 3px;
    background-color: var(--ul-bg-surface);
    font-size: 0.8125rem;
    line-height: 1.5;
    margin: 0.5rem 0 1rem 0;
    color: var(--ul-text-primary);
}}

.ul-callout-info      {{ border-left-color: var(--ul-info-fg);      background-color: var(--ul-info-bg); }}
.ul-callout-warning   {{ border-left-color: var(--ul-warning-fg);   background-color: var(--ul-warning-bg); }}
.ul-callout-danger    {{ border-left-color: var(--ul-danger-fg);    background-color: var(--ul-danger-bg); }}
.ul-callout-positive  {{ border-left-color: var(--ul-positive-fg);  background-color: var(--ul-positive-bg); }}
.ul-callout-benchmark {{ border-left-color: var(--ul-benchmark-fg); background-color: var(--ul-benchmark-bg); }}

.ul-mono {{
    font-family: var(--ul-font-mono);
    font-variant-numeric: tabular-nums;
}}

.ul-inline-code {{
    font-family: var(--ul-font-mono);
    font-size: 0.77rem;
    padding: 0.08rem 0.36rem;
    border-radius: 4px;
    background-color: var(--ul-bg-surface-elevated);
    color: var(--ul-text-primary);
    border: 1px solid var(--ul-border-subtle);
}}

/* Theme-aware compact static summary / governance / policy table (QA-03) */
.ul-table-wrap {{
    width: 100%;
    overflow-x: auto;
    border: 1px solid var(--ul-border-subtle);
    border-radius: 8px;
    background-color: var(--ul-bg-surface);
    margin: 0.35rem 0 0.9rem 0;
}}

.ul-table {{
    width: 100%;
    border-collapse: collapse;
    font-family: var(--ul-font-sans);
    font-size: 0.8rem;
    line-height: 1.4;
    color: var(--ul-text-primary);
}}

.ul-table thead th {{
    background-color: var(--ul-bg-surface-elevated);
    color: var(--ul-text-secondary);
    font-size: 0.71rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    padding: 0.55rem 0.75rem;
    text-align: left;
    border-bottom: 1px solid var(--ul-border-subtle);
    white-space: nowrap;
}}

.ul-table thead th.ul-num {{
    text-align: right;
}}

.ul-table tbody td {{
    padding: 0.52rem 0.75rem;
    border-bottom: 1px solid var(--ul-border-subtle);
    color: var(--ul-text-primary);
    vertical-align: top;
}}

.ul-table tbody tr:last-child td {{
    border-bottom: none;
}}

.ul-table tbody tr:hover td {{
    background-color: var(--ul-bg-surface-elevated);
}}

.ul-table tbody td.ul-num {{
    font-family: var(--ul-font-mono);
    font-variant-numeric: tabular-nums;
    text-align: right;
    white-space: nowrap;
}}

.ul-table tbody td.ul-code-cell {{
    font-family: var(--ul-font-mono);
    font-size: 0.76rem;
    white-space: nowrap;
}}

.ul-table tbody td.ul-wrap {{
    min-width: 180px;
    white-space: normal;
}}

/* Responsive Inference Pipeline stage cards (QA-07) */
.ul-pipeline-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 0.75rem;
    margin: 0.5rem 0 1rem 0;
}}

.ul-pipeline-card {{
    padding: 0.85rem 0.95rem;
    border: 1px solid var(--ul-border-subtle);
    border-radius: 8px;
    background-color: var(--ul-bg-surface);
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
    min-width: 0;
}}

.ul-pipeline-head {{
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 0.3rem;
}}

.ul-pipeline-module {{
    font-family: var(--ul-font-mono);
    font-size: 0.72rem;
    color: var(--ul-text-muted);
    word-break: break-word;
    line-height: 1.3;
}}

.ul-pipeline-title {{
    font-weight: 600;
    font-size: 0.86rem;
    color: var(--ul-text-primary);
    margin-top: 0.1rem;
}}

.ul-pipeline-detail {{
    font-size: 0.78rem;
    line-height: 1.48;
    color: var(--ul-text-secondary);
}}

/* Phase 5: Tasteful Linear/Vercel Welcome, Guided Tour, and Progressive-Disclosure Guidance */
.ul-welcome-panel {{
    padding: 1.25rem 1.4rem;
    border-radius: 10px;
    border: 1px solid var(--ul-border-subtle);
    border-left: 3px solid var(--ul-accent);
    background-color: var(--ul-bg-surface);
    margin: 0.25rem 0 1rem 0;
}}

.ul-welcome-eyebrow {{
    color: var(--ul-accent);
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.35rem;
}}

.ul-welcome-title {{
    color: var(--ul-text-primary);
    font-size: 1.28rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    line-height: 1.3;
    margin: 0 0 0.45rem 0;
}}

.ul-welcome-lead {{
    color: var(--ul-text-primary);
    font-size: 0.92rem;
    line-height: 1.5;
    margin: 0 0 0.45rem 0;
}}

.ul-welcome-sub {{
    color: var(--ul-text-secondary);
    font-size: 0.83rem;
    line-height: 1.5;
    margin: 0;
}}

.ul-tour-card {{
    padding: 1.05rem 1.2rem;
    border-radius: 10px;
    border: 1px solid var(--ul-accent);
    background-color: var(--ul-bg-surface);
    margin: 0.35rem 0 1rem 0;
}}

.ul-tour-steps {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    margin-bottom: 0.75rem;
}}

.ul-tour-pill {{
    font-size: 0.72rem;
    font-weight: 500;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
    border: 1px solid var(--ul-border-subtle);
    background-color: var(--ul-bg-surface-elevated);
    color: var(--ul-text-secondary);
}}

.ul-tour-pill-active {{
    border-color: var(--ul-accent);
    background-color: var(--ul-accent-subtle);
    color: var(--ul-accent);
    font-weight: 600;
}}

.ul-tour-pill-done {{
    border-color: var(--ul-positive-fg);
    background-color: var(--ul-positive-bg);
    color: var(--ul-positive-fg);
}}

.ul-workflow-step {{
    padding: 0.8rem 0.9rem;
    border-radius: 8px;
    border: 1px solid var(--ul-border-subtle);
    background-color: var(--ul-bg-surface);
    min-height: 112px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    margin-bottom: 0.45rem;
}}

.ul-guide-item {{
    padding: 0.45rem 0;
    border-bottom: 1px solid var(--ul-border-subtle);
    font-size: 0.82rem;
    line-height: 1.5;
}}

.ul-guide-item:last-child {{
    border-bottom: none;
    padding-bottom: 0.1rem;
}}

.ul-guide-q {{
    font-weight: 600;
    color: var(--ul-text-primary);
    margin-bottom: 0.15rem;
}}

.ul-guide-a {{
    color: var(--ul-text-secondary);
}}

.ul-sidebar-card {{
    padding: 0.75rem 0.85rem;
    border-radius: 8px;
    border: 1px solid var(--ul-border-subtle);
    background-color: var(--ul-bg-surface);
    margin: 0.5rem 0 0.75rem 0;
    font-size: 0.78rem;
    line-height: 1.45;
}}

.ul-sidebar-label {{
    color: var(--ul-text-muted);
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.25rem;
}}

.ul-page-header {{
    display: flex;
    flex-wrap: wrap;
    align-items: flex-start;
    justify-content: space-between;
    gap: 0.75rem;
    padding-bottom: 0.9rem;
    margin-bottom: 1.25rem;
    border-bottom: 1px solid var(--ul-border-subtle);
}}

.ul-page-subtitle {{
    color: var(--ul-text-secondary);
    font-size: 0.875rem;
    margin: 0.2rem 0 0 0;
    line-height: 1.45;
}}

/* Keyboard focus accessibility */
button:focus-visible,
input:focus-visible,
select:focus-visible,
textarea:focus-visible,
a:focus-visible,
[role="tab"]:focus-visible {{
    outline: 2px solid var(--ul-focus-ring) !important;
    outline-offset: 2px !important;
}}

/* Reduced motion */
@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        transition-duration: 0.01ms !important;
        animation-duration: 0.01ms !important;
    }}
}}
</style>
"""


def apply_theme(tokens: ThemeTokens) -> None:
    """Inject the active Dark or Light theme CSS into the Streamlit page."""
    st.markdown(build_theme_css(tokens), unsafe_allow_html=True)
