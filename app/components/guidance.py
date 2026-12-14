"""Reusable Phase 5 onboarding, guided tour, contextual guidance, next-step, and empty-state components."""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import streamlit as st

from app.state import (
    clear_action_notice,
    finish_tour,
    get_state,
    next_tour_step,
    prev_tour_step,
    skip_tour,
    start_tour,
)

from .badges import badge_html, format_safe_inline_code, render_callout


@dataclass(frozen=True)
class TourStep:
    """Single step in the 5-step interactive Uplift Lab walkthrough."""

    step_num: int
    short_label: str
    title: str
    summary: str
    action_tip: str
    page_key: str
    page_label: str


TOUR_STEPS: Tuple[TourStep, ...] = (
    TourStep(
        step_num=1,
        short_label="1. Load data",
        title="Load Data — Start With a Verified Benchmark or Upload Customers",
        summary=(
            "Every analysis begins with a validated customer table containing the 10 canonical telecom features. "
            "You can load the built-in synthetic benchmark (CP10 Test B, 20,000 customers) with one click, "
            "or upload your own CSV/Parquet file in Data Explorer."
        ),
        action_tip=(
            "Try clicking 'Load Demo Benchmark' on Overview to explore the full workflow immediately — "
            "no file preparation required."
        ),
        page_key="overview",
        page_label="Overview",
    ),
    TourStep(
        step_num=2,
        short_label="2. Explore data",
        title="Explore Data — Audit Schema Quality & Distribution Shift",
        summary=(
            "Data Explorer checks that all 10 required features have valid types and domains, compares your batch "
            "against the 80,000-row CP9 training reference, and flags soft out-of-distribution (OOD) shifts without "
            "dropping valid customers."
        ),
        action_tip=(
            "Download the 25-row Sample CSV Template in Data Explorer if you want to see the exact expected "
            "column names and value ranges before uploading custom data."
        ),
        page_key="data_explorer",
        page_label="Data Explorer",
    ),
    TourStep(
        step_num=3,
        short_label="3. Compare models",
        title="Compare Models — Score & Inspect Individual Uplift Predictions",
        summary=(
            "Model Lab runs up to five frozen Checkpoint 10 uplift learners (`S-Learner`, `T-Learner`, `X-Learner`, "
            "`DR-Learner`, `Propensity-OR-LogitBoost`) to estimate each customer's incremental response to treatment, "
            "rank customers into deciles, and inspect individual customer profiles."
        ),
        action_tip=(
            "Score all five models to compare how differently they rank customers and separate persuadable "
            "customers (positive uplift) from do-not-disturb risks (negative uplift)."
        ),
        page_key="model_lab",
        page_label="Model Lab",
    ),
    TourStep(
        step_num=4,
        short_label="4. Simulate campaigns",
        title="Simulate Campaigns — Balance Targeting Budget & Unit Economics",
        summary=(
            "Campaign Simulator translates uplift rankings and your unit economics (conversion value, contact cost, "
            "offer cost) into estimated incremental conversions, net return, and ROI across targeting budgets "
            "from 0% to 100%."
        ),
        action_tip=(
            "Compare 10%, 20%, 30%, and 50% budgets or click 'Jump to Profit-Maximising Budget' — "
            "targeting 100% of customers often lowers net return by contacting negative-uplift segments."
        ),
        page_key="campaign_simulator",
        page_label="Campaign Simulator",
    ),
    TourStep(
        step_num=5,
        short_label="5. Evaluate models",
        title="Evaluate Models — Separate Synthetic Ground Truth from Observational Audits",
        summary=(
            "Causal Evaluation keeps two regimes strictly separate: Ground-Truth Synthetic Benchmark evaluation "
            "(PEHE, MAE, true ATE bias, Oracle policy value — locked to SHA-256-verified synthetic benchmarks) "
            "and Observational Causal Audit (cross-fitted R-Loss, IPW-Qini, DR diagnostics, covariate balance)."
        ),
        action_tip=(
            "Never judge a causal model from one metric alone. Inspect overlap, covariate balance, and "
            "remember that observational audits cannot rule out unmeasured confounding."
        ),
        page_key="causal_evaluation",
        page_label="Causal Evaluation",
    ),
)


def navigate_to_page(page_key: str) -> bool:
    """Navigate cleanly to a registered st.Page by internal key if available."""
    pages_map = st.session_state.get("_nav_pages", {})
    if page_key in pages_map:
        st.switch_page(pages_map[page_key])
        return True
    return False


def render_guided_tour(*, key_prefix: str = "tour", current_page_key: Optional[str] = None) -> None:
    """Render the lightweight inline 5-step guided tour when tour_active is True."""
    if not bool(get_state("tour_active")):
        return

    total = len(TOUR_STEPS)
    step_idx = max(0, min(int(get_state("tour_step")), total - 1))
    step = TOUR_STEPS[step_idx]
    pct = int(round(((step_idx + 1) / total) * 100))

    pills_html = []
    for i, s in enumerate(TOUR_STEPS):
        if i == step_idx:
            cls = "ul-tour-pill ul-tour-pill-active"
        elif i < step_idx:
            cls = "ul-tour-pill ul-tour-pill-done"
        else:
            cls = "ul-tour-pill"
        pills_html.append(f'<span class="{cls}">{html.escape(s.short_label)}</span>')

    st.markdown(
        '<div class="ul-tour-card">'
        f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.5rem;">'
        f'<span style="font-size:0.74rem;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;color:var(--ul-accent);">'
        f"Guided Walkthrough &middot; Step {step.step_num} of {total}</span>"
        f'<span class="ul-mono" style="font-size:0.74rem;color:var(--ul-text-secondary);">{pct}% complete</span>'
        f"</div>"
        f'<div class="ul-tour-steps">{"".join(pills_html)}</div>'
        f'<div style="font-size:0.98rem;font-weight:600;color:var(--ul-text-primary);margin-bottom:0.35rem;">'
        f"{html.escape(step.title)}</div>"
        f'<div style="font-size:0.84rem;line-height:1.52;color:var(--ul-text-secondary);margin-bottom:0.45rem;">'
        f"{format_safe_inline_code(step.summary)}</div>"
        f'<div style="font-size:0.81rem;line-height:1.48;color:var(--ul-text-primary);">'
        f"<strong>Practical tip:</strong> {format_safe_inline_code(step.action_tip)}</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    st.progress((step_idx + 1) / total)

    c_prev, c_next, c_jump, c_skip = st.columns([0.18, 0.22, 0.34, 0.26], gap="small")
    with c_prev:
        if st.button(
            "Previous",
            type="secondary",
            key=f"{key_prefix}_prev_btn",
            disabled=(step_idx == 0),
            use_container_width=True,
        ):
            prev_tour_step()
            st.rerun()
    with c_next:
        is_last = step_idx == total - 1
        if st.button(
            "Finish Tour" if is_last else "Next Step",
            type="primary",
            key=f"{key_prefix}_next_btn",
            use_container_width=True,
        ):
            if is_last:
                finish_tour()
            else:
                next_tour_step(total_steps=total)
            st.rerun()
    with c_jump:
        if current_page_key != step.page_key:
            if st.button(
                f"Open {step.page_label}",
                type="secondary",
                key=f"{key_prefix}_jump_{step.page_key}",
                use_container_width=True,
            ):
                navigate_to_page(step.page_key)
    with c_skip:
        if st.button(
            "Skip Tour",
            type="secondary",
            key=f"{key_prefix}_skip_btn",
            use_container_width=True,
        ):
            skip_tour()
            st.rerun()


def render_contextual_guide(
    title: str,
    items: Sequence[Tuple[str, str]],
    *,
    intro: Optional[str] = None,
    expanded: bool = False,
) -> None:
    """Render a compact progressive-disclosure contextual guidance expander."""
    with st.expander(title, expanded=expanded):
        if intro:
            st.markdown(
                f'<p style="font-size:0.83rem;color:var(--ul-text-secondary);margin-bottom:0.6rem;">'
                f"{format_safe_inline_code(intro)}</p>",
                unsafe_allow_html=True,
            )
        blocks = []
        for heading, answer in items:
            blocks.append(
                '<div class="ul-guide-item">'
                f'<div class="ul-guide-q">{html.escape(heading)}</div>'
                f'<div class="ul-guide-a">{format_safe_inline_code(answer)}</div>'
                "</div>"
            )
        st.markdown("".join(blocks), unsafe_allow_html=True)


def render_next_step_banner(
    *,
    title: str,
    body: str,
    next_page: Optional[str] = None,
    next_label: Optional[str] = None,
    secondary_page: Optional[str] = None,
    secondary_label: Optional[str] = None,
    key: str,
    tone: str = "positive",
) -> None:
    """Render a verified workflow confirmation notice with 1-click next-step navigation."""
    render_callout(title, body, tone=tone)
    actions = []
    if next_page and next_label:
        actions.append((next_page, next_label, "primary", f"{key}_primary"))
    if secondary_page and secondary_label:
        actions.append((secondary_page, secondary_label, "secondary", f"{key}_secondary"))
    if not actions:
        return
    cols = st.columns([0.34, 0.34, 0.32] if len(actions) == 2 else [0.38, 0.62], gap="small")
    for idx, (pg_key, lbl, btype, bkey) in enumerate(actions):
        with cols[idx]:
            if st.button(lbl, type=btype, key=bkey, use_container_width=True):  # type: ignore[arg-type]
                navigate_to_page(pg_key)


def render_pending_action_notice(*, key_prefix: str) -> None:
    """Render an active session action notice if it matches the current active dataset, with dismiss button."""
    notice = get_state("last_action_notice")
    if not isinstance(notice, dict):
        return
    if notice.get("dataset_key") != get_state("active_dataset_key"):
        clear_action_notice()
        return

    render_callout(
        str(notice.get("title", "Action Complete")),
        str(notice.get("body", "")),
        tone=str(notice.get("tone", "positive")),
    )
    next_page = notice.get("next_page")
    next_label = notice.get("next_label")
    c1, c2, _ = st.columns([0.34, 0.20, 0.46], gap="small")
    if next_page and next_label:
        with c1:
            if st.button(str(next_label), type="primary", key=f"{key_prefix}_notice_next", use_container_width=True):
                clear_action_notice()
                navigate_to_page(str(next_page))
    with c2:
        if st.button("Dismiss", type="secondary", key=f"{key_prefix}_notice_dismiss", use_container_width=True):
            clear_action_notice()
            st.rerun()


def render_guided_empty_state(
    *,
    callout_title: str,
    what_page_does: str,
    why_action_needed: str,
    tone: str = "info",
) -> None:
    """Render a helpful empty-state explanation before action buttons on any page."""
    render_callout(
        callout_title,
        f"{what_page_does} {why_action_needed}",
        tone=tone,
    )


def render_welcome_section(
    *,
    has_dataset: bool,
    has_scored: bool,
    active_label: str,
    on_load_demo: Callable[[], None],
) -> None:
    """Render the adaptive Overview welcome panel (first-time onboarding vs active-dataset next steps)."""
    tour_done = bool(get_state("tour_completed"))
    tour_active = bool(get_state("tour_active"))

    if not has_dataset:
        st.markdown(
            '<div class="ul-welcome-panel">'
            '<div class="ul-welcome-eyebrow">Causal Marketing Workbench</div>'
            '<div class="ul-welcome-title">Welcome to Uplift Lab</div>'
            '<p class="ul-welcome-lead">'
            "Discover which customers are most likely to respond to your campaigns &mdash; and, more importantly, "
            "who is likely to respond <strong>because</strong> of them."
            "</p>"
            '<p class="ul-welcome-sub">'
            "Uplift Lab helps you explore causal machine learning, estimate individual treatment effects, "
            "compare five frozen uplift models, and simulate data-driven campaign targeting policies."
            "</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns([0.36, 0.32, 0.32], gap="small")
        with c1:
            if st.button(
                "Load Demo Benchmark",
                type="primary",
                key="overview_load_demo_benchmark",
                use_container_width=True,
                help="Loads SHA-256-verified synthetic CP10 Test B (20,000 customers) with known ground truth — not real production data.",
            ):
                on_load_demo()
        with c2:
            tour_lbl = "Restart Quick Tour" if tour_done else "Take a Quick Tour"
            if st.button(
                tour_lbl,
                type="secondary",
                key="overview_start_tour_btn",
                use_container_width=True,
                disabled=tour_active,
                help="Walk through Uplift Lab's 5-step workflow inline without leaving the workspace.",
            ):
                start_tour()
                st.rerun()
        with c3:
            if st.button(
                "Open Help & Learning Centre",
                type="secondary",
                key="overview_open_help_btn",
                use_container_width=True,
                help="Browse plain-language guides to uplift modelling, metrics, and application workflows.",
            ):
                navigate_to_page("help_centre")
        return

    # Adaptive post-load guided next steps (no intrusive repeat welcome banner)
    next_step_text = (
        "Models are scored — simulate campaign budgets in Campaign Simulator or verify causal performance in Causal Evaluation."
        if has_scored
        else "Your dataset is loaded and validated. Next, inspect feature quality in Data Explorer or score customers in Model Lab."
    )
    st.markdown(
        '<div class="ul-welcome-panel">'
        '<div class="ul-welcome-eyebrow">Workspace Active &middot; Recommended Next Steps</div>'
        f'<div class="ul-welcome-title" style="font-size:1.08rem;">Ready to analyse: {html.escape(active_label)}</div>'
        f'<p class="ul-welcome-sub">{html.escape(next_step_text)}</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    steps_cfg = [
        (
            "1. Explore Data",
            "Audit schema quality, OOD shifts, and feature distributions.",
            badge_html("Ready", "positive"),
            "Open Data Explorer",
            "overview_next_data_explorer",
            "data_explorer",
            "secondary",
        ),
        (
            "2. Compare Models",
            "Generate uplift scores, deciles, and customer profiles.",
            badge_html("Scored", "positive") if has_scored else badge_html("Next Step", "info"),
            "Open Model Lab",
            "overview_next_model_lab",
            "model_lab",
            "secondary" if has_scored else "primary",
        ),
        (
            "3. Simulate Campaign",
            "Test targeting budgets, costs, net return, and ROI.",
            badge_html("Next Step", "info") if has_scored else badge_html("After Scoring", "neutral"),
            "Open Simulator",
            "overview_next_simulator",
            "campaign_simulator",
            "primary" if has_scored else "secondary",
        ),
        (
            "4. Evaluate Models",
            "Audit synthetic ground truth or observational R-Loss & balance.",
            badge_html("Available", "info"),
            "Open Causal Evaluation",
            "overview_next_causal_eval",
            "causal_evaluation",
            "secondary",
        ),
    ]

    cols = st.columns(4, gap="small")
    for col, (st_title, st_desc, st_badge, btn_lbl, btn_key, pg_key, btn_type) in zip(cols, steps_cfg):
        with col:
            st.markdown(
                '<div class="ul-workflow-step">'
                f'<div style="display:flex;align-items:center;justify-content:space-between;gap:0.35rem;margin-bottom:0.3rem;">'
                f'<span style="font-size:0.84rem;font-weight:600;color:var(--ul-text-primary);">{html.escape(st_title)}</span>'
                f"{st_badge}"
                "</div>"
                f'<div style="font-size:0.78rem;line-height:1.45;color:var(--ul-text-secondary);">{html.escape(st_desc)}</div>'
                "</div>",
                unsafe_allow_html=True,
            )
            if st.button(btn_lbl, type=btn_type, key=btn_key, use_container_width=True):  # type: ignore[arg-type]
                navigate_to_page(pg_key)
