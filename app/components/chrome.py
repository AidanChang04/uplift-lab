"""Shared page header and persistent sidebar chrome (workspace status + Dark/Light switch)."""

from __future__ import annotations

import html

import streamlit as st

from app.state import clear_active_dataset, get_state, set_theme_mode, start_tour
from app.theme import ThemeTokens
from src.app_core.config import MODEL_SPECS

from .badges import badge_html, epistemic_mode_badge_html


def build_brand_logo_svg(tokens: ThemeTokens) -> str:
    """Build a crisp Linear/Vercel-style theme-synchronized SVG brand mark for st.logo()."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="210" height="32" viewBox="0 0 210 32">'
        f'<rect x="1" y="4" width="24" height="24" rx="6" fill="{tokens.accent}" />'
        f'<path d="M7.5 19.5 L12.5 12.5 L16 16 L19.5 11" fill="none" stroke="#FFFFFF" stroke-width="2.2" '
        f'stroke-linecap="round" stroke-linejoin="round" />'
        f'<circle cx="19.5" cy="11" r="1.8" fill="#FFFFFF" />'
        f'<text x="34" y="21.5" fill="{tokens.text_primary}" font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif" '
        f'font-size="16" font-weight="600" letter-spacing="-0.3">Uplift Lab</text>'
        f'<rect x="122" y="7" width="80" height="18" rx="4" fill="{tokens.bg_surface_elevated}" stroke="{tokens.border_strong}" stroke-width="1" />'
        f'<text x="162" y="19.5" text-anchor="middle" fill="{tokens.text_secondary}" '
        f'font-family="JetBrains Mono, Consolas, monospace" font-size="9.5" font-weight="600">CP10 FROZEN</text>'
        f"</svg>"
    )


def render_sidebar_logo(tokens: ThemeTokens) -> None:
    """Render Uplift Lab brand mark natively at the top of the sidebar above st.navigation (QA-14)."""
    st.logo(build_brand_logo_svg(tokens), size="large")


def render_page_header(title: str, subtitle: str) -> None:
    """Render a crisp single-H1 page header with active epistemic provenance badge."""
    validated = get_state("active_validated_dataset")
    mode = get_state("active_operating_mode")
    has_dataset = validated is not None
    is_verified = bool(validated.is_registry_verified_benchmark) if validated is not None else False
    benchmark_id = validated.benchmark_id if validated is not None else None

    mode_badge = epistemic_mode_badge_html(
        mode,
        is_registry_verified=is_verified,
        benchmark_id=benchmark_id,
        has_dataset=has_dataset,
    )
    st.markdown(
        f'<div class="ul-page-header">'
        f'<div><h1>{html.escape(title)}</h1>'
        f'<p class="ul-page-subtitle">{html.escape(subtitle)}</p></div>'
        f'<div style="display:flex;align-items:center;gap:0.4rem;flex-wrap:wrap;">{mode_badge}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_sidebar_chrome() -> None:
    """Render active workspace status card and Dark/Light theme switcher below sidebar navigation."""
    with st.sidebar:
        # Active dataset & operating-mode status summary
        validated = get_state("active_validated_dataset")
        report = get_state("active_validation_report")
        label = str(get_state("active_dataset_label"))
        mode = get_state("active_operating_mode")
        primary_id = str(get_state("primary_model_id"))
        primary_name = MODEL_SPECS[primary_id].display_name if primary_id in MODEL_SPECS else primary_id

        if validated is not None and report is not None:
            status_badge = epistemic_mode_badge_html(
                mode,
                is_registry_verified=validated.is_registry_verified_benchmark,
                benchmark_id=validated.benchmark_id,
                has_dataset=True,
            )
            detail_line = f'<span class="ul-mono">{report.n_rows:,}</span> rows &middot; OOD: <span class="ul-mono">{report.n_ood_rows:,}</span>'
        else:
            status_badge = badge_html("No Dataset Loaded", "neutral")
            detail_line = "Load demo benchmark or upload CSV/Parquet"

        st.markdown(
            '<div class="ul-sidebar-card">'
            '<div class="ul-sidebar-label">Active Workspace</div>'
            f'<div style="font-weight:500;margin-bottom:0.35rem;">{html.escape(label)}</div>'
            f'<div style="margin-bottom:0.35rem;">{status_badge}</div>'
            f'<div style="color:var(--ul-text-secondary);">{detail_line}</div>'
            f'<div style="color:var(--ul-text-muted);margin-top:0.3rem;">Primary Model: <span class="ul-mono">{html.escape(primary_name)}</span></div>'
            "</div>",
            unsafe_allow_html=True,
        )

        if validated is not None:
            if st.button("Clear Active Dataset", key="sidebar_clear_dataset", use_container_width=True):
                clear_active_dataset()
                st.rerun()

        st.divider()

        # Obvious Dark / Light theme switch (Dark default, single-pass via on_change)
        current_theme = str(get_state("theme_mode"))
        options = ["Dark", "Light"]
        default_label = "Dark" if current_theme == "dark" else "Light"

        def _sync_theme_from_switch() -> None:
            val = st.session_state.get("sidebar_theme_switch")
            if isinstance(val, str) and val.lower() in ("dark", "light"):
                set_theme_mode(val.lower())

        chosen = st.segmented_control(
            "Appearance",
            options=options,
            default=default_label,
            key="sidebar_theme_switch",
            selection_mode="single",
            on_change=_sync_theme_from_switch,
        )
        if chosen is not None and chosen.lower() != current_theme:
            set_theme_mode(chosen.lower())
            st.rerun()

        # Subtle sidebar Help & Guided Tour restart controls (always reachable from any page)
        st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
        h_l, h_r = st.columns(2, gap="small")
        with h_l:
            tour_label = "Restart Tour" if bool(get_state("tour_completed")) else "Quick Tour"
            if st.button(tour_label, key="sidebar_quick_tour_btn", use_container_width=True):
                start_tour()
                st.rerun()
        with h_r:
            if st.button("Help Guide", key="sidebar_help_btn", use_container_width=True):
                pages_map = st.session_state.get("_nav_pages", {})
                if "help_centre" in pages_map:
                    st.switch_page(pages_map["help_centre"])
