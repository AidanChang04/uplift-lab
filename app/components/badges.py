"""Semantic badges and epistemic callouts distinguishing simulation, observational, and benchmark modes."""

from __future__ import annotations

import html
import re
from typing import Optional

import streamlit as st

from src.app_core.config import OperatingMode, VALIDATED_BENCHMARK_DATASETS

_INLINE_CODE_RE = re.compile(r"`([^`]+)`")


def format_safe_inline_code(text: str) -> str:
    """HTML-escape dynamic text first, then wrap backtick spans in safe inline <code> tags."""
    escaped = html.escape(text)
    return _INLINE_CODE_RE.sub(r'<code class="ul-inline-code">\1</code>', escaped)


def badge_html(text: str, tone: str = "neutral") -> str:
    """Return a clean escaped HTML span for a semantic status pill."""
    valid_tones = {"positive", "warning", "danger", "info", "benchmark", "neutral"}
    safe_tone = tone if tone in valid_tones else "neutral"
    return f'<span class="ul-badge ul-badge-{safe_tone}">{html.escape(text)}</span>'


def epistemic_mode_badge_html(
    mode: OperatingMode,
    *,
    is_registry_verified: bool = False,
    benchmark_id: Optional[str] = None,
    has_dataset: bool = True,
) -> str:
    """Build epistemic provenance badge(s) clearly separating production, observational, and verified benchmark modes."""
    if not has_dataset:
        return badge_html("No Dataset Loaded", "neutral")

    if mode == OperatingMode.GROUND_TRUTH_BENCHMARK and is_registry_verified:
        badges = [badge_html("Verified Synthetic Benchmark (SHA-256)", "benchmark")]
        if benchmark_id and benchmark_id in VALIDATED_BENCHMARK_DATASETS:
            is_untouched = bool(VALIDATED_BENCHMARK_DATASETS[benchmark_id].get("is_untouched_holdout", False))
            if is_untouched:
                badges.append(badge_html("Untouched Holdout", "positive"))
            else:
                badges.append(badge_html("Previously Evaluated — Not Untouched", "warning"))
        return " ".join(badges)

    if mode == OperatingMode.OBSERVATIONAL_AUDIT:
        return badge_html("Observational Audit (No Ground Truth)", "warning")

    return badge_html("Production Scoring (Unlabeled)", "info")


def render_callout(title: str, body: str, tone: str = "info") -> None:
    """Render a minimal left-accent bordered callout box with safe inline code formatting."""
    valid_tones = {"info", "warning", "danger", "positive", "benchmark"}
    safe_tone = tone if tone in valid_tones else "info"
    safe_title = html.escape(title)
    safe_body = format_safe_inline_code(body)
    st.markdown(
        f'<div class="ul-callout ul-callout-{safe_tone}">'
        f"<strong>{safe_title}</strong><br/>{safe_body}"
        f"</div>",
        unsafe_allow_html=True,
    )
