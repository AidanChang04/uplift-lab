"""Restrained metric strip component with tabular numeric formatting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import streamlit as st


@dataclass(frozen=True)
class MetricItem:
    """Single KPI metric entry for a top summary strip (keep to 3–5 per view)."""

    label: str
    value: str
    delta: Optional[str] = None
    delta_color: str = "off"
    delta_arrow: str = "off"
    help_text: Optional[str] = None


def render_metric_strip(items: Sequence[MetricItem]) -> None:
    """Render a compact horizontal strip of 1–5 metrics using native st.metric."""
    if not items:
        return
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        with col:
            st.metric(
                label=item.label,
                value=item.value,
                delta=item.delta,
                delta_color=item.delta_color,  # type: ignore[arg-type]
                delta_arrow=item.delta_arrow,  # type: ignore[arg-type]
                help=item.help_text,
            )
