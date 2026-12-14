"""Standardized st.dataframe wrapper, theme-aware compact HTML tables, currency formatting, and CSV export."""

from __future__ import annotations

import html
import math
from typing import Any, Callable, Dict, Optional, Sequence, Set, Union

import pandas as pd
import streamlit as st

from .badges import badge_html


def format_currency(value: Any, *, signed: bool = False) -> str:
    """Format numeric currency cleanly as -$1,613.27 / $20,258.84 (never $-1613.27)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(v):
        return "N/A"
    if abs(v) < 0.005:
        return "$0.00"
    if v < 0.0:
        return f"-${abs(v):,.2f}"
    prefix = "+$" if signed else "$"
    return f"{prefix}{v:,.2f}"


def _status_badge_tone(val: str) -> str:
    low = val.strip().lower()
    if low in {"pass", "verified", "yes", "true", "supported"}:
        return "positive"
    if low in {"fail", "failed", "error", "missing", "mismatch"}:
        return "danger"
    if low in {"available", "active"}:
        return "info"
    if low in {"warning", "caution", "previously evaluated"}:
        return "warning"
    return "neutral"


def build_compact_table_html(
    df: pd.DataFrame,
    *,
    headers: Optional[Dict[str, str]] = None,
    formatters: Optional[Dict[str, Callable[[Any], str]]] = None,
    numeric_cols: Optional[Sequence[str]] = None,
    code_cols: Optional[Sequence[str]] = None,
    badge_cols: Optional[Sequence[str]] = None,
    wrap_cols: Optional[Sequence[str]] = None,
    empty_message: str = "No rows to display.",
) -> str:
    """Build an XSS-safe, theme-aware static HTML table using --ul-* CSS tokens.

    Intended strictly for compact summary, policy, governance, and integrity tables
    (not large interactive customer-level tables).
    """
    if df.empty:
        return (
            '<div class="ul-table-wrap" style="padding:0.75rem 0.9rem;color:var(--ul-text-secondary);font-size:0.8rem;">'
            f"{html.escape(empty_message)}"
            "</div>"
        )

    header_map = headers or {}
    fmt_map = formatters or {}
    code_set: Set[str] = set(code_cols or ())
    badge_set: Set[str] = set(badge_cols or ())
    wrap_set: Set[str] = set(wrap_cols or ())

    if numeric_cols is not None:
        num_set: Set[str] = set(numeric_cols)
    else:
        num_set = {
            c
            for c in df.columns
            if c not in code_set
            and c not in badge_set
            and pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])
        }

    head_cells = []
    for col in df.columns:
        label = header_map.get(col, str(col))
        cls = ' class="ul-num"' if col in num_set else ""
        head_cells.append(f"<th{cls}>{html.escape(label)}</th>")

    body_rows = []
    for _, row in df.iterrows():
        cells = []
        for col in df.columns:
            raw = row[col]
            if col in fmt_map:
                text = str(fmt_map[col](raw))
            elif pd.isna(raw):
                text = "—"
            elif isinstance(raw, bool):
                text = "Yes" if raw else "No"
            else:
                text = str(raw)

            if col in badge_set:
                cell_inner = badge_html(text, _status_badge_tone(text))
                cells.append(f"<td>{cell_inner}</td>")
            else:
                classes = []
                if col in num_set:
                    classes.append("ul-num")
                if col in code_set:
                    classes.append("ul-code-cell")
                if col in wrap_set:
                    classes.append("ul-wrap")
                cls_attr = f' class="{" ".join(classes)}"' if classes else ""
                cells.append(f"<td{cls_attr}>{html.escape(text)}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")

    return (
        '<div class="ul-table-wrap">'
        '<table class="ul-table">'
        f"<thead><tr>{''.join(head_cells)}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
        "</div>"
    )


def render_compact_table(
    df: pd.DataFrame,
    *,
    headers: Optional[Dict[str, str]] = None,
    formatters: Optional[Dict[str, Callable[[Any], str]]] = None,
    numeric_cols: Optional[Sequence[str]] = None,
    code_cols: Optional[Sequence[str]] = None,
    badge_cols: Optional[Sequence[str]] = None,
    wrap_cols: Optional[Sequence[str]] = None,
    empty_message: str = "No rows to display.",
) -> None:
    """Render an XSS-safe, theme-aware compact summary/policy/governance table."""
    st.markdown(
        build_compact_table_html(
            df,
            headers=headers,
            formatters=formatters,
            numeric_cols=numeric_cols,
            code_cols=code_cols,
            badge_cols=badge_cols,
            wrap_cols=wrap_cols,
            empty_message=empty_message,
        ),
        unsafe_allow_html=True,
    )


def render_dataframe(
    df: pd.DataFrame,
    *,
    column_config: Optional[Dict[str, Any]] = None,
    height: Optional[int] = None,
    hide_index: bool = True,
) -> None:
    """Render a standardized full-width interactive Streamlit dataframe (for large data tables)."""
    kwargs: Dict[str, Any] = {
        "hide_index": hide_index,
        "width": "stretch",
    }
    if column_config is not None:
        kwargs["column_config"] = column_config
    if height is not None:
        kwargs["height"] = height
    st.dataframe(df, **kwargs)


def render_csv_download(
    label: str,
    data: Union[pd.DataFrame, bytes],
    filename: str,
    *,
    key: str,
    help_text: Optional[str] = None,
) -> None:
    """Render a clean CSV download button."""
    payload = data if isinstance(data, bytes) else data.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=label,
        data=payload,
        file_name=filename,
        mime="text/csv",
        key=key,
        help=help_text,
    )
