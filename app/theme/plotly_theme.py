"""Shared Plotly layout and theme synchronization using ThemeTokens."""

from __future__ import annotations

from typing import Any, Dict, Optional

import plotly.graph_objects as go

from .tokens import ThemeTokens

PLOTLY_CONFIG: Dict[str, Any] = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": [
        "lasso2d",
        "select2d",
        "autoScale2d",
        "hoverClosestCartesian",
        "hoverCompareCartesian",
        "toggleSpikelines",
    ],
}


def build_plotly_layout(
    tokens: ThemeTokens,
    *,
    title: Optional[str] = None,
    height: int = 360,
    show_legend: bool = True,
    xaxis_title: Optional[str] = None,
    yaxis_title: Optional[str] = None,
    show_xgrid: bool = False,
    show_ygrid: bool = True,
    hovermode: str = "x unified",
) -> Dict[str, Any]:
    """Build a theme-synchronized Plotly layout dict conforming to DESIGN.md."""
    top_margin = 76 if (title and show_legend) else (54 if title else 36)
    layout: Dict[str, Any] = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "height": height,
        "font": {
            "family": tokens.font_sans,
            "size": 12,
            "color": tokens.text_primary,
        },
        "margin": {"l": 48, "r": 24, "t": top_margin, "b": 44},
        "hovermode": hovermode,
        "hoverlabel": {
            "bgcolor": tokens.bg_surface_elevated,
            "bordercolor": tokens.border_strong,
            "font": {
                "family": tokens.font_mono,
                "size": 12,
                "color": tokens.text_primary,
            },
        },
        "showlegend": show_legend,
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11.5, "color": tokens.text_secondary},
        },
        "xaxis": {
            "title": {"text": xaxis_title, "font": {"size": 12, "color": tokens.text_secondary}} if xaxis_title else None,
            "showgrid": show_xgrid,
            "gridcolor": tokens.chart_grid,
            "gridwidth": 1,
            "zeroline": False,
            "linecolor": tokens.border_subtle,
            "tickfont": {"family": tokens.font_mono, "size": 11, "color": tokens.text_secondary},
        },
        "yaxis": {
            "title": {"text": yaxis_title, "font": {"size": 12, "color": tokens.text_secondary}} if yaxis_title else None,
            "showgrid": show_ygrid,
            "gridcolor": tokens.chart_grid,
            "gridwidth": 1,
            "zeroline": True,
            "zerolinecolor": tokens.chart_zero_line,
            "zerolinewidth": 1,
            "linecolor": tokens.border_subtle,
            "tickfont": {"family": tokens.font_mono, "size": 11, "color": tokens.text_secondary},
        },
    }
    if title:
        layout["title"] = {
            "text": title,
            "x": 0.0,
            "xanchor": "left",
            "y": 0.97,
            "yanchor": "top",
            "pad": {"b": 8},
            "font": {"size": 14, "color": tokens.text_primary},
        }
    return layout


def apply_plotly_theme(
    fig: go.Figure,
    tokens: ThemeTokens,
    *,
    title: Optional[str] = None,
    height: int = 360,
    show_legend: bool = True,
    xaxis_title: Optional[str] = None,
    yaxis_title: Optional[str] = None,
    show_xgrid: bool = False,
    show_ygrid: bool = True,
    hovermode: str = "x unified",
) -> go.Figure:
    """Apply Uplift Lab's active Dark/Light theme layout onto a Plotly Figure."""
    fig.update_layout(
        **build_plotly_layout(
            tokens,
            title=title,
            height=height,
            show_legend=show_legend,
            xaxis_title=xaxis_title,
            yaxis_title=yaxis_title,
            show_xgrid=show_xgrid,
            show_ygrid=show_ygrid,
            hovermode=hovermode,
        )
    )
    return fig
