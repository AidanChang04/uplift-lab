"""Unit tests for dual-theme design tokens, WCAG AA contrast, CSS, and Plotly synchronization."""

from __future__ import annotations

from dataclasses import fields

import plotly.graph_objects as go
import pytest

from app.theme import (
    DARK_THEME,
    LIGHT_THEME,
    MODEL_COLORS_DARK,
    MODEL_COLORS_LIGHT,
    ThemeTokens,
    apply_plotly_theme,
    build_plotly_layout,
    build_theme_css,
    contrast_ratio,
    get_model_color,
    get_theme_tokens,
)
from src.app_core.config import MODEL_SPECS


def test_dark_and_light_themes_share_exact_token_contract():
    token_fields = [f.name for f in fields(ThemeTokens)]
    for name in token_fields:
        assert getattr(DARK_THEME, name)
        assert getattr(LIGHT_THEME, name)
    assert get_theme_tokens("dark") == DARK_THEME
    assert get_theme_tokens("LIGHT") == LIGHT_THEME
    with pytest.raises(ValueError, match="Unsupported theme mode"):
        get_theme_tokens("solarized")


@pytest.mark.parametrize("tokens", [DARK_THEME, LIGHT_THEME])
def test_wcag_aa_contrast_ratios_in_both_themes(tokens: ThemeTokens):
    # Primary, secondary, and muted text must achieve >= 4.5:1 against both canvas and primary surface
    for bg in (tokens.bg_canvas, tokens.bg_surface, tokens.bg_sidebar):
        assert contrast_ratio(tokens.text_primary, bg) >= 12.0, f"{tokens.mode} primary on {bg}"
        assert contrast_ratio(tokens.text_secondary, bg) >= 6.0, f"{tokens.mode} secondary on {bg}"
        assert contrast_ratio(tokens.text_muted, bg) >= 4.5, f"{tokens.mode} muted on {bg}"
    # White text on primary accent button must pass >= 4.5:1
    assert contrast_ratio("#FFFFFF", tokens.accent) >= 4.5


def test_permanent_model_colors_and_plotly_sync():
    assert set(MODEL_COLORS_DARK.keys()) == set(MODEL_SPECS.keys())
    assert set(MODEL_COLORS_LIGHT.keys()) == set(MODEL_SPECS.keys())
    for mid, spec in MODEL_SPECS.items():
        assert get_model_color(mid, "dark") == get_model_color(spec.display_name, "dark")
        assert get_model_color(mid, "light") == get_model_color(spec.display_name, "light")

    assert get_model_color("Oracle (true_uplift)", "dark") == DARK_THEME.oracle_color
    assert get_model_color("Random Baseline", "light") == LIGHT_THEME.random_color

    for tokens in (DARK_THEME, LIGHT_THEME):
        layout = build_plotly_layout(tokens, title="Test Chart", height=320, xaxis_title="X", yaxis_title="Y")
        assert layout["paper_bgcolor"] == "rgba(0,0,0,0)"
        assert layout["font"]["color"] == tokens.text_primary
        assert layout["yaxis"]["gridcolor"] == tokens.chart_grid

        fig = go.Figure(data=[go.Scatter(x=[0, 1], y=[0, 1])])
        apply_plotly_theme(fig, tokens, title="Synced")
        assert fig.layout.font.color == tokens.text_primary


def test_theme_css_includes_a11y_focus_reduced_motion_and_tabular_nums():
    for tokens in (DARK_THEME, LIGHT_THEME):
        css = build_theme_css(tokens)
        assert tokens.bg_canvas in css
        assert tokens.accent in css
        assert ":focus-visible" in css
        assert "prefers-reduced-motion: reduce" in css
        assert "tabular-nums" in css
