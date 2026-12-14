"""Phase 4D.2 regression tests for visual consistency, safe HTML tables/callouts, currency, and CSS selectors."""

from __future__ import annotations

import pandas as pd
import pytest

from app.components import (
    MetricItem,
    build_brand_logo_svg,
    build_compact_table_html,
    format_currency,
    format_safe_inline_code,
)
from app.theme import DARK_THEME, LIGHT_THEME, build_theme_css


def test_format_currency_negative_commas_and_edge_cases():
    assert format_currency(-1613.27) == "-$1,613.27"
    assert format_currency(20258.84) == "$20,258.84"
    assert format_currency(15276.35, signed=True) == "+$15,276.35"
    assert format_currency(-0.001) == "$0.00"
    assert format_currency(0.0) == "$0.00"
    assert format_currency(float("nan")) == "N/A"
    assert format_currency(float("inf")) == "N/A"
    assert "$-" not in format_currency(-1613.27)


def test_format_safe_inline_code_converts_backticks_and_escapes_xss():
    raw = "Partition (`cp10_fresh_holdout_testB`) uses `<script>alert(1)</script>` and <b>bold</b>."
    rendered = format_safe_inline_code(raw)
    assert '<code class="ul-inline-code">cp10_fresh_holdout_testB</code>' in rendered
    assert '<code class="ul-inline-code">&lt;script&gt;alert(1)&lt;/script&gt;</code>' in rendered
    assert "&lt;b&gt;bold&lt;/b&gt;" in rendered
    assert "<script>" not in rendered
    assert "<b>" not in rendered
    assert "`" not in rendered


def test_build_compact_table_html_is_xss_safe_and_theme_tokenized():
    df = pd.DataFrame(
        [
            {"Name": "X-Learner <img src=x onerror=alert(1)>", "Status": "PASS", "Net": -1613.27, "Digest": "abc12345"},
            {"Name": "S-Learner", "Status": "Failed", "Net": 20258.84, "Digest": "def67890"},
        ]
    )
    html_out = build_compact_table_html(
        df,
        headers={"Name": "Model <hdr>", "Status": "Integrity", "Net": "Est. Net", "Digest": "SHA-256"},
        formatters={"Net": lambda v: format_currency(v)},
        numeric_cols=["Net"],
        code_cols=["Digest"],
        badge_cols=["Status"],
    )
    assert "<table class=\"ul-table\">" in html_out
    assert "&lt;img src=x onerror=alert(1)&gt;" in html_out
    assert "<img " not in html_out
    assert "&lt;hdr&gt;" in html_out
    assert "-$1,613.27" in html_out
    assert "$20,258.84" in html_out
    assert 'class="ul-badge ul-badge-positive"' in html_out
    assert 'class="ul-badge ul-badge-danger"' in html_out
    assert 'class="ul-code-cell"' in html_out
    assert 'class="ul-num"' in html_out

    empty_html = build_compact_table_html(pd.DataFrame(), empty_message="No rows <empty>")
    assert "&lt;empty&gt;" in empty_html


def test_metric_item_defaults_delta_arrow_off():
    item = MetricItem(label="Active Dataset", value="Loaded", delta="CP10 Test B")
    assert item.delta_arrow == "off"
    assert item.delta_color == "off"


@pytest.mark.parametrize("tokens", [DARK_THEME, LIGHT_THEME])
def test_brand_logo_svg_and_remediated_theme_css_selectors(tokens):
    svg = build_brand_logo_svg(tokens)
    assert svg.startswith("<svg ") and svg.endswith("</svg>")
    assert "Uplift Lab" in svg
    assert "CP10 FROZEN" in svg
    assert tokens.accent in svg
    assert tokens.text_primary in svg

    css = build_theme_css(tokens)
    for expected_selector in (
        '[data-testid="stAppDeployButton"]',
        '[data-testid="stMetricDelta"]',
        '[data-testid="stNumberInputStepDown"]',
        '[data-testid="stBaseButton-segmented_control"]',
        '[data-testid="stBaseButton-segmented_controlActive"]',
        '[data-testid="stButtonGroup"] button[aria-checked="false"]',
        '[data-testid="stButtonGroup"] button[aria-checked="true"]',
        '[data-testid="stMultiSelect"] [data-baseweb="tag"]',
        '[data-testid="stTabs"] [data-baseweb="tab-highlight"]',
        '[data-testid="stTooltipIcon"]',
        ".ul-table-wrap",
        ".ul-pipeline-grid",
        ".ul-inline-code",
    ):
        assert expected_selector in css, f"Missing selector {expected_selector} in {tokens.mode} CSS"
