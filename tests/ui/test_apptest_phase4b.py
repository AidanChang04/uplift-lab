"""Streamlit AppTest integration tests for Phase 4B (Shell, Dual Theme, Overview, Data Explorer)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from app.components.charts import build_feature_distribution_chart, build_feature_shift_chart
from app.services import make_sample_csv_template, validate_uploaded_dataset
from app.state import set_active_dataset
from app.theme import DARK_THEME, LIGHT_THEME
from src.app_core.config import OperatingMode

APP_MAIN_PATH = str(Path(__file__).resolve().parents[2] / "app" / "main.py")


def test_app_startup_defaults_no_dataset_dark_theme_and_demo_benchmark_load():
    at = AppTest.from_file(APP_MAIN_PATH, default_timeout=15)
    at.run()

    assert not at.exception
    assert at.session_state["theme_mode"] == "dark"
    assert at.session_state["active_validated_dataset"] is None
    assert at.session_state["active_dataset_label"] == "No dataset loaded"

    # Prominent Load Demo Benchmark button exists and clearly loads synthetic verified CP10 Test B
    demo_btn = at.button(key="overview_load_demo_benchmark")
    assert demo_btn.label == "Load Demo Benchmark"
    demo_btn.click().run()

    assert not at.exception
    validated = at.session_state["active_validated_dataset"]
    assert validated is not None
    assert validated.is_registry_verified_benchmark is True
    assert validated.benchmark_id == "cp10_fresh_holdout_testB"
    assert len(validated.features_raw) == 20_000
    assert at.session_state["active_operating_mode"] == OperatingMode.GROUND_TRUTH_BENCHMARK

    # Sidebar theme switch toggles Dark -> Light -> Dark via real widget interaction without losing dataset
    at.button_group(key="sidebar_theme_switch").select("Light").run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "light"
    assert at.session_state["active_validated_dataset"] is not None

    at.button_group(key="sidebar_theme_switch").select("Dark").run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "dark"

    # Clear Active Dataset resets workspace cleanly while preserving theme
    at.button(key="sidebar_clear_dataset").click().run()
    assert not at.exception
    assert at.session_state["active_validated_dataset"] is None
    assert at.session_state["active_dataset_label"] == "No dataset loaded"
    assert at.session_state["theme_mode"] == "dark"


def test_data_explorer_navigation_upload_mode_guard_and_benchmark_exploration():
    at = AppTest.from_file(APP_MAIN_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    # Navigate from Overview -> Data Explorer via CTA button
    at.button(key="overview_goto_data_explorer").click().run()
    assert not at.exception

    # Verify upload operating-mode options NEVER expose Ground-Truth Benchmark
    assert any("Data Explorer" in m.value for m in at.markdown)
    upload_mode_widget = at.button_group(key="de_upload_mode")
    assert set(upload_mode_widget.options) == {"Production Scoring", "Observational Audit"}

    # Switch source to Registered Benchmark via real widget click and load Test B
    at.button_group(key="de_source_choice").select("Registered Benchmark").run()
    assert not at.exception

    at.button(key="de_load_benchmark_btn").click().run()
    assert not at.exception
    assert at.session_state["active_validated_dataset"] is not None
    assert at.session_state["active_validated_dataset"].is_registry_verified_benchmark is True
    assert len(at.tabs) == 3

    # Verify Light theme also renders Data Explorer charts & tables with zero exceptions
    at.button_group(key="sidebar_theme_switch").select("Light").run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "light"


def test_data_explorer_handles_invalid_upload_and_shifted_segment_states():
    at = AppTest.from_file(APP_MAIN_PATH, default_timeout=15)
    at.run()
    at.button(key="overview_goto_data_explorer").click().run()
    assert not at.exception

    # 1. Inject a failed validation report (missing column) via set_active_dataset
    df_bad, _ = make_sample_csv_template(n_rows=15, seed=9)
    df_bad = df_bad.drop(columns=["churn_risk"])
    rep_bad, val_bad, key_bad = validate_uploaded_dataset(df_bad, mode=OperatingMode.PRODUCTION_SCORING)
    assert not rep_bad.is_valid and val_bad is None

    set_active_dataset(
        dataset_key=key_bad,
        label="bad_upload.csv",
        source="uploaded_file",
        report=rep_bad,
        validated=val_bad,
        state=at.session_state,
    )
    at.run()
    assert not at.exception
    assert at.session_state["active_validated_dataset"] is None
    assert any("Validation Failed" in m.value for m in at.markdown)

    # 2. Inject a shifted valid segment (soft OOD warnings, all rows retained)
    df_shift, _ = make_sample_csv_template(n_rows=40, seed=11)
    df_shift["monthly_spend"] = df_shift["monthly_spend"] + 250.0  # strong batch shift + extreme
    rep_sh, val_sh, key_sh = validate_uploaded_dataset(df_shift, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep_sh.is_valid and val_sh is not None and len(rep_sh.ood_warnings) > 0

    set_active_dataset(
        dataset_key=key_sh,
        label="vip_segment.csv",
        source="uploaded_file",
        report=rep_sh,
        validated=val_sh,
        state=at.session_state,
    )
    at.run()
    assert not at.exception
    assert at.session_state["active_validated_dataset"] is not None
    assert any("Soft OOD Warnings Detected" in m.value for m in at.markdown)


def test_workspace_plotly_chart_builders_in_dark_and_light_themes():
    df_sample, _ = make_sample_csv_template(n_rows=30, seed=42)
    rep, ds, _ = validate_uploaded_dataset(df_sample, mode=OperatingMode.PRODUCTION_SCORING)
    assert rep.is_valid and ds is not None and rep.ood_feature_summary is not None

    for tokens in (DARK_THEME, LIGHT_THEME):
        fig_shift = build_feature_shift_chart(rep.ood_feature_summary, tokens)
        assert len(fig_shift.data) == 1
        assert fig_shift.layout.font.color == tokens.text_primary

        fig_cont = build_feature_distribution_chart(ds.features_raw["monthly_spend"], "monthly_spend", tokens)
        assert len(fig_cont.data) == 1

        fig_bin = build_feature_distribution_chart(ds.features_raw["contract_type"], "contract_type", tokens)
        assert len(fig_bin.data) == 2
