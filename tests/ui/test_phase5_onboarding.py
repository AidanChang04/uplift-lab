"""Phase 5 regression tests: Onboarding, 5-Step Guided Tour, Help & Learning Centre, Contextual Tips, and Next Steps."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.components import TOUR_STEPS
from app.state import (
    clear_action_notice,
    clear_active_dataset,
    finish_tour,
    init_session_state,
    next_tour_step,
    prev_tour_step,
    set_action_notice,
    skip_tour,
    start_tour,
)
from app.theme import DARK_THEME, LIGHT_THEME, build_theme_css

APP_MAIN_PATH = str(Path(__file__).resolve().parents[2] / "app" / "main.py")


def test_guided_tour_state_machine_navigation_completion_skip_and_restart():
    store = {}
    init_session_state(store)
    assert store["tour_active"] is False
    assert store["tour_step"] == 0
    assert store["tour_completed"] is False
    assert store["tour_dismissed"] is False
    assert store["onboarding_completed"] is False
    assert len(TOUR_STEPS) == 5

    # Start tour & test clamping on Previous at step 0
    start_tour(store)
    assert store["tour_active"] is True
    assert store["tour_step"] == 0
    assert prev_tour_step(store) == 0

    # Advance through all steps 0 -> 1 -> 2 -> 3 -> 4 -> finish
    assert next_tour_step(state=store) == 1
    assert next_tour_step(state=store) == 2
    assert prev_tour_step(store) == 1
    assert next_tour_step(state=store) == 2
    assert next_tour_step(state=store) == 3
    assert next_tour_step(state=store) == 4
    assert store["tour_active"] is True

    # Final step completes tour and marks onboarding completed
    next_tour_step(state=store)
    assert store["tour_active"] is False
    assert store["tour_completed"] is True
    assert store["onboarding_completed"] is True

    # Restart and skip cleanly
    start_tour(store)
    assert store["tour_active"] is True
    assert store["tour_step"] == 0
    skip_tour(store)
    assert store["tour_active"] is False
    assert store["tour_dismissed"] is True

    # Explicit finish helper works directly
    start_tour(store)
    finish_tour(store)
    assert store["tour_active"] is False
    assert store["tour_completed"] is True


def test_action_notice_cleared_on_dataset_reset():
    store = {}
    init_session_state(store)
    set_action_notice(
        title="Dataset Ready",
        body="Head to Model Lab.",
        next_page="model_lab",
        next_label="Go to Model Lab",
        state=store,
    )
    assert store["last_action_notice"] is not None
    assert store["last_action_notice"]["title"] == "Dataset Ready"

    clear_active_dataset(store)
    assert store["last_action_notice"] is None

    set_action_notice(title="Scored", body="Done.", state=store)
    clear_action_notice(store)
    assert store["last_action_notice"] is None


def test_phase5_css_tokens_present_in_dark_and_light_themes():
    for tokens in (DARK_THEME, LIGHT_THEME):
        css = build_theme_css(tokens)
        for cls in (".ul-welcome-panel", ".ul-tour-card", ".ul-tour-pill", ".ul-workflow-step", ".ul-guide-item"):
            assert cls in css, f"Missing Phase 5 CSS class {cls} in {tokens.mode}"


def test_apptest_first_time_onboarding_tour_lifecycle_and_adaptive_overview():
    """Verify welcome section, full 5-step tour navigation/completion/restart/skip, and post-load adaptive Overview."""
    at = AppTest.from_file(APP_MAIN_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # 1. First-time empty Overview shows welcoming message & primary/secondary actions
    joined_md = "\n".join(m.value for m in at.markdown)
    assert "Welcome to Uplift Lab" in joined_md
    assert "What does this mean?" in "\n".join(e.label for e in at.expander)
    assert at.button(key="overview_load_demo_benchmark").label == "Load Demo Benchmark"
    assert at.button(key="overview_start_tour_btn").label == "Take a Quick Tour"

    # 2. Launch 5-step Guided Tour, navigate Next -> Prev -> Finish
    at.button(key="overview_start_tour_btn").click().run()
    assert not at.exception
    assert at.session_state["tour_active"] is True
    assert at.session_state["tour_step"] == 0
    assert any("Step 1 of 5" in m.value for m in at.markdown)

    at.button(key="overview_tour_next_btn").click().run()
    assert at.session_state["tour_step"] == 1
    assert any("Step 2 of 5" in m.value for m in at.markdown)

    at.button(key="overview_tour_prev_btn").click().run()
    assert at.session_state["tour_step"] == 0

    for _ in range(4):
        at.button(key="overview_tour_next_btn").click().run()
    assert at.session_state["tour_step"] == 4
    assert at.button(key="overview_tour_next_btn").label == "Finish Tour"

    at.button(key="overview_tour_next_btn").click().run()
    assert not at.exception
    assert at.session_state["tour_active"] is False
    assert at.session_state["tour_completed"] is True

    # 3. Restart tour from sidebar and skip cleanly
    at.sidebar.button(key="sidebar_quick_tour_btn").click().run()
    assert at.session_state["tour_active"] is True
    at.button(key="overview_tour_skip_btn").click().run()
    assert at.session_state["tour_active"] is False
    assert at.session_state["tour_dismissed"] is True

    # 4. Load Demo Benchmark -> initial welcome banner replaced by adaptive Next Steps & confirmation notice
    at.button(key="overview_load_demo_benchmark").click().run()
    assert not at.exception
    assert at.session_state["active_validated_dataset"] is not None
    assert at.session_state["onboarding_completed"] is True
    post_md = "\n".join(m.value for m in at.markdown)
    assert "Welcome to Uplift Lab" not in post_md
    assert "Ready to analyse:" in post_md
    assert "Dataset Ready" in post_md
    assert at.button(key="overview_next_model_lab").label == "Open Model Lab"


def test_apptest_help_centre_tabs_tour_restart_and_dual_theme():
    """Verify Help & Learning Centre navigation, 4 organized tabs, tour trigger, and Dark/Light switching."""
    at = AppTest.from_file(APP_MAIN_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # Navigate to Help & Learning Centre from Overview CTA
    at.button(key="overview_open_help_btn").click().run()
    assert not at.exception
    assert any("Help &amp; Learning Centre" in m.value for m in at.markdown)
    assert len(at.tabs) == 4
    assert [t.label for t in at.tabs] == [
        "Getting Started",
        "Understanding Uplift Modelling",
        "Using the Application",
        "Understanding Results",
    ]
    joined_md = "\n".join(m.value for m in at.markdown)
    assert "Persuadable" in joined_md
    assert "Do-Not-Disturb" in joined_md
    assert "Propensity-OR-LogitBoost" in joined_md

    # Start tour directly from Help Centre & toggle Light -> Dark cleanly
    at.button(key="hc_start_tour_btn").click().run()
    assert not at.exception
    assert at.session_state["tour_active"] is True

    at.sidebar.button_group(key="sidebar_theme_switch").select("Light").run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "light"

    at.sidebar.button_group(key="sidebar_theme_switch").select("Dark").run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "dark"
