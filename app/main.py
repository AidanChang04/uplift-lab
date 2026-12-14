"""Uplift Lab — Shared Streamlit 1.68 entrypoint (callable st.Page + st.navigation)."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure repository root is importable when invoked via `streamlit run app/main.py`
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import streamlit as st

from app.components import render_sidebar_chrome, render_sidebar_logo
from app.views import (
    campaign_simulator,
    causal_evaluation,
    data_explorer,
    help_centre,
    model_lab,
    model_system,
    overview,
)
from app.state import get_state, init_session_state
from app.theme import apply_theme, get_theme_tokens


def main() -> None:
    st.set_page_config(
        page_title="Uplift Lab",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()
    tokens = get_theme_tokens(str(get_state("theme_mode")))
    apply_theme(tokens)
    render_sidebar_logo(tokens)

    pg_overview = st.Page(overview.render, title="Overview", url_path="overview", default=True)
    pg_data = st.Page(data_explorer.render, title="Data Explorer", url_path="data-explorer")
    pg_model_lab = st.Page(model_lab.render, title="Model Lab", url_path="model-lab")
    pg_simulator = st.Page(campaign_simulator.render, title="Campaign Simulator", url_path="campaign-simulator")
    pg_causal = st.Page(causal_evaluation.render, title="Causal Evaluation", url_path="causal-evaluation")
    pg_system = st.Page(model_system.render, title="Model & System", url_path="model-system")
    pg_help = st.Page(help_centre.render, title="Help & Learning Centre", url_path="help-centre")

    st.session_state["_nav_pages"] = {
        "overview": pg_overview,
        "data_explorer": pg_data,
        "model_lab": pg_model_lab,
        "campaign_simulator": pg_simulator,
        "causal_evaluation": pg_causal,
        "model_system": pg_system,
        "help_centre": pg_help,
    }

    pages = {
        "Workspace": [pg_overview, pg_data],
        "Modelling & Decisions": [pg_model_lab, pg_simulator],
        "Verification & Governance": [pg_causal, pg_system],
        "Resources": [pg_help],
    }

    pg = st.navigation(pages, position="sidebar")
    render_sidebar_chrome()
    pg.run()


main()
