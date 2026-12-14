"""Page 7 — Help & Learning Centre: Task-oriented onboarding, uplift concepts, and result interpretation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components import (
    navigate_to_page,
    render_callout,
    render_compact_table,
    render_contextual_guide,
    render_guided_tour,
    render_page_header,
)
from app.services import DEMO_BENCHMARK_ID, load_registered_benchmark
from app.state import get_state, set_action_notice, set_active_dataset, start_tour


def _load_demo_from_help() -> None:
    try:
        with st.spinner("Verifying SHA-256 digest and loading synthetic CP10 Test B benchmark..."):
            rep, val, key, label = load_registered_benchmark(DEMO_BENCHMARK_ID)
        set_active_dataset(
            dataset_key=key,
            label=label,
            source="registered_benchmark",
            report=rep,
            validated=val,
        )
        set_action_notice(
            title="Demo Benchmark Ready",
            body="Your dataset is ready (20,000 synthetic customers). Next, head to Model Lab to generate customer-level uplift predictions.",
            tone="positive",
            next_page="model_lab",
            next_label="Go to Model Lab",
        )
        navigate_to_page("overview")
    except Exception as exc:
        st.error(f"Could not load demo benchmark: {exc}")


def render() -> None:
    render_page_header(
        title="Help & Learning Centre",
        subtitle="Plain-language guides to uplift modelling, application workflows, and interpreting causal evaluation results.",
    )

    render_guided_tour(key_prefix="help_tour", current_page_key="help_centre")

    # Quick-action strip for restarting tour or loading sample benchmark
    validated = get_state("active_validated_dataset")
    with st.container(border=True):
        a1, a2, a3 = st.columns([0.36, 0.34, 0.30], gap="small")
        with a1:
            tour_lbl = "Restart 5-Step Guided Tour" if bool(get_state("tour_completed")) else "Start 5-Step Guided Tour"
            if st.button(
                tour_lbl,
                type="primary",
                key="hc_start_tour_btn",
                use_container_width=True,
                disabled=bool(get_state("tour_active")),
            ):
                start_tour()
                st.rerun()
        with a2:
            if validated is None:
                if st.button(
                    "Load Demo Benchmark (CP10 Test B)",
                    type="secondary",
                    key="hc_load_demo_btn",
                    use_container_width=True,
                ):
                    _load_demo_from_help()
            else:
                if st.button(
                    "Go to Model Lab",
                    type="secondary",
                    key="hc_goto_model_lab_btn",
                    use_container_width=True,
                ):
                    navigate_to_page("model_lab")
        with a3:
            if st.button(
                "Return to Overview",
                type="secondary",
                key="hc_goto_overview_btn",
                use_container_width=True,
            ):
                navigate_to_page("overview")

    tab_start, tab_concepts, tab_usage, tab_results = st.tabs(
        [
            "Getting Started",
            "Understanding Uplift Modelling",
            "Using the Application",
            "Understanding Results",
        ]
    )

    # === TAB 1: GETTING STARTED ===
    with tab_start:
        st.markdown("### What is Uplift Lab?")
        st.markdown(
            "Uplift Lab is an interactive workspace for **causal marketing analytics**. Instead of predicting only "
            "who is likely to convert, uplift models estimate how much a marketing intervention (such as a retention "
            "call or discount offer) **changes** each customer's conversion probability."
        )

        st.markdown("### Complete Your First Analysis in 5 Steps")
        workflow_df = pd.DataFrame(
            [
                {
                    "Step": "1. Load Data",
                    "Where": "Overview or Data Explorer",
                    "What You Do": "Click 'Load Demo Benchmark' (20k synthetic customers) or upload a CSV/Parquet file with the 10 canonical features.",
                },
                {
                    "Step": "2. Audit Data",
                    "Where": "Data Explorer",
                    "What You Do": "Confirm schema validation passes, inspect any soft OOD shift warnings, and compare feature distributions vs training.",
                },
                {
                    "Step": "3. Score & Rank",
                    "Where": "Model Lab",
                    "What You Do": "Score one or all five frozen CP10 models, review top-to-bottom uplift deciles, and inspect individual customer profiles.",
                },
                {
                    "Step": "4. Simulate Budget",
                    "Where": "Campaign Simulator",
                    "What You Do": "Enter conversion value, contact cost, and offer cost to compare targeting percentages (e.g., 10%, 20%, 50%, Profit-Max).",
                },
                {
                    "Step": "5. Evaluate Models",
                    "Where": "Causal Evaluation",
                    "What You Do": "Audit ground-truth accuracy on verified synthetic benchmarks or cross-fitted observational R-Loss & covariate balance.",
                },
            ]
        )
        render_compact_table(workflow_df, wrap_cols=["What You Do"])

        render_contextual_guide(
            "Quick answers — How to load your own data safely",
            [
                (
                    "What file formats and columns are supported?",
                    "CSV and Parquet files containing the 10 canonical telecom features (`tenure_months`, `monthly_spend`, "
                    "`data_usage_gb`, `call_minutes`, `complaint_count`, `contract_type`, `payment_delay`, "
                    "`engagement_score`, `churn_risk`, `campaign_eligible`). Download the 25-row Sample CSV Template in "
                    "Data Explorer to inspect the exact format.",
                ),
                (
                    "Which operating mode should I pick for uploaded data?",
                    "Choose `Production Scoring` when uploading unlabeled customers to rank and simulate campaigns. "
                    "Choose `Observational Audit` when your file also includes historical binary `treatment` and `conversion` columns.",
                ),
                (
                    "Why is Ground-Truth Benchmark mode locked for uploaded files?",
                    "Real-world customer tables never contain both counterfactual outcomes for the same customer. "
                    "Ground-truth evaluation is restricted to SHA-256-verified synthetic benchmarks (`Test A` and `Test B`).",
                ),
            ],
        )

    # === TAB 2: UNDERSTANDING UPLIFT MODELLING ===
    with tab_concepts:
        st.markdown("### Why Uplift Differs From Conversion Propensity")
        st.markdown(
            "A standard conversion model predicts `P(Y=1 | X)` — who is likely to buy. Targeting high-propensity "
            "customers often wastes budget on **Sure Things** who would convert anyway, or annoys **Do-Not-Disturb** "
            "customers whose probability drops when contacted. Uplift modelling estimates the **Individual Treatment Effect (ITE)**:"
        )
        st.code("Uplift (ITE) = P(Conversion = 1 | Treatment = 1, X) - P(Conversion = 1 | Treatment = 0, X)", language="text")

        st.markdown("#### Illustrative Example: Four Customer Archetypes")
        archetypes_df = pd.DataFrame(
            [
                {
                    "Customer Segment": "Persuadable",
                    "p_control (No Contact)": "15%",
                    "p_treatment (Contacted)": "38%",
                    "True Uplift (ITE)": "+23 pp",
                    "Targeting Action": "Target — campaign creates genuine incremental conversion.",
                },
                {
                    "Customer Segment": "Sure Thing",
                    "p_control (No Contact)": "82%",
                    "p_treatment (Contacted)": "83%",
                    "True Uplift (ITE)": "+1 pp",
                    "Targeting Action": "Low priority — converts even without spending offer/contact cost.",
                },
                {
                    "Customer Segment": "Lost Cause",
                    "p_control (No Contact)": "4%",
                    "p_treatment (Contacted)": "4%",
                    "True Uplift (ITE)": "0 pp",
                    "Targeting Action": "Skip — campaign has negligible incremental impact.",
                },
                {
                    "Customer Segment": "Do-Not-Disturb",
                    "p_control (No Contact)": "42%",
                    "p_treatment (Contacted)": "31%",
                    "True Uplift (ITE)": "-11 pp",
                    "Targeting Action": "Exclude — outreach actively reduces conversion (negative uplift).",
                },
            ]
        )
        render_compact_table(
            archetypes_df,
            numeric_cols=["p_control (No Contact)", "p_treatment (Contacted)", "True Uplift (ITE)"],
            wrap_cols=["Targeting Action"],
        )

        st.markdown("### The Five Frozen Checkpoint 10 Model Families")
        families_df = pd.DataFrame(
            [
                {
                    "Model": "S-Learner",
                    "Core Idea": "One LightGBM classifier trained with treatment as an input feature; predicts p(T=1) - p(T=0).",
                    "Strengths & Trade-offs": "Simple and well-regularized; can under-estimate weak effects if trees split rarely on treatment.",
                },
                {
                    "Model": "T-Learner",
                    "Core Idea": "Two separate LightGBM classifiers fit independently on treated and control customers.",
                    "Strengths & Trade-offs": "Flexible, but regularization differences between arms can introduce bias under confounding.",
                },
                {
                    "Model": "X-Learner",
                    "Core Idea": "Two-stage imputed-effect learner combining treated/control effect models via propensity e_hat(x).",
                    "Strengths & Trade-offs": "Strong ITE accuracy on Checkpoint 10 Test B; estimates uplift directly without p0/p1 heads.",
                },
                {
                    "Model": "DR-Learner",
                    "Core Idea": "Regresses on doubly robust AIPW pseudo-outcomes constructed from cross-fitted nuisance models.",
                    "Strengths & Trade-offs": "Theoretically doubly robust, but inverse-propensity terms increase variance in weak-overlap tails.",
                },
                {
                    "Model": "Propensity-OR-LogitBoost",
                    "Core Idea": "Custom propensity-centred Bernoulli boosting: p(x,t) = sigma(alpha(x) + (t - e(x)) * delta(x)).",
                    "Strengths & Trade-offs": "Bounded-weight convex objective outputting uplift, p0/p1, and e_hat(x); not doubly robust or globally Neyman-orthogonal.",
                },
            ]
        )
        render_compact_table(families_df, wrap_cols=["Core Idea", "Strengths & Trade-offs"])

        render_contextual_guide(
            "Advanced Note — Potential Outcomes & Why Counterfactuals Are Unobservable",
            [
                (
                    "Fundamental Problem of Causal Inference",
                    "For any real customer we observe either `Y(1)` (if treated) or `Y(0)` (if control), never both "
                    "simultaneously. That is why ground-truth ITE (`true_uplift = p_treatment - p_control`) exists only "
                    "in synthetically generated benchmarks.",
                ),
                (
                    "Treatment vs Control Confounding",
                    "In observational data, customers who received treatment often differ systematically from untreated "
                    "customers (e.g., higher churn risk or spend). Propensity-adjusted methods (`e_hat(x)`) correct for "
                    "observed confounders, but cannot correct for unmeasured confounders.",
                ),
            ],
        )

    # === TAB 3: USING THE APPLICATION ===
    with tab_usage:
        st.markdown("### Task Guides by Page")
        page_guides = [
            (
                "Data Explorer",
                "Validate customer CSV/Parquet files, download the 25-row Sample CSV Template, check soft OOD warnings, and inspect feature distributions against the CP9 training baseline.",
                "data_explorer",
            ),
            (
                "Model Lab",
                "Score one or all five frozen models, inspect decile monotonicity (D10 highest to D1 lowest), drill into individual customers, compare multi-model rank agreement, and export ranked CSVs.",
                "model_lab",
            ),
            (
                "Campaign Simulator",
                "Test targeting budgets (0%–100%), toggle negative-uplift exclusion, adjust unit revenue/contact/offer assumptions, inspect the Profit-Maximising budget, and export the targeted audience.",
                "campaign_simulator",
            ),
            (
                "Causal Evaluation",
                "Audit verified synthetic benchmarks (Regime A: PEHE, MAE, Bias, Oracle Policy) or run 5-fold cross-fitted observational audits (Regime B: R-Loss, IPW-Qini, DR diagnostics, covariate balance).",
                "causal_evaluation",
            ),
            (
                "Model & System",
                "Verify SHA-256 integrity for all five frozen model artifacts and both registered benchmarks, inspect the 10-feature schema contract, and run the 40,000-row Test A/B exact parity audit.",
                "model_system",
            ),
        ]
        for idx, (pname, pdesc, pkey) in enumerate(page_guides):
            c_txt, c_btn = st.columns([0.74, 0.26], gap="small")
            with c_txt:
                st.markdown(f"**{pname}** — {pdesc}")
            with c_btn:
                if st.button(f"Open {pname}", type="secondary", key=f"hc_open_{pkey}_{idx}", use_container_width=True):
                    navigate_to_page(pkey)

    # === TAB 4: UNDERSTANDING RESULTS ===
    with tab_results:
        st.markdown("### Reading Key Uplift & Causal Metrics")
        metrics_df = pd.DataFrame(
            [
                {
                    "Metric": "Predicted Uplift Score",
                    "Regime": "Model Lab / Simulator",
                    "Direction": "Higher = stronger predicted lift",
                    "How to Read It": "Estimated change in conversion probability (e.g., +0.05 = +5 percentage points). Does NOT guarantee an individual customer will convert.",
                },
                {
                    "Metric": "PEHE (ITE RMSE) & MAE",
                    "Regime": "Synthetic Ground Truth Only",
                    "Direction": "Lower is better",
                    "How to Read It": "Root mean squared (or mean absolute) error between predicted and true individual treatment effects. Unavailable on real observational data.",
                },
                {
                    "Metric": "Cross-Fitted R-Loss",
                    "Regime": "Observational Audit (Primary)",
                    "Direction": "Lower is better",
                    "How to Read It": "Primary CP10 observational selection criterion targeting overlap-weighted ITE error using out-of-fold nuisance models.",
                },
                {
                    "Metric": "Qini / AUUC / IPW-Qini / DR-Qini",
                    "Regime": "Ranking Diagnostics",
                    "Direction": "Higher is better",
                    "How to Read It": "Measures cumulative incremental gain from ranking customers by predicted uplift versus random targeting. Under confounding, use propensity-adjusted IPW/DR variants as secondary diagnostics.",
                },
                {
                    "Metric": "Estimated Net Return & ROI",
                    "Regime": "Campaign Simulator",
                    "Direction": "Higher is better (model-estimated)",
                    "How to Read It": "Computed from sum of predicted uplift among targeted customers and your economic assumptions. Shows N/A when total campaign cost is $0.00.",
                },
            ]
        )
        render_compact_table(metrics_df, wrap_cols=["How to Read It"])

        render_callout(
            "Responsible Interpretation Reminder",
            "Model-estimated uplift and simulated campaign ROI are statistical expectations — not realized campaign outcomes. "
            "Observational diagnostics (`R-Loss`, `IPW-Qini`, `DR-Qini`, `|SMD|`) check observed covariates only and cannot rule out unmeasured confounding.",
            tone="warning",
        )
