"""Page 1 — Overview: Workspace orientation, 1-click Demo Benchmark, and frozen CP10 model summary."""

from __future__ import annotations

import streamlit as st

from app.components import (
    MetricItem,
    navigate_to_page,
    render_callout,
    render_compact_table,
    render_contextual_guide,
    render_guided_tour,
    render_metric_strip,
    render_page_header,
    render_pending_action_notice,
    render_welcome_section,
)
from app.services import (
    DEMO_BENCHMARK_ID,
    get_model_integrity_table,
    load_registered_benchmark,
)
from app.state import get_state, set_action_notice, set_active_dataset
from src.app_core.config import DEFAULT_MODEL_ID, MODEL_SPECS, VALIDATED_BENCHMARK_DATASETS


def _load_benchmark_into_session(benchmark_id: str) -> None:
    try:
        with st.spinner("Verifying SHA-256 digest and loading registered synthetic benchmark..."):
            report, validated, dataset_key, label = load_registered_benchmark(benchmark_id)
        set_active_dataset(
            dataset_key=dataset_key,
            label=label,
            source="registered_benchmark",
            report=report,
            validated=validated,
        )
        set_action_notice(
            title="Dataset Ready",
            body=f"Loaded {label} ({report.n_rows:,} synthetic customers). Next, head to Model Lab to generate customer-level uplift predictions.",
            tone="positive",
            next_page="model_lab",
            next_label="Go to Model Lab",
        )
        st.rerun()
    except Exception as exc:
        st.error(f"Failed to load registered benchmark '{benchmark_id}': {exc}")


def render() -> None:
    render_page_header(
        title="Overview",
        subtitle="Research-grade telecom uplift modelling workspace backed by five SHA-256-verified Checkpoint 10 learners.",
    )

    integrity_df = get_model_integrity_table()
    n_models = len(integrity_df)
    n_pass = int((integrity_df["Status"] == "PASS").sum())
    if n_pass < n_models:
        render_callout(
            "Artifact Integrity Failure",
            f"Only {n_pass}/{n_models} frozen Checkpoint 10 artifacts passed SHA-256 verification. "
            "Do not trust scoring outputs until integrity is restored.",
            tone="danger",
        )

    validated = get_state("active_validated_dataset")
    report = get_state("active_validation_report")
    active_label = str(get_state("active_dataset_label"))
    primary_id = str(get_state("primary_model_id"))
    primary_name = MODEL_SPECS.get(primary_id, MODEL_SPECS[DEFAULT_MODEL_ID]).display_name
    has_scored = get_state("scored_batch") is not None

    # Inline interactive 5-step guided tour (shown only when activated)
    render_guided_tour(key_prefix="overview_tour", current_page_key="overview")

    # Verified post-action confirmation banner (e.g. after loading a dataset)
    render_pending_action_notice(key_prefix="overview")

    # Adaptive welcome panel (first-time onboarding vs active-dataset next steps)
    render_welcome_section(
        has_dataset=(validated is not None),
        has_scored=has_scored,
        active_label=active_label,
        on_load_demo=lambda: _load_benchmark_into_session(DEMO_BENCHMARK_ID),
    )

    # Top workspace summary strip (4 metrics)
    if validated is not None and report is not None:
        rows_val = f"{report.n_rows:,}"
        ood_delta = f"{report.n_ood_rows:,} OOD-range row(s)"
        if validated.is_registry_verified_benchmark:
            mode_val = "Verified Benchmark"
            mode_delta = "Synthetic ground truth"
        elif report.mode.value == "observational_audit":
            mode_val = "Observational Audit"
            mode_delta = "Observed T & Y only"
        else:
            mode_val = "Production Scoring"
            mode_delta = "Unlabeled features"
    else:
        rows_val = "—"
        ood_delta = "No dataset loaded"
        mode_val = "Idle"
        mode_delta = "Awaiting dataset"

    render_metric_strip(
        [
            MetricItem(label="Active Dataset", value="Loaded" if validated is not None else "None", delta=active_label),
            MetricItem(label="Operating Mode", value=mode_val, delta=mode_delta),
            MetricItem(
                label="Frozen CP10 Models",
                value=f"{n_pass} / {n_models} Verified",
                delta=f"Default: {primary_name}",
                help_text="All five Checkpoint 10 models verified via SHA-256 against checkpoint10_frozen_manifest.json.",
            ),
            MetricItem(label="Active Rows", value=rows_val, delta=ood_delta),
        ]
    )

    st.markdown("## Workspace Actions")
    left_col, right_col = st.columns(2, gap="medium")

    with left_col:
        with st.container(border=True):
            st.markdown("### Demo & Registered Synthetic Benchmarks")
            st.caption(
                "Registered Checkpoint 10 benchmarks contain 20,000 synthetic telecom customers verified via SHA-256 "
                "with known counterfactual ground truth — for reproducible evaluation, not real production customers."
            )
            if validated is not None:
                if st.button(
                    "Reload Demo Benchmark (CP10 Test B)",
                    type="secondary",
                    key="overview_reload_demo_benchmark",
                    use_container_width=True,
                ):
                    _load_benchmark_into_session(DEMO_BENCHMARK_ID)

            with st.expander("Other Registered Synthetic Benchmarks", expanded=(validated is None)):
                st.caption(
                    "Test A (cp9_paired_testA, 20k) was previously evaluated during Checkpoint 9 and is "
                    "provided strictly for paired CP9-vs-CP10 comparison — not as an untouched holdout."
                )
                if st.button(
                    "Load CP9 Paired Benchmark (Test A, 20k)",
                    type="secondary",
                    key="overview_load_testA_benchmark",
                    use_container_width=True,
                ):
                    _load_benchmark_into_session("cp9_paired_testA")

    with right_col:
        with st.container(border=True):
            st.markdown("### Custom Customer Data & Direct Navigation")
            st.caption(
                "Upload your own customer table containing the 10 canonical telecom features in Data Explorer, "
                "or jump directly to any module below."
            )
            nav_r1_l, nav_r1_r = st.columns(2, gap="small")
            with nav_r1_l:
                if st.button(
                    "Open Data Explorer",
                    type="secondary",
                    key="overview_goto_data_explorer",
                    use_container_width=True,
                ):
                    navigate_to_page("data_explorer")
            with nav_r1_r:
                if st.button(
                    "Open Model Lab",
                    type="secondary",
                    key="overview_goto_model_lab",
                    use_container_width=True,
                ):
                    navigate_to_page("model_lab")

            nav_r2_l, nav_r2_r = st.columns(2, gap="small")
            with nav_r2_l:
                if st.button(
                    "Open Simulator",
                    type="secondary",
                    key="overview_goto_simulator",
                    use_container_width=True,
                ):
                    navigate_to_page("campaign_simulator")
            with nav_r2_r:
                if st.button(
                    "Open Causal Evaluation",
                    type="secondary",
                    key="overview_goto_causal_eval",
                    use_container_width=True,
                ):
                    navigate_to_page("causal_evaluation")

            if st.button(
                "Open Model & System Governance",
                type="secondary",
                key="overview_goto_model_system",
                use_container_width=True,
            ):
                navigate_to_page("model_system")

    render_contextual_guide(
        "What does this mean? — Uplift modelling basics & where to start",
        [
            (
                "What is uplift modelling?",
                "Uplift modelling estimates the Individual Treatment Effect (ITE): how much contacting a customer "
                "changes their conversion probability (`P(Y=1|T=1, X) - P(Y=1|T=0, X)`), rather than simply who is "
                "most likely to convert overall.",
            ),
            (
                "Why is predicting conversion probability alone insufficient?",
                "High-probability customers are often 'Sure Things' who would convert even without an offer, while "
                "some customers are 'Do-Not-Disturb' segments whose conversion probability drops when contacted. "
                "Targeting by uplift focuses budget on 'Persuadables' who respond because of the campaign.",
            ),
            (
                "What should I do first?",
                "Click 'Load Demo Benchmark' above (or upload a CSV in Data Explorer), then move to Model Lab to "
                "score customers and Campaign Simulator to explore targeting budgets and estimated ROI.",
            ),
        ],
    )

    if validated is not None:
        st.markdown("## Active Dataset Summary")
        if validated.is_registry_verified_benchmark:
            meta = VALIDATED_BENCHMARK_DATASETS.get(validated.benchmark_id or "", {})
            untouched_note = (
                "This is an untouched synthetic holdout benchmark with SHA-256-verified counterfactual ground truth."
                if meta.get("is_untouched_holdout")
                else "This synthetic benchmark was previously evaluated in Checkpoint 9 (paired comparison only, not untouched)."
            )
            render_callout(
                f"Loaded Synthetic Verified Benchmark: {active_label}",
                f"{untouched_note} Synthetic benchmark records are for reproducible evaluation and do not represent live production customers.",
                tone="benchmark",
            )
        else:
            render_callout(
                f"Active Uploaded Dataset: {active_label}",
                f"Validated in {report.mode.value} mode ({report.n_rows:,} rows). Inspect schema and OOD diagnostics in Data Explorer.",
                tone="info",
            )

    st.markdown("## Frozen Checkpoint 10 Model Registry")
    st.caption(
        "All five learners were trained on the 80,000-row CP9 observational training split with boosting rounds "
        "pre-selected strictly by 5-fold cross-fitted validation R-Loss."
    )
    display_cols = [
        "Model",
        "Selected_Rounds",
        "Potential_Proba",
        "Propensity",
        "Status",
        "SHA256_Prefix",
        "Theoretical_Notes",
    ]
    render_compact_table(
        integrity_df[display_cols],
        headers={
            "Model": "Model",
            "Selected_Rounds": "R-Loss Rounds",
            "Potential_Proba": "p0 / p1",
            "Propensity": "Propensity",
            "Status": "SHA-256",
            "SHA256_Prefix": "Digest",
            "Theoretical_Notes": "Methodological Notes",
        },
        formatters={
            "Selected_Rounds": lambda v: f"{int(v):d}",
            "Potential_Proba": lambda v: "Yes" if bool(v) else "No",
            "Propensity": lambda v: "Yes" if bool(v) else "No",
        },
        numeric_cols=["Selected_Rounds"],
        code_cols=["SHA256_Prefix"],
        badge_cols=["Status"],
        wrap_cols=["Theoretical_Notes"],
    )
