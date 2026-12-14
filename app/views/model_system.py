"""Page 6 — Model & System: Technical governance, frozen CP10 registry, integrity, schema, pipeline & diagnostics."""

from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from app.components import (
    MetricItem,
    badge_html,
    render_callout,
    render_compact_table,
    render_contextual_guide,
    render_guided_tour,
    render_metric_strip,
    render_page_header,
)
from app.services import (
    build_system_health_table,
    get_application_version,
    get_architecture_layers,
    get_benchmark_integrity_table,
    get_feature_schema_table,
    get_frozen_manifest,
    get_inference_pipeline_stages,
    get_model_integrity_table,
    get_runtime_environment_table,
    run_parity_audit,
)
from app.state import get_state
from src.app_core.registry import ArtifactIntegrityError


def _render_pipeline_flow_html() -> str:
    stages = get_inference_pipeline_stages()
    cards = []
    for stg in stages:
        cards.append(
            "<div class='ul-pipeline-card'>"
            "<div class='ul-pipeline-head'>"
            f"<span class='ul-badge ul-badge-info'>Stage {html.escape(stg['stage'])}</span>"
            f"<span class='ul-pipeline-module'>{html.escape(stg['module'])}</span>"
            "</div>"
            f"<div class='ul-pipeline-title'>{html.escape(stg['name'])}</div>"
            f"<div class='ul-pipeline-detail'>{html.escape(stg['detail'])}</div>"
            "</div>"
        )
    return "<div class='ul-pipeline-grid'>" + "".join(cards) + "</div>"


def render() -> None:
    render_page_header(
        title="Model & System",
        subtitle="Frozen Checkpoint 10 model registry, SHA-256 artifact integrity, canonical schema contract, inference lifecycle, and local system diagnostics.",
    )

    render_guided_tour(key_prefix="ms_tour", current_page_key="model_system")

    model_df = get_model_integrity_table()
    bench_df = get_benchmark_integrity_table()

    manifest_ok = True
    manifest_data = {}
    manifest_error = ""
    try:
        manifest_data = get_frozen_manifest()
    except ArtifactIntegrityError as exc:
        manifest_ok = False
        manifest_error = str(exc)

    n_mod = len(model_df)
    n_mod_pass = int((model_df["Status"] == "PASS").sum())
    n_bench = len(bench_df)
    n_bench_pass = int((bench_df["Status"] == "PASS").sum())

    if n_mod_pass < n_mod or n_bench_pass < n_bench or not manifest_ok:
        render_callout(
            "Integrity Verification Failure Detected",
            f"Model artifacts verified: {n_mod_pass}/{n_mod}. Registered benchmarks verified: {n_bench_pass}/{n_bench}. "
            + (f"Manifest error: {manifest_error}. " if not manifest_ok else "")
            + "Inspect the Artifact Integrity tab immediately; failed checks are never downgraded to warnings.",
            tone="danger",
        )

    freeze_status = str(manifest_data.get("freeze_status", "Unavailable")) if manifest_ok else "Failed"
    app_ver = get_application_version()

    render_metric_strip(
        [
            MetricItem(
                label="Model Artifacts",
                value=f"{n_mod_pass} / {n_mod} Verified" if n_mod_pass == n_mod else f"{n_mod_pass} / {n_mod} Failed",
                delta="Frozen CP10 joblib artifacts",
            ),
            MetricItem(
                label="Registered Benchmarks",
                value=f"{n_bench_pass} / {n_bench} Verified" if n_bench_pass == n_bench else f"{n_bench_pass} / {n_bench} Failed",
                delta="CP9 Test A & CP10 Test B",
            ),
            MetricItem(
                label="Manifest Status",
                value="Frozen" if freeze_status == "FROZEN_BEFORE_TEST_EVALUATION" else freeze_status,
                delta=str(manifest_data.get("primary_selection_criterion", "Unavailable")) if manifest_ok else "Manifest unreadable",
            ),
            MetricItem(
                label="Local Application Runtime",
                value=f"v{app_ver}" if app_ver != "Unavailable" else "Unavailable",
                delta=f"Theme: {str(get_state('theme_mode')).capitalize()}",
            ),
        ]
    )

    render_callout(
        "Scope of Cryptographic Verification",
        "Passing SHA-256 integrity checks verifies that frozen Checkpoint 10 research artifacts and registered benchmark files "
        "have not been altered on disk. It does NOT guarantee predictive accuracy, out-of-distribution robustness, or causal validity "
        "on new production populations.",
        tone="info",
    )

    render_contextual_guide(
        "What does this mean? — Model integrity, SHA-256 verification, benchmark parity & inference pipeline",
        [
            (
                "Why does model artifact integrity matter?",
                "Serialized `joblib` files can silently corrupt or drift between research runs and application serving. "
                "Checking integrity before every load ensures you are always scoring with the exact frozen Checkpoint 10 artifacts.",
            ),
            (
                "What does SHA-256 verification actually check?",
                "SHA-256 computes a 64-character cryptographic fingerprint of each model and benchmark file on disk and "
                "compares it to `checkpoint10_frozen_manifest.json`. Even a 1-byte change fails verification immediately — "
                "with zero silent fallback to another model.",
            ),
            (
                "What does benchmark parity mean?",
                "The on-demand Parity Audit scores all 40,000 rows (`Test A` + `Test B`) across all five models and checks "
                "that live application predictions match persisted research outputs row-for-row (`max_abs_diff == 0.0`).",
            ),
            (
                "How does the inference pipeline work?",
                "Every batch flows through 8 deterministic stages: input ingestion -> schema & soft OOD validation -> "
                "canonical 10-feature ordering -> SHA-256-verified model load -> model-native inference -> output finiteness "
                "checks -> deterministic ranking -> optional policy simulation. Expand the 'Inference Pipeline & Architecture' "
                "tab for module-level details.",
            ),
        ],
    )

    tab_health, tab_registry, tab_integrity, tab_schema, tab_pipeline = st.tabs(
        [
            "System Health & Diagnostics",
            "Model Registry",
            "Artifact Integrity & Parity",
            "Feature Schema & Validation",
            "Inference Pipeline & Architecture",
        ]
    )

    # === TAB 1: SYSTEM HEALTH & DIAGNOSTICS ===
    with tab_health:
        st.markdown("### Session & System Health")
        st.caption(
            "Explicitly distinguishes Verified (cryptographic match), Available (loaded/present), "
            "Not loaded, Not applicable, and Failed states. No secrets, environment variables, or host filesystem paths are exposed."
        )
        health_df = build_system_health_table(st.session_state, model_df, bench_df)
        render_compact_table(
            health_df,
            headers={
                "Check": "System / Session Check",
                "State": "State",
                "Detail": "Observed Status",
            },
            badge_cols=["State"],
            wrap_cols=["Detail"],
        )

        st.markdown("### Runtime & Pinned Package Versions")
        env_df = get_runtime_environment_table()
        render_compact_table(
            env_df[["Component", "Version"]],
            headers={
                "Component": "Runtime / Package",
                "Version": "Installed Version",
            },
            code_cols=["Version"],
        )

    # === TAB 2: MODEL REGISTRY ===
    with tab_registry:
        render_callout(
            "Frozen Research Artifacts — Not Live Production-Trained Models",
            "All five learners below are frozen Checkpoint 10 research artifacts trained on the 80,000-row CP9 synthetic observational "
            "training split with boosting rounds pre-selected via 5-fold cross-fitted validation R-Loss. Training timestamps, live "
            "retraining pipelines, and production deployment telemetry do not exist in this local research application.",
            tone="warning",
        )
        st.markdown("### Registered Checkpoint 10 Models")
        render_compact_table(
            model_df[
                [
                    "model_id",
                    "Model",
                    "Model_Family",
                    "Artifact_Origin",
                    "Selected_Rounds",
                    "Uplift_Scoring",
                    "Potential_Proba",
                    "Propensity",
                    "Verification_State",
                    "Expected_SHA256_Prefix",
                ]
            ],
            headers={
                "model_id": "Model ID",
                "Model": "Name",
                "Model_Family": "Model Family",
                "Artifact_Origin": "Origin",
                "Selected_Rounds": "R-Loss Rounds",
                "Uplift_Scoring": "Uplift",
                "Potential_Proba": "p0 / p1",
                "Propensity": "e_hat",
                "Verification_State": "Integrity",
                "Expected_SHA256_Prefix": "Manifest SHA-256",
            },
            formatters={
                "Selected_Rounds": lambda v: f"{int(v):d}",
                "Uplift_Scoring": lambda v: "Yes" if bool(v) else "No",
                "Potential_Proba": lambda v: "Yes" if bool(v) else "No",
                "Propensity": lambda v: "Yes" if bool(v) else "No",
            },
            numeric_cols=["Selected_Rounds"],
            code_cols=["model_id", "Expected_SHA256_Prefix"],
            badge_cols=["Verification_State"],
            wrap_cols=["Model_Family"],
        )

        st.markdown("### Model-Specific Limitations & Theoretical Notes")
        render_compact_table(
            model_df[["Model", "Selected_Rounds", "Relative_Path", "Theoretical_Notes"]],
            headers={
                "Model": "Model",
                "Selected_Rounds": "R-Loss Rounds",
                "Relative_Path": "Relative Artifact Path",
                "Theoretical_Notes": "Documented Capabilities & Limitations",
            },
            formatters={"Selected_Rounds": lambda v: f"{int(v):d}"},
            numeric_cols=["Selected_Rounds"],
            code_cols=["Relative_Path"],
            wrap_cols=["Theoretical_Notes"],
        )

        with st.expander("Frozen Checkpoint 10 Manifest Metadata (Read-Only)", expanded=False):
            if manifest_ok:
                st.json(manifest_data)
            else:
                st.error(f"Could not read frozen manifest: {manifest_error}")

    # === TAB 3: ARTIFACT INTEGRITY & PARITY ===
    with tab_integrity:
        hdr_l, hdr_r = st.columns([0.72, 0.28])
        with hdr_l:
            st.markdown("### Model Artifact SHA-256 Verification")
        with hdr_r:
            if st.button("Re-Verify SHA-256 Digests", type="secondary", key="ms_reverify_btn", use_container_width=True):
                st.rerun()

        render_compact_table(
            model_df[
                [
                    "Model",
                    "Verification_State",
                    "Expected_SHA256_Prefix",
                    "Actual_SHA256_Prefix",
                    "Detail",
                    "Relative_Path",
                ]
            ],
            headers={
                "Model": "Model",
                "Verification_State": "Status",
                "Expected_SHA256_Prefix": "Expected SHA-256",
                "Actual_SHA256_Prefix": "Actual SHA-256",
                "Detail": "Verification Result",
                "Relative_Path": "Relative Path",
            },
            code_cols=["Expected_SHA256_Prefix", "Actual_SHA256_Prefix", "Relative_Path"],
            badge_cols=["Verification_State"],
            wrap_cols=["Detail"],
        )

        st.markdown("### Registered Synthetic Benchmark Dataset Integrity")
        render_compact_table(
            bench_df[
                [
                    "benchmark_id",
                    "Verification_State",
                    "Untouched_Holdout",
                    "Expected_SHA256_Prefix",
                    "Actual_SHA256_Prefix",
                    "Label",
                    "Detail",
                ]
            ],
            headers={
                "benchmark_id": "Benchmark ID",
                "Verification_State": "Status",
                "Untouched_Holdout": "Holdout Status",
                "Expected_SHA256_Prefix": "Expected SHA-256",
                "Actual_SHA256_Prefix": "Actual SHA-256",
                "Label": "Description",
                "Detail": "Verification Result",
            },
            formatters={
                "Untouched_Holdout": lambda v: "Untouched" if bool(v) else "Previously Evaluated",
            },
            code_cols=["benchmark_id", "Expected_SHA256_Prefix", "Actual_SHA256_Prefix"],
            badge_cols=["Verification_State"],
            wrap_cols=["Label", "Detail"],
        )

        with st.expander("Full 64-Character Expected vs Actual SHA-256 Digests & Relative Paths", expanded=False):
            st.markdown("#### Model Artifacts")
            render_compact_table(
                model_df[["Model", "Verification_State", "Relative_Path", "Expected_SHA256", "Actual_SHA256"]],
                headers={
                    "Model": "Model",
                    "Verification_State": "Status",
                    "Relative_Path": "Relative Path",
                    "Expected_SHA256": "Expected SHA-256 (64-char)",
                    "Actual_SHA256": "Actual SHA-256 (64-char)",
                },
                code_cols=["Relative_Path", "Expected_SHA256", "Actual_SHA256"],
                badge_cols=["Verification_State"],
            )
            st.markdown("#### Registered Benchmarks")
            render_compact_table(
                bench_df[["benchmark_id", "Verification_State", "Relative_Path", "Expected_SHA256", "Actual_SHA256"]],
                headers={
                    "benchmark_id": "Benchmark ID",
                    "Verification_State": "Status",
                    "Relative_Path": "Relative Path",
                    "Expected_SHA256": "Expected SHA-256 (64-char)",
                    "Actual_SHA256": "Actual SHA-256 (64-char)",
                },
                code_cols=["benchmark_id", "Relative_Path", "Expected_SHA256", "Actual_SHA256"],
                badge_cols=["Verification_State"],
            )

        st.divider()
        st.markdown("### On-Demand Frozen Test A & Test B Prediction Parity Audit")
        st.caption(
            "Scores both 20,000-row registered benchmarks (CP9 Test A and CP10 Test B) across all 5 frozen models and compares "
            "row-for-row against persisted Checkpoint 10 predictions. Expected target: max_abs_diff == 0.0."
        )
        if st.button("Run Frozen Test A & Test B Parity Audit", type="primary", key="ms_run_parity_btn"):
            try:
                with st.spinner("Loading registered benchmarks and verifying exact 0.0 prediction parity across 40,000 rows..."):
                    parity_df = run_parity_audit()
                st.session_state["_ms_parity_result"] = parity_df
            except Exception as exc:
                st.session_state["_ms_parity_result"] = None
                st.error(f"Parity audit failed: {exc}")

        parity_res: pd.DataFrame | None = st.session_state.get("_ms_parity_result")
        if parity_res is not None:
            all_pass = bool((parity_res["Status"] == "PASS").all())
            if all_pass:
                render_callout(
                    "Parity Audit PASS — Exact 0.0 Reproduction",
                    "All five frozen CP10 models reproduced persisted Test A and Test B predictions with max_abs_diff == 0.0 and exact customer_id alignment.",
                    tone="positive",
                )
            else:
                render_callout(
                    "Parity Audit FAILED",
                    "One or more models deviated from persisted Checkpoint 10 predictions. Do not trust predictions until investigated.",
                    tone="danger",
                )
            render_compact_table(
                parity_res,
                headers={
                    "Model": "Model",
                    "TestA_Max_Abs_Diff": "Test A max_abs_diff",
                    "TestB_Max_Abs_Diff": "Test B max_abs_diff",
                    "Row_Alignment": "Customer ID Alignment",
                    "Status": "Status",
                },
                formatters={
                    "TestA_Max_Abs_Diff": lambda v: f"{float(v):.1e}",
                    "TestB_Max_Abs_Diff": lambda v: f"{float(v):.1e}",
                },
                numeric_cols=["TestA_Max_Abs_Diff", "TestB_Max_Abs_Diff"],
                badge_cols=["Status"],
            )

    # === TAB 4: FEATURE SCHEMA & VALIDATION ===
    with tab_schema:
        st.markdown("### Canonical 10-Feature Input Schema (`src/app_core/config.py`)")
        st.caption("Authoritative feature ordering, types, allowed domain bounds, and CP9 80,000-row training reference statistics.")
        schema_df = get_feature_schema_table()
        render_compact_table(
            schema_df,
            headers={
                "Order": "#",
                "Feature": "Feature Name",
                "Expected_Type": "Type",
                "Required": "Required",
                "Allowed_Domain": "Allowed Range / Values",
                "CP9_Train_Range": "CP9 Train Observed",
                "CP9_Train_Mean": "Train Mean",
                "CP9_Train_SD": "Train SD",
                "Validation_Rules": "Validation Rules",
            },
            formatters={
                "Order": lambda v: f"{int(v):d}",
                "Required": lambda v: "Yes" if bool(v) else "No",
                "CP9_Train_Mean": lambda v: f"{float(v):.4f}",
                "CP9_Train_SD": lambda v: f"{float(v):.4f}",
            },
            numeric_cols=["Order", "CP9_Train_Mean", "CP9_Train_SD"],
            code_cols=["Feature", "Allowed_Domain", "CP9_Train_Range"],
            wrap_cols=["Validation_Rules"],
        )

        st.markdown("### Validation & Provenance Contract")
        with st.container(border=True):
            st.markdown(
                """
- **Missing and unexpected columns:** Any missing canonical feature fails validation (`MISSING_FEATURES`) and blocks scoring. Unexpected extra CRM columns are explicitly recorded via `EXTRA_COLUMNS_IGNORED` and ignored without rejecting valid uploads.
- **Invalid types and domain values:** Missing (`NaN`/`null`), infinite (`±Inf`), non-numeric strings, boolean dtypes in continuous/integer columns, non-integer decimals in integer columns, invalid binary values outside `{0, 1}`, and values outside `domain_min`/`domain_max` trigger hard row-indexed errors.
- **Canonical feature ordering:** `src/app_core/preprocessing.py` enforces exact 10-feature training column ordering (`CANONICAL_FEATURES`) and `int64`/`float64` dtypes with zero external scaling or PCA, preventing positional or name mismatch across all five learners.
- **Soft out-of-distribution (OOD) warnings:** Values outside observed CP9 training extrema or batches exhibiting mean shift (`> 0.50 SD`) or tail concentration emit soft warnings while **retaining every domain-valid customer** for scoring.
- **Schema validation vs benchmark provenance:** Passing `validate_dataset()` confirms schema validity only. Ground-truth evaluation (`evaluate_ground_truth()`) additionally requires a SHA-256-verified, sealed `_BenchmarkProvenance` token issued exclusively by `load_validated_benchmark()`; uploaded files and caller-supplied `is_validated_benchmark=True` flags are strictly rejected (`UntrustedBenchmarkError`).
                """
            )

    # === TAB 5: INFERENCE PIPELINE & ARCHITECTURE ===
    with tab_pipeline:
        st.markdown("### Local Batch Inference Lifecycle")
        st.markdown(_render_pipeline_flow_html(), unsafe_allow_html=True)

        render_callout(
            "Local Batch Application — Not a Real-Time Production Serving Cluster",
            "Uplift Lab runs locally as an interactive Streamlit batch application backed by in-process joblib models and local Parquet/CSV files "
            "(no external database, cloud API, message queue, or online real-time serving deployment). Predicted uplift is a model expectation "
            "estimating P(Y=1|X,T=1) − P(Y=1|X,T=0) and is NOT an observed individual treatment effect.",
            tone="info",
        )

        st.markdown("### Application Architecture Responsibilities")
        arch_df = get_architecture_layers()
        render_compact_table(
            arch_df,
            headers={
                "Layer": "Architectural Layer",
                "Responsibility": "Authoritative Responsibility",
            },
            wrap_cols=["Responsibility"],
        )
