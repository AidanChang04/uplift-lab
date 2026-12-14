"""Page 2 — Data Explorer: Dataset ingestion, explicit mode validation, soft OOD audit, and feature distributions."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components import (
    MetricItem,
    build_feature_distribution_chart,
    build_feature_shift_chart,
    navigate_to_page,
    render_callout,
    render_compact_table,
    render_contextual_guide,
    render_csv_download,
    render_dataframe,
    render_guided_empty_state,
    render_guided_tour,
    render_metric_strip,
    render_page_header,
    render_pending_action_notice,
)
from app.services import (
    DEMO_BENCHMARK_ID,
    load_registered_benchmark,
    make_sample_csv_template,
    parse_uploaded_file,
    validate_uploaded_dataset,
)
from app.state import get_state, set_action_notice, set_active_dataset
from app.theme import PLOTLY_CONFIG, get_theme_tokens
from src.app_core.config import (
    CANONICAL_FEATURES,
    FEATURE_SPECS,
    OperatingMode,
    VALIDATED_BENCHMARK_DATASETS,
)


def _build_schema_contract_df() -> pd.DataFrame:
    rows = []
    for col in CANONICAL_FEATURES:
        sp = FEATURE_SPECS[col]
        rows.append({
            "Feature": sp.name,
            "Type": sp.kind,
            "Domain_Min": sp.domain_min,
            "Domain_Max": sp.domain_max,
            "CP9_Train_Min": round(sp.train_min, 4),
            "CP9_Train_Mean": round(sp.train_mean, 4),
            "CP9_Train_Max": round(sp.train_max, 4),
            "CP9_Train_P05": round(sp.train_q05, 4),
            "CP9_Train_P95": round(sp.train_q95, 4),
        })
    return pd.DataFrame(rows)


def render() -> None:
    tokens = get_theme_tokens(str(get_state("theme_mode")))

    render_page_header(
        title="Data Explorer",
        subtitle="Load a verified synthetic benchmark or upload customer data for schema validation and OOD screening.",
    )

    render_guided_tour(key_prefix="de_tour", current_page_key="data_explorer")
    render_pending_action_notice(key_prefix="de")

    render_contextual_guide(
        "What does this mean? — Required features, validation errors, OOD warnings & benchmarks",
        [
            (
                "What does a valid dataset look like?",
                "It must contain all 10 canonical telecom columns (`tenure_months`, `monthly_spend`, `data_usage_gb`, "
                "`call_minutes`, `complaint_count`, `contract_type`, `payment_delay`, `engagement_score`, `churn_risk`, "
                "`campaign_eligible`) with finite numeric values inside allowed domain bounds. Column order does not "
                "matter — preprocessing automatically reorders them.",
            ),
            (
                "What causes hard validation errors?",
                "Missing required features, `NaN`/null or infinite values, non-numeric text strings, decimals inside "
                "integer columns (`tenure_months`, `complaint_count`, `payment_delay`), values outside `{0, 1}` in binary "
                "columns, or out-of-domain negatives. Hard errors block scoring until resolved.",
            ),
            (
                "What do soft out-of-distribution (OOD) warnings mean?",
                "Soft OOD warnings flag customers whose values sit outside the observed CP9 80k training range or "
                "batches with a mean shift > `0.50 SD`. Domain-valid customers are NEVER dropped — they are flagged so "
                "you can interpret extrapolations cautiously.",
            ),
            (
                "Registered benchmarks vs arbitrary uploads",
                "Registered benchmarks (`Test A` and `Test B`) are SHA-256-verified synthetic datasets with known "
                "counterfactual outcomes. Uploaded files run strictly in `Production Scoring` or `Observational Audit` "
                "mode and can never unlock ground-truth evaluation.",
            ),
        ],
    )

    # === Section 1: Data Source & Explicit Mode Selector ===
    with st.container(border=True):
        src_col, ctrl_col = st.columns([0.36, 0.64], gap="large")
        with src_col:
            st.markdown("### 1. Data Source")
            source_choice = st.segmented_control(
                "Source",
                options=["Upload CSV / Parquet", "Registered Benchmark"],
                default="Upload CSV / Parquet",
                key="de_source_choice",
                selection_mode="single",
            )
            st.caption(
                "Uploaded files support Production Scoring (unlabeled) or Observational Audit "
                "(observed treatment & conversion). Ground-Truth Benchmark evaluation is restricted "
                "exclusively to SHA-256-verified registered synthetic benchmarks."
            )

        with ctrl_col:
            if source_choice == "Registered Benchmark":
                st.markdown("### 2. Load SHA-256-Verified Synthetic Benchmark")
                bench_ids = list(VALIDATED_BENCHMARK_DATASETS.keys())
                selected_bid = st.selectbox(
                    "Registered Benchmark",
                    options=bench_ids,
                    index=bench_ids.index(DEMO_BENCHMARK_ID),
                    format_func=lambda bid: str(VALIDATED_BENCHMARK_DATASETS[bid]["label"]),
                    key="de_benchmark_select",
                )
                is_untouched = bool(VALIDATED_BENCHMARK_DATASETS[selected_bid].get("is_untouched_holdout", False))
                st.caption(
                    "Synthetic telecom dataset with verified potential outcomes — not real production customer data. "
                    + ("Untouched holdout partition." if is_untouched else "Previously evaluated in CP9 (paired comparison only).")
                )
                if st.button(
                    "Load & Verify Benchmark",
                    type="primary",
                    key="de_load_benchmark_btn",
                ):
                    try:
                        with st.spinner("Verifying SHA-256 digest and loading benchmark..."):
                            rep, val, key, label = load_registered_benchmark(selected_bid)
                        set_active_dataset(
                            dataset_key=key,
                            label=label,
                            source="registered_benchmark",
                            report=rep,
                            validated=val,
                        )
                        set_action_notice(
                            title="Benchmark Verified & Ready",
                            body=f"Loaded {label} ({rep.n_rows:,} rows). Inspect distributions below or head to Model Lab to generate uplift predictions.",
                            tone="positive",
                            next_page="model_lab",
                            next_label="Go to Model Lab",
                        )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Benchmark load failed: {exc}")
            else:
                st.markdown("### 2. Upload & Validate Custom Dataset")
                upload_mode_label = st.segmented_control(
                    "Explicit Operating Mode (Uploaded Files)",
                    options=["Production Scoring", "Observational Audit"],
                    default="Production Scoring",
                    key="de_upload_mode",
                    selection_mode="single",
                    help="Production Scoring uses only the 10 customer features. Observational Audit also requires binary 'treatment' and 'conversion' columns.",
                )
                upload_mode = (
                    OperatingMode.OBSERVATIONAL_AUDIT
                    if upload_mode_label == "Observational Audit"
                    else OperatingMode.PRODUCTION_SCORING
                )
                uploaded = st.file_uploader(
                    "Upload customer file (.csv or .parquet)",
                    type=["csv", "parquet"],
                    key="de_file_uploader",
                )

                act_left, act_right = st.columns([0.45, 0.55])
                with act_left:
                    validate_clicked = st.button(
                        "Validate & Activate Dataset",
                        type="primary",
                        key="de_validate_upload_btn",
                        disabled=(uploaded is None),
                        use_container_width=True,
                    )
                with act_right:
                    _, sample_csv_bytes = make_sample_csv_template(n_rows=25, seed=42)
                    render_csv_download(
                        label="Download 25-row Sample CSV Template",
                        data=sample_csv_bytes,
                        filename="uplift_lab_synthetic_sample_25.csv",
                        key="de_download_sample_csv",
                        help_text=(
                            "Generates 25 synthetic example rows drawn from canonical FEATURE_SPECS bounds "
                            "(10 input features only; no treatment, conversion, or ground-truth columns)."
                        ),
                    )
                st.caption(
                    "Sample CSV contains 25 synthetic example rows with only the 10 canonical input features "
                    "(no treatment, conversion, potential outcomes, or ground-truth columns)."
                )

                if validate_clicked and uploaded is not None:
                    try:
                        with st.spinner(f"Parsing and validating '{uploaded.name}'..."):
                            df_raw = parse_uploaded_file(uploaded.getvalue(), uploaded.name)
                            rep, val, key = validate_uploaded_dataset(df_raw, mode=upload_mode)
                        set_active_dataset(
                            dataset_key=key,
                            label=uploaded.name,
                            source="uploaded_file",
                            report=rep,
                            validated=val,
                        )
                        if rep.is_valid and val is not None:
                            set_action_notice(
                                title="Dataset Validated & Ready",
                                body=f"Validated '{uploaded.name}' ({rep.n_rows:,} rows) in {rep.mode.value} mode. Next, head to Model Lab to score customers.",
                                tone="positive",
                                next_page="model_lab",
                                next_label="Go to Model Lab",
                            )
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Could not process '{uploaded.name}': {exc}")

    # === Section 2: Active Validation Report & Exploration ===
    report = get_state("active_validation_report")
    validated = get_state("active_validated_dataset")

    if report is None:
        render_guided_empty_state(
            callout_title="No Dataset Loaded",
            what_page_does="Data Explorer validates your customer table against the 10-feature schema contract and checks for feature drift against the CP9 training reference.",
            why_action_needed="Load the verified synthetic demo benchmark in one click, download the 25-row synthetic sample CSV template above, or upload your own CSV/Parquet file to begin.",
            tone="info",
        )
        ec1, ec2 = st.columns([0.42, 0.58], gap="small")
        with ec1:
            if st.button(
                "Load Demo Benchmark (Synthetic CP10 Test B)",
                type="primary",
                key="de_empty_load_demo_btn",
                use_container_width=True,
            ):
                try:
                    with st.spinner("Verifying SHA-256 digest and loading benchmark..."):
                        rep_d, val_d, key_d, label_d = load_registered_benchmark(DEMO_BENCHMARK_ID)
                    set_active_dataset(
                        dataset_key=key_d,
                        label=label_d,
                        source="registered_benchmark",
                        report=rep_d,
                        validated=val_d,
                    )
                    set_action_notice(
                        title="Demo Benchmark Ready",
                        body=f"Loaded {label_d} ({rep_d.n_rows:,} synthetic rows). Explore feature audits below or head to Model Lab to score customers.",
                        tone="positive",
                        next_page="model_lab",
                        next_label="Go to Model Lab",
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not load demo benchmark: {exc}")
        with ec2:
            if st.button("Open Help & Learning Centre", type="secondary", key="de_empty_open_help_btn"):
                navigate_to_page("help_centre")

        with st.expander("Canonical 10-Feature Input Schema Contract", expanded=True):
            render_compact_table(
                _build_schema_contract_df(),
                headers={
                    "Feature": "Feature",
                    "Type": "Type",
                    "Domain_Min": "Domain Min",
                    "Domain_Max": "Domain Max",
                    "CP9_Train_Min": "CP9 Min",
                    "CP9_Train_Mean": "CP9 Mean",
                    "CP9_Train_Max": "CP9 Max",
                    "CP9_Train_P05": "CP9 P05",
                    "CP9_Train_P95": "CP9 P95",
                },
                code_cols=["Feature"],
            )
        return

    # Validation summary strip
    ood_pct = (100.0 * report.n_ood_rows / report.n_rows) if report.n_rows > 0 else 0.0
    render_metric_strip(
        [
            MetricItem(
                label="Validation Status",
                value="PASS" if report.is_valid else "FAILED",
                delta=f"{len(report.errors)} hard error(s)",
            ),
            MetricItem(label="Rows", value=f"{report.n_rows:,}", delta="10 canonical features"),
            MetricItem(
                label="OOD-Range Rows",
                value=f"{report.n_ood_rows:,}",
                delta=f"{ood_pct:.2f}% (retained for scoring)",
                help_text="Soft OOD warnings never reject domain-valid customers.",
            ),
            MetricItem(
                label="Warnings / Notes",
                value=f"{len(report.ood_warnings)} warn",
                delta=f"{len(report.info_notes)} info note(s)",
            ),
        ]
    )

    # Hard error view when invalid
    if not report.is_valid or validated is None:
        render_callout(
            "Validation Failed — Downstream Scoring Blocked",
            "Resolve the hard schema or domain errors below and re-upload the dataset.",
            tone="danger",
        )
        err_df = pd.DataFrame(
            [
                {
                    "Code": e.code,
                    "Column": e.column or "(dataset)",
                    "Affected_Rows": e.affected_rows,
                    "Sample_Row_Indices": ", ".join(str(i) for i in e.sample_row_indices) or "—",
                    "Message": e.message,
                }
                for e in report.errors
            ]
        )
        render_compact_table(
            err_df,
            headers={
                "Code": "Code",
                "Column": "Column",
                "Affected_Rows": "Affected Rows",
                "Sample_Row_Indices": "Sample Indices",
                "Message": "Error Detail",
            },
            code_cols=["Code", "Column", "Sample_Row_Indices"],
            numeric_cols=["Affected_Rows"],
            wrap_cols=["Message"],
        )
        return

    # Info notes (e.g. EXTRA_COLUMNS_IGNORED, GROUND_TRUTH_IGNORED_IN_PROD)
    for note in report.info_notes:
        render_callout(f"Info — {note.code}", note.message, tone="info")

    # Tabbed analytical inspection for valid dataset
    tab_audit, tab_dist, tab_preview = st.tabs(
        ["Schema & OOD Audit", "Feature Distributions vs CP9 Train", "Data Preview & Contract"]
    )

    with tab_audit:
        if report.ood_warnings:
            render_callout(
                f"Soft OOD Warnings Detected ({len(report.ood_warnings)}) — All Valid Customers Retained",
                "Out-of-distribution warnings highlight values outside the observed CP9 80k training range or "
                "shifted feature distributions. No domain-valid rows were dropped.",
                tone="warning",
            )
            warn_df = pd.DataFrame(
                [
                    {
                        "Code": w.code,
                        "Column": w.column or "(dataset)",
                        "Affected_Rows": w.affected_rows,
                        "Sample_Row_Indices": ", ".join(str(i) for i in w.sample_row_indices) or "—",
                        "Message": w.message,
                    }
                    for w in report.ood_warnings
                ]
            )
            render_compact_table(
                warn_df,
                headers={
                    "Code": "Code",
                    "Column": "Column",
                    "Affected_Rows": "Affected Rows",
                    "Sample_Row_Indices": "Sample Indices",
                    "Message": "Warning Detail",
                },
                code_cols=["Code", "Column", "Sample_Row_Indices"],
                numeric_cols=["Affected_Rows"],
                wrap_cols=["Message"],
            )
        else:
            render_callout(
                "In-Distribution — Zero OOD Warnings",
                "All 10 canonical features fall cleanly within CP9 training reference bounds with no material batch shift.",
                tone="positive",
            )

        if report.ood_feature_summary is not None:
            st.markdown("### 10-Feature OOD & Distribution Summary")
            render_compact_table(
                report.ood_feature_summary,
                headers={
                    "Feature": "Feature",
                    "Batch_Min": "Batch Min",
                    "Batch_Mean": "Batch Mean",
                    "Batch_Max": "Batch Max",
                    "Train_Min": "Train Min",
                    "Train_Mean": "Train Mean",
                    "Train_Max": "Train Max",
                    "Rows_Outside_Train_Range": "OOB Range",
                    "Rows_Extreme_Z": "|z| > 4",
                    "Pct_Outside_Q01_Q99": "% Outside P01–P99",
                    "Batch_Mean_Shift_SD": "Mean Shift (SD)",
                },
                formatters={
                    "Batch_Min": lambda v: f"{float(v):.3f}",
                    "Batch_Mean": lambda v: f"{float(v):.3f}",
                    "Batch_Max": lambda v: f"{float(v):.3f}",
                    "Train_Min": lambda v: f"{float(v):.3f}",
                    "Train_Mean": lambda v: f"{float(v):.3f}",
                    "Train_Max": lambda v: f"{float(v):.3f}",
                    "Rows_Outside_Train_Range": lambda v: f"{int(v):,}",
                    "Rows_Extreme_Z": lambda v: f"{int(v):,}",
                    "Pct_Outside_Q01_Q99": lambda v: f"{float(v):.2f}%",
                    "Batch_Mean_Shift_SD": lambda v: f"{float(v):.3f}",
                },
                code_cols=["Feature"],
            )
            render_csv_download(
                label="Download OOD Summary CSV",
                data=report.ood_feature_summary,
                filename="uplift_lab_ood_summary.csv",
                key="de_download_ood_summary",
            )

    with tab_dist:
        if report.ood_feature_summary is not None:
            col_l, col_r = st.columns([1.0, 1.0], gap="medium")
            with col_l:
                fig_shift = build_feature_shift_chart(report.ood_feature_summary, tokens)
                st.plotly_chart(fig_shift, width="stretch", config=PLOTLY_CONFIG)
            with col_r:
                selected_feat = st.selectbox(
                    "Inspect Feature Distribution",
                    options=list(CANONICAL_FEATURES),
                    key="de_dist_feature_select",
                )
                fig_dist = build_feature_distribution_chart(
                    validated.features_raw[selected_feat],
                    selected_feat,
                    tokens,
                )
                st.plotly_chart(fig_dist, width="stretch", config=PLOTLY_CONFIG)

    with tab_preview:
        st.markdown("### Validated Feature Preview (First 100 Rows)")
        preview_df = validated.features_raw.head(100).copy()
        preview_df.insert(0, "customer_id", validated.customer_ids.head(100).to_numpy())
        render_dataframe(preview_df, height=340)

        with st.expander("Canonical 10-Feature Schema & CP9 Training Reference"):
            render_compact_table(
                _build_schema_contract_df(),
                headers={
                    "Feature": "Feature",
                    "Type": "Type",
                    "Domain_Min": "Domain Min",
                    "Domain_Max": "Domain Max",
                    "CP9_Train_Min": "CP9 Min",
                    "CP9_Train_Mean": "CP9 Mean",
                    "CP9_Train_Max": "CP9 Max",
                    "CP9_Train_P05": "CP9 P05",
                    "CP9_Train_P95": "CP9 P95",
                },
                code_cols=["Feature"],
            )
