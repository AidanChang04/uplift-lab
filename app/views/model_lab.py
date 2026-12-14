"""Page 3 — Model Lab: Multi-model scoring, uplift ranking, deciles, customer inspection, and comparison."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import streamlit as st

from app.components import (
    MetricItem,
    badge_html,
    build_customer_model_comparison_chart,
    build_decile_uplift_chart,
    build_uplift_distribution_chart,
    navigate_to_page,
    render_callout,
    render_compact_table,
    render_contextual_guide,
    render_csv_download,
    render_dataframe,
    render_guided_empty_state,
    render_guided_tour,
    render_metric_strip,
    render_next_step_banner,
    render_page_header,
)
from app.services import (
    DEMO_BENCHMARK_ID,
    build_model_comparison_summary,
    build_ranked_export_dataframe,
    build_ranked_outputs,
    extract_customer_profile,
    load_registered_benchmark,
    score_dataset,
)
from app.state import get_state, set_action_notice, set_active_dataset, set_selected_models
from app.theme import PLOTLY_CONFIG, get_theme_tokens
from src.app_core.config import MODEL_SPECS
from src.app_core.inference import MultiModelScoredBatch, PredictionIntegrityError
from src.app_core.registry import ArtifactIntegrityError


def _capabilities_reference_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Model": spec.display_name,
                "R_Loss_Rounds": spec.selected_rounds,
                "Uplift_Scoring": True,
                "Potential_Outcomes_p0_p1": spec.supports_potential_proba,
                "Propensity_e_hat": spec.supports_propensity,
                "Architecture_Summary": spec.theoretical_notes,
            }
            for spec in MODEL_SPECS.values()
        ]
    )


def _format_capability_explanation(model_id: str) -> str:
    spec = MODEL_SPECS[model_id]
    parts: List[str] = ["Outputs predicted uplift (ITE)."]
    if spec.supports_potential_proba:
        parts.append("Outputs counterfactual conversion probabilities p_control and p_treatment.")
    else:
        parts.append(
            "Does NOT output p_control or p_treatment (this architecture estimates treatment effects directly "
            "via second-stage regression rather than separate potential-outcome probability heads)."
        )
    if spec.supports_propensity:
        parts.append("Outputs cross-fitted propensity score e_hat(x) clipped to [0.02, 0.98].")
    else:
        parts.append("Does NOT output an explicit propensity score e_hat(x) at inference time.")
    return " ".join(parts)


def _run_scoring(validated, model_ids: List[str], primary_model_id: str) -> None:
    set_selected_models(model_ids, primary_model_id=primary_model_id)
    try:
        with st.spinner(f"Scoring {len(validated.features_raw):,} rows across {len(model_ids)} frozen CP10 model(s)..."):
            batch = score_dataset(validated, model_ids=model_ids)
        st.session_state["scored_batch"] = batch
        st.session_state["scored_dataset_key"] = get_state("active_dataset_key")
        st.session_state["gt_eval_result"] = None
        st.session_state["obs_eval_result"] = None
        set_action_notice(
            title="Scoring Complete",
            body=(
                f"Generated uplift predictions across {len(model_ids)} frozen model(s). "
                "You can now inspect individual customers, compare model rankings, or simulate a campaign."
            ),
            tone="positive",
            next_page="campaign_simulator",
            next_label="Open Campaign Simulator",
        )
    except (ArtifactIntegrityError, PredictionIntegrityError, ValueError, KeyError) as exc:
        st.session_state["scored_batch"] = None
        st.session_state["scored_dataset_key"] = None
        st.error(f"Scoring failed — no fallback model was substituted: {exc}")


def _build_spearman_agreement_df(batch: MultiModelScoredBatch) -> pd.DataFrame:
    mids = list(batch.results.keys())
    names = [MODEL_SPECS[m].display_name for m in mids]
    mat = np.ones((len(mids), len(mids)), dtype=np.float64)
    for i, mi in enumerate(mids):
        for j in range(i + 1, len(mids)):
            mj = mids[j]
            corr = float(spearmanr(batch.results[mi].uplift, batch.results[mj].uplift)[0])
            mat[i, j] = corr
            mat[j, i] = corr
    df = pd.DataFrame(mat, index=names, columns=names)
    df.insert(0, "Model", names)
    return df.reset_index(drop=True)


def render() -> None:
    tokens = get_theme_tokens(str(get_state("theme_mode")))

    render_page_header(
        title="Model Lab",
        subtitle="Score validated customer batches, inspect deterministic uplift rankings and deciles, and compare model predictions.",
    )

    render_guided_tour(key_prefix="ml_tour", current_page_key="model_lab")

    validated = get_state("active_validated_dataset")
    report = get_state("active_validation_report")
    active_label = str(get_state("active_dataset_label"))

    # === Empty State: No Validated Dataset Loaded ===
    if validated is None or report is None or not report.is_valid:
        render_guided_empty_state(
            callout_title="No Validated Dataset Loaded",
            what_page_does="Model Lab scores customers across up to five frozen Checkpoint 10 uplift learners, ranks them into deciles, and lets you inspect individual customer profiles.",
            why_action_needed="Load the SHA-256-verified synthetic demo benchmark below or validate a custom CSV/Parquet dataset in Data Explorer first.",
            tone="info",
        )
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            if st.button(
                "Load Demo Benchmark (Synthetic CP10 Test B)",
                type="primary",
                key="ml_empty_load_demo",
                use_container_width=True,
                help="Loads 20,000 synthetic telecom records with SHA-256 verification (not real production customers).",
            ):
                try:
                    with st.spinner("Verifying SHA-256 and loading synthetic benchmark..."):
                        rep_b, val_b, key_b, label_b = load_registered_benchmark(DEMO_BENCHMARK_ID)
                    set_active_dataset(
                        dataset_key=key_b,
                        label=label_b,
                        source="registered_benchmark",
                        report=rep_b,
                        validated=val_b,
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not load demo benchmark: {exc}")
        with c2:
            if st.button(
                "Open Data Explorer",
                type="secondary",
                key="ml_empty_goto_de",
                use_container_width=True,
            ):
                pages_map = st.session_state.get("_nav_pages", {})
                if "data_explorer" in pages_map:
                    st.switch_page(pages_map["data_explorer"])
        return

    # === Epistemic Dataset Identification Notice ===
    if validated.is_registry_verified_benchmark:
        render_callout(
            f"Active Synthetic Benchmark: {active_label} ({report.n_rows:,} synthetic records)",
            "Synthetic benchmark customers are used for reproducible evaluation and do not represent live production customers. "
            "Uplift scores below are model predictions — not observed treatment effects.",
            tone="benchmark",
        )
    else:
        render_callout(
            f"Active Dataset: {active_label} ({report.n_rows:,} rows · {report.mode.value})",
            "All uplift scores, deciles, and rankings shown in Model Lab are model-predicted estimates, not observed individual treatment effects.",
            tone="info",
        )

    # === Section 1: Model Selection & Capability Bar ===
    all_model_ids = list(MODEL_SPECS.keys())
    cur_primary = str(get_state("primary_model_id"))
    if cur_primary not in MODEL_SPECS:
        cur_primary = all_model_ids[0]
    cur_selected = [m for m in get_state("selected_model_ids") if m in MODEL_SPECS]
    if cur_primary not in cur_selected:
        cur_selected = [cur_primary] + cur_selected

    with st.container(border=True):
        sel_l, sel_m, sel_r = st.columns([0.30, 0.44, 0.26], gap="medium")
        with sel_l:
            chosen_primary = st.selectbox(
                "Primary Model (Ranking & Inspector)",
                options=all_model_ids,
                index=all_model_ids.index(cur_primary),
                format_func=lambda mid: MODEL_SPECS[mid].display_name,
                key="ml_primary_model_select",
            )
        with sel_m:
            default_multi = list(dict.fromkeys([chosen_primary] + cur_selected))
            chosen_models = st.multiselect(
                "Models to Score / Compare",
                options=all_model_ids,
                default=default_multi,
                format_func=lambda mid: MODEL_SPECS[mid].display_name,
                key="ml_compare_models_select",
                help="Select one or more frozen Checkpoint 10 learners. Primary model is always included.",
            )
            effective_models = list(dict.fromkeys([chosen_primary] + list(chosen_models)))
        with sel_r:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            score_clicked = st.button(
                "Score Selected Models",
                type="primary",
                key="ml_score_btn",
                use_container_width=True,
            )

        # Capability pills clearly distinguishing uplift vs potential outcomes vs propensity
        p_spec = MODEL_SPECS[chosen_primary]
        cap_html = " ".join(
            [
                badge_html("Uplift Score: Supported", "positive"),
                badge_html(
                    "p_control / p_treatment: Supported" if p_spec.supports_potential_proba else "p_control / p_treatment: Unsupported",
                    "positive" if p_spec.supports_potential_proba else "neutral",
                ),
                badge_html(
                    "Propensity e_hat(x): Supported" if p_spec.supports_propensity else "Propensity e_hat(x): Unsupported",
                    "positive" if p_spec.supports_propensity else "neutral",
                ),
            ]
        )
        st.markdown(f"<div style='margin-top:0.25rem;display:flex;gap:0.4rem;flex-wrap:wrap;'>{cap_html}</div>", unsafe_allow_html=True)
        st.caption(_format_capability_explanation(chosen_primary))

    if score_clicked or st.session_state.pop("_ml_pending_score_all_five", False):
        _run_scoring(validated, effective_models, primary_model_id=chosen_primary)

    batch: MultiModelScoredBatch | None = get_state("scored_batch")

    # If user changed primary model to one already in scored_batch, update primary_model_id smoothly
    if batch is not None and chosen_primary in batch.results and chosen_primary != get_state("primary_model_id"):
        set_selected_models(list(batch.results.keys()), primary_model_id=chosen_primary)

    # === Unscored State ===
    if batch is None or chosen_primary not in batch.results:
        render_callout(
            "Ready to Score",
            f"Click 'Score Selected Models' above to run SHA-256-verified inference on {report.n_rows:,} rows "
            f"using {', '.join(MODEL_SPECS[m].display_name for m in effective_models)}.",
            tone="info",
        )
        st.markdown("### Frozen CP10 Model Capabilities")
        render_compact_table(
            _capabilities_reference_df(),
            headers={
                "Model": "Model",
                "R_Loss_Rounds": "R-Loss Rounds",
                "Uplift_Scoring": "Uplift Score",
                "Potential_Outcomes_p0_p1": "p_control / p_treatment",
                "Propensity_e_hat": "Propensity e_hat",
                "Architecture_Summary": "Methodological Notes",
            },
            formatters={
                "R_Loss_Rounds": lambda v: f"{int(v):d}",
                "Uplift_Scoring": lambda v: "Yes" if bool(v) else "No",
                "Potential_Outcomes_p0_p1": lambda v: "Yes" if bool(v) else "No",
                "Propensity_e_hat": lambda v: "Yes" if bool(v) else "No",
            },
            numeric_cols=["R_Loss_Rounds"],
            wrap_cols=["Architecture_Summary"],
        )
        return

    # === Scored Analytical Workspace ===
    render_next_step_banner(
        title="Scoring Complete — Next Steps",
        body=(
            f"Scored {len(batch.results)} model(s) on {report.n_rows:,} rows. Inspect top deciles and individual "
            "customers below, or continue to Campaign Simulator to test targeting budgets and ROI."
        ),
        next_page="campaign_simulator",
        next_label="Simulate Campaign",
        secondary_page="causal_evaluation",
        secondary_label="Evaluate Models",
        key="ml_scored_next",
        tone="positive",
    )

    with st.expander("What does this mean? — Interpreting uplift scores, deciles & propensity vs uplift", expanded=False):
        st.markdown(
            """
- **What an uplift score represents:** The estimated change in conversion probability caused by contacting the customer (`P(Y=1|T=1, X) - P(Y=1|T=0, X)`). For example, `+0.06` estimates a `+6` percentage-point incremental lift.
- **Why positive uplift does not guarantee conversion:** Uplift is a probability difference, not a certainty. A customer moving from `10%` to `16%` has strong positive uplift (`+0.06`) even though most customers in that group still do not convert.
- **What the top decile (`D10`) means:** The top 10% of customers ranked by predicted uplift — typically the strongest candidates for budget-constrained targeting.
- **Why models can rank customers differently:** S-, T-, X-, DR-, and P-OR-LogitBoost make different bias-variance trade-offs under confounding. Use **Model Comparison** to inspect agreement and **Causal Evaluation** to audit model quality.
- **Inspecting an individual customer:** Open the **Customer Inspector** tab and enter any rank (`1` = highest predicted uplift) to inspect their 10 features and per-model outputs.
            """
        )
        st.markdown("##### Illustrative Example: Conversion Propensity vs Incremental Treatment Effect")
        ex_df = pd.DataFrame(
            [
                {"Customer": "Customer A (Sure Thing)", "No-Contact Conv.": "80%", "Contacted Conv.": "81%", "Predicted Uplift": "+0.01", "Takeaway": "High conversion propensity, minimal incremental gain."},
                {"Customer": "Customer B (Persuadable)", "No-Contact Conv.": "18%", "Contacted Conv.": "34%", "Predicted Uplift": "+0.16", "Takeaway": "Moderate propensity, high causal lift — prioritize."},
                {"Customer": "Customer C (Do-Not-Disturb)", "No-Contact Conv.": "40%", "Contacted Conv.": "31%", "Predicted Uplift": "-0.09", "Takeaway": "Outreach lowers conversion — exclude from targeting."},
            ]
        )
        render_compact_table(
            ex_df,
            numeric_cols=["No-Contact Conv.", "Contacted Conv.", "Predicted Uplift"],
            wrap_cols=["Takeaway"],
        )

    primary_res = batch.results[chosen_primary]
    u_primary = primary_res.uplift
    n_total = len(u_primary)
    n_pos = int(np.sum(u_primary > 1e-4))
    n_neg = int(np.sum(u_primary < -1e-4))
    n_zero = n_total - n_pos - n_neg
    latency_ms = float(batch.inference_seconds.get(chosen_primary, 0.0) * 1000.0)

    # Restrained 4-metric summary strip (concise non-truncating labels, QA-13)
    render_metric_strip(
        [
            MetricItem(
                label=f"Mean Uplift · {primary_res.display_name}",
                value=f"{float(np.mean(u_primary)):+.4f}",
                delta=f"SD {float(np.std(u_primary)):.4f}",
                help_text="Mean and standard deviation of model-predicted uplift (not observed effect).",
            ),
            MetricItem(
                label="Positive Uplift (> +1e-4)",
                value=f"{100.0 * n_pos / n_total:.1f}%",
                delta=f"{n_pos:,} of {n_total:,}",
            ),
            MetricItem(
                label="Negative / Do-Not-Disturb",
                value=f"{100.0 * n_neg / n_total:.1f}%",
                delta=f"{n_neg:,} neg · {n_zero:,} near-zero",
                help_text="Customers with predicted uplift < -1e-4 (potential do-not-disturb risk).",
            ),
            MetricItem(
                label="Inference / OOD Rows",
                value=f"{latency_ms:.0f} ms",
                delta=f"{report.n_ood_rows:,} OOD-range row(s)",
            ),
        ]
    )

    ranked_df, deciles_df = build_ranked_outputs(batch, model_id=chosen_primary, n_deciles=10, sort_by_rank=True)
    scored_ids = list(batch.results.keys())

    tab_rank, tab_inspect, tab_compare = st.tabs(
        ["Uplift Ranking & Deciles", "Customer Inspector", "Model Comparison"]
    )

    # --- TAB 1: UPLIFT RANKING & DECILES ---
    with tab_rank:
        ch_l, ch_r = st.columns([1.0, 1.0], gap="medium")
        with ch_l:
            fig_hist = build_uplift_distribution_chart(batch, [chosen_primary], tokens)
            st.plotly_chart(fig_hist, width="stretch", config=PLOTLY_CONFIG)
        with ch_r:
            fig_dec = build_decile_uplift_chart(deciles_df, chosen_primary, tokens)
            st.plotly_chart(fig_dec, width="stretch", config=PLOTLY_CONFIG)

        st.markdown("### Decile-Level Uplift Summary")
        st.caption(
            "Decile 10 contains the highest model-predicted uplift customers; Decile 1 contains the lowest. "
            "Cumulative figures are model-estimated expectations (sum of predicted uplift), not observed conversions."
        )
        render_compact_table(
            deciles_df,
            headers={
                "uplift_decile": "Decile",
                "customers": "Customers",
                "min_predicted_uplift": "Min Pred. Uplift",
                "mean_predicted_uplift": "Mean Pred. Uplift",
                "max_predicted_uplift": "Max Pred. Uplift",
                "pct_positive_uplift": "% Positive",
                "model_estimated_incr_conversions": "Model-Est Conv.",
                "cumulative_customers": "Cum. Customers",
                "cumulative_model_est_incr_conversions": "Cum. Model-Est Conv.",
            },
            formatters={
                "uplift_decile": lambda v: f"D{int(v)}",
                "customers": lambda v: f"{int(v):,}",
                "min_predicted_uplift": lambda v: f"{float(v):+.5f}",
                "mean_predicted_uplift": lambda v: f"{float(v):+.5f}",
                "max_predicted_uplift": lambda v: f"{float(v):+.5f}",
                "pct_positive_uplift": lambda v: f"{float(v):.1f}%",
                "model_estimated_incr_conversions": lambda v: f"{float(v):,.2f}",
                "cumulative_customers": lambda v: f"{int(v):,}",
                "cumulative_model_est_incr_conversions": lambda v: f"{float(v):,.2f}",
            },
            code_cols=["uplift_decile"],
        )

        st.markdown("### Ranked Customer Table")
        f1, f2, f3, f4 = st.columns([0.28, 0.24, 0.24, 0.24], gap="small")
        with f1:
            seg_filter = st.selectbox(
                "Uplift Segment",
                options=[
                    "All Segments",
                    "Positive Uplift (Persuadable)",
                    "Near-Zero Uplift (Neutral)",
                    "Negative Uplift (Do-Not-Disturb)",
                ],
                key="ml_segment_filter",
            )
        with f2:
            max_dec = int(ranked_df["uplift_decile"].max())
            min_dec = int(ranked_df["uplift_decile"].min())
            if max_dec > min_dec:
                dec_range = st.slider(
                    "Decile Range",
                    min_value=min_dec,
                    max_value=max_dec,
                    value=(min_dec, max_dec),
                    key="ml_decile_range",
                )
            else:
                dec_range = (min_dec, max_dec)
        with f3:
            sort_choice = st.selectbox(
                "Sort Order",
                options=["Rank (Highest Uplift)", "Lowest Uplift First", "Customer ID (Asc)"],
                key="ml_sort_choice",
            )
        with f4:
            cid_query = st.text_input("Search Customer ID", value="", key="ml_cid_search", placeholder="e.g. 10042")
            ood_only = st.checkbox("OOD-range rows only", value=False, key="ml_ood_only")

        view_df = ranked_df.copy()
        if seg_filter != "All Segments":
            view_df = view_df[view_df["uplift_segment"] == seg_filter]
        view_df = view_df[(view_df["uplift_decile"] >= dec_range[0]) & (view_df["uplift_decile"] <= dec_range[1])]
        if ood_only:
            view_df = view_df[view_df["ood_flag"]]
        if cid_query.strip():
            q = cid_query.strip().lower()
            view_df = view_df[view_df["customer_id"].astype(str).str.lower().str.contains(q, regex=False)]

        if sort_choice == "Lowest Uplift First":
            view_df = view_df.sort_values(["uplift_rank"], ascending=False)
        elif sort_choice == "Customer ID (Asc)":
            view_df = view_df.sort_values(["customer_id", "uplift_rank"], ascending=[True, True])

        display_cols = [
            "customer_id",
            "uplift_rank",
            "top_targeting_pct",
            "uplift_decile",
            "uplift_segment",
            "predicted_uplift",
        ]
        for aux_col in ("pred_p_control", "pred_p_treatment", "pred_propensity"):
            if aux_col in view_df.columns:
                display_cols.append(aux_col)
        display_cols.append("ood_flag")

        st.caption(f"Showing {len(view_df):,} of {n_total:,} customers (capped display at 2,000 rows; CSV export contains all {n_total:,} ranked rows).")
        render_dataframe(
            view_df[display_cols].head(2000),
            height=380,
            column_config={
                "customer_id": st.column_config.TextColumn("Customer ID"),
                "uplift_rank": st.column_config.NumberColumn("Rank", format="%d", width="small"),
                "top_targeting_pct": st.column_config.NumberColumn("Top %", format="%.2f%%", width="small"),
                "uplift_decile": st.column_config.NumberColumn("Decile", format="D%d", width="small"),
                "uplift_segment": st.column_config.TextColumn("Segment", width="medium"),
                "predicted_uplift": st.column_config.NumberColumn("Predicted Uplift", format="%+.5f"),
                "pred_p_control": st.column_config.NumberColumn("Pred p(Y=1|T=0)", format="%.4f"),
                "pred_p_treatment": st.column_config.NumberColumn("Pred p(Y=1|T=1)", format="%.4f"),
                "pred_propensity": st.column_config.NumberColumn("Pred e_hat(x)", format="%.4f"),
                "ood_flag": st.column_config.CheckboxColumn("OOD", width="small"),
            },
        )

        export_df = build_ranked_export_dataframe(batch, primary_model_id=chosen_primary, sort_by_rank=True)
        render_csv_download(
            label=f"Download Ranked Customers CSV ({primary_res.display_name})",
            data=export_df,
            filename=f"uplift_lab_ranked_{chosen_primary}.csv",
            key="ml_download_ranked_csv",
            help_text="Exports customer_id, deterministic rank, decile, segment, predicted uplift, supported auxiliary outputs, and OOD flag. Excludes private/provenance metadata.",
        )

    # --- TAB 2: INDIVIDUAL CUSTOMER INSPECTOR ---
    with tab_inspect:
        st.markdown("### Individual Customer Profile & Model Outputs")
        ic1, ic2 = st.columns([0.35, 0.65], gap="medium")
        with ic1:
            selected_rank = int(
                st.number_input(
                    "Inspect Customer by Uplift Rank (1 = Highest)",
                    min_value=1,
                    max_value=n_total,
                    value=1,
                    step=1,
                    key="ml_inspect_rank",
                )
            )
        ranked_row = ranked_df.iloc[selected_rank - 1]
        orig_row_idx = int(ranked_row["original_row_index"])
        profile = extract_customer_profile(batch, row_index=orig_row_idx)

        with ic2:
            seg_text = str(ranked_row["uplift_segment"])
            dec_val = int(ranked_row["uplift_decile"])
            seg_tone = (
                "positive"
                if "Positive" in seg_text
                else ("danger" if "Negative" in seg_text else "neutral")
            )
            ood_badge = badge_html("OOD-Range Flagged", "warning") if profile["ood_flag"] else badge_html("Within Train Range", "positive")
            rank_badge = badge_html(f"Rank #{selected_rank:,} / {n_total:,}", "info")
            dec_badge = badge_html(f"Decile D{dec_val}", "neutral")
            seg_badge = badge_html(seg_text, seg_tone)
            st.markdown(
                f"<div style='padding-top:1.35rem;display:flex;gap:0.45rem;flex-wrap:wrap;align-items:center;'>"
                f"<span class='ul-mono' style='font-weight:600;'>Customer ID: {profile['customer_id']}</span>"
                f"{rank_badge}{dec_badge}{seg_badge}{ood_badge}"
                f"</div>",
                unsafe_allow_html=True,
            )

        # Explicit capability explanation for primary model
        primary_spec = MODEL_SPECS[chosen_primary]
        if not primary_spec.supports_potential_proba or not primary_spec.supports_propensity:
            render_callout(
                f"Model Output Support — {primary_spec.display_name}",
                _format_capability_explanation(chosen_primary),
                tone="info",
            )

        prof_l, prof_r = st.columns([1.0, 1.0], gap="medium")
        with prof_l:
            st.markdown("#### Canonical Input Features vs CP9 Training Reference")
            render_compact_table(
                profile["features_df"],
                headers={
                    "Feature": "Feature",
                    "Value": "Customer Value",
                    "Train_P05": "CP9 P05",
                    "Train_Median": "CP9 Median",
                    "Train_P95": "CP9 P95",
                    "Within_Train_Range": "In Range",
                },
                formatters={
                    "Value": lambda v: f"{float(v):.4f}",
                    "Train_P05": lambda v: f"{float(v):.2f}",
                    "Train_Median": lambda v: f"{float(v):.2f}",
                    "Train_P95": lambda v: f"{float(v):.2f}",
                    "Within_Train_Range": lambda v: "Yes" if bool(v) else "OOD",
                },
                code_cols=["Feature"],
                badge_cols=["Within_Train_Range"],
            )
        with prof_r:
            st.markdown("#### Scored Model Outputs for This Customer")
            fig_cust = build_customer_model_comparison_chart(profile["models_df"], tokens)
            st.plotly_chart(fig_cust, width="stretch", config=PLOTLY_CONFIG)

            formatted_models = profile["models_df"].copy()
            formatted_models["p_control"] = [
                f"{r['Pred_P_Control']:.4f}" if pd.notna(r["Pred_P_Control"]) else "Not supported"
                for _, r in formatted_models.iterrows()
            ]
            formatted_models["p_treatment"] = [
                f"{r['Pred_P_Treatment']:.4f}" if pd.notna(r["Pred_P_Treatment"]) else "Not supported"
                for _, r in formatted_models.iterrows()
            ]
            formatted_models["propensity_e_hat"] = [
                f"{r['Pred_Propensity']:.4f}" if pd.notna(r["Pred_Propensity"]) else "Not supported"
                for _, r in formatted_models.iterrows()
            ]
            render_compact_table(
                formatted_models[["Model", "Predicted_Uplift", "p_control", "p_treatment", "propensity_e_hat"]],
                headers={
                    "Model": "Model",
                    "Predicted_Uplift": "Pred. Uplift",
                    "p_control": "p_control",
                    "p_treatment": "p_treatment",
                    "propensity_e_hat": "Propensity e_hat",
                },
                formatters={"Predicted_Uplift": lambda v: f"{float(v):+.5f}"},
                numeric_cols=["Predicted_Uplift", "p_control", "p_treatment", "propensity_e_hat"],
            )

    # --- TAB 3: MULTI-MODEL COMPARISON ---
    with tab_compare:
        render_callout(
            "Predictive Comparison Only — Not Causal Evaluation",
            "This view compares descriptive prediction distributions and rank agreement across models. "
            "Predicted uplift is not an observed treatment effect and cannot establish causal superiority; "
            "use Causal Evaluation for observational R-Loss / IPW / DR diagnostics or verified synthetic benchmarks.",
            tone="info",
        )

        if len(scored_ids) < 2:
            st.caption("Only one model is currently scored. Score additional models to compare distributions and rank agreement.")

            def _request_score_all_five() -> None:
                st.session_state["ml_compare_models_select"] = list(all_model_ids)
                st.session_state["_ml_pending_score_all_five"] = True

            st.button(
                "Score All 5 Frozen CP10 Models",
                type="primary",
                key="ml_score_all_five_btn",
                on_click=_request_score_all_five,
            )
        else:
            fig_multi = build_uplift_distribution_chart(batch, scored_ids, tokens)
            st.plotly_chart(fig_multi, width="stretch", config=PLOTLY_CONFIG)

            st.markdown("### Descriptive Prediction Summary Across Scored Models")
            comp_df = build_model_comparison_summary(batch)
            render_compact_table(
                comp_df[
                    [
                        "Model",
                        "Selected_Rounds",
                        "Mean_Pred_Uplift",
                        "Std_Pred_Uplift",
                        "Median_Pred_Uplift",
                        "Pct_Positive",
                        "Pct_Near_Zero",
                        "Pct_Negative",
                        "Supports_Potential_Proba",
                        "Supports_Propensity",
                        "Inference_Ms",
                    ]
                ],
                headers={
                    "Model": "Model",
                    "Selected_Rounds": "Rounds",
                    "Mean_Pred_Uplift": "Mean Pred.",
                    "Std_Pred_Uplift": "SD Pred.",
                    "Median_Pred_Uplift": "Median Pred.",
                    "Pct_Positive": "% Pos",
                    "Pct_Near_Zero": "% Neutral",
                    "Pct_Negative": "% Neg",
                    "Supports_Potential_Proba": "p0/p1",
                    "Supports_Propensity": "Prop.",
                    "Inference_Ms": "Latency (ms)",
                },
                formatters={
                    "Selected_Rounds": lambda v: f"{int(v):d}",
                    "Mean_Pred_Uplift": lambda v: f"{float(v):+.5f}",
                    "Std_Pred_Uplift": lambda v: f"{float(v):.5f}",
                    "Median_Pred_Uplift": lambda v: f"{float(v):+.5f}",
                    "Pct_Positive": lambda v: f"{float(v):.1f}%",
                    "Pct_Near_Zero": lambda v: f"{float(v):.1f}%",
                    "Pct_Negative": lambda v: f"{float(v):.1f}%",
                    "Supports_Potential_Proba": lambda v: "Yes" if bool(v) else "No",
                    "Supports_Propensity": lambda v: "Yes" if bool(v) else "No",
                    "Inference_Ms": lambda v: f"{float(v):.0f}",
                },
            )

            st.markdown("### Pairwise Rank Agreement (Spearman Correlation of Predicted Uplift)")
            st.caption("Measures ordering agreement between learners on the active batch; high agreement does not imply unbiasedness.")
            sp_df = _build_spearman_agreement_df(batch)
            sp_fmts = {col: (lambda v: f"{float(v):.4f}") for col in sp_df.columns if col != "Model"}
            render_compact_table(sp_df, formatters=sp_fmts)
