"""Page 4 — Campaign Simulator: Model-estimated targeting budget curves, economics, and target audience export."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import streamlit as st

from app.components import (
    MetricItem,
    badge_html,
    build_policy_conversions_chart,
    build_policy_net_return_chart,
    format_currency,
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
)
from app.services import (
    DEMO_BENCHMARK_ID,
    build_fine_policy_curve,
    build_target_export_dataframe,
    find_optimal_policy,
    format_breakeven,
    format_roi,
    is_batch_valid_for_dataset_and_model,
    load_registered_benchmark,
    score_dataset,
    simulate_budget,
    simulate_curve,
)
from app.state import get_state, set_active_dataset, set_selected_models
from app.theme import PLOTLY_CONFIG, get_theme_tokens
from src.app_core.config import MODEL_SPECS
from src.app_core.inference import MultiModelScoredBatch, PredictionIntegrityError
from src.app_core.policy import CampaignEconomics, DEFAULT_BUDGET_PCTS
from src.app_core.registry import ArtifactIntegrityError


def _score_model_for_simulator(validated, active_dataset_key: str, model_id: str) -> None:
    try:
        with st.spinner(f"Scoring {len(validated.features_raw):,} rows with {MODEL_SPECS[model_id].display_name}..."):
            batch = score_dataset(validated, model_ids=[model_id])
        set_selected_models([model_id], primary_model_id=model_id)
        st.session_state["scored_batch"] = batch
        st.session_state["scored_dataset_key"] = active_dataset_key
        st.session_state["gt_eval_result"] = None
        st.session_state["obs_eval_result"] = None
    except (ArtifactIntegrityError, PredictionIntegrityError, ValueError, KeyError) as exc:
        st.session_state["scored_batch"] = None
        st.session_state["scored_dataset_key"] = None
        st.error(f"Scoring failed — no stale predictions or fallback model used: {exc}")


def render() -> None:
    tokens = get_theme_tokens(str(get_state("theme_mode")))

    render_page_header(
        title="Campaign Simulator",
        subtitle="Explore targeting budgets and user-supplied campaign economics using model-predicted uplift rankings.",
    )

    render_guided_tour(key_prefix="cs_tour", current_page_key="campaign_simulator")

    # Mandatory persistent epistemic simulation notice
    render_callout(
        "MODEL_ESTIMATED_SIMULATION_NOT_OBSERVED",
        "All incremental conversions, incremental revenue, net return, and ROI values on this page are "
        "model-estimated expectations computed from predicted uplift and user-supplied economic assumptions — "
        "NOT observed or guaranteed campaign outcomes. Offer cost is modelled per targeted customer "
        "(unit targeting cost = contact cost + offer cost).",
        tone="info",
    )

    validated = get_state("active_validated_dataset")
    report = get_state("active_validation_report")
    active_dataset_key = get_state("active_dataset_key")
    active_label = str(get_state("active_dataset_label"))

    # === Empty State: No Validated Dataset Loaded ===
    if validated is None or report is None or not report.is_valid or active_dataset_key is None:
        render_guided_empty_state(
            callout_title="No Validated Dataset Loaded",
            what_page_does="Campaign Simulator lets you test targeting budgets, contact/offer costs, and expected net return using model-predicted uplift rankings.",
            why_action_needed="Load the verified synthetic demo benchmark below or validate a custom dataset in Data Explorer to begin simulating campaigns.",
            tone="warning",
        )
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            if st.button(
                "Load Demo Benchmark (Synthetic CP10 Test B)",
                type="primary",
                key="cs_empty_load_demo",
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
                key="cs_empty_goto_de",
                use_container_width=True,
            ):
                pages_map = st.session_state.get("_nav_pages", {})
                if "data_explorer" in pages_map:
                    st.switch_page(pages_map["data_explorer"])
        return

    if validated.is_registry_verified_benchmark:
        st.caption(
            f"Active Synthetic Benchmark: {active_label} ({report.n_rows:,} synthetic records — not real production customers)."
        )
    else:
        st.caption(f"Active Dataset: {active_label} ({report.n_rows:,} rows · {report.mode.value}).")

    # === Section 1: Model Selection & Stale-Prediction-Safe Reuse ===
    all_model_ids = list(MODEL_SPECS.keys())
    cur_primary = str(get_state("primary_model_id"))
    if cur_primary not in MODEL_SPECS:
        cur_primary = all_model_ids[0]

    with st.container(border=True):
        m_col, s_col = st.columns([0.55, 0.45], gap="medium")
        with m_col:
            chosen_model = st.selectbox(
                "Registered CP10 Model for Policy Simulation",
                options=all_model_ids,
                index=all_model_ids.index(cur_primary),
                format_func=lambda mid: MODEL_SPECS[mid].display_name,
                key="cs_model_select",
            )

        batch: MultiModelScoredBatch | None = get_state("scored_batch")
        scored_key = get_state("scored_dataset_key")
        batch_valid = is_batch_valid_for_dataset_and_model(
            scored_batch=batch,
            scored_dataset_key=scored_key,
            active_dataset_key=active_dataset_key,
            expected_n_rows=report.n_rows,
            model_id=chosen_model,
        )

        with s_col:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            if batch_valid:
                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:0.45rem;padding-top:0.3rem;'>"
                    f"{badge_html('Predictions Ready', 'positive')}"
                    f"<span style='font-size:0.8rem;color:var(--ul-text-secondary);'>Reusing verified predictions for active dataset</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            else:
                if st.button(
                    f"Score {MODEL_SPECS[chosen_model].display_name} for Simulation",
                    type="primary",
                    key="cs_score_model_btn",
                    use_container_width=True,
                ):
                    _score_model_for_simulator(validated, active_dataset_key, chosen_model)
                    batch = get_state("scored_batch")
                    scored_key = get_state("scored_dataset_key")
                    batch_valid = is_batch_valid_for_dataset_and_model(
                        scored_batch=batch,
                        scored_dataset_key=scored_key,
                        active_dataset_key=active_dataset_key,
                        expected_n_rows=report.n_rows,
                        model_id=chosen_model,
                    )

    if not batch_valid or batch is None:
        render_callout(
            "Model Not Yet Scored on Active Dataset",
            f"Click 'Score {MODEL_SPECS[chosen_model].display_name} for Simulation' above (or score models in Model Lab). "
            "Predictions from previous datasets or other models are never reused.",
            tone="info",
        )
        return

    render_contextual_guide(
        "Tips & tricks — Understanding targeting %, incremental conversions, net return & ROI",
        [
            (
                "What does targeting percentage mean?",
                "Targeting `X%` selects the top `X%` of customers ranked deterministically from highest to lowest "
                "predicted uplift. Enabling 'Exclude negative predicted uplift' stops before contacting customers "
                "predicted to react negatively (`< 0`).",
            ),
            (
                "Why is targeting 100% rarely optimal?",
                "Each extra contacted customer adds contact + offer cost. Once predicted uplift drops below the "
                "breakeven uplift (`unit_cost / conversion_value`), adding more customers reduces net return. "
                "Compare `10%`, `20%`, `50%`, and the Profit-Maximising budget instead of assuming higher reach is better.",
            ),
            (
                "What do incremental conversions, net return, and ROI represent?",
                "Incremental conversions equal the sum of predicted uplift among targeted customers. Net return is "
                "`estimated_incremental_revenue - campaign_cost`. ROI is `net_return / campaign_cost` and displays "
                "`N/A` whenever campaign cost is `$0.00`.",
            ),
            (
                "Why are these estimates rather than guaranteed outcomes?",
                "All financial figures depend on both uplift model accuracy and your user-supplied economic inputs. "
                "Validate real campaign lift with a randomized holdout before committing full marketing spend.",
            ),
        ],
    )

    # === Section 2: Interactive Controls & Simulation Workspace ===
    uplift = batch.results[chosen_model].uplift
    stored_econ: CampaignEconomics = get_state("economics")
    stored_budget = float(get_state("budget_pct"))
    stored_excl = bool(get_state("exclude_negative_uplift"))

    @st.fragment
    def _simulator_workspace() -> None:
        ctrl_col, res_col = st.columns([0.38, 0.62], gap="medium")

        with ctrl_col:
            with st.container(border=True):
                st.markdown("### User-Supplied Assumptions")
                st.caption("Inputs below are user assumptions — not learned model parameters.")

                # Budget slider + quick preset buttons using on_click callbacks (runs before widget init)
                if "cs_budget_slider" not in st.session_state:
                    st.session_state["cs_budget_slider"] = stored_budget

                budget_pct = float(
                    st.slider(
                        "Targeting Budget (% of Customers)",
                        min_value=0.0,
                        max_value=100.0,
                        step=1.0,
                        key="cs_budget_slider",
                        help="Percentage of customers targeted in deterministic descending order of predicted uplift.",
                    )
                )

                exclude_neg = st.checkbox(
                    "Exclude negative predicted uplift (< 0)",
                    value=stored_excl,
                    key="cs_exclude_neg",
                    help="Drops customers with predicted_uplift < 0.0 within the budget cap (exact 0.0 uplift retained per policy.py).",
                )

                st.divider()
                st.markdown("#### Unit Campaign Economics")
                conv_value = float(
                    st.number_input(
                        "Revenue per Incremental Conversion ($)",
                        min_value=0.0,
                        value=float(stored_econ.conversion_value),
                        step=5.0,
                        format="%.2f",
                        key="cs_conv_value",
                        help="User assumption: incremental revenue attributed to one model-estimated incremental conversion.",
                    )
                )
                contact_cost = float(
                    st.number_input(
                        "Contact Cost per Targeted Customer ($)",
                        min_value=0.0,
                        value=float(stored_econ.contact_cost),
                        step=0.25,
                        format="%.2f",
                        key="cs_contact_cost",
                        help="User assumption: outreach/contact cost incurred for every targeted customer.",
                    )
                )
                offer_cost = float(
                    st.number_input(
                        "Offer Cost per Targeted Customer ($)",
                        min_value=0.0,
                        value=float(stored_econ.offer_cost),
                        step=0.50,
                        format="%.2f",
                        key="cs_offer_cost",
                        help="User assumption: promotional/offer cost incurred per targeted customer (not conversion-contingent).",
                    )
                )

                try:
                    econ = CampaignEconomics(
                        conversion_value=conv_value,
                        contact_cost=contact_cost,
                        offer_cost=offer_cost,
                    )
                except ValueError as exc:
                    st.error(f"Invalid economic assumptions: {exc}")
                    return

                st.session_state["economics"] = econ
                st.session_state["budget_pct"] = budget_pct
                st.session_state["exclude_negative_uplift"] = exclude_neg

                opt_res = find_optimal_policy(uplift, economics=econ)

                st.markdown(
                    f"<div class='ul-sidebar-card' style='margin-top:0.65rem;'>"
                    f"<div class='ul-sidebar-label'>Derived Economic Thresholds</div>"
                    f"<div>Unit Targeting Cost: <span class='ul-mono'>${econ.unit_targeting_cost:,.2f}</span> / targeted</div>"
                    f"<div>Breakeven Uplift: <span class='ul-mono'>{format_breakeven(econ.breakeven_uplift)}</span></div>"
                    f"<div>Profit-Max Budget: <span class='ul-mono'>{opt_res.budget_pct:.1f}%</span> ({opt_res.customers_targeted:,} customers)</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                def _jump_to_optimal() -> None:
                    st.session_state["cs_budget_slider"] = float(round(opt_res.budget_pct, 1))

                st.button(
                    f"Jump to Profit-Maximising Budget ({opt_res.budget_pct:.1f}%)",
                    type="secondary",
                    key="cs_jump_optimal_btn",
                    on_click=_jump_to_optimal,
                    use_container_width=True,
                )

                overlay_models = False
                if len(batch.results) >= 2:
                    overlay_models = st.checkbox(
                        f"Overlay all {len(batch.results)} scored models",
                        value=False,
                        key="cs_overlay_models",
                    )

        # Compute authoritative policy results via src.app_core.policy
        selected_res = simulate_budget(
            predicted_uplift=uplift,
            budget_pct=budget_pct,
            economics=econ,
            exclude_negative_uplift=exclude_neg,
        )
        fine_curve = build_fine_policy_curve(
            predicted_uplift=uplift,
            economics=econ,
            exclude_negative_uplift=exclude_neg,
            step_pct=5.0,
        )
        std_curve = simulate_curve(
            predicted_uplift=uplift,
            economics=econ,
            budget_pcts=DEFAULT_BUDGET_PCTS,
            exclude_negative_uplift=exclude_neg,
        )

        overlay_dict: Dict[str, pd.DataFrame] | None = None
        if overlay_models and len(batch.results) >= 2:
            overlay_dict = {
                mid: build_fine_policy_curve(
                    res.uplift,
                    economics=econ,
                    exclude_negative_uplift=exclude_neg,
                    step_pct=5.0,
                )
                for mid, res in batch.results.items()
            }

        with res_col:
            # Edge-case notice when targeting includes negative uplift or zero customers
            if selected_res.n_negative_uplift_targeted > 0:
                render_callout(
                    f"Negative Predicted Uplift Included ({selected_res.n_negative_uplift_targeted:,} customers)",
                    "The selected budget targets customers with negative predicted uplift (< 0). "
                    "Enable 'Exclude negative predicted uplift' or lower the budget to avoid predicted do-not-disturb drag.",
                    tone="warning",
                )
            elif float(np.max(uplift)) <= 0.0:
                render_callout(
                    "All Customers Have Non-Positive Predicted Uplift",
                    "No customer exceeds 0.0 predicted uplift under this model; profit-maximising policy targets 0 customers (Treat None).",
                    tone="warning",
                )

            # Restrained 4-metric strip clearly distinguishing targeting, conversions, and financial estimates
            target_share = 100.0 * selected_res.customers_targeted / selected_res.total_customers
            neg_delta = (
                f"{selected_res.n_negative_uplift_targeted:,} neg-uplift targeted"
                if selected_res.n_negative_uplift_targeted > 0
                else f"{target_share:.1f}% of {selected_res.total_customers:,}"
            )
            render_metric_strip(
                [
                    MetricItem(
                        label="Customers Targeted",
                        value=f"{selected_res.customers_targeted:,}",
                        delta=neg_delta,
                        help_text="Selected deterministically by (-predicted_uplift, original_row_index).",
                    ),
                    MetricItem(
                        label="Est. Incr. Conversions",
                        value=f"{selected_res.model_est_incr_conversions:,.2f}",
                        delta=f"{selected_res.model_est_lift_vs_random_conversions:+,.2f} vs Random",
                        help_text="Model-estimated sum of predicted uplift among targeted customers (Treat-None = 0.00).",
                    ),
                    MetricItem(
                        label="Est. Net Return",
                        value=format_currency(selected_res.model_est_net_return),
                        delta=f"{format_currency(selected_res.model_est_net_return - selected_res.random_est_net_return, signed=True)} vs Random",
                        help_text="Model-estimated incremental revenue minus campaign cost (Treat-None = $0.00).",
                    ),
                    MetricItem(
                        label="Est. ROI",
                        value=format_roi(selected_res.model_est_roi),
                        delta=f"Cost {format_currency(selected_res.estimated_campaign_cost)}",
                        help_text="Estimated Net Return / Campaign Cost. Displays N/A when campaign cost is $0.00.",
                    ),
                ]
            )

            st.caption(
                f"Simulation complete for {selected_res.budget_pct:.1f}% targeting ({selected_res.customers_targeted:,} customers). "
                "Try adjusting the targeting slider or clicking 'Jump to Profit-Maximising Budget' to see how estimated outcomes change."
            )

            # Policy Curve Visualizations
            ch_tab_net, ch_tab_conv = st.tabs(["Estimated Net Return Curve", "Estimated Incremental Conversions"])
            with ch_tab_net:
                fig_net = build_policy_net_return_chart(
                    fine_curve,
                    selected_res,
                    opt_res,
                    chosen_model,
                    tokens,
                    overlay_curves=overlay_dict,
                )
                st.plotly_chart(fig_net, width="stretch", config=PLOTLY_CONFIG)
            with ch_tab_conv:
                fig_conv = build_policy_conversions_chart(
                    fine_curve,
                    selected_res,
                    chosen_model,
                    tokens,
                    overlay_curves=overlay_dict,
                )
                st.plotly_chart(fig_conv, width="stretch", config=PLOTLY_CONFIG)

        # === Full-Width Policy & Baseline Comparison (QA-05: readable at 1024px & 1440px) ===
        st.markdown("### Policy & Baseline Comparison (Model-Estimated)")
        baseline_rows = [
            {
                "Policy": "Treat None (0%)",
                "Targeted": 0,
                "Budget_Pct": 0.0,
                "Est_Incr_Conv": 0.0,
                "Est_Incr_Rev": 0.0,
                "Camp_Cost": 0.0,
                "Est_Net_Return": 0.0,
                "Est_ROI": "N/A",
            },
            {
                "Policy": f"Random Targeting ({selected_res.customers_targeted:,} customers)",
                "Targeted": selected_res.customers_targeted,
                "Budget_Pct": selected_res.budget_pct,
                "Est_Incr_Conv": selected_res.random_est_incr_conversions,
                "Est_Incr_Rev": selected_res.random_est_incr_conversions * econ.conversion_value,
                "Camp_Cost": selected_res.estimated_campaign_cost,
                "Est_Net_Return": selected_res.random_est_net_return,
                "Est_ROI": format_roi(
                    selected_res.random_est_net_return / selected_res.estimated_campaign_cost
                    if selected_res.estimated_campaign_cost > 0.0
                    else float("nan")
                ),
            },
            {
                "Policy": f"Selected Policy ({MODEL_SPECS[chosen_model].display_name} · {selected_res.budget_pct:.1f}%)",
                "Targeted": selected_res.customers_targeted,
                "Budget_Pct": selected_res.budget_pct,
                "Est_Incr_Conv": selected_res.model_est_incr_conversions,
                "Est_Incr_Rev": selected_res.model_est_incr_revenue,
                "Camp_Cost": selected_res.estimated_campaign_cost,
                "Est_Net_Return": selected_res.model_est_net_return,
                "Est_ROI": format_roi(selected_res.model_est_roi),
            },
            {
                "Policy": f"Profit-Maximising Policy ({opt_res.budget_pct:.1f}%)",
                "Targeted": opt_res.customers_targeted,
                "Budget_Pct": opt_res.budget_pct,
                "Est_Incr_Conv": opt_res.model_est_incr_conversions,
                "Est_Incr_Rev": opt_res.model_est_incr_revenue,
                "Camp_Cost": opt_res.estimated_campaign_cost,
                "Est_Net_Return": opt_res.model_est_net_return,
                "Est_ROI": format_roi(opt_res.model_est_roi),
            },
        ]
        render_compact_table(
            pd.DataFrame(baseline_rows),
            headers={
                "Policy": "Policy",
                "Targeted": "Targeted",
                "Budget_Pct": "Budget %",
                "Est_Incr_Conv": "Est. Conv.",
                "Est_Incr_Rev": "Est. Rev.",
                "Camp_Cost": "Cost",
                "Est_Net_Return": "Est. Net",
                "Est_ROI": "Est. ROI",
            },
            formatters={
                "Targeted": lambda v: f"{int(v):,}",
                "Budget_Pct": lambda v: f"{float(v):.1f}%",
                "Est_Incr_Conv": lambda v: f"{float(v):,.2f}",
                "Est_Incr_Rev": lambda v: format_currency(v),
                "Camp_Cost": lambda v: format_currency(v),
                "Est_Net_Return": lambda v: format_currency(v),
            },
            numeric_cols=[
                "Targeted",
                "Budget_Pct",
                "Est_Incr_Conv",
                "Est_Incr_Rev",
                "Camp_Cost",
                "Est_Net_Return",
                "Est_ROI",
            ],
        )

        # === Bottom Section: Budget Milestone Table & Selected Target Audience ===
        tab_budgets, tab_audience = st.tabs(["Standard Budget Comparison Table", "Selected Target Audience & Export"])

        with tab_budgets:
            disp_curve = std_curve.copy()
            disp_curve["Est_ROI"] = [format_roi(v) for v in disp_curve["model_est_roi"]]
            render_compact_table(
                disp_curve[
                    [
                        "budget_pct",
                        "customers_targeted",
                        "min_selected_predicted_uplift",
                        "mean_selected_predicted_uplift",
                        "n_negative_uplift_targeted",
                        "model_est_incr_conversions",
                        "random_est_incr_conversions",
                        "model_est_incr_revenue",
                        "estimated_campaign_cost",
                        "model_est_net_return",
                        "Est_ROI",
                    ]
                ],
                headers={
                    "budget_pct": "Budget %",
                    "customers_targeted": "Targeted",
                    "min_selected_predicted_uplift": "Min Uplift",
                    "mean_selected_predicted_uplift": "Mean Uplift",
                    "n_negative_uplift_targeted": "Neg Uplift",
                    "model_est_incr_conversions": "Model Conv.",
                    "random_est_incr_conversions": "Random Conv.",
                    "model_est_incr_revenue": "Est. Rev.",
                    "estimated_campaign_cost": "Cost",
                    "model_est_net_return": "Est. Net",
                    "Est_ROI": "Est. ROI",
                },
                formatters={
                    "budget_pct": lambda v: f"{float(v):.0f}%",
                    "customers_targeted": lambda v: f"{int(v):,}",
                    "min_selected_predicted_uplift": lambda v: "—" if pd.isna(v) else f"{float(v):+.5f}",
                    "mean_selected_predicted_uplift": lambda v: "—" if pd.isna(v) else f"{float(v):+.5f}",
                    "n_negative_uplift_targeted": lambda v: f"{int(v):,}",
                    "model_est_incr_conversions": lambda v: f"{float(v):,.2f}",
                    "random_est_incr_conversions": lambda v: f"{float(v):,.2f}",
                    "model_est_incr_revenue": lambda v: format_currency(v),
                    "estimated_campaign_cost": lambda v: format_currency(v),
                    "model_est_net_return": lambda v: format_currency(v),
                },
                numeric_cols=[
                    "budget_pct",
                    "customers_targeted",
                    "min_selected_predicted_uplift",
                    "mean_selected_predicted_uplift",
                    "n_negative_uplift_targeted",
                    "model_est_incr_conversions",
                    "random_est_incr_conversions",
                    "model_est_incr_revenue",
                    "estimated_campaign_cost",
                    "model_est_net_return",
                    "Est_ROI",
                ],
            )

        with tab_audience:
            _, export_df = build_target_export_dataframe(
                batch=batch,
                model_id=chosen_model,
                budget_pct=budget_pct,
                economics=econ,
                exclude_negative_uplift=exclude_neg,
            )

            if len(export_df) == 0:
                render_callout(
                    "0 Customers Selected at Current Policy Settings",
                    "Increase the targeting budget percentage or adjust the negative-uplift exclusion toggle to select a target audience.",
                    tone="info",
                )
            else:
                fa1, fa2, fa3 = st.columns([0.34, 0.34, 0.32], gap="small")
                with fa1:
                    aud_seg = st.selectbox(
                        "Filter Segment",
                        options=[
                            "All Segments",
                            "Positive Uplift (Persuadable)",
                            "Near-Zero Uplift (Neutral)",
                            "Negative Uplift (Do-Not-Disturb)",
                        ],
                        key="cs_aud_seg",
                    )
                with fa2:
                    aud_sort = st.selectbox(
                        "Sort Audience",
                        options=["Rank (Highest Uplift)", "Lowest Uplift First", "Customer ID (Asc)"],
                        key="cs_aud_sort",
                    )
                with fa3:
                    aud_query = st.text_input("Search Customer ID", value="", key="cs_aud_cid", placeholder="e.g. 10042")
                    aud_ood = st.checkbox("OOD-range rows only", value=False, key="cs_aud_ood")

                aud_view = export_df.copy()
                if aud_seg != "All Segments":
                    aud_view = aud_view[aud_view["uplift_segment"] == aud_seg]
                if aud_ood:
                    aud_view = aud_view[aud_view["ood_flag"]]
                if aud_query.strip():
                    q = aud_query.strip().lower()
                    aud_view = aud_view[aud_view["customer_id"].astype(str).str.lower().str.contains(q, regex=False)]
                if aud_sort == "Lowest Uplift First":
                    aud_view = aud_view.sort_values("uplift_rank", ascending=False)
                elif aud_sort == "Customer ID (Asc)":
                    aud_view = aud_view.sort_values(["customer_id", "uplift_rank"], ascending=[True, True])

                st.caption(
                    f"Showing {len(aud_view):,} of {len(export_df):,} targeted customers (capped display at 2,000 rows; "
                    f"CSV download includes all {len(export_df):,} deterministically ranked targeted customers)."
                )
                render_dataframe(
                    aud_view[
                        [
                            "customer_id",
                            "uplift_rank",
                            "top_targeting_pct",
                            "uplift_decile",
                            "uplift_segment",
                            "predicted_uplift",
                            "ood_flag",
                        ]
                    ].head(2000),
                    height=340,
                    column_config={
                        "customer_id": st.column_config.TextColumn("Customer ID"),
                        "uplift_rank": st.column_config.NumberColumn("Rank", format="%d", width="small"),
                        "top_targeting_pct": st.column_config.NumberColumn("Top %", format="%.2f%%", width="small"),
                        "uplift_decile": st.column_config.NumberColumn("Decile", format="D%d", width="small"),
                        "uplift_segment": st.column_config.TextColumn("Segment", width="medium"),
                        "predicted_uplift": st.column_config.NumberColumn("Predicted Uplift", format="%+.5f"),
                        "ood_flag": st.column_config.CheckboxColumn("OOD", width="small"),
                    },
                )
                render_csv_download(
                    label=f"Download Target Audience CSV ({len(export_df):,} customers)",
                    data=export_df,
                    filename=f"uplift_lab_target_audience_{chosen_model}_{int(round(budget_pct))}pct.csv",
                    key="cs_download_target_csv",
                    help_text="Exports customer_id, deterministic rank, predicted uplift, OOD flag, and MODEL_ESTIMATED_SIMULATION_NOT_OBSERVED basis. Excludes private/provenance metadata.",
                )

    _simulator_workspace()
