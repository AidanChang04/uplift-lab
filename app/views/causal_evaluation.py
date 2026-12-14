"""Page 5 — Causal Evaluation: Strictly separated Ground-Truth Synthetic Benchmark vs Observational Causal Audit."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from app.components import (
    MetricItem,
    badge_html,
    build_gt_decile_calibration_chart,
    build_gt_ite_error_chart,
    build_gt_pehe_bias_chart,
    build_gt_policy_value_chart,
    build_obs_love_plot,
    build_obs_rloss_chart,
    build_obs_secondary_metric_chart,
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
    check_ground_truth_eligibility,
    check_observational_eligibility,
    is_batch_valid_for_dataset_and_model,
    is_eval_fresh,
    load_registered_benchmark,
    make_gt_eval_signature,
    make_obs_eval_signature,
    run_ground_truth_evaluation,
    run_observational_evaluation,
    score_dataset,
)
from app.state import get_state, set_active_dataset
from app.theme import PLOTLY_CONFIG, get_theme_tokens
from src.app_core.config import MODEL_SPECS, VALIDATED_BENCHMARK_DATASETS
from src.app_core.evaluation import (
    GroundTruthEvaluationResult,
    OBSERVATIONAL_CAUSAL_ASSUMPTIONS,
    ObservationalEvaluationResult,
)
from src.app_core.inference import MultiModelScoredBatch, PredictionIntegrityError
from src.app_core.registry import ArtifactIntegrityError, PredictionResult
from src.app_core.validation import UntrustedBenchmarkError, ValidatedDataset

_REGIME_OBS = "Observational Causal Audit (No Ground Truth)"
_REGIME_GT = "Ground-Truth Synthetic Benchmark (Verified Only)"


def _load_registered_into_session(benchmark_id: str) -> None:
    try:
        with st.spinner("Verifying SHA-256 digest and loading registered synthetic benchmark..."):
            rep, val, key, label = load_registered_benchmark(benchmark_id)
        set_active_dataset(
            dataset_key=key,
            label=label,
            source="registered_benchmark",
            report=rep,
            validated=val,
        )
        st.rerun()
    except Exception as exc:
        st.error(f"Failed to load registered benchmark '{benchmark_id}': {exc}")


def _obtain_predictions_for_models(
    validated: ValidatedDataset,
    active_dataset_key: str,
    model_ids: List[str],
) -> Dict[str, PredictionResult]:
    """Reuse matching scored_batch predictions if complete for active dataset, otherwise score via UpliftInferenceService."""
    existing_batch: MultiModelScoredBatch | None = get_state("scored_batch")
    scored_key = get_state("scored_dataset_key")
    n_rows = len(validated.features_raw)

    all_cached = all(
        is_batch_valid_for_dataset_and_model(
            scored_batch=existing_batch,
            scored_dataset_key=scored_key,
            active_dataset_key=active_dataset_key,
            expected_n_rows=n_rows,
            model_id=mid,
        )
        for mid in model_ids
    )
    if all_cached and existing_batch is not None:
        return {mid: existing_batch.results[mid] for mid in model_ids}

    # Score requested models cleanly (never reusing stale or partial batches from another dataset)
    batch = score_dataset(validated, model_ids=model_ids)
    st.session_state["scored_batch"] = batch
    st.session_state["scored_dataset_key"] = active_dataset_key
    return {mid: batch.results[mid] for mid in model_ids}


def _render_methodology_guide() -> None:
    with st.expander("Methodology & Interpretation Guide (Ground-Truth vs Observational Regimes)", expanded=False):
        st.markdown(
            """
1. **Why ground-truth ITE evaluation is possible on synthetic benchmarks:** In synthetic benchmarks (`cp10_fresh_holdout_testB` and `cp9_paired_testA`), the data-generating process (DGP) supplies both potential conversion probabilities (`p_control`, `p_treatment`) and exact `true_uplift = p_treatment - p_control`. This permits direct calculation of PEHE, true ATE bias, decile calibration, and exact expected Oracle policy value.
2. **Why real-world observational data lacks individual ground truth:** In real campaigns each customer is observed under only one treatment arm (`T=1` or `T=0`), never both simultaneously (the Fundamental Problem of Causal Inference). Individual counterfactuals and PEHE are therefore fundamentally unobservable in production data.
3. **What Cross-Fitted R-Loss measures and why cross-fitting is required:** R-Loss evaluates `mean(((Y - m_hat(X)) - (T - e_hat(X)) * tau_hat(X))^2)`, which equals overlap-weighted squared ITE error `E[e*(X)(1 - e*(X))(tau*(X) - tau_hat(X))^2]` up to a constant independent of `tau_hat` under unconfoundedness and accurate nuisances. Strictly out-of-fold cross-fitting ensures no customer's outcome or treatment ever enters its own nuisance estimate `(e_hat, m_hat, mu0_hat, mu1_hat)`.
4. **Why R-Loss is the primary selection criterion in Checkpoint 10:** Unlike naive unweighted observed Qini (which rewards confounding bias under observational treatment assignment), R-Loss is properly orthogonalized to nuisance error and avoids extreme inverse-propensity variance explosions by naturally down-weighting weak-overlap regions.
5. **Why IPW-Qini and DR-Qini are secondary diagnostics:** Inverse-propensity-weighted Qini (`IPW-Qini`) depends heavily on propensity specification and can suffer high variance under weak overlap. Doubly robust criteria (`DR-Qini`, `DR-Policy-Pos`) are consistent if either propensity or outcome nuisances are correctly specified, but remain noisy finite-sample diagnostics — never proof of causal correctness.
6. **Why unmeasured confounding remains an untestable limitation:** All observational estimators (`R-Loss`, `IPW-Qini`, `DR-Qini`, `DR-Policy-Pos`) rely on strong ignorability (no unobserved confounders affecting both treatment assignment and conversion). A strong R-Loss score cannot prove that true ITEs were recovered if hidden confounders exist.
7. **Why synthetic performance does not guarantee live telecom generalization:** Synthetic telecom DGPs approximate real customer behaviour with clean, known functional forms and bounded overlap (`0.10 <= e(x) <= 0.90`). Real marketing campaigns face unmeasured selection bias, non-stationarity, interference, and shifting offer economics; validate with randomized holdouts before deployment.
            """
        )


def _render_ground_truth_regime(
    validated: ValidatedDataset,
    active_dataset_key: str,
    active_label: str,
    tokens,
) -> None:
    st.markdown("## Regime A — Ground-Truth Synthetic Benchmark Evaluation")

    eligible, reason = check_ground_truth_eligibility(validated)
    if not eligible:
        render_callout(
            "Ground-Truth Evaluation Locked — Registry-Verified Synthetic Benchmark Required",
            f"{reason} Switch to 'Observational Causal Audit' to evaluate observed (treatment, conversion) data without ground truth, "
            "or load one of the two SHA-256-verified synthetic benchmarks below.",
            tone="warning",
        )
        b1, b2 = st.columns(2, gap="medium")
        with b1:
            if st.button(
                "Load CP10 Fresh Holdout (Test B, 20k — Untouched Synthetic)",
                type="primary",
                key="ce_gt_lock_load_testB",
                use_container_width=True,
            ):
                _load_registered_into_session(DEMO_BENCHMARK_ID)
        with b2:
            if st.button(
                "Load CP9 Paired Benchmark (Test A, 20k — Previously Evaluated)",
                type="secondary",
                key="ce_gt_lock_load_testA",
                use_container_width=True,
            ):
                _load_registered_into_session("cp9_paired_testA")
        return

    # Synthetic & provenance disclosure
    bid = validated.benchmark_id or ""
    meta = VALIDATED_BENCHMARK_DATASETS.get(bid, {})
    is_untouched = bool(meta.get("is_untouched_holdout", False))
    holdout_note = (
        "Untouched synthetic holdout partition (`cp10_fresh_holdout_testB`)."
        if is_untouched
        else "Previously evaluated in Checkpoint 9 (`cp9_paired_testA`) — use strictly for paired CP9-vs-CP10 comparison, NOT as an untouched holdout."
    )
    render_callout(
        f"Verified Synthetic Benchmark — {active_label}",
        f"{holdout_note} Ground-truth individual treatment effects (`p_control`, `p_treatment`, `true_uplift`) are available ONLY because "
        "this dataset was synthetically generated from a known observational DGP; real-world observational campaign data does not contain true counterfactuals.",
        tone="benchmark",
    )

    all_model_ids = list(MODEL_SPECS.keys())
    with st.container(border=True):
        gt_models = st.multiselect(
            "Frozen CP10 Models to Evaluate (Same Benchmark Conditions)",
            options=all_model_ids,
            default=all_model_ids,
            format_func=lambda mid: MODEL_SPECS[mid].display_name,
            key="ce_gt_models_select",
        )
        c2, c3 = st.columns([0.50, 0.50], gap="medium")
        with c2:
            n_draws = int(
                st.selectbox(
                    "Random Baseline Draws",
                    options=[200, 500, 1000],
                    index=2,
                    key="ce_gt_random_draws",
                    help="Number of reproducible Monte Carlo draws (seed=42) for the Random targeting baseline.",
                )
            )
        with c3:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            run_gt_clicked = st.button(
                "Run Ground-Truth Evaluation",
                type="primary",
                key="ce_run_gt_btn",
                disabled=(len(gt_models) == 0),
                use_container_width=True,
            )

    if not gt_models:
        st.info("Select at least one registered CP10 model to evaluate.")
        return

    budget_pcts = (10.0, 20.0, 30.0, 50.0, 75.0, 100.0)
    expected_sig = make_gt_eval_signature(
        dataset_key=active_dataset_key,
        model_ids=gt_models,
        budget_pcts=budget_pcts,
        random_seed=42,
        n_random_draws=n_draws,
    )

    if run_gt_clicked:
        try:
            with st.spinner(f"Scoring and evaluating {len(gt_models)} frozen CP10 model(s) against verified synthetic ground truth..."):
                preds_map = _obtain_predictions_for_models(validated, active_dataset_key, gt_models)
                gt_res = run_ground_truth_evaluation(
                    validated=validated,
                    predictions=preds_map,
                    budget_pcts=budget_pcts,
                    random_seed=42,
                    n_random_draws=n_draws,
                )
            st.session_state["gt_eval_result"] = gt_res
            st.session_state["gt_eval_signature"] = expected_sig
        except (UntrustedBenchmarkError, ArtifactIntegrityError, PredictionIntegrityError, ValueError) as exc:
            st.session_state["gt_eval_result"] = None
            st.session_state["gt_eval_signature"] = None
            st.error(f"Ground-truth evaluation failed (no fallback used): {exc}")
            return

    gt_result: GroundTruthEvaluationResult | None = get_state("gt_eval_result")
    gt_sig = get_state("gt_eval_signature")

    if not is_eval_fresh(gt_result, gt_sig, expected_sig) or gt_result is None:
        render_callout(
            "Ground-Truth Evaluation Ready",
            "Click 'Run Ground-Truth Evaluation' above to compute PEHE, MAE, true ATE error, Pearson/Spearman correlations, "
            "decile calibration, and exact expected policy value vs Oracle and Random baselines.",
            tone="info",
        )
        return

    metrics_df = gt_result.metrics_df.sort_values("PEHE", ascending=True).reset_index(drop=True)
    best_pehe_row = metrics_df.iloc[0]
    best_spearman_row = metrics_df.sort_values("Spearman", ascending=False).iloc[0]
    true_ate = float(metrics_df["Mean_True_Uplift"].iloc[0])

    render_metric_strip(
        [
            MetricItem(
                label="True Synthetic ATE",
                value=f"{true_ate:+.5f}",
                delta=f"SD {float(metrics_df['Std_True_Uplift'].iloc[0]):.4f} · {float(metrics_df['Pct_Positive_True'].iloc[0]):.1f}% pos",
                help_text="Exact mean of known true_uplift across this synthetic benchmark partition.",
            ),
            MetricItem(
                label="Lowest PEHE (ITE RMSE)",
                value=f"{float(best_pehe_row['PEHE']):.5f}",
                delta=f"{best_pehe_row['Model']} (Bias {float(best_pehe_row['Mean_Bias']):+.4f})",
                help_text="Root mean squared error between predicted and true individual treatment effects (lower is better).",
            ),
            MetricItem(
                label="Highest Spearman Corr.",
                value=f"{float(best_spearman_row['Spearman']):.4f}",
                delta=str(best_spearman_row["Model"]),
                help_text="Rank correlation between predicted and true individual treatment effects.",
            ),
            MetricItem(
                label="Treat-Nobody Baseline",
                value=f"{gt_result.baseline_treat_nobody_expected:,.1f}",
                delta="Expected baseline conversions (sum p_control)",
            ),
        ]
    )

    st.markdown("### Ground-Truth Accuracy Leaderboard (Synthetic Potential Outcomes)")
    st.caption(
        "Regime: Ground-Truth Synthetic Benchmark (`evaluate_ground_truth`). "
        "ATE Estimation Error = `Mean_Bias = Mean_Pred_Uplift - Mean_True_Uplift`. "
        "Note: Unweighted observed Qini/AUUC (confounded under observational treatment assignment) and live bootstrap CIs "
        "are not produced by `evaluate_ground_truth()` and are intentionally reported as unavailable rather than fabricated."
    )
    render_compact_table(
        metrics_df[
            [
                "Model",
                "PEHE",
                "MAE",
                "Mean_Pred_Uplift",
                "Mean_True_Uplift",
                "Mean_Bias",
                "Pearson",
                "Spearman",
                "Calibration_Slope",
                "Calibration_Intercept",
                "Decile_Calibration_MAE",
                "Pct_Positive_Pred",
            ]
        ],
        headers={
            "Model": "Model",
            "PEHE": "PEHE ↓",
            "MAE": "MAE ↓",
            "Mean_Pred_Uplift": "Pred ATE",
            "Mean_True_Uplift": "True ATE",
            "Mean_Bias": "ATE Error (Bias)",
            "Pearson": "Pearson ↑",
            "Spearman": "Spearman ↑",
            "Calibration_Slope": "Calib. Slope",
            "Calibration_Intercept": "Calib. Int.",
            "Decile_Calibration_MAE": "Decile Calib. MAE ↓",
            "Pct_Positive_Pred": "% Pos Pred",
        },
        formatters={
            "PEHE": lambda v: f"{float(v):.5f}",
            "MAE": lambda v: f"{float(v):.5f}",
            "Mean_Pred_Uplift": lambda v: f"{float(v):+.5f}",
            "Mean_True_Uplift": lambda v: f"{float(v):+.5f}",
            "Mean_Bias": lambda v: f"{float(v):+.5f}",
            "Pearson": lambda v: f"{float(v):.4f}",
            "Spearman": lambda v: f"{float(v):.4f}",
            "Calibration_Slope": lambda v: f"{float(v):.3f}",
            "Calibration_Intercept": lambda v: f"{float(v):+.4f}",
            "Decile_Calibration_MAE": lambda v: f"{float(v):.5f}",
            "Pct_Positive_Pred": lambda v: f"{float(v):.1f}%",
        },
    )

    gt_tab_acc, gt_tab_pol, gt_tab_cal = st.tabs(
        ["PEHE & ITE Error", "Expected Policy Value vs Oracle", "Decile Calibration"]
    )

    with gt_tab_acc:
        col_a, col_b = st.columns([1.05, 0.95], gap="medium")
        with col_a:
            st.plotly_chart(build_gt_pehe_bias_chart(metrics_df, tokens), width="stretch", config=PLOTLY_CONFIG)
            st.caption("Measures root mean squared error vs true_uplift (PEHE) and average treatment-effect bias (Pred ATE − True ATE).")
        with col_b:
            err_model = st.selectbox(
                "Inspect Individual ITE Error Distribution",
                options=gt_models,
                format_func=lambda mid: MODEL_SPECS[mid].display_name,
                key="ce_gt_err_model_select",
            )
            batch_cur: MultiModelScoredBatch | None = get_state("scored_batch")
            if batch_cur is not None and err_model in batch_cur.results and validated.ground_truth_cols is not None:
                fig_err = build_gt_ite_error_chart(
                    batch_cur.results[err_model].uplift,
                    validated.ground_truth_cols["true_uplift"].to_numpy(dtype=np.float64),
                    err_model,
                    tokens,
                )
                st.plotly_chart(fig_err, width="stretch", config=PLOTLY_CONFIG)
                st.caption("Distribution of individual-level estimation error (predicted uplift − true uplift); narrower and centered at 0 is better.")

    with gt_tab_pol:
        st.plotly_chart(build_gt_policy_value_chart(gt_result.policy_df, tokens), width="stretch", config=PLOTLY_CONFIG)
        st.caption(
            "Outcome Basis: `GROUND_TRUTH_EXPECTED_POLICY_VALUE` (exact sum of `p_treatment - p_control` for top-k ranked customers, "
            "compared against Monte Carlo Random targeting and the Oracle policy ranked by `true_uplift`)."
        )
        render_dataframe(
            gt_result.policy_df,
            height=320,
            column_config={
                "Policy": st.column_config.TextColumn("Policy", width="medium"),
                "Budget_Pct": st.column_config.NumberColumn("Budget %", format="%.0f%%", width="small"),
                "Customers_Targeted": st.column_config.NumberColumn("Targeted", format="%d"),
                "Expected_Policy_Value": st.column_config.NumberColumn("Expected Total Conv.", format="%.2f"),
                "Expected_Incremental_Conversions": st.column_config.NumberColumn("True Exp. Incr. Conv.", format="%.2f"),
                "Oracle_Capture_Pct": st.column_config.NumberColumn("Oracle Capture %", format="%.1f%%"),
                "Diff_vs_Random": st.column_config.NumberColumn("vs Random", format="%+.2f"),
                "Diff_vs_Oracle": st.column_config.NumberColumn("vs Oracle", format="%+.2f"),
                "Outcome_Basis": st.column_config.TextColumn("Outcome Basis"),
            },
        )

    with gt_tab_cal:
        st.plotly_chart(
            build_gt_decile_calibration_chart(gt_result.decile_calibration_df, tokens),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
        st.caption("Points closer to the dotted `y = x` diagonal indicate better calibration between mean predicted and mean true uplift across deciles.")
        render_dataframe(gt_result.decile_calibration_df, height=300)

    dl1, dl2 = st.columns(2, gap="small")
    with dl1:
        render_csv_download(
            label="Download Ground-Truth Metrics CSV",
            data=metrics_df,
            filename=f"uplift_lab_gt_metrics_{bid}.csv",
            key="ce_dl_gt_metrics",
        )
    with dl2:
        render_csv_download(
            label="Download Ground-Truth Policy Value CSV",
            data=gt_result.policy_df,
            filename=f"uplift_lab_gt_policy_{bid}.csv",
            key="ce_dl_gt_policy",
        )

    render_next_step_banner(
        title="Ground-Truth Evaluation Complete",
        body="Explore how these models translate into budget-constrained ROI in Campaign Simulator, or verify artifact SHA-256 integrity and exact 0.0 parity in Model & System.",
        next_page="campaign_simulator",
        next_label="Open Campaign Simulator",
        secondary_page="model_system",
        secondary_label="Open Model & System",
        key="ce_gt_done_next",
        tone="positive",
    )


def _render_observational_regime(
    validated: ValidatedDataset,
    active_dataset_key: str,
    active_label: str,
    tokens,
) -> None:
    st.markdown("## Regime B — Observational Causal Evaluation (No Ground Truth)")

    obs_view_note = (
        "Running in Observational Audit view on a synthetic benchmark: ground-truth columns (`p_control`, `p_treatment`, `true_uplift`) "
        "are strictly unused and inaccessible here — evaluation relies exclusively on observed binary `(treatment, conversion)`."
        if validated.is_registry_verified_benchmark
        else f"Evaluating observed `(treatment, conversion)` outcomes on '{active_label}' without counterfactual ground truth."
    )
    render_callout(
        "Observational Causal Audit — Propensity-Adjusted & Cross-Fitted (Not Ground-Truth PEHE)",
        f"{obs_view_note} Cross-fitted R-Loss is the primary CP10 model-selection criterion; IPW-Qini, DR-Qini, and DR-Policy-Pos are "
        "secondary diagnostics. Observational metrics cannot establish causal correctness if unmeasured confounding is present, "
        "and a strong R-Loss score does not prove recovery of true individual treatment effects.",
        tone="warning",
    )

    eligible, elig_msg = check_observational_eligibility(validated)
    if not eligible:
        render_callout("Dataset Ineligible for Observational Causal Audit", elig_msg, tone="danger")
        if st.button("Open Data Explorer (Upload Observational Dataset)", type="secondary", key="ce_obs_goto_de"):
            pages_map = st.session_state.get("_nav_pages", {})
            if "data_explorer" in pages_map:
                st.switch_page(pages_map["data_explorer"])
        return

    all_model_ids = list(MODEL_SPECS.keys())
    stored_cfg = dict(get_state("obs_eval_config"))
    default_clip: Tuple[float, float] = tuple(stored_cfg.get("propensity_clip", (0.02, 0.98)))  # type: ignore[assignment]

    with st.container(border=True):
        obs_models = st.multiselect(
            "Frozen CP10 Models to Audit (Identical CV Folds)",
            options=all_model_ids,
            default=all_model_ids,
            format_func=lambda mid: MODEL_SPECS[mid].display_name,
            key="ce_obs_models_select",
        )
        oc2, oc3, oc4 = st.columns([0.28, 0.34, 0.38], gap="medium")
        with oc2:
            n_splits = int(
                st.selectbox(
                    "CV Folds",
                    options=[3, 5],
                    index=1 if int(stored_cfg.get("n_splits", 5)) == 5 else 0,
                    key="ce_obs_n_splits",
                    help="Stratified cross-fitting folds for independent evaluator nuisances (e_hat, m_hat, mu0_hat, mu1_hat).",
                )
            )
        with oc3:
            clip_lo = float(
                st.selectbox(
                    "Propensity Clip",
                    options=[0.01, 0.02, 0.05],
                    index=[0.01, 0.02, 0.05].index(default_clip[0]) if default_clip[0] in (0.01, 0.02, 0.05) else 1,
                    format_func=lambda v: f"[{v:.2f}, {1.0 - v:.2f}]",
                    key="ce_obs_prop_clip",
                    help="Symmetric overlap clipping interval applied to out-of-fold estimated propensities.",
                )
            )
            prop_clip = (clip_lo, round(1.0 - clip_lo, 4))
        with oc4:
            st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
            run_obs_clicked = st.button(
                "Run Observational Audit",
                type="primary",
                key="ce_run_obs_btn",
                disabled=(len(obs_models) == 0),
                use_container_width=True,
            )
        st.caption(f"Eligibility check: {elig_msg} · Cross-fitting fits 4 independent LightGBM nuisance models per fold strictly on training folds.")

    if not obs_models:
        st.info("Select at least one registered CP10 model to audit.")
        return

    random_state = int(stored_cfg.get("random_state", 42))
    expected_sig = make_obs_eval_signature(
        dataset_key=active_dataset_key,
        model_ids=obs_models,
        n_splits=n_splits,
        propensity_clip=prop_clip,
        random_state=random_state,
    )
    st.session_state["obs_eval_config"] = {
        "n_splits": n_splits,
        "propensity_clip": prop_clip,
        "random_state": random_state,
    }

    if run_obs_clicked:
        try:
            with st.spinner(
                f"Cross-fitting {n_splits}-fold observational nuisances (e_hat, m_hat, mu0, mu1) and evaluating {len(obs_models)} model(s)..."
            ):
                preds_map = _obtain_predictions_for_models(validated, active_dataset_key, obs_models)
                obs_res = run_observational_evaluation(
                    validated=validated,
                    predictions=preds_map,
                    n_splits=n_splits,
                    propensity_clip=prop_clip,
                    random_state=random_state,
                )
            st.session_state["obs_eval_result"] = obs_res
            st.session_state["obs_eval_signature"] = expected_sig
        except (ArtifactIntegrityError, PredictionIntegrityError, ValueError, RuntimeError) as exc:
            st.session_state["obs_eval_result"] = None
            st.session_state["obs_eval_signature"] = None
            st.error(f"Observational causal audit failed (no fallback used): {exc}")
            return

    obs_result: ObservationalEvaluationResult | None = get_state("obs_eval_result")
    obs_sig = get_state("obs_eval_signature")

    if not is_eval_fresh(obs_result, obs_sig, expected_sig) or obs_result is None:
        render_callout(
            "Observational Audit Ready — Explicit Run Required",
            "Cross-fitting fits independent nuisance models per fold and is triggered explicitly to keep navigation responsive. "
            "Click 'Run Observational Audit' above.",
            tone="info",
        )
        return

    # === 1. Overlap & Balance Warnings FIRST ===
    if obs_result.overlap_warnings:
        for warn_msg in obs_result.overlap_warnings:
            render_callout("Overlap / Balance Caution", warn_msg, tone="warning")
    else:
        render_callout(
            "Overlap & IPW Balance Diagnostics Acceptable",
            "Effective sample size ratios exceed 50%, extreme propensities (<0.10 or >0.90) are <= 20%, "
            "and residual max |SMD| after IPW is <= 0.10. This checks observed covariates only and cannot rule out unmeasured confounding.",
            tone="positive",
        )

    # === 2. Propensity & Overlap Diagnostic Strip (4 metrics) ===
    ps = obs_result.propensity_summary
    render_metric_strip(
        [
            MetricItem(
                label="Treatment Prevalence",
                value=f"{100.0 * ps['treatment_prevalence']:.1f}%",
                delta=f"OOF Propensity AUC {ps['oof_propensity_roc_auc']:.4f}",
                help_text="Share of treated customers and out-of-fold propensity discrimination (AUC > 0.5 indicates non-random assignment).",
            ),
            MetricItem(
                label="IPW ESS Ratios (T / C)",
                value=f"{100.0 * ps['ess_treated_ratio']:.1f}% / {100.0 * ps['ess_control_ratio']:.1f}%",
                delta=f"{ps['pct_extreme_propensity_lt10_gt90']:.1f}% extreme (<0.10 or >0.90)",
                help_text="Kish effective sample size ratio under inverse-propensity weighting; < 50% signals weak overlap.",
            ),
            MetricItem(
                label="Max |SMD| Before → After IPW",
                value=f"{ps['max_abs_smd_before_ipw']:.3f} → {ps['max_abs_smd_after_ipw']:.3f}",
                delta="Threshold <= 0.10 after IPW",
                help_text="Maximum absolute standardized mean difference across the 10 canonical covariates.",
            ),
            MetricItem(
                label="OOF Propensity Range",
                value=f"[{ps['oof_propensity_min']:.3f}, {ps['oof_propensity_max']:.3f}]",
                delta=f"Brier e={ps['oof_propensity_brier']:.4f} · m={ps['oof_marginal_m_brier']:.4f}",
            ),
        ]
    )

    # === 3. Primary vs Secondary Causal Leaderboard & Visualizations ===
    summary_df = obs_result.summary_metrics_df
    obs_tab_crit, obs_tab_bal, obs_tab_folds = st.tabs(
        ["Primary R-Loss & Secondary Diagnostics", "Propensity Overlap & Covariate Balance", "Per-Fold Stability & Export"]
    )

    with obs_tab_crit:
        c_prim, c_sec = st.columns([1.0, 1.0], gap="medium")
        with c_prim:
            st.markdown(f"{badge_html('Primary Selection Criterion (CP10)', 'info')}", unsafe_allow_html=True)
            st.plotly_chart(build_obs_rloss_chart(summary_df, tokens), width="stretch", config=PLOTLY_CONFIG)
            st.caption(
                "Cross-fitted R-Loss (lower is better) targets overlap-weighted ITE error E[e*(1-e*)(tau* - tau_hat)^2]. "
                "Places reduced weight on weak-overlap tails and cannot detect unmeasured confounding."
            )
        with c_sec:
            st.markdown(f"{badge_html('Secondary Diagnostics (Non-Primary)', 'neutral')}", unsafe_allow_html=True)
            sec_choice = st.selectbox(
                "Select Secondary Diagnostic Metric",
                options=[
                    ("IPW_Qini_Hajek_Mean", "IPW_Qini_Hajek_Std", "IPW-Qini (Hajek-Stabilized)"),
                    ("DR_Qini_Mean", "DR_Qini_Std", "DR-Qini (AIPW)"),
                    ("DR_Policy_Pos_Mean", "DR_Policy_Pos_Std", "DR-Policy-Pos (tau_hat > 0)"),
                ],
                format_func=lambda t: t[2],
                key="ce_obs_sec_metric_select",
            )
            st.plotly_chart(
                build_obs_secondary_metric_chart(summary_df, sec_choice[0], sec_choice[1], sec_choice[2], tokens),
                width="stretch",
                config=PLOTLY_CONFIG,
            )
            st.caption("Secondary diagnostics evaluate de-confounded ranking/policy value under observed covariates; noisy and not proof of causal correctness.")

        st.markdown("### Observational Causal Summary Leaderboard (Sorted by Primary R-Loss)")
        st.caption(
            "Regime: Observational Causal Audit (`evaluate_observational`). Ground-truth PEHE, true ATE, and Oracle policy value "
            "are intentionally unavailable in observational evaluation."
        )
        render_compact_table(
            summary_df,
            headers={
                "Model": "Model",
                "R_Loss_Mean": "R-Loss Mean ↓ (Primary)",
                "R_Loss_Std": "R-Loss SD",
                "IPW_Qini_Hajek_Mean": "IPW-Qini (Hajek) ↑",
                "IPW_Qini_Hajek_Std": "IPW-Qini SD",
                "DR_Qini_Mean": "DR-Qini ↑",
                "DR_Qini_Std": "DR-Qini SD",
                "DR_Policy_Pos_Mean": "DR-Policy (>0) ↑",
                "DR_Policy_Pos_Std": "DR-Policy SD",
                "DR_Policy_20pct_Mean": "DR-Policy 20%",
                "DR_Policy_50pct_Mean": "DR-Policy 50%",
            },
            formatters={
                "R_Loss_Mean": lambda v: f"{float(v):.6f}",
                "R_Loss_Std": lambda v: f"{float(v):.6f}",
                "IPW_Qini_Hajek_Mean": lambda v: f"{float(v):.5f}",
                "IPW_Qini_Hajek_Std": lambda v: f"{float(v):.5f}",
                "DR_Qini_Mean": lambda v: f"{float(v):.5f}",
                "DR_Qini_Std": lambda v: f"{float(v):.5f}",
                "DR_Policy_Pos_Mean": lambda v: f"{float(v):.5f}",
                "DR_Policy_Pos_Std": lambda v: f"{float(v):.5f}",
                "DR_Policy_20pct_Mean": lambda v: f"{float(v):.5f}",
                "DR_Policy_50pct_Mean": lambda v: f"{float(v):.5f}",
            },
        )

    with obs_tab_bal:
        st.plotly_chart(build_obs_love_plot(obs_result.covariate_balance_df, tokens), width="stretch", config=PLOTLY_CONFIG)
        st.caption("Compares absolute standardized mean differences (|SMD|) between treated and control groups before and after inverse-propensity weighting.")
        render_compact_table(
            obs_result.covariate_balance_df,
            headers={
                "Feature": "Feature",
                "SMD_Before_IPW": "SMD Before IPW",
                "Abs_SMD_Before_IPW": "|SMD| Before IPW",
                "SMD_After_IPW": "SMD After IPW",
                "Abs_SMD_After_IPW": "|SMD| After IPW",
            },
            formatters={
                "SMD_Before_IPW": lambda v: f"{float(v):+.4f}",
                "Abs_SMD_Before_IPW": lambda v: f"{float(v):.4f}",
                "SMD_After_IPW": lambda v: f"{float(v):+.4f}",
                "Abs_SMD_After_IPW": lambda v: f"{float(v):.4f}",
            },
            code_cols=["Feature"],
        )

    with obs_tab_folds:
        st.markdown("### Per-Fold Cross-Fitted Evaluation Results")
        st.caption("Exposes fold-to-fold variability across stratified out-of-fold validation partitions (note: fold SD does not represent full bootstrap CI).")
        render_dataframe(obs_result.fold_metrics_df, height=340)
        d1, d2 = st.columns(2, gap="small")
        with d1:
            render_csv_download(
                label="Download Observational Summary CSV",
                data=summary_df,
                filename="uplift_lab_observational_summary.csv",
                key="ce_dl_obs_summary",
            )
        with d2:
            render_csv_download(
                label="Download Covariate Balance CSV",
                data=obs_result.covariate_balance_df,
                filename="uplift_lab_ipw_covariate_balance.csv",
                key="ce_dl_obs_balance",
            )

    # === 4. Mandatory Causal Assumptions Block ===
    st.markdown("### Causal Assumptions & Limitations (Observational Regime)")
    assumptions_text = "\n".join(f"- {a}" for a in (obs_result.causal_assumptions or OBSERVATIONAL_CAUSAL_ASSUMPTIONS))
    with st.container(border=True):
        st.markdown(assumptions_text)


def render() -> None:
    tokens = get_theme_tokens(str(get_state("theme_mode")))

    render_page_header(
        title="Causal Evaluation",
        subtitle="Methodologically separated evaluation for SHA-256-verified synthetic benchmarks versus observational data without ground truth.",
    )

    render_guided_tour(key_prefix="ce_tour", current_page_key="causal_evaluation")

    render_contextual_guide(
        "What does this mean? — Ground-truth vs observational evaluation & key causal metrics",
        [
            (
                "Why are Ground-Truth Synthetic Evaluation and Observational Audit strictly separate?",
                "Ground-truth evaluation compares predictions directly against known counterfactual probabilities "
                "(`p_control`, `p_treatment`, `true_uplift`), which exist ONLY in synthetic benchmarks (`Test A` and `Test B`). "
                "Observational audits rely strictly on observed `(treatment, conversion)` outcomes.",
            ),
            (
                "What do ATE, PEHE, MAE, Qini, and R-Loss measure?",
                "`ATE` is average treatment effect; `PEHE` (RMSE) and `MAE` measure individual treatment-effect error "
                "against synthetic ground truth (lower is better); `R-Loss` is our primary cross-fitted observational "
                "criterion (lower is better); `IPW-Qini` and `DR-Qini` are secondary propensity-adjusted ranking diagnostics (higher is better).",
            ),
            (
                "Why can't observational evaluation prove causal correctness?",
                "All observational metrics assume strong ignorability (no unmeasured confounders). Good `R-Loss` or "
                "`|SMD|` balance checks observed covariates only and cannot rule out hidden confounding.",
            ),
            (
                "Why avoid judging a model from a single metric?",
                "A model can achieve strong rank ordering (`Spearman` / `Qini`) while exhibiting average bias (`ATE Error`) "
                "or weak calibration. Always inspect ITE error, calibration, policy value, and overlap diagnostics together.",
            ),
        ],
    )

    validated = get_state("active_validated_dataset")
    report = get_state("active_validation_report")
    active_dataset_key = get_state("active_dataset_key")
    active_label = str(get_state("active_dataset_label"))

    # === Empty State: No Validated Dataset Loaded ===
    if validated is None or report is None or not report.is_valid or active_dataset_key is None:
        render_guided_empty_state(
            callout_title="No Eligible Dataset Loaded",
            what_page_does="Causal Evaluation audits model accuracy across two strictly separated regimes: Ground-Truth Synthetic Benchmark evaluation (Test A / Test B) and Cross-Fitted Observational Causal Audit.",
            why_action_needed="Load one of the SHA-256-verified synthetic benchmarks below or upload an observational CSV/Parquet dataset containing binary `treatment` and `conversion` columns in Data Explorer.",
            tone="info",
        )
        e1, e2, e3 = st.columns(3, gap="medium")
        with e1:
            if st.button(
                "Load CP10 Test B (Untouched Synthetic)",
                type="primary",
                key="ce_empty_load_testB",
                use_container_width=True,
                help="SHA-256-verified synthetic holdout benchmark with known potential outcomes (not real production data).",
            ):
                _load_registered_into_session(DEMO_BENCHMARK_ID)
        with e2:
            if st.button(
                "Load CP9 Test A (Paired Synthetic)",
                type="secondary",
                key="ce_empty_load_testA",
                use_container_width=True,
                help="Previously evaluated synthetic benchmark used strictly for paired CP9-vs-CP10 comparison.",
            ):
                _load_registered_into_session("cp9_paired_testA")
        with e3:
            if st.button(
                "Open Data Explorer (Upload Data)",
                type="secondary",
                key="ce_empty_goto_de",
                use_container_width=True,
            ):
                pages_map = st.session_state.get("_nav_pages", {})
                if "data_explorer" in pages_map:
                    st.switch_page(pages_map["data_explorer"])
        _render_methodology_guide()
        return

    # === Top-Level Evaluation Regime Switcher ===
    default_regime = _REGIME_GT if validated.is_registry_verified_benchmark else _REGIME_OBS
    selected_regime = st.segmented_control(
        "Evaluation Regime (Strictly Non-Interchangeable)",
        options=[_REGIME_OBS, _REGIME_GT],
        default=default_regime,
        key="ce_regime_switch",
        selection_mode="single",
        help="Observational Audit uses observed (treatment, conversion) only. Ground-Truth Benchmark is locked to SHA-256-verified synthetic benchmarks.",
    )
    active_regime = selected_regime or default_regime

    if active_regime == _REGIME_GT:
        _render_ground_truth_regime(validated, active_dataset_key, active_label, tokens)
    else:
        _render_observational_regime(validated, active_dataset_key, active_label, tokens)

    st.divider()
    _render_methodology_guide()
