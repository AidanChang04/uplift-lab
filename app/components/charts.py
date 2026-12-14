"""Theme-synchronized Plotly chart builders for Phase 4B workspace exploration."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from app.theme import ThemeTokens, apply_plotly_theme, get_model_color
from src.app_core.config import FEATURE_SPECS, MODEL_SPECS
from src.app_core.inference import MultiModelScoredBatch
from src.app_core.policy import PolicySimulationResult


def build_feature_shift_chart(
    ood_summary_df: pd.DataFrame,
    tokens: ThemeTokens,
    *,
    shift_threshold: float = 0.50,
) -> go.Figure:
    """Horizontal bar chart showing batch mean shift (in CP9 training SDs) across all 10 features."""
    df_plot = ood_summary_df.sort_values("Batch_Mean_Shift_SD", ascending=True)
    shifts = df_plot["Batch_Mean_Shift_SD"].to_numpy(dtype=np.float64)
    colors = [tokens.warning_fg if val > shift_threshold else tokens.accent for val in shifts]

    fig = go.Figure(
        data=[
            go.Bar(
                y=df_plot["Feature"],
                x=shifts,
                orientation="h",
                marker={"color": colors, "line": {"width": 0}},
                text=[f"{v:.2f} SD" for v in shifts],
                textposition="outside",
                textfont={"family": tokens.font_mono, "size": 11, "color": tokens.text_secondary},
                hovertemplate="<b>%{y}</b><br>Mean Shift: %{x:.3f} training SDs<extra></extra>",
            )
        ]
    )
    fig.add_vline(
        x=shift_threshold,
        line_width=1.5,
        line_dash="dash",
        line_color=tokens.warning_fg,
        annotation_text=f"Shift Threshold ({shift_threshold:.2f} SD)",
        annotation_position="top left",
        annotation_font={"size": 11, "color": tokens.warning_fg},
        annotation={"xshift": -6, "yshift": -4},
    )
    apply_plotly_theme(
        fig,
        tokens,
        title="Batch Mean Shift vs CP9 Training Reference (SD)",
        height=360,
        show_legend=False,
        xaxis_title="|Batch Mean − CP9 Train Mean| / CP9 Train SD",
        yaxis_title=None,
        show_xgrid=True,
        show_ygrid=False,
        hovermode="y",
    )
    max_x = max(float(shifts.max()) * 1.30 if len(shifts) else 1.0, shift_threshold * 1.45)
    fig.update_xaxes(range=[0.0, max_x])
    return fig


def build_feature_distribution_chart(
    values: pd.Series,
    feature_name: str,
    tokens: ThemeTokens,
) -> go.Figure:
    """Plot batch distribution of a canonical feature overlaid with CP9 training reference markers."""
    spec = FEATURE_SPECS[feature_name]
    arr = values.to_numpy(dtype=np.float64)

    fig = go.Figure()
    if spec.kind == "binary":
        batch_p1 = float(np.mean(arr == 1.0))
        batch_p0 = 1.0 - batch_p1
        train_p1 = float(spec.train_mean)
        train_p0 = 1.0 - train_p1

        fig.add_trace(
            go.Bar(
                name="Active Batch",
                x=["0", "1"],
                y=[batch_p0 * 100.0, batch_p1 * 100.0],
                marker_color=tokens.accent,
                hovertemplate="Value %{x}: %{y:.1f}%<extra>Active Batch</extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                name="CP9 Train Reference",
                x=["0", "1"],
                y=[train_p0 * 100.0, train_p1 * 100.0],
                marker_color=tokens.random_color,
                opacity=0.65,
                hovertemplate="Value %{x}: %{y:.1f}%<extra>CP9 Train</extra>",
            )
        )
        fig.update_layout(barmode="group")
        apply_plotly_theme(
            fig,
            tokens,
            title=f"Distribution: {feature_name} (Binary)",
            height=360,
            show_legend=True,
            xaxis_title=feature_name,
            yaxis_title="Share of Customers (%)",
        )
        return fig

    fig.add_trace(
        go.Histogram(
            x=arr,
            nbinsx=35 if spec.kind == "continuous" else min(20, max(5, int(arr.max() - arr.min() + 1))),
            name="Active Batch",
            marker_color=tokens.accent,
            opacity=0.82,
            hovertemplate=f"{feature_name}: %{{x}}<br>Count: %{{y:,}}<extra></extra>",
        )
    )
    for label, x_val, dash, color in (
        ("Train P05", spec.train_q05, "dot", tokens.text_muted),
        ("Train Median", spec.train_q50, "dash", tokens.positive_fg),
        ("Train P95", spec.train_q95, "dot", tokens.text_muted),
    ):
        fig.add_vline(
            x=x_val,
            line_width=1.4,
            line_dash=dash,
            line_color=color,
            annotation_text=f"{label} ({x_val:.1f})",
            annotation_position="top",
            annotation_font={"size": 10, "color": color},
        )

    apply_plotly_theme(
        fig,
        tokens,
        title=f"Distribution: {feature_name} vs CP9 Train Quantiles",
        height=360,
        show_legend=False,
        xaxis_title=feature_name,
        yaxis_title="Customer Count",
    )
    return fig


def build_uplift_distribution_chart(
    batch: MultiModelScoredBatch,
    model_ids: Sequence[str],
    tokens: ThemeTokens,
) -> go.Figure:
    """Plot predicted uplift histogram for one or more scored models with 0.0 boundary marker."""
    fig = go.Figure()
    multi = len(model_ids) > 1

    for mid in model_ids:
        if mid not in batch.results:
            continue
        res = batch.results[mid]
        color = get_model_color(mid, tokens.mode)
        fig.add_trace(
            go.Histogram(
                x=res.uplift,
                nbinsx=45,
                name=res.display_name,
                marker_color=color,
                opacity=0.52 if multi else 0.82,
                histnorm="probability density" if multi else "",
                hovertemplate=f"<b>{res.display_name}</b><br>Predicted Uplift: %{{x:.4f}}<br>"
                + ("Density: %{y:.2f}" if multi else "Customers: %{y:,}")
                + "<extra></extra>",
            )
        )

    if multi:
        fig.update_layout(barmode="overlay")

    fig.add_vline(
        x=0.0,
        line_width=1.5,
        line_dash="dash",
        line_color=tokens.chart_zero_line,
        annotation_text="0.0 (Neutral)",
        annotation_position="top right",
        annotation_font={"size": 10.5, "color": tokens.text_secondary},
        annotation={"xshift": 6, "yshift": -16 if multi else -4},
    )

    title = (
        "Predicted Uplift Distributions Across Scored Models"
        if multi
        else f"Predicted Uplift Distribution — {MODEL_SPECS[model_ids[0]].display_name}"
    )
    apply_plotly_theme(
        fig,
        tokens,
        title=title,
        height=400 if multi else 360,
        show_legend=multi,
        xaxis_title="Model-Predicted Uplift (Not Observed Effect)",
        yaxis_title="Density" if multi else "Customer Count",
    )
    if multi:
        fig.update_layout(margin={"t": 84}, legend={"y": 1.02})
    return fig


def build_decile_uplift_chart(
    deciles_df: pd.DataFrame,
    model_id: str,
    tokens: ThemeTokens,
) -> go.Figure:
    """Bar chart of mean model-predicted uplift from Decile 10 (highest) to Decile 1 (lowest)."""
    df_plot = deciles_df.sort_values("uplift_decile", ascending=False).copy()
    labels = [f"D{int(d)}" for d in df_plot["uplift_decile"]]
    means = df_plot["mean_predicted_uplift"].to_numpy(dtype=np.float64)
    model_color = get_model_color(model_id, tokens.mode)
    bar_colors = [model_color if val >= 0.0 else tokens.danger_fg for val in means]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=means,
                marker={"color": bar_colors, "line": {"width": 0}},
                text=[f"{v:+.4f}" for v in means],
                textposition="outside",
                textfont={"family": tokens.font_mono, "size": 10, "color": tokens.text_secondary},
                customdata=df_plot[["customers", "pct_positive_uplift"]].to_numpy(),
                hovertemplate=(
                    "<b>Decile %{x}</b><br>"
                    "Mean Predicted Uplift: %{y:+.5f}<br>"
                    "Customers: %{customdata[0]:,}<br>"
                    "Positive Uplift Share: %{customdata[1]:.1f}%<extra></extra>"
                ),
            )
        ]
    )
    apply_plotly_theme(
        fig,
        tokens,
        title=f"Mean Predicted Uplift by Decile — {MODEL_SPECS[model_id].display_name}",
        height=360,
        show_legend=False,
        xaxis_title="Predicted Uplift Decile (D10 = Highest, D1 = Lowest)",
        yaxis_title="Mean Predicted Uplift",
    )
    return fig


def build_customer_model_comparison_chart(
    models_df: pd.DataFrame,
    tokens: ThemeTokens,
) -> go.Figure:
    """Horizontal bar chart comparing predicted uplift across scored models for one customer."""
    df_plot = models_df.sort_values("Predicted_Uplift", ascending=True).copy()
    colors = [get_model_color(mid, tokens.mode) for mid in df_plot["model_id"]]
    vals = df_plot["Predicted_Uplift"].to_numpy(dtype=np.float64)

    fig = go.Figure(
        data=[
            go.Bar(
                y=df_plot["Model"],
                x=vals,
                orientation="h",
                marker={"color": colors, "line": {"width": 0}},
                text=[f"{v:+.5f}" for v in vals],
                textposition="outside",
                textfont={"family": tokens.font_mono, "size": 11, "color": tokens.text_secondary},
                hovertemplate="<b>%{y}</b><br>Predicted Uplift: %{x:+.6f}<extra></extra>",
            )
        ]
    )
    fig.add_vline(x=0.0, line_width=1.4, line_color=tokens.chart_zero_line)
    apply_plotly_theme(
        fig,
        tokens,
        title="Model-Predicted Uplift for Selected Customer",
        height=max(240, 62 * len(df_plot) + 90),
        show_legend=False,
        xaxis_title="Predicted Uplift",
        yaxis_title=None,
        show_xgrid=True,
        show_ygrid=False,
        hovermode="y",
    )
    max_abs = max(float(np.max(np.abs(vals))) * 1.35 if len(vals) else 0.05, 0.02)
    fig.update_xaxes(range=[-max_abs, max_abs])
    return fig


def build_policy_net_return_chart(
    curve_df: pd.DataFrame,
    selected_result: PolicySimulationResult,
    optimal_result: PolicySimulationResult,
    model_id: str,
    tokens: ThemeTokens,
    *,
    overlay_curves: Optional[Dict[str, pd.DataFrame]] = None,
) -> go.Figure:
    """Plot model-estimated net return vs targeting budget with Random, Treat-None, selected & optimal markers."""
    fig = go.Figure()

    # Optional secondary model overlays first so primary model stays crisp on top
    if overlay_curves:
        for other_mid, other_df in overlay_curves.items():
            if other_mid == model_id:
                continue
            fig.add_trace(
                go.Scatter(
                    x=other_df["budget_pct"],
                    y=other_df["model_est_net_return"],
                    mode="lines",
                    name=MODEL_SPECS[other_mid].display_name,
                    line={"color": get_model_color(other_mid, tokens.mode), "width": 1.6},
                    opacity=0.65,
                    hovertemplate=f"<b>{MODEL_SPECS[other_mid].display_name}</b>: $%{{y:,.2f}}<extra></extra>",
                )
            )

    # Random targeting baseline
    fig.add_trace(
        go.Scatter(
            x=curve_df["budget_pct"],
            y=curve_df["random_est_net_return"],
            mode="lines",
            name="Random Targeting Baseline",
            line={"color": tokens.random_color, "width": 1.6, "dash": "dot"},
            hovertemplate="Random Baseline: $%{y:,.2f}<extra></extra>",
        )
    )

    # Primary model curve
    primary_color = get_model_color(model_id, tokens.mode)
    primary_name = MODEL_SPECS[model_id].display_name
    fig.add_trace(
        go.Scatter(
            x=curve_df["budget_pct"],
            y=curve_df["model_est_net_return"],
            mode="lines",
            name=f"{primary_name} (Model-Est.)",
            line={"color": primary_color, "width": 2.4},
            hovertemplate=f"<b>{primary_name}</b>: $%{{y:,.2f}}<extra></extra>",
        )
    )

    # Selected budget marker
    fig.add_trace(
        go.Scatter(
            x=[selected_result.budget_pct],
            y=[selected_result.model_est_net_return],
            mode="markers",
            name=f"Selected ({selected_result.budget_pct:.0f}%)",
            marker={"color": primary_color, "size": 10, "line": {"color": tokens.bg_surface, "width": 2}},
            hovertemplate="Selected (%{x:.1f}%): $%{y:,.2f}<extra></extra>",
        )
    )

    # Profit-maximising policy marker
    fig.add_trace(
        go.Scatter(
            x=[optimal_result.budget_pct],
            y=[optimal_result.model_est_net_return],
            mode="markers",
            name=f"Profit-Max ({optimal_result.budget_pct:.1f}%)",
            marker={"symbol": "diamond", "color": tokens.positive_fg, "size": 10, "line": {"color": tokens.bg_surface, "width": 1.5}},
            hovertemplate="Profit-Max (%{x:.1f}%): $%{y:,.2f}<extra></extra>",
        )
    )

    # Selected budget cursor line + Treat-None ($0) reference
    fig.add_vline(
        x=selected_result.budget_pct,
        line_width=1.2,
        line_dash="dash",
        line_color=primary_color,
    )
    fig.add_hline(
        y=0.0,
        line_width=1.1,
        line_color=tokens.chart_zero_line,
        annotation_text="Treat None ($0)",
        annotation_position="top left",
        annotation_font={"size": 10.5, "color": tokens.text_muted},
        annotation={"xshift": 8, "yshift": 4},
    )

    apply_plotly_theme(
        fig,
        tokens,
        title="Estimated Net Return vs Budget (Not Observed)",
        height=420,
        show_legend=True,
        xaxis_title="Targeting Budget (% of Customers)",
        yaxis_title="Estimated Net Return ($)",
    )
    fig.update_layout(
        margin={"t": 52, "b": 96},
        legend={"orientation": "h", "yanchor": "top", "y": -0.24, "xanchor": "left", "x": 0.0},
    )
    fig.update_xaxes(range=[0.0, 100.0])
    return fig


def build_policy_conversions_chart(
    curve_df: pd.DataFrame,
    selected_result: PolicySimulationResult,
    model_id: str,
    tokens: ThemeTokens,
    *,
    overlay_curves: Optional[Dict[str, pd.DataFrame]] = None,
) -> go.Figure:
    """Plot model-estimated incremental conversions vs targeting budget against Random & Treat-None baselines."""
    fig = go.Figure()

    if overlay_curves:
        for other_mid, other_df in overlay_curves.items():
            if other_mid == model_id:
                continue
            fig.add_trace(
                go.Scatter(
                    x=other_df["budget_pct"],
                    y=other_df["model_est_incr_conversions"],
                    mode="lines",
                    name=MODEL_SPECS[other_mid].display_name,
                    line={"color": get_model_color(other_mid, tokens.mode), "width": 1.6},
                    opacity=0.65,
                    hovertemplate=f"<b>{MODEL_SPECS[other_mid].display_name}</b>: %{{y:,.2f}} conv<extra></extra>",
                )
            )

    fig.add_trace(
        go.Scatter(
            x=curve_df["budget_pct"],
            y=curve_df["random_est_incr_conversions"],
            mode="lines",
            name="Random Targeting Baseline",
            line={"color": tokens.random_color, "width": 1.6, "dash": "dot"},
            hovertemplate="Random Baseline: %{y:,.2f} conv<extra></extra>",
        )
    )

    primary_color = get_model_color(model_id, tokens.mode)
    primary_name = MODEL_SPECS[model_id].display_name
    fig.add_trace(
        go.Scatter(
            x=curve_df["budget_pct"],
            y=curve_df["model_est_incr_conversions"],
            mode="lines",
            name=f"{primary_name} (Model-Est.)",
            line={"color": primary_color, "width": 2.4},
            hovertemplate=f"<b>{primary_name}</b>: %{{y:,.2f}} conv<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[selected_result.budget_pct],
            y=[selected_result.model_est_incr_conversions],
            mode="markers",
            name=f"Selected ({selected_result.budget_pct:.0f}%)",
            marker={"color": primary_color, "size": 10, "line": {"color": tokens.bg_surface, "width": 2}},
            hovertemplate="Selected (%{x:.1f}%): %{y:,.2f} conv<extra></extra>",
        )
    )

    fig.add_vline(
        x=selected_result.budget_pct,
        line_width=1.2,
        line_dash="dash",
        line_color=primary_color,
    )
    fig.add_hline(
        y=0.0,
        line_width=1.1,
        line_color=tokens.chart_zero_line,
        annotation_text="Treat None (0)",
        annotation_position="top left",
        annotation_font={"size": 10.5, "color": tokens.text_muted},
        annotation={"xshift": 8, "yshift": 4},
    )

    apply_plotly_theme(
        fig,
        tokens,
        title="Estimated Incremental Conversions vs Budget",
        height=420,
        show_legend=True,
        xaxis_title="Targeting Budget (% of Customers)",
        yaxis_title="Estimated Incremental Conversions",
    )
    fig.update_layout(
        margin={"t": 52, "b": 96},
        legend={"orientation": "h", "yanchor": "top", "y": -0.24, "xanchor": "left", "x": 0.0},
    )
    fig.update_xaxes(range=[0.0, 100.0])
    return fig


# === Phase 4C Checkpoint 3: Causal Evaluation Chart Builders ===


def build_gt_pehe_bias_chart(
    metrics_df: pd.DataFrame,
    tokens: ThemeTokens,
) -> go.Figure:
    """Compare models by Ground-Truth PEHE (lower is better) alongside ATE Mean Bias annotation."""
    df_plot = metrics_df.sort_values("PEHE", ascending=False).copy()
    colors = [get_model_color(str(m), tokens.mode) for m in df_plot["Model"]]
    pehe_vals = df_plot["PEHE"].to_numpy(dtype=np.float64)
    bias_vals = df_plot["Mean_Bias"].to_numpy(dtype=np.float64)

    fig = go.Figure(
        data=[
            go.Bar(
                y=df_plot["Model"],
                x=pehe_vals,
                orientation="h",
                marker={"color": colors, "line": {"width": 0}},
                text=[f"PEHE {p:.4f} (Bias {b:+.4f})" for p, b in zip(pehe_vals, bias_vals)],
                textposition="outside",
                textfont={"family": tokens.font_mono, "size": 11, "color": tokens.text_secondary},
                customdata=df_plot[["MAE", "Mean_Bias", "Spearman"]].to_numpy(),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "PEHE (RMSE vs true_uplift): %{x:.5f}<br>"
                    "MAE: %{customdata[0]:.5f}<br>"
                    "ATE Mean Bias (Pred − True): %{customdata[1]:+.5f}<br>"
                    "Spearman Rank Corr: %{customdata[2]:.4f}<extra></extra>"
                ),
            )
        ]
    )
    apply_plotly_theme(
        fig,
        tokens,
        title="Ground-Truth ITE Accuracy — PEHE & ATE Mean Bias (Lower PEHE is Better)",
        height=max(280, 56 * len(df_plot) + 100),
        show_legend=False,
        xaxis_title="PEHE (Root Mean Squared ITE Error, probability units)",
        yaxis_title=None,
        show_xgrid=True,
        show_ygrid=False,
        hovermode="y",
    )
    max_x = float(pehe_vals.max()) * 1.48 if len(pehe_vals) else 0.1
    fig.update_xaxes(range=[0.0, max_x])
    return fig


def build_gt_policy_value_chart(
    policy_df: pd.DataFrame,
    tokens: ThemeTokens,
) -> go.Figure:
    """Plot exact Ground-Truth Expected Incremental Conversions (from p1 - p0) vs Oracle and Random."""
    fig = go.Figure()

    for policy_name, grp in policy_df.groupby("Policy", sort=False):
        grp_s = grp.sort_values("Budget_Pct")
        name_str = str(policy_name)
        color = get_model_color(name_str, tokens.mode)
        if "Oracle" in name_str:
            dash, width = "dash", 2.0
        elif "Random" in name_str:
            dash, width = "dot", 1.7
        else:
            dash, width = "solid", 2.2

        fig.add_trace(
            go.Scatter(
                x=grp_s["Budget_Pct"],
                y=grp_s["Expected_Incremental_Conversions"],
                mode="lines+markers",
                name=name_str,
                line={"color": color, "width": width, "dash": dash},
                marker={"size": 5},
                customdata=grp_s[["Oracle_Capture_Pct", "Diff_vs_Random"]].to_numpy(),
                hovertemplate=(
                    f"<b>{name_str}</b><br>"
                    "Budget: %{x:.0f}%<br>"
                    "True Expected Incr. Conv.: %{y:,.2f}<br>"
                    "Oracle Capture: %{customdata[0]:.1f}%<br>"
                    "vs Random: %{customdata[1]:+,.2f}<extra></extra>"
                ),
            )
        )

    apply_plotly_theme(
        fig,
        tokens,
        title="Ground-Truth Expected Policy Value (Exact p_treatment − p_control)",
        height=390,
        show_legend=True,
        xaxis_title="Targeting Budget (% of Synthetic Benchmark Customers)",
        yaxis_title="True Expected Incremental Conversions",
    )
    return fig


def build_gt_decile_calibration_chart(
    decile_df: pd.DataFrame,
    tokens: ThemeTokens,
) -> go.Figure:
    """Plot mean predicted uplift vs mean true uplift across uplift deciles with y=x calibration line."""
    fig = go.Figure()

    lo = float(min(decile_df["mean_predicted_uplift"].min(), decile_df["mean_true_uplift"].min()))
    hi = float(max(decile_df["mean_predicted_uplift"].max(), decile_df["mean_true_uplift"].max()))
    pad = max((hi - lo) * 0.08, 0.005)

    fig.add_trace(
        go.Scatter(
            x=[lo - pad, hi + pad],
            y=[lo - pad, hi + pad],
            mode="lines",
            name="Perfect Calibration (y = x)",
            line={"color": tokens.random_color, "width": 1.4, "dash": "dot"},
            hoverinfo="skip",
        )
    )

    for model_name, grp in decile_df.groupby("Model", sort=False):
        grp_s = grp.sort_values("decile")
        name_str = str(model_name)
        fig.add_trace(
            go.Scatter(
                x=grp_s["mean_predicted_uplift"],
                y=grp_s["mean_true_uplift"],
                mode="lines+markers",
                name=name_str,
                line={"color": get_model_color(name_str, tokens.mode), "width": 2.0},
                marker={"size": 6},
                customdata=grp_s[["decile", "calibration_error"]].to_numpy(),
                hovertemplate=(
                    f"<b>{name_str} (D%{{customdata[0]}})</b><br>"
                    "Mean Pred. Uplift: %{x:+.5f}<br>"
                    "Mean True Uplift: %{y:+.5f}<br>"
                    "Error (Pred − True): %{customdata[1]:+.5f}<extra></extra>"
                ),
            )
        )

    apply_plotly_theme(
        fig,
        tokens,
        title="Ground-Truth Uplift Decile Calibration (Predicted vs True ITE)",
        height=390,
        show_legend=True,
        xaxis_title="Mean Predicted Uplift (by Decile)",
        yaxis_title="Mean True Uplift (by Decile)",
        show_xgrid=True,
        show_ygrid=True,
        hovermode="closest",
    )
    return fig


def build_gt_ite_error_chart(
    pred_uplift: np.ndarray,
    true_uplift: np.ndarray,
    model_id: str,
    tokens: ThemeTokens,
) -> go.Figure:
    """Histogram of individual ITE estimation errors (predicted - true_uplift) on verified synthetic data."""
    err = np.asarray(pred_uplift, dtype=np.float64) - np.asarray(true_uplift, dtype=np.float64)
    color = get_model_color(model_id, tokens.mode)
    name = MODEL_SPECS[model_id].display_name if model_id in MODEL_SPECS else model_id

    fig = go.Figure(
        data=[
            go.Histogram(
                x=err,
                nbinsx=45,
                name=name,
                marker_color=color,
                opacity=0.82,
                hovertemplate="ITE Error (Pred − True): %{x:+.4f}<br>Customers: %{y:,}<extra></extra>",
            )
        ]
    )
    fig.add_vline(
        x=0.0,
        line_width=1.5,
        line_dash="dash",
        line_color=tokens.positive_fg,
        annotation_text="Zero Error",
        annotation_position="top",
        annotation_font={"size": 10, "color": tokens.positive_fg},
    )
    apply_plotly_theme(
        fig,
        tokens,
        title=f"ITE Prediction Error Distribution — {name} (Pred − True Uplift)",
        height=340,
        show_legend=False,
        xaxis_title="Individual Treatment Effect Error (probability units)",
        yaxis_title="Synthetic Customer Count",
    )
    return fig


def build_obs_rloss_chart(
    summary_df: pd.DataFrame,
    tokens: ThemeTokens,
) -> go.Figure:
    """Primary observational selection criterion: Cross-fitted R-Loss (Mean ± 1 Fold SD, lower is better)."""
    df_plot = summary_df.sort_values("R_Loss_Mean", ascending=False).copy()
    colors = [get_model_color(str(m), tokens.mode) for m in df_plot["Model"]]
    means = df_plot["R_Loss_Mean"].to_numpy(dtype=np.float64)
    stds = df_plot["R_Loss_Std"].fillna(0.0).to_numpy(dtype=np.float64)

    fig = go.Figure(
        data=[
            go.Scatter(
                x=means,
                y=df_plot["Model"],
                mode="markers+text",
                marker={"color": colors, "size": 11, "line": {"color": tokens.bg_surface, "width": 1.5}},
                error_x={"type": "data", "array": stds, "visible": True, "color": tokens.text_secondary, "thickness": 1.5},
                text=[f"{m:.6f} ± {s:.5f}" for m, s in zip(means, stds)],
                textposition="top center",
                textfont={"family": tokens.font_mono, "size": 10, "color": tokens.text_secondary},
                hovertemplate="<b>%{y}</b><br>Mean Cross-Fitted R-Loss: %{x:.6f}<br>Fold SD: ±%{error_x.array:.6f}<extra></extra>",
            )
        ]
    )
    apply_plotly_theme(
        fig,
        tokens,
        title="Primary Observational Criterion — Cross-Fitted R-Loss (Lower is Better)",
        height=max(290, 58 * len(df_plot) + 100),
        show_legend=False,
        xaxis_title="Mean Cross-Fitted R-Loss ± 1 Fold SD (Overlap-Weighted; Not PEHE)",
        yaxis_title=None,
        show_xgrid=True,
        show_ygrid=False,
        hovermode="y",
    )
    return fig


def build_obs_secondary_metric_chart(
    summary_df: pd.DataFrame,
    metric_mean_col: str,
    metric_std_col: Optional[str],
    metric_label: str,
    tokens: ThemeTokens,
) -> go.Figure:
    """Secondary observational diagnostic comparison (IPW-Qini Hajek, DR-Qini, or DR-Policy-Pos)."""
    df_plot = summary_df.sort_values(metric_mean_col, ascending=True).copy()
    colors = [get_model_color(str(m), tokens.mode) for m in df_plot["Model"]]
    means = df_plot[metric_mean_col].to_numpy(dtype=np.float64)
    stds = (
        df_plot[metric_std_col].fillna(0.0).to_numpy(dtype=np.float64)
        if metric_std_col and metric_std_col in df_plot.columns
        else np.zeros_like(means)
    )

    fig = go.Figure(
        data=[
            go.Bar(
                y=df_plot["Model"],
                x=means,
                orientation="h",
                marker={"color": colors, "line": {"width": 0}},
                error_x={"type": "data", "array": stds, "visible": bool(metric_std_col), "color": tokens.text_secondary, "thickness": 1.3},
                hovertemplate=f"<b>%{{y}}</b><br>{metric_label}: %{{x:.5f}}<extra></extra>",
            )
        ]
    )
    fig.add_vline(x=0.0, line_width=1.2, line_color=tokens.chart_zero_line)
    apply_plotly_theme(
        fig,
        tokens,
        title=f"Secondary Observational Diagnostic — {metric_label} (Higher is Better)",
        height=max(290, 58 * len(df_plot) + 100),
        show_legend=False,
        xaxis_title=f"{metric_label} (Mean ± 1 Fold SD; Diagnostic Only)",
        yaxis_title=None,
        show_xgrid=True,
        show_ygrid=False,
        hovermode="y",
    )
    return fig


def build_obs_love_plot(
    balance_df: pd.DataFrame,
    tokens: ThemeTokens,
    *,
    balance_threshold: float = 0.10,
) -> go.Figure:
    """Covariate balance Love Plot showing |SMD| Before vs After IPW across all 10 canonical features."""
    df_plot = balance_df.sort_values("Abs_SMD_Before_IPW", ascending=True).copy()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df_plot["Abs_SMD_Before_IPW"],
            y=df_plot["Feature"],
            mode="markers",
            name="Before IPW (Raw Confounded)",
            marker={"color": tokens.danger_fg, "size": 9, "symbol": "circle-open", "line": {"width": 2}},
            hovertemplate="<b>%{y}</b><br>|SMD| Before IPW: %{x:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_plot["Abs_SMD_After_IPW"],
            y=df_plot["Feature"],
            mode="markers",
            name="After IPW (Weighted)",
            marker={"color": tokens.positive_fg, "size": 9, "symbol": "circle"},
            hovertemplate="<b>%{y}</b><br>|SMD| After IPW: %{x:.4f}<extra></extra>",
        )
    )
    fig.add_vline(
        x=balance_threshold,
        line_width=1.5,
        line_dash="dash",
        line_color=tokens.warning_fg,
        annotation_text=f"Balance Threshold ({balance_threshold:.2f})",
        annotation_position="top right",
        annotation_font={"size": 10, "color": tokens.warning_fg},
    )
    apply_plotly_theme(
        fig,
        tokens,
        title="IPW Covariate Balance Love Plot (|SMD| Before vs After Weighting)",
        height=380,
        show_legend=True,
        xaxis_title="Absolute Standardized Mean Difference (|SMD|)",
        yaxis_title=None,
        show_xgrid=True,
        show_ygrid=False,
        hovermode="y",
    )
    max_x = max(
        float(df_plot["Abs_SMD_Before_IPW"].max()) * 1.18 if len(df_plot) else 0.25,
        balance_threshold * 1.5,
    )
    fig.update_xaxes(range=[0.0, max_x])
    return fig
