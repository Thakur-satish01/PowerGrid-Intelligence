"""Unified enterprise Plotly visualization suite for PowerGrid Intelligence."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from dashboard.theme import CHART_SERIES_PALETTE, COLORS, apply_enterprise_chart_theme
from dashboard.utils import (
    build_alert_composition_items,
    build_composition_breakdown,
    parse_pg_size_to_mb,
)


WEEKDAY_LABELS: dict[int, str] = {
    1: "Mon",
    2: "Tue",
    3: "Wed",
    4: "Thu",
    5: "Fri",
    6: "Sat",
    7: "Sun",
}


def empty_chart_notice(message: str, height: int = 320) -> go.Figure:
    """Render an informative dark empty-state Plotly canvas."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color=COLORS["text_secondary"]),
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 28, 45, 0.45)",
        height=height,
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def plot_hourly_profile(df: pd.DataFrame, title: str = "Hourly Average Load Profile") -> go.Figure:
    """Plot 24-hour demand profile with subtle teal area gradient and linear segments."""
    if df.empty:
        return empty_chart_notice("No valid hourly load observations for the selected scope.")
    ordered = df.sort_values("hour")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ordered["hour"],
            y=ordered["mean_load_kw"],
            mode="lines+markers",
            name="Mean Load (kW)",
            line=dict(color=COLORS["teal"], width=2.4, shape="linear"),
            marker=dict(size=6, color=COLORS["teal"], line=dict(color=COLORS["bg_app"], width=1)),
            fill="tozeroy",
            fillcolor="rgba(45, 212, 191, 0.13)",
            hovertemplate="Hour %{x:02d}:00<br>Mean Load: <b>%{y:,.2f} kW</b><extra></extra>",
        )
    )
    fig.update_xaxes(dtick=2)
    return apply_enterprise_chart_theme(
        fig,
        title=title,
        xaxis_title="Hour of Day (Consumption Start, 00–23h)",
        yaxis_title="Average Load (kW)",
        height=350,
        show_legend=False,
    )


def plot_monthly_trends(df: pd.DataFrame, title: str = "Monthly Consumption Trend") -> go.Figure:
    """Plot monthly average load bars with custom hover formatting."""
    if df.empty:
        return empty_chart_notice("No valid monthly observations for the selected scope.")
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["consumption_period"],
            y=df["mean_load_kw"],
            name="Mean Load (kW)",
            marker=dict(color=COLORS["blue"], line=dict(color="rgba(96, 165, 250, 0.9)", width=0.5)),
            hovertemplate="Period: %{x}<br>Mean Load: <b>%{y:,.2f} kW</b><extra></extra>",
        )
    )
    return apply_enterprise_chart_theme(
        fig,
        title=title,
        xaxis_title="Consumption Month",
        yaxis_title="Average Load (kW)",
        height=350,
        hovermode="x",
        show_legend=False,
    )


def plot_load_time_series(
    df: pd.DataFrame,
    title: str = "Electricity Load History",
    x_col: str = "timestamp",
    y_col: str = "load_kw",
    color_col: str = "meter_id",
) -> go.Figure:
    """Plot linear time-series lines preserving missing gaps (`connectgaps=False`)."""
    if df.empty:
        return empty_chart_notice("No records found for the selected meter(s) and date range.")

    fig = go.Figure()
    groups = df[color_col].astype(str).unique().tolist() if color_col in df.columns else ["Series"]
    single_series = len(groups) == 1

    for idx, grp in enumerate(groups):
        sub = df[df[color_col].astype(str) == grp] if color_col in df.columns else df
        sub = sub.sort_values(x_col)
        color = CHART_SERIES_PALETTE[idx % len(CHART_SERIES_PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=sub[x_col],
                y=sub[y_col],
                mode="lines",
                name=grp,
                connectgaps=False,
                line=dict(color=color, width=1.8, shape="linear"),
                fill="tozeroy" if single_series else None,
                fillcolor="rgba(45, 212, 191, 0.11)" if single_series else None,
                hovertemplate=f"{grp}<br>%{{x}}<br>Load: <b>%{{y:,.2f}} kW</b><extra></extra>",
            )
        )

    return apply_enterprise_chart_theme(
        fig,
        title=title,
        xaxis_title="Timestamp (Local WET/WEST)",
        yaxis_title="Load (kW)",
        height=390,
        show_legend=not single_series,
    )


def plot_hour_weekday_heatmap(df: pd.DataFrame, title: str = "Hour × Weekday Consumption Heatmap") -> go.Figure:
    """Plot 24h × 7-day average consumption matrix computed from valid observations."""
    if df.empty or df["mean_load_kw"].dropna().empty:
        return empty_chart_notice("No valid observations available for hour-by-weekday matrix.")

    piv = df.pivot(index="isodow", columns="hour", values="mean_load_kw").reindex(
        index=[1, 2, 3, 4, 5, 6, 7],
        columns=list(range(24)),
    )
    y_labels = [WEEKDAY_LABELS[d] for d in piv.index]
    x_labels = [f"{h:02d}h" for h in piv.columns]

    fig = go.Figure(
        data=go.Heatmap(
            z=piv.to_numpy(dtype=float),
            x=x_labels,
            y=y_labels,
            colorscale=[
                [0.0, "#0C1424"],
                [0.25, "#16334D"],
                [0.55, "#1E6F78"],
                [0.82, "#2DD4BF"],
                [1.0, "#FBBF24"],
            ],
            colorbar=dict(
                title=dict(text="kW", font=dict(color=COLORS["text_secondary"], size=11)),
                tickfont=dict(color=COLORS["text_secondary"], size=10),
            ),
            hoverongaps=False,
            hovertemplate="Day: <b>%{y}</b> • Hour: <b>%{x}</b><br>Mean Load: <b>%{z:,.2f} kW</b><extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return apply_enterprise_chart_theme(
        fig,
        title=title,
        xaxis_title="Hour of Day (Consumption Start)",
        yaxis_title="Day of Week",
        height=340,
        hovermode="closest",
        show_legend=False,
    )


def plot_weekday_vs_weekend(df: pd.DataFrame) -> go.Figure:
    """Plot weekday vs. weekend hourly demand curves."""
    if df.empty:
        return empty_chart_notice("No valid observations for weekday/weekend comparison.")
    fig = go.Figure()
    for is_wknd, label, color in ((False, "Weekday", COLORS["teal"]), (True, "Weekend", COLORS["warning"])):
        sub = df[df["is_weekend"] == is_wknd].sort_values("hour")
        if not sub.empty:
            fig.add_trace(
                go.Scatter(
                    x=sub["hour"],
                    y=sub["mean_load_kw"],
                    mode="lines+markers",
                    name=label,
                    line=dict(color=color, width=2.2, shape="linear"),
                    marker=dict(size=5),
                    hovertemplate=f"{label} %{{x:02d}}:00<br>Mean Load: <b>%{{y:,.2f}} kW</b><extra></extra>",
                )
            )
    fig.update_xaxes(dtick=2)
    return apply_enterprise_chart_theme(
        fig,
        title="Weekday vs. Weekend Hourly Load Profile",
        xaxis_title="Hour of Day (00–23h)",
        yaxis_title="Average Load (kW)",
        height=350,
    )


def plot_load_histogram(values: pd.Series, title: str = "Valid Load Distribution (kW)") -> go.Figure:
    """Plot dark-themed load histogram of valid hourly kW readings."""
    clean = values.dropna()
    if clean.empty:
        return empty_chart_notice("No valid numeric observations to plot distribution.")
    fig = go.Figure(
        data=[
            go.Histogram(
                x=clean,
                nbinsx=48,
                marker=dict(color=COLORS["blue"], line=dict(color=COLORS["bg_card"], width=0.5)),
                opacity=0.88,
                name="Hourly Observations",
                hovertemplate="Load Bin: %{x:.1f} kW<br>Count: <b>%{y:,}</b><extra></extra>",
            )
        ]
    )
    return apply_enterprise_chart_theme(
        fig,
        title=title,
        xaxis_title="Load (kW)",
        yaxis_title="Observation Count",
        height=350,
        hovermode="x",
        show_legend=False,
    )


def plot_meter_comparison_bar(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    y_title: str,
    color: str = COLORS["teal"],
    horizontal: bool = False,
) -> go.Figure:
    """Plot meter-level ranking or metric comparison bar chart."""
    if df.empty:
        return empty_chart_notice("No meter-level records available.")

    if horizontal:
        ordered = df.sort_values(y_col, ascending=True)
        fig = go.Figure(
            data=[
                go.Bar(
                    x=ordered[y_col],
                    y=ordered[x_col],
                    orientation="h",
                    marker=dict(color=color),
                    name=y_title,
                    hovertemplate="%{y}<br>" + y_title + ": <b>%{x:,.2f}</b><extra></extra>",
                )
            ]
        )
        return apply_enterprise_chart_theme(
            fig,
            title=title,
            xaxis_title=y_title,
            yaxis_title="Meter ID",
            height=420,
            hovermode="y",
            show_legend=False,
        )

    fig = go.Figure(
        data=[
            go.Bar(
                x=df[x_col],
                y=df[y_col],
                marker=dict(color=color),
                name=y_title,
                hovertemplate="%{x}<br>" + y_title + ": <b>%{y:,.2f}</b><extra></extra>",
            )
        ]
    )
    return apply_enterprise_chart_theme(
        fig,
        title=title,
        xaxis_title="Meter ID",
        yaxis_title=y_title,
        height=360,
        hovermode="x",
        show_legend=False,
    )


def plot_data_quality_donut(quality: dict[str, Any], title: str = "") -> go.Figure:
    """Plot fixed-order, toggle-proof composition doughnut for hourly grid slots."""
    comp = build_composition_breakdown(
        [
            ("Valid Targets", int(quality.get("valid_rows", 0)), COLORS["teal"]),
            ("Pre-Activation (NULL)", int(quality.get("pre_activation_rows", 0)), COLORS["text_muted"]),
            ("Active DST Excluded", int(quality.get("active_dst_rows", 0)), COLORS["danger"]),
            ("Active Incomplete (<4)", int(quality.get("active_incomplete_rows", 0)), COLORS["warning"]),
        ]
    )
    total = int(comp["total"])
    if total <= 0:
        return empty_chart_notice("No hourly grid quality metadata available.")

    fig = go.Figure(
        data=[
            go.Pie(
                labels=[r["label"] for r in comp["items"]],
                values=[r["count"] for r in comp["items"]],
                hole=0.72,
                sort=False,
                direction="clockwise",
                rotation=90,
                textinfo="none",
                marker=dict(
                    colors=[r["color"] for r in comp["items"]],
                    line=dict(color=COLORS["bg_card"], width=2),
                ),
                hovertemplate="<b>%{label}</b><br>Rows: <b>%{value:,}</b><br>Share: <b>%{percent:.2%}</b><extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:11px;color:#94A3B8'>Total Grid Slots</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        align="center",
        font=dict(size=15, color=COLORS["text_primary"]),
    )
    return apply_enterprise_chart_theme(
        fig,
        title=title,
        height=260,
        hovermode="closest",
        show_legend=False,
    )


def plot_forecast_actual_vs_predicted(df: pd.DataFrame, title: str) -> go.Figure:
    """Plot actual (solid blue) vs XGBoost predicted (dashed teal) time series."""
    if df.empty:
        return empty_chart_notice("No forecast records match the selected filters.")
    ordered = df.sort_values("timestamp")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ordered["timestamp"],
            y=ordered["actual_load_kw"],
            mode="lines",
            name="Actual Load (kW)",
            connectgaps=False,
            line=dict(color=COLORS["blue"], width=1.9, shape="linear"),
            hovertemplate="%{x}<br>Actual: <b>%{y:,.2f} kW</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ordered["timestamp"],
            y=ordered["predicted_load_kw"],
            mode="lines",
            name="XGBoost Forecast (kW)",
            connectgaps=False,
            line=dict(color=COLORS["teal"], width=1.7, dash="dash", shape="linear"),
            hovertemplate="%{x}<br>Predicted: <b>%{y:,.2f} kW</b><extra></extra>",
        )
    )
    return apply_enterprise_chart_theme(
        fig,
        title=title,
        xaxis_title="Timestamp (Hour-Ending, Local WET/WEST)",
        yaxis_title="Load (kW)",
        height=400,
    )


def plot_historical_playback_sequence(
    df: pd.DataFrame,
    meter_id: str,
    speed_multiplier: float = 1.0,
) -> go.Figure:
    """Build a dark client-side Plotly animation over saved historical predictions.

    Supports Play, Pause, Restart, 0.5x/1x/2x speeds, timestamp scrubber slider,
    stable axes, and live HUD displaying current timestamp, progress %, actual load,
    forecast load, and current absolute error. Strictly plays back saved predictions.
    """
    if df.empty or len(df) < 4:
        return empty_chart_notice("At least 4 forecast timestamps are required for sequence playback.")

    ordered = df.sort_values("timestamp").reset_index(drop=True)
    x_all = ordered["timestamp"].astype(str).tolist()
    y_actual = ordered["actual_load_kw"].astype(float).tolist()
    y_pred = ordered["predicted_load_kw"].astype(float).tolist()

    start_idx = min(12, max(2, len(ordered) // 4))
    step_stride = max(1, (len(ordered) - start_idx) // 40)
    indices = list(range(start_idx, len(ordered), step_stride))
    if indices[-1] != len(ordered) - 1:
        indices.append(len(ordered) - 1)

    y_min = max(0.0, float(min(min(y_actual), min(y_pred))) * 0.90)
    y_max = max(1.0, float(max(max(y_actual), max(y_pred))) * 1.08)

    frame_ms = max(45, int(round(180.0 / max(0.25, float(speed_multiplier)))))
    trans_ms = max(25, frame_ms // 2)

    def _hud_annotation(end_i: int, step_pos: int, total_steps: int) -> list[dict[str, Any]]:
        act_v = y_actual[end_i]
        pred_v = y_pred[end_i]
        err_v = abs(act_v - pred_v)
        pct = (step_pos / max(1, total_steps - 1)) * 100.0
        hud = (
            f"<b>{x_all[end_i]}</b>  |  Progress: <b>{pct:.0f}%</b>  |  "
            f"Actual: <span style='color:#60A5FA'><b>{act_v:.2f} kW</b></span>  |  "
            f"Forecast: <span style='color:#2DD4BF'><b>{pred_v:.2f} kW</b></span>  |  "
            f"|Error|: <span style='color:#FBBF24'><b>{err_v:.2f} kW</b></span>"
        )
        return [
            dict(
                text=hud,
                x=0.5,
                y=1.04,
                yanchor="bottom",
                xref="paper",
                yref="paper",
                showarrow=False,
                align="center",
                bgcolor="#121F30",
                bordercolor="#27384D",
                borderwidth=1,
                borderpad=7,
                font=dict(size=11, color=COLORS["text_primary"]),
            )
        ]

    frames = []
    slider_steps = []
    total_frames = len(indices)
    for step_idx, end_i in enumerate(indices):
        sl = slice(0, end_i + 1)
        ts_lbl = x_all[end_i]
        frames.append(
            go.Frame(
                name=str(end_i),
                data=[
                    go.Scatter(x=x_all[sl], y=y_actual[sl]),
                    go.Scatter(x=x_all[sl], y=y_pred[sl]),
                    go.Scatter(x=[x_all[end_i]], y=[y_pred[end_i]]),
                ],
                layout=go.Layout(annotations=_hud_annotation(end_i, step_idx, total_frames)),
            )
        )
        slider_steps.append(
            dict(
                args=[[str(end_i)], dict(frame=dict(duration=frame_ms, redraw=False), mode="immediate")],
                label=ts_lbl[5:16],
                method="animate",
            )
        )

    first_i = indices[0]
    fig = go.Figure(
        data=[
            go.Scatter(
                x=x_all[: first_i + 1],
                y=y_actual[: first_i + 1],
                mode="lines",
                name="Retrospective Actual (kW)",
                line=dict(color=COLORS["blue"], width=2.0, shape="linear"),
            ),
            go.Scatter(
                x=x_all[: first_i + 1],
                y=y_pred[: first_i + 1],
                mode="lines",
                name="Saved XGBoost Forecast (kW)",
                line=dict(color=COLORS["teal"], width=2.0, dash="dash", shape="linear"),
            ),
            go.Scatter(
                x=[x_all[first_i]],
                y=[y_pred[first_i]],
                mode="markers",
                name="Playback Cursor",
                marker=dict(
                    color=COLORS["warning"],
                    size=11,
                    symbol="diamond",
                    line=dict(color=COLORS["text_primary"], width=1.5),
                ),
            ),
        ],
        frames=frames,
    )
    apply_enterprise_chart_theme(
        fig,
        title=f"Saved Historical Prediction Sequence Playback — {meter_id} ({speed_multiplier}x, Not Fresh Inference)",
        xaxis_title="Timestamp (Hour-Ending, Local WET/WEST)",
        yaxis_title="Load (kW)",
        height=515,
        show_legend=True,
        legend_position="top",
    )
    fig.update_yaxes(range=[y_min, y_max], autorange=False, fixedrange=True)
    fig.update_xaxes(range=[x_all[0], x_all[-1]], autorange=False)
    fig.update_layout(
        margin=dict(l=54, r=22, t=145, b=120),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.18,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(15, 23, 37, 0.78)",
            bordercolor="rgba(39, 56, 77, 0.7)",
            borderwidth=1,
            font=dict(size=11, color=COLORS["text_secondary"]),
        ),
        annotations=_hud_annotation(first_i, 0, total_frames),
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.0,
                y=-0.24,
                yanchor="top",
                xanchor="left",
                showactive=False,
                bgcolor=COLORS["bg_elevated"],
                bordercolor=COLORS["border_strong"],
                borderwidth=1,
                font=dict(color=COLORS["text_primary"], size=11),
                buttons=[
                    dict(
                        label="▶ Play",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(duration=frame_ms, redraw=False),
                                fromcurrent=True,
                                transition=dict(duration=trans_ms),
                            ),
                        ],
                    ),
                    dict(
                        label="⏸ Pause",
                        method="animate",
                        args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")],
                    ),
                    dict(
                        label="↺ Restart",
                        method="animate",
                        args=[[str(first_i)], dict(frame=dict(duration=0, redraw=False), mode="immediate")],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=0,
                steps=slider_steps,
                x=0.27,
                len=0.73,
                y=-0.23,
                yanchor="top",
                currentvalue=dict(
                    prefix="Timeline Step: ",
                    font=dict(color=COLORS["text_secondary"], size=11),
                ),
                bgcolor=COLORS["bg_card"],
                activebgcolor=COLORS["teal"],
                bordercolor=COLORS["border"],
                font=dict(color=COLORS["text_secondary"], size=9),
            )
        ],
    )
    return fig


def plot_residual_and_abs_error(df: pd.DataFrame) -> tuple[go.Figure, go.Figure]:
    """Create separate signed residual and absolute error time-series figures."""
    if df.empty:
        empty = empty_chart_notice("No residual records match the selected filters.")
        return empty, empty

    ordered = df.sort_values("timestamp")
    res_fig = go.Figure()
    res_fig.add_trace(
        go.Scatter(
            x=ordered["timestamp"],
            y=ordered["residual_kw"],
            mode="lines",
            name="Signed Residual (kW)",
            connectgaps=False,
            line=dict(color=COLORS["warning"], width=1.4, shape="linear"),
            hovertemplate="%{x}<br>Residual: <b>%{y:+,.2f} kW</b><extra></extra>",
        )
    )
    res_fig.add_hline(y=0.0, line_dash="dot", line_color=COLORS["text_secondary"])
    apply_enterprise_chart_theme(
        res_fig,
        title="Signed Forecast Residual (Actual − Predicted)",
        xaxis_title="Timestamp",
        yaxis_title="Residual (kW)",
        height=330,
        show_legend=False,
    )

    abs_fig = go.Figure()
    abs_fig.add_trace(
        go.Scatter(
            x=ordered["timestamp"],
            y=ordered["absolute_error_kw"],
            mode="lines",
            name="Absolute Error (kW)",
            connectgaps=False,
            line=dict(color=COLORS["danger"], width=1.4, shape="linear"),
            fill="tozeroy",
            fillcolor="rgba(251, 113, 133, 0.12)",
            hovertemplate="%{x}<br>|Error|: <b>%{y:,.2f} kW</b><extra></extra>",
        )
    )
    apply_enterprise_chart_theme(
        abs_fig,
        title="Absolute Forecast Error Over Time",
        xaxis_title="Timestamp",
        yaxis_title="Absolute Error (kW)",
        height=330,
        show_legend=False,
    )
    return res_fig, abs_fig


def plot_residual_distribution(residuals: pd.Series, title: str = "Forecast Residual Distribution (kW)") -> go.Figure:
    """Plot histogram of forecasting residuals with zero-error reference."""
    clean = pd.Series(residuals).dropna()
    if clean.empty:
        return empty_chart_notice("No residual observations available.")
    fig = go.Figure(
        data=[
            go.Histogram(
                x=clean,
                nbinsx=60,
                marker=dict(color=COLORS["violet"], line=dict(color=COLORS["bg_card"], width=0.4)),
                opacity=0.88,
                name="Residuals",
                hovertemplate="Residual Bin: %{x:.2f} kW<br>Count: <b>%{y:,}</b><extra></extra>",
            )
        ]
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color=COLORS["teal"])
    return apply_enterprise_chart_theme(
        fig,
        title=title,
        xaxis_title="Signed Residual (Actual − Predicted, kW)",
        yaxis_title="Observation Count",
        height=350,
        hovermode="x",
        show_legend=False,
    )


def plot_predicted_vs_actual_scatter(df: pd.DataFrame) -> go.Figure:
    """Plot predicted vs actual scatter (bounded sample for UI responsiveness) with y=x line."""
    if df.empty:
        return empty_chart_notice("No forecast observations to plot scatter.")
    sample_df = df if len(df) <= 15000 else df.sample(15000, random_state=42)
    max_val = float(max(sample_df["actual_load_kw"].max(), sample_df["predicted_load_kw"].max(), 1.0))

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=sample_df["actual_load_kw"],
            y=sample_df["predicted_load_kw"],
            mode="markers",
            name="Observations",
            marker=dict(size=4, color=COLORS["blue"], opacity=0.38),
            hovertemplate="Actual: %{x:,.2f} kW<br>Predicted: %{y:,.2f} kW<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0.0, max_val],
            y=[0.0, max_val],
            mode="lines",
            name="Ideal (y = x)",
            line=dict(color=COLORS["teal"], dash="dash", width=2),
        )
    )
    return apply_enterprise_chart_theme(
        fig,
        title=f"Predicted vs. Actual Load (n={len(sample_df):,} plotted)",
        xaxis_title="Actual Load (kW)",
        yaxis_title="Predicted Load (kW)",
        height=390,
        hovermode="closest",
    )


def plot_baseline_comparison(
    labels: Sequence[str],
    values: Sequence[float],
    metric_name: str,
    title: str,
) -> go.Figure:
    """Plot horizontal or vertical bar comparison across lag baselines and XGBoost."""
    colors = [COLORS["text_muted"], COLORS["blue"], COLORS["violet"], COLORS["teal"]][: len(labels)]
    fig = go.Figure(
        data=[
            go.Bar(
                x=list(labels),
                y=list(values),
                marker=dict(color=colors),
                text=[f"{v:.2f}" for v in values],
                textposition="outside",
                textfont=dict(color=COLORS["text_primary"], size=11),
                hovertemplate="%{x}<br>" + metric_name + ": <b>%{y:.4f}</b><extra></extra>",
            )
        ]
    )
    max_y = max(values) if values else 1.0
    fig.update_yaxes(range=[0, max_y * 1.18])
    return apply_enterprise_chart_theme(
        fig,
        title=title,
        xaxis_title="Model",
        yaxis_title=metric_name,
        height=350,
        hovermode="x",
        show_legend=False,
    )


def plot_severity_distribution(severity_counts: dict[str, int], title: str = "") -> go.Figure:
    """Plot fixed-order, toggle-proof Stage-1 alert pool doughnut consistent with `src/anomaly_detection.py`."""
    comp = build_composition_breakdown(
        build_alert_composition_items(
            filtered_candidate_count=int(severity_counts.get("candidate_only", 0)),
            high_severity_count=int(severity_counts.get("high", 0)),
            medium_severity_count=int(severity_counts.get("medium", 0)),
        )
    )
    total = int(comp["total"])
    if total <= 0:
        return empty_chart_notice("No alert severity records match the current scope.")

    fig = go.Figure(
        data=[
            go.Pie(
                labels=[r["label"] for r in comp["items"]],
                values=[r["count"] for r in comp["items"]],
                hole=0.72,
                sort=False,
                direction="clockwise",
                rotation=90,
                textinfo="none",
                marker=dict(
                    colors=[r["color"] for r in comp["items"]],
                    line=dict(color=COLORS["bg_card"], width=2),
                ),
                hovertemplate="<b>%{label}</b><br>Alerts: <b>%{value:,}</b><br>Share of Stage-1 Pool: <b>%{percent:.2%}</b><extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:11px;color:#94A3B8'>Stage-1 Candidates</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        align="center",
        font=dict(size=15, color=COLORS["text_primary"]),
    )
    return apply_enterprise_chart_theme(
        fig,
        title=title,
        height=260,
        hovermode="closest",
        show_legend=False,
    )


def plot_alert_detection_funnel(
    monitored: int,
    candidate: int,
    validated: int,
    title: str = "Two-Stage Surveillance Share (% of Monitored Scope)",
) -> go.Figure:
    """Visualize stage proportions cleanly via horizontal bars without squashed trapezoid distortion."""
    if monitored <= 0:
        return empty_chart_notice("No monitored observations in selected scope.")

    pcts = [100.0, candidate / monitored * 100.0, validated / monitored * 100.0]
    counts = [monitored, candidate, validated]
    labels = [
        "Stage 0: Monitored Observations",
        "Stage 1: IF Candidates",
        "Stage 2: Retained (Unverified)",
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                y=list(reversed(labels)),
                x=list(reversed(pcts)),
                orientation="h",
                marker_color=list(reversed([COLORS["blue"], COLORS["warning"], COLORS["danger"]])),
                text=[f"{c:,} ({p:.2f}%)" for c, p in reversed(list(zip(counts, pcts)))],
                textposition="outside",
                textfont=dict(color=COLORS["text_primary"], size=11),
                hovertemplate="%{y}<br>Percentage of Scope: <b>%{x:.2f}%</b><extra></extra>",
            )
        ]
    )
    fig.update_xaxes(range=[0, 122])
    return apply_enterprise_chart_theme(
        fig,
        title=title,
        xaxis_title="% of Monitored Observations",
        yaxis_title="",
        height=300,
        hovermode="y",
        show_legend=False,
    )


def plot_anomaly_overlay(df: pd.DataFrame, title: str) -> go.Figure:
    """Plot observed vs predicted load with Stage-1 candidate and Stage-2 validated markers."""
    if df.empty:
        return empty_chart_notice("No anomaly monitoring observations match filters.")
    ordered = df.sort_values("timestamp")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ordered["timestamp"],
            y=ordered["observed_load_kw"],
            mode="lines",
            name="Observed Load (kW)",
            connectgaps=False,
            line=dict(color=COLORS["blue"], width=1.5, shape="linear"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ordered["timestamp"],
            y=ordered["predicted_load_kw"],
            mode="lines",
            name="XGBoost Forecast (kW)",
            connectgaps=False,
            line=dict(color=COLORS["teal"], width=1.3, dash="dash", shape="linear"),
        )
    )
    cand_only = ordered[ordered["candidate_alert"] & (~ordered["validated_alert"])]
    if not cand_only.empty:
        fig.add_trace(
            go.Scatter(
                x=cand_only["timestamp"],
                y=cand_only["observed_load_kw"],
                mode="markers",
                name="Candidate Only (Filtered)",
                marker=dict(color=COLORS["warning"], size=7, symbol="circle-open", line=dict(width=1.5)),
            )
        )
    validated = ordered[ordered["validated_alert"]]
    if not validated.empty:
        fig.add_trace(
            go.Scatter(
                x=validated["timestamp"],
                y=validated["observed_load_kw"],
                mode="markers",
                name="Validated Alert (Unverified)",
                marker=dict(color=COLORS["danger"], size=9, symbol="x"),
            )
        )
    return apply_enterprise_chart_theme(
        fig,
        title=title,
        xaxis_title="Timestamp (Local WET/WEST)",
        yaxis_title="Load (kW)",
        height=400,
    )


def plot_confusion_matrix_plotly(cm: list[list[int]], title: str) -> go.Figure:
    """Render interactive 2x2 benchmark confusion matrix heatmap."""
    z = np.asarray(cm, dtype=int)
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Normal", "Predicted Anomaly"],
            y=["Assumed Normal", "Injected Anomaly"],
            text=[[f"TN: {z[0,0]:,}", f"FP: {z[0,1]:,}"], [f"FN: {z[1,0]:,}", f"TP: {z[1,1]:,}"]],
            texttemplate="<b>%{text}</b>",
            textfont=dict(size=13),
            colorscale=[[0.0, "#111C2D"], [0.5, "#1E4B6E"], [1.0, "#2DD4BF"]],
            showscale=False,
            hovertemplate="%{y} / %{x}<br>Count: <b>%{z:,}</b><extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return apply_enterprise_chart_theme(
        fig,
        title=title,
        xaxis_title="Detector Prediction",
        yaxis_title="Benchmark Ground Truth",
        height=320,
        hovermode="closest",
        show_legend=False,
    )


def plot_precision_recall_f1_comparison(base_metrics: dict[str, Any], opt_metrics: dict[str, Any]) -> go.Figure:
    """Compare Stage-1 baseline vs Stage-2 optimized Precision, Recall, and F1-score."""
    metrics = ["Precision", "Recall", "F1-Score"]
    base_vals = [
        float(base_metrics["precision"]) * 100.0,
        float(base_metrics["recall"]) * 100.0,
        float(base_metrics["f1_score"]) * 100.0,
    ]
    opt_vals = [
        float(opt_metrics["precision"]) * 100.0,
        float(opt_metrics["recall"]) * 100.0,
        float(opt_metrics["f1_score"]) * 100.0,
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                name="Stage-1 Baseline IF",
                x=metrics,
                y=base_vals,
                marker_color=COLORS["blue"],
                text=[f"{v:.2f}%" for v in base_vals],
                textposition="outside",
            ),
            go.Bar(
                name="Stage-2 Two-Stage (|Z| ≥ 4.0)",
                x=metrics,
                y=opt_vals,
                marker_color=COLORS["teal"],
                text=[f"{v:.2f}%" for v in opt_vals],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 112])
    return apply_enterprise_chart_theme(
        fig,
        title="Stage-1 vs. Stage-2 Classification Metrics (Semi-Synthetic Test)",
        xaxis_title="Classification Metric",
        yaxis_title="Percentage (%)",
        height=350,
        hovermode="x",
    )


def plot_false_positive_tradeoff(base_metrics: dict[str, Any], opt_metrics: dict[str, Any], far_pct: float) -> go.Figure:
    """Visualize false-positive alert reduction vs. true positive retention."""
    cats = ["False Positives", "True Positives", "False Negatives"]
    b_vals = [int(base_metrics["fp"]), int(base_metrics["tp"]), int(base_metrics["fn"])]
    o_vals = [int(opt_metrics["fp"]), int(opt_metrics["tp"]), int(opt_metrics["fn"])]

    fig = go.Figure(
        data=[
            go.Bar(name="Stage-1 Baseline IF", x=cats, y=b_vals, marker_color=COLORS["warning"], text=[f"{v:,}" for v in b_vals], textposition="outside"),
            go.Bar(name="Stage-2 Optimized", x=cats, y=o_vals, marker_color=COLORS["teal"], text=[f"{v:,}" for v in o_vals], textposition="outside"),
        ]
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, max(b_vals + o_vals) * 1.18])
    return apply_enterprise_chart_theme(
        fig,
        title=f"False Positive Reduction ({far_pct:.2f}%) vs. True-Positive Trade-Off",
        xaxis_title="Outcome Category",
        yaxis_title="Observation Count",
        height=350,
        hovermode="x",
    )


def plot_anomaly_score_distribution_interactive(
    bench_preds: pd.DataFrame,
    threshold: float,
) -> go.Figure:
    """Interactive dark distribution of Isolation Forest scores separating injected anomalies."""
    if bench_preds.empty or "isolation_forest_score" not in bench_preds.columns:
        return empty_chart_notice("No anomaly score distribution records available.")

    norm_scores = bench_preds.loc[~bench_preds["is_injected_anomaly"].astype(bool), "isolation_forest_score"]
    anom_scores = bench_preds.loc[bench_preds["is_injected_anomaly"].astype(bool), "isolation_forest_score"]

    # Bounded histogram calculation with normalized density so 65k vs 659 remains legible
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=norm_scores,
            histnorm="probability density",
            nbinsx=55,
            name=f"Assumed Normal (n={len(norm_scores):,})",
            marker_color=COLORS["blue"],
            opacity=0.62,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=anom_scores,
            histnorm="probability density",
            nbinsx=45,
            name=f"Injected Anomaly (n={len(anom_scores):,})",
            marker_color=COLORS["danger"],
            opacity=0.68,
        )
    )
    fig.add_vline(
        x=float(threshold),
        line_dash="dash",
        line_color=COLORS["warning"],
        annotation_text=f"p97 Stage-1 Cutoff ({threshold:.4f})",
        annotation_font_color=COLORS["warning"],
    )
    fig.update_layout(barmode="overlay")
    return apply_enterprise_chart_theme(
        fig,
        title="Isolation Forest Anomaly Score Density (-score_samples())",
        xaxis_title="Continuous Isolation Forest Score",
        yaxis_title="Probability Density",
        height=370,
        hovermode="x",
    )


def plot_feature_importance(gain_dict: dict[str, float], top_n: int = 15) -> go.Figure:
    """Plot horizontal bar chart of top XGBoost features by average split gain."""
    items = sorted(gain_dict.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    items_rev = list(reversed(items))
    fig = go.Figure(
        data=[
            go.Bar(
                x=[v for _, v in items_rev],
                y=[k for k, _ in items_rev],
                orientation="h",
                marker=dict(color=COLORS["teal"]),
                hovertemplate="%{y}<br>Avg Gain: <b>%{x:,.1f}</b><extra></extra>",
            )
        ]
    )
    return apply_enterprise_chart_theme(
        fig,
        title=f"Top {len(items)} XGBoost Predictors by Split Gain",
        xaxis_title="Average Split Gain",
        yaxis_title="Feature",
        height=440,
        hovermode="y",
        show_legend=False,
    )


def plot_db_storage_composition(tables_df: pd.DataFrame) -> go.Figure:
    """Plot stacked PostgreSQL table vs. index storage footprint in MB."""
    if tables_df.empty:
        return empty_chart_notice("No table storage metadata returned from PostgreSQL.")

    df = tables_df.copy()
    df["data_mb"] = df["table_size"].apply(parse_pg_size_to_mb)
    df["index_mb"] = df["indexes_size"].apply(parse_pg_size_to_mb)
    df = df.sort_values("data_mb", ascending=True)

    fig = go.Figure(
        data=[
            go.Bar(
                name="Table Heap (MB)",
                y=df["table_name"],
                x=df["data_mb"],
                orientation="h",
                marker_color=COLORS["blue"],
                hovertemplate="%{y}<br>Heap: <b>%{x:.2f} MB</b><extra></extra>",
            ),
            go.Bar(
                name="Indexes (MB)",
                y=df["table_name"],
                x=df["index_mb"],
                orientation="h",
                marker_color=COLORS["teal"],
                hovertemplate="%{y}<br>Indexes: <b>%{x:.2f} MB</b><extra></extra>",
            ),
        ]
    )
    fig.update_layout(barmode="stack")
    return apply_enterprise_chart_theme(
        fig,
        title="PostgreSQL Storage Composition by Relation (Heap vs. Indexes)",
        xaxis_title="Storage Size (MB)",
        yaxis_title="Table",
        height=330,
        hovermode="y",
    )


def plot_db_benchmark_timings(bench_df: pd.DataFrame) -> go.Figure:
    """Plot representative PostgreSQL EXPLAIN ANALYZE median latencies (indexed only)."""
    if bench_df.empty:
        return empty_chart_notice("No EXPLAIN ANALYZE benchmark measurements loaded.")

    df = bench_df.sort_values("execution_time_ms_median", ascending=True).copy()
    fig = go.Figure(
        data=[
            go.Bar(
                x=df["execution_time_ms_median"],
                y=df["query_name"],
                orientation="h",
                marker_color=COLORS["violet"],
                text=[f"{v:.3f} ms" for v in df["execution_time_ms_median"]],
                textposition="outside",
                textfont=dict(color=COLORS["text_primary"], size=11),
                hovertemplate="%{y}<br>Median: <b>%{x:.3f} ms</b><extra></extra>",
            )
        ]
    )
    max_x = float(df["execution_time_ms_median"].max()) if not df.empty else 1.0
    fig.update_xaxes(range=[0, max(max_x * 1.25, 1.0)])
    return apply_enterprise_chart_theme(
        fig,
        title="Representative Indexed Query Execution Time (3-Run Warmed Median, ms)",
        xaxis_title="Median Execution Time (ms)",
        yaxis_title="Query Benchmark",
        height=320,
        hovermode="y",
        show_legend=False,
    )
