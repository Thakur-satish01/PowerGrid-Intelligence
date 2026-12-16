"""Page 4: Anomaly Monitoring — Unverified Statistical Alert Investigation Center (Module 07C)."""

from __future__ import annotations

from datetime import date
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.charts import (
    empty_chart_notice,
    plot_anomaly_overlay,
)
from dashboard.components import (
    render_anomaly_stage_pipeline,
    render_chart_toolbar,
    render_compact_alert_card,
    render_composition_doughnut,
    render_data_table,
    render_dataframe_download,
    render_empty_state,
    render_error_state,
    render_filter_panel_header,
    render_kpi_row,
    render_page_header,
    render_section_header,
)
from dashboard.services import fetch_anomaly_monitoring, fetch_meter_directory, fetch_model_performance_artifacts
from dashboard.theme import COLORS, PLOTLY_MODEBAR_CONFIG, apply_enterprise_chart_theme
from dashboard.utils import (
    TIME_WINDOW_PRESETS,
    apply_time_window_preset,
    build_alert_composition_items,
    filter_alerts_by_search,
    format_metric_value,
    sanitize_error_message,
)


def _plot_daily_alert_trend(daily_df: pd.DataFrame) -> go.Figure:
    """Plot candidate vs retained Stage-2 daily alert trajectory."""
    if daily_df.empty:
        return empty_chart_notice("No daily alert observations match the selected scope.")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily_df["consumption_date"],
            y=daily_df["candidate_alerts"],
            mode="lines",
            name="Stage-1 IF Candidates",
            line=dict(color=COLORS["warning"], width=1.6, shape="linear"),
            hovertemplate="%{x}<br>Stage-1 Candidates: <b>%{y:,}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df["consumption_date"],
            y=daily_df["validated_alerts"],
            mode="lines",
            name="Stage-2 Retained (Unverified)",
            line=dict(color=COLORS["danger"], width=2.0, shape="linear"),
            fill="tozeroy",
            fillcolor="rgba(251, 113, 133, 0.14)",
            hovertemplate="%{x}<br>Stage-2 Retained: <b>%{y:,}</b><extra></extra>",
        )
    )
    return apply_enterprise_chart_theme(
        fig,
        title="Daily Unverified Statistical Alert History",
        xaxis_title="Consumption Date (Local WET/WEST)",
        yaxis_title="Alert Count",
        height=350,
    )


def render() -> None:
    """Render Anomaly Monitoring alert investigation center backed by PostgreSQL."""
    render_page_header(
        title="Anomaly Monitoring",
        subtitle="Jul–Dec 2014 Unlabelled Surveillance Pipeline, Score Diagnostics & Alert Queue",
        scope_label="Original UCI alerts are unverified statistical anomalies requiring human review (NOT confirmed theft or faults)",
        badges=[("Stage 1: IF >= p97", "warning"), ("Stage 2: |Z| >= 4.0", "danger")],
    )

    try:
        meters_df, _ = fetch_meter_directory()
    except Exception as exc:
        render_error_state("Unable to fetch registered meters", sanitize_error_message(exc))
        return

    available_meters = tuple(meters_df["meter_id"].astype(str).tolist())

    # Top in-page Filter Panel for concise access without sidebar bloat
    with st.container():
        st.markdown('<div class="pg-filter-banner">', unsafe_allow_html=True)
        render_filter_panel_header("Surveillance Filters", "Filter original-data monitoring queue")
        f1, f2, f3, f4, f5 = st.columns([1.05, 1.35, 1.15, 0.95, 1.0])
        with f1:
            meter_choice = st.selectbox("Meter Filter", options=("All Meters", *available_meters), index=0)
        with f2:
            date_range = st.date_input(
                "Monitoring Date Range",
                value=(date(2014, 7, 1), date(2014, 12, 31)),
                min_value=date(2014, 7, 1),
                max_value=date(2014, 12, 31),
            )
        with f3:
            alert_mode = st.selectbox(
                "Alert Stage Mode",
                options=["Validated Alerts Only", "All Candidate Alerts"],
                index=0,
            )
        with f4:
            severity_filter = st.selectbox(
                "Severity Filter",
                options=("All", "high", "medium", "candidate_only"),
                index=0,
            )
        with f5:
            row_limit = st.selectbox("Table Limit", options=[250, 500, 1000, 2500, 5000], index=2)
        st.markdown("</div>", unsafe_allow_html=True)

    if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
        st.warning("Select both start and end dates.")
        return
    start_d, end_d = date_range
    if start_d > end_d:
        render_error_state("Invalid Date Range", "Start date cannot be after end date.")
        return

    try:
        with st.spinner("Querying unverified statistical alerts from PostgreSQL..."):
            data, timing = fetch_anomaly_monitoring(
                meter_selection=meter_choice,
                start_date_iso=start_d.isoformat(),
                end_date_iso=end_d.isoformat(),
                severity_filter=severity_filter,
                alert_mode=alert_mode,
                limit=int(row_limit),
                available_meters=available_meters,
            )
    except Exception as exc:
        render_error_state("Anomaly query failed", sanitize_error_message(exc))
        return

    counts = data["scope_counts"]
    alerts_df: pd.DataFrame = data["alerts_table"]
    daily_df: pd.DataFrame = data["daily_trend"]
    overlay_df: pd.DataFrame = data["overlay_series"]

    # High-level KPI strip respecting exact `src/anomaly_detection.py` severity definitions
    render_kpi_row(
        [
            {"label": "Monitored Observations", "value": format_metric_value(counts["monitored_in_scope"], 0), "subtext": f"Scope: {meter_choice}", "accent": "blue"},
            {"label": "Stage-1 IF Candidates", "value": format_metric_value(counts["candidate_in_scope"], 0), "subtext": "IF >= 0.5891 cutoff", "accent": "warning"},
            {"label": "Stage-2 Retained Alerts", "value": format_metric_value(counts["validated_in_scope"], 0), "subtext": "Unverified |Z| >= 4.0", "accent": "danger"},
            {"label": "High Severity (|Z| ≥ 5.0)", "value": format_metric_value(counts["high_in_scope"], 0), "subtext": "Strongest statistical outliers", "accent": "danger"},
            {"label": "Medium Severity (4.0 ≤ |Z| < 5.0)", "value": format_metric_value(counts["medium_in_scope"], 0), "subtext": "Moderate retained outliers", "accent": "warning"},
        ]
    )

    render_section_header(
        "Three-Stage Filtering Pipeline & Alert Pool Composition",
        "Exact percentages of monitored pool and Stage-1 retention rates",
    )
    render_anomaly_stage_pipeline(
        monitored=int(counts["monitored_in_scope"]),
        candidate=int(counts["candidate_in_scope"]),
        validated=int(counts["validated_in_scope"]),
        filtered_out=int(counts["candidate_only_in_scope"]),
    )

    c1, c2 = st.columns([1.0, 1.3])
    with c1:
        alert_items = build_alert_composition_items(
            filtered_candidate_count=int(counts["candidate_only_in_scope"]),
            high_severity_count=int(counts["high_in_scope"]),
            medium_severity_count=int(counts["medium_in_scope"]),
        )
        render_composition_doughnut(
            title="Stage-1 Candidate Pool Breakdown",
            subtitle=f"Scope: {meter_choice} ({start_d} to {end_d})",
            items=alert_items,
            center_label="Stage-1 Candidates",
            chart_key="anomalies_stage1_pool",
            badge_text=f"{int(counts['validated_in_scope']):,} Retained",
            badge_tone="danger",
            height=225,
        )
    with c2:
        st.plotly_chart(_plot_daily_alert_trend(daily_df), width="stretch", config=PLOTLY_MODEBAR_CONFIG)

    if meter_choice != "All Meters" and not overlay_df.empty:
        render_section_header(f"Meter Anomaly Signal Inspection — {meter_choice}", "Single-meter signal overlay & detector thresholds")
        window_preset = st.selectbox(
            "Meter Signal Display Window",
            options=list(TIME_WINDOW_PRESETS.keys()),
            index=2,
            key="anom_overlay_window",
        )
        overlay_view = apply_time_window_preset(overlay_df, window_preset, timestamp_col="timestamp")
        st.plotly_chart(
            plot_anomaly_overlay(overlay_view, f"Observed vs. Forecast Load with Anomaly Markers ({meter_choice} | {window_preset})"),
            width="stretch",
            config=PLOTLY_MODEBAR_CONFIG,
        )
        render_chart_toolbar(f"Hourly ({window_preset})", point_count=len(overlay_view))

        c3, c4 = st.columns(2)
        with c3:
            z_fig = go.Figure()
            z_fig.add_trace(
                go.Scatter(
                    x=overlay_view["timestamp"],
                    y=overlay_view["robust_z_score"],
                    name="Robust Z-Score",
                    connectgaps=False,
                    line=dict(color=COLORS["teal"], width=1.4, shape="linear"),
                )
            )
            z_fig.add_hline(y=4.0, line_dash="dash", line_color=COLORS["warning"], annotation_text="+4.0 Gate")
            z_fig.add_hline(y=5.0, line_dash="dot", line_color=COLORS["danger"], annotation_text="+5.0 High")
            z_fig.add_hline(y=-4.0, line_dash="dash", line_color=COLORS["warning"], annotation_text="−4.0 Gate")
            apply_enterprise_chart_theme(
                z_fig,
                title="MAD-Normalized Robust Z-Score Timeline",
                xaxis_title="Timestamp",
                yaxis_title="Robust Z-Score",
                height=330,
                show_legend=False,
            )
            st.plotly_chart(z_fig, width="stretch", config=PLOTLY_MODEBAR_CONFIG)
        with c4:
            if_fig = go.Figure()
            if_fig.add_trace(
                go.Scatter(
                    x=overlay_view["timestamp"],
                    y=overlay_view["isolation_forest_score"],
                    name="-score_samples()",
                    connectgaps=False,
                    line=dict(color=COLORS["warning"], width=1.4, shape="linear"),
                )
            )
            try:
                if_cutoff = float(
                    fetch_model_performance_artifacts()["anomaly_metrics"]["selected_detector"][
                        "stage1_if_score_threshold"
                    ]
                )
                if_fig.add_hline(
                    y=if_cutoff,
                    line_dash="dash",
                    line_color=COLORS["danger"],
                    annotation_text=f"p97 Cutoff ({if_cutoff:.4f})",
                )
            except Exception:
                pass
            apply_enterprise_chart_theme(
                if_fig,
                title="Isolation Forest Score Timeline (-score_samples())",
                xaxis_title="Timestamp",
                yaxis_title="IF Score",
                height=330,
                show_legend=False,
            )
            st.plotly_chart(if_fig, width="stretch", config=PLOTLY_MODEBAR_CONFIG)
    else:
        st.info("Select a specific meter above to inspect its hourly load overlay, Robust Z-score, and Isolation Forest timeline.")

    render_section_header("Unverified Statistical Alert Investigation Queue", "Searchable, sortable & exportable")
    search_query = st.text_input(
        "Filter Queue by Meter ID, Severity, Date, or Review Reason",
        value="",
        placeholder="e.g. MT_001, high, medium, spike, 2014-10...",
        key="anomaly_search_query",
    )
    filtered_alerts = filter_alerts_by_search(alerts_df, search_query)

    if filtered_alerts.empty:
        render_empty_state(
            "No Matching Statistical Alerts",
            "No unverified alert rows match the active PostgreSQL filters and text query.",
            hint="Clear the search box or switch Alert Stage Mode to 'All Candidate Alerts'.",
        )
    else:
        preview_rows = filtered_alerts.head(4)
        p_cols = st.columns(2)
        for idx, (_, row) in enumerate(preview_rows.iterrows()):
            with p_cols[idx % 2]:
                render_compact_alert_card(
                    meter_id=str(row["meter_id"]),
                    timestamp=str(row["timestamp"]),
                    severity=str(row["severity"]),
                    z_score=float(row["robust_z_score"]),
                    if_score=float(row["isolation_forest_score"]),
                    observed_kw=float(row["observed_load_kw"]),
                    predicted_kw=float(row["predicted_load_kw"]),
                    reason=str(row.get("suggested_review_reason", "")),
                )

        display_alerts = filtered_alerts.rename(
            columns={
                "timestamp": "Timestamp (Hour-End)",
                "meter_id": "Meter ID",
                "observed_load_kw": "Observed (kW)",
                "predicted_load_kw": "Forecast (kW)",
                "residual_kw": "Residual (kW)",
                "robust_z_score": "Robust Z-Score",
                "isolation_forest_score": "IF Score",
                "candidate_alert": "Stage-1 Candidate",
                "validated_alert": "Stage-2 Retained (Unverified)",
                "severity": "Severity",
                "suggested_review_reason": "Suggested Review Reason",
            }
        ).copy()
        display_alerts["Severity"] = display_alerts["Severity"].map(
            lambda s: {"high": "● HIGH", "medium": "▲ MEDIUM", "candidate_only": "◈ CANDIDATE ONLY"}.get(str(s), str(s).upper())
        )
        st.caption(f"Showing {len(filtered_alerts):,} matching unverified statistical alert rows (capped at {int(row_limit):,}).")
        render_data_table(
            display_alerts,
            height=440,
            column_config={
                "Observed (kW)": st.column_config.NumberColumn(format="%.2f"),
                "Forecast (kW)": st.column_config.NumberColumn(format="%.2f"),
                "Residual (kW)": st.column_config.NumberColumn(format="%.2f"),
                "Robust Z-Score": st.column_config.NumberColumn(format="%.2f"),
                "IF Score": st.column_config.NumberColumn(format="%.4f"),
            },
        )
        render_dataframe_download(
            filtered_alerts,
            filename=f"unverified_anomaly_alerts_{meter_choice}_{severity_filter}.csv",
            label="Download Filtered Alerts CSV",
            key="dl_alerts",
        )

    st.caption(
        f"Query timing — PostgreSQL execution: `{timing['db_execution_ms']} ms` | "
        f"Total service response: `{timing['total_response_ms']} ms`"
    )
