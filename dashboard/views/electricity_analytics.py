"""Page 2: Electricity Analytics — Interactive Meter Analytics Workspace (Module 07C)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.charts import (
    plot_hour_weekday_heatmap,
    plot_hourly_profile,
    plot_load_histogram,
    plot_load_time_series,
    plot_meter_comparison_bar,
    plot_monthly_trends,
    plot_weekday_vs_weekend,
)
from dashboard.components import (
    render_chart_toolbar,
    render_data_table,
    render_dataframe_download,
    render_empty_state,
    render_error_state,
    render_filter_panel_header,
    render_kpi_row,
    render_page_header,
    render_section_header,
)
from dashboard.services import fetch_electricity_analytics, fetch_meter_directory
from dashboard.theme import COLORS, PLOTLY_MODEBAR_CONFIG
from dashboard.utils import (
    TIME_WINDOW_PRESETS,
    UCI_MAX_CONSUMPTION_DATE,
    UCI_MIN_CONSUMPTION_DATE,
    apply_time_window_preset,
    compute_energy_kwh_with_coverage,
    format_metric_value,
    sanitize_error_message,
)


def render() -> None:
    """Render interactive Electricity Analytics workspace with compact top controls."""
    render_page_header(
        title="Electricity Analytics",
        subtitle="SQL-Aggregated Meter Demand Profiling, Heatmaps & Coverage-Aware Energy Accounting",
        scope_label="Missing/pre-activation hours remain SQL NULL (never coerced to 0)",
        badges=[("Live PostgreSQL Queries", "teal"), ("Coverage-Aware kWh", "blue")],
    )

    try:
        meters_df, global_meter_stats = fetch_meter_directory()
    except Exception as exc:
        render_error_state("Unable to fetch meter directory", sanitize_error_message(exc))
        return

    available_meters = tuple(meters_df["meter_id"].astype(str).tolist())

    # Top in-page Filter Panel so users never have to scroll a packed sidebar
    with st.container():
        st.markdown('<div class="pg-filter-banner">', unsafe_allow_html=True)
        render_filter_panel_header("Workspace Scope & Aggregation Controls", "SQL-backed filters")
        f1, f2, f3, f4, f5 = st.columns([1.0, 1.35, 1.35, 1.0, 1.1])
        with f1:
            primary_meter = st.selectbox("Primary Meter", options=available_meters, index=3)
        with f2:
            compare_meters = st.multiselect(
                "Compare Meters",
                options=[m for m in available_meters if m != primary_meter],
                default=[],
            )
        with f3:
            date_range = st.date_input(
                "Consumption Date Range",
                value=(pd.Timestamp("2012-01-01").date(), UCI_MAX_CONSUMPTION_DATE),
                min_value=UCI_MIN_CONSUMPTION_DATE,
                max_value=UCI_MAX_CONSUMPTION_DATE,
            )
        with f4:
            aggregation = st.selectbox("SQL Resolution", options=["Daily", "Monthly", "Hourly"], index=0)
        with f5:
            window_preset = st.selectbox(
                "Chart Display Window",
                options=list(TIME_WINDOW_PRESETS.keys()),
                index=3,
                help="Scopes the time-series plot without altering KPI totals or CSV downloads.",
            )
        st.markdown("</div>", unsafe_allow_html=True)

    selected_meters = tuple([primary_meter, *compare_meters])

    if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
        st.warning("Please select both a start date and an end date.")
        return
    start_d, end_d = date_range
    if start_d > end_d:
        render_error_state("Invalid Date Range", "Start date cannot be after end date.")
        return

    try:
        with st.spinner("Querying meter telemetry from PostgreSQL..."):
            data, timing = fetch_electricity_analytics(
                selected_meters=selected_meters,
                start_date_iso=start_d.isoformat(),
                end_date_iso=end_d.isoformat(),
                aggregation=aggregation,
                available_meters=available_meters,
            )
    except Exception as exc:
        render_error_state("PostgreSQL query failed", sanitize_error_message(exc))
        return

    series_df: pd.DataFrame = data["series"]
    stats_df: pd.DataFrame = data["meter_stats"]
    expected_hrs = int(data["expected_hours_per_meter"])

    if stats_df.empty or int(stats_df["valid_hours"].sum()) == 0:
        render_empty_state(
            "No Valid Observations in Selected Scope",
            f"No valid hourly targets exist for {', '.join(selected_meters)} between {start_d} and {end_d}.",
            hint="For example, 2011 is pre-activation across all 15 UCI meters. Expand the start date into 2012–2014.",
        )
        return

    total_valid_hrs = int(stats_df["valid_hours"].sum())
    total_expected_hrs = int(expected_hrs * len(selected_meters))
    coverage_pct = round(total_valid_hrs / total_expected_hrs * 100.0, 2) if total_expected_hrs > 0 else 0.0
    total_kwh = float(stats_df["total_kwh"].dropna().sum())

    if aggregation == "Hourly" and not series_df.empty:
        if len(selected_meters) == 1:
            kwh_info = compute_energy_kwh_with_coverage(series_df["load_kw"], expected_hrs)
            mean_kw_val = kwh_info["mean_kw"]
            std_kw_val = kwh_info["std_kw"]
            min_kw_val = kwh_info["min_kw"]
            max_kw_val = kwh_info["max_kw"]
        else:
            valid_s = series_df["load_kw"].dropna()
            mean_kw_val = float(valid_s.mean()) if not valid_s.empty else None
            std_kw_val = float(valid_s.std(ddof=1)) if len(valid_s) >= 2 else None
            min_kw_val = float(valid_s.min()) if not valid_s.empty else None
            max_kw_val = float(valid_s.max()) if not valid_s.empty else None
    else:
        mean_kw_val = total_kwh / total_valid_hrs if total_valid_hrs > 0 else None
        min_kw_val = float(stats_df["min_kw"].dropna().min())
        max_kw_val = float(stats_df["max_kw"].dropna().max())
        std_kw_val = float(stats_df["std_kw"].dropna().mean()) if len(stats_df["std_kw"].dropna()) > 0 else None

    render_kpi_row(
        [
            {"label": "Average Load", "value": format_metric_value(mean_kw_val, 2, " kW"), "subtext": "Filtered valid hours", "accent": "teal"},
            {"label": "Minimum Load", "value": format_metric_value(min_kw_val, 2, " kW"), "subtext": "Lowest valid reading", "accent": "blue"},
            {"label": "Peak Load (Max)", "value": format_metric_value(max_kw_val, 2, " kW"), "subtext": "Highest valid reading", "accent": "warning"},
            {"label": "Load Std. Dev.", "value": format_metric_value(std_kw_val, 2, " kW"), "subtext": "Sample dispersion", "accent": "violet"},
            {"label": "Observed Energy", "value": format_metric_value(total_kwh, 0, " kWh"), "subtext": "Valid mean kW × 1h", "accent": "success"},
            {"label": "Valid Coverage", "value": f"{coverage_pct:.2f}%", "subtext": f"{total_valid_hrs:,} / {total_expected_hrs:,} hrs", "accent": "teal"},
        ]
    )

    if aggregation == "Hourly" and len(series_df) >= 100000:
        st.warning("Hourly SQL pull is capped at 100,000 rows; use Daily aggregation or narrow the date range for complete span.")

    plot_series = apply_time_window_preset(series_df, window_preset, timestamp_col="timestamp")
    render_section_header(
        "Interactive Consumption History",
        f"Filtered Scope: {', '.join(selected_meters)} • {start_d} to {end_d}",
    )
    st.plotly_chart(
        plot_load_time_series(
            plot_series,
            title=f"{aggregation} Load History ({', '.join(selected_meters)} | {window_preset})",
        ),
        width="stretch",
        config=PLOTLY_MODEBAR_CONFIG,
    )
    render_chart_toolbar(
        f"{aggregation} ({window_preset})",
        point_count=len(plot_series),
        scope_note=f"Full filtered rows: {len(series_df):,} • Missing gaps preserved",
    )

    render_section_header("Temporal Demand Signatures", "Computed across filtered valid hours")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            plot_hour_weekday_heatmap(data.get("hour_weekday_heatmap", pd.DataFrame())),
            width="stretch",
            config=PLOTLY_MODEBAR_CONFIG,
        )
    with c2:
        st.plotly_chart(plot_weekday_vs_weekend(data["weekday_weekend"]), width="stretch", config=PLOTLY_MODEBAR_CONFIG)

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            plot_hourly_profile(data["hourly_profile"], "Filtered 24-Hour Load Profile"),
            width="stretch",
            config=PLOTLY_MODEBAR_CONFIG,
        )
    with c4:
        st.plotly_chart(
            plot_load_histogram(data["histogram_values"], "Filtered Valid Load Distribution (kW)"),
            width="stretch",
            config=PLOTLY_MODEBAR_CONFIG,
        )

    c5, c6 = st.columns(2)
    with c5:
        st.plotly_chart(
            plot_monthly_trends(data["monthly_trends"], "Filtered Monthly Load Trends"),
            width="stretch",
            config=PLOTLY_MODEBAR_CONFIG,
        )
    with c6:
        st.plotly_chart(
            plot_meter_comparison_bar(
                global_meter_stats,
                x_col="meter_id",
                y_col="avg_load_kw",
                title="Fleet Ranking: All 15 Meters (Full Valid History)",
                y_title="Mean Load (kW)",
                color=COLORS["violet"],
                horizontal=True,
            ),
            width="stretch",
            config=PLOTLY_MODEBAR_CONFIG,
        )

    render_section_header("Filtered Meter Statistics & CSV Export", "Exact coverage-aware SQL metrics")
    render_data_table(
        stats_df,
        column_config={
            "meter_id": st.column_config.TextColumn("Meter"),
            "total_hours": st.column_config.NumberColumn("Grid Hours", format="%d"),
            "valid_hours": st.column_config.NumberColumn("Valid Hours", format="%d"),
            "mean_kw": st.column_config.NumberColumn("Mean (kW)", format="%.2f"),
            "min_kw": st.column_config.NumberColumn("Min (kW)", format="%.2f"),
            "max_kw": st.column_config.NumberColumn("Max (kW)", format="%.2f"),
            "std_kw": st.column_config.NumberColumn("Std Dev (kW)", format="%.2f"),
            "total_kwh": st.column_config.NumberColumn("Energy (kWh)", format="%.1f"),
        },
    )
    render_dataframe_download(
        series_df,
        filename=f"electricity_analytics_{primary_meter}_{aggregation.lower()}.csv",
        label="Download Full Filtered Load Series CSV",
        key="dl_elec_series",
    )

    st.caption(
        f"Query timing — PostgreSQL execution: `{timing['db_execution_ms']} ms` | "
        f"Total service response: `{timing['total_response_ms']} ms`"
    )
