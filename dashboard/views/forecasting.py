"""Page 3: Load Forecasting — Saved Predictions, Baselines & Replay (Module 07C)."""

from __future__ import annotations

from datetime import date
import pandas as pd
import streamlit as st

from dashboard.charts import (
    plot_baseline_comparison,
    plot_forecast_actual_vs_predicted,
    plot_historical_playback_sequence,
    plot_meter_comparison_bar,
    plot_predicted_vs_actual_scatter,
    plot_residual_and_abs_error,
    plot_residual_distribution,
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
from dashboard.services import (
    fetch_forecast_scope,
    fetch_meter_directory,
    get_cached_xgboost_bundle,
    run_historical_forecast_replay,
)
from dashboard.theme import PLOTLY_MODEBAR_CONFIG
from dashboard.utils import (
    TIME_WINDOW_PRESETS,
    apply_time_window_preset,
    format_metric_value,
    sanitize_error_message,
)


def render() -> None:
    """Render enterprise Load Forecasting workspace and upgraded replay center."""
    render_page_header(
        title="Load Forecasting",
        subtitle="XGBoost One-Hour-Ahead Forecasts, Matching-Scope Baselines & Historical Replay",
        scope_label="Displays saved retrospective predictions (Jan–Dec 2014)",
        badges=[("Horizon: 1h Rolling", "blue"), ("Frozen Model: cfg_03_deep_d8_reg", "violet")],
    )

    try:
        meters_df, _ = fetch_meter_directory()
    except Exception as exc:
        render_error_state("Unable to load registered meters", sanitize_error_message(exc))
        return

    available_meters = tuple(meters_df["meter_id"].astype(str).tolist())

    # Top in-page Filter Panel for streamlined UX
    with st.container():
        st.markdown('<div class="pg-filter-banner">', unsafe_allow_html=True)
        render_filter_panel_header("Forecasting Scope Filters", "Meter, split & window selection")
        f1, f2, f3, f4 = st.columns([1.15, 1.05, 1.45, 1.15])
        with f1:
            meter_choice = st.selectbox("Meter Scope", options=("All Meters", *available_meters), index=4)
        with f2:
            split_choice = st.selectbox("Evaluation Split", options=("test", "validation", "All (Val + Test)"), index=0)
        default_start = date(2014, 7, 1) if split_choice == "test" else date(2014, 1, 1)
        default_end = date(2014, 12, 31) if split_choice != "validation" else date(2014, 6, 30)
        with f3:
            date_range = st.date_input(
                "Consumption Date Range",
                value=(default_start, default_end),
                min_value=date(2014, 1, 1),
                max_value=date(2014, 12, 31),
            )
        with f4:
            window_preset = st.selectbox(
                "Chart Display Window",
                options=list(TIME_WINDOW_PRESETS.keys()),
                index=2 if meter_choice != "All Meters" else 3,
                help="Narrows time-series visuals without changing evaluated metrics or CSV downloads.",
            )
        st.markdown("</div>", unsafe_allow_html=True)

    if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
        st.warning("Select both start and end dates.")
        return
    start_d, end_d = date_range
    if start_d > end_d:
        render_error_state("Invalid Date Range", "Start date cannot be after end date.")
        return

    try:
        with st.spinner("Fetching forecast predictions and causal baselines from PostgreSQL..."):
            data, timing = fetch_forecast_scope(
                meter_selection=meter_choice,
                start_date_iso=start_d.isoformat(),
                end_date_iso=end_d.isoformat(),
                split_filter=split_choice,
                available_meters=available_meters,
            )
    except Exception as exc:
        render_error_state("Forecast query failed", sanitize_error_message(exc))
        return

    preds_df: pd.DataFrame = data["predictions"]
    if preds_df.empty:
        render_empty_state(
            "No Forecast Predictions Found",
            "No saved forecast rows match the selected meter, split, and consumption date range.",
            hint="Validation spans Jan–Jun 2014 and Test spans Jul–Dec 2014.",
        )
        return

    try:
        _, meta = get_cached_xgboost_bundle()
        best_iter = meta.get("best_iteration", 944)
        hp = meta.get("hyperparameters", {})
        st.caption(
            f"Active Model: `{hp.get('config_name', 'cfg_03_deep_d8_reg')}` • "
            f"`best_iteration={best_iter}` • `max_depth={hp.get('max_depth', 8)}` • "
            f"`learning_rate={hp.get('learning_rate', 0.03)}` • `34 causal predictors`"
        )
    except Exception:
        pass

    m = data["xgb_metrics"]
    render_kpi_row(
        [
            {"label": "Evaluated Rows", "value": format_metric_value(m["total_observations"], 0), "subtext": f"Scope: {meter_choice} ({split_choice})", "accent": "blue"},
            {"label": "MAE", "value": format_metric_value(m["mae_kw"], 4, " kW"), "subtext": "Mean absolute error", "accent": "teal"},
            {"label": "RMSE", "value": format_metric_value(m["rmse_kw"], 4, " kW"), "subtext": "Root mean squared error", "accent": "blue"},
            {"label": "WAPE", "value": format_metric_value(m["wape_pct"], 4, "%"), "subtext": "Volume-weighted % error", "accent": "teal"},
            {
                "label": "Pos-Load MAPE",
                "value": format_metric_value(m["mape_pct"], 4, "%"),
                "subtext": f"n={m['mape_evaluated_count']:,} pos (0-load: {m['zero_load_count']:,})",
                "accent": "warning",
            },
            {"label": "R² Score", "value": format_metric_value(m["r2"], 4), "subtext": "Explained variance", "accent": "violet"},
        ]
    )

    if meter_choice == "All Meters" and len(preds_df) > 10000:
        base_plot_df = (
            preds_df.groupby("timestamp", as_index=False)[
                ["actual_load_kw", "predicted_load_kw", "residual_kw", "absolute_error_kw"]
            ]
            .mean()
        )
        scope_note = "Cross-meter hourly mean across 15 meters"
    else:
        base_plot_df = preds_df
        scope_note = f"Single-meter hourly series ({meter_choice})"

    plot_df = apply_time_window_preset(base_plot_df, window_preset, timestamp_col="timestamp")
    render_section_header("Actual vs. Predicted Electricity Demand", f"Chart window: {window_preset}")
    st.plotly_chart(
        plot_forecast_actual_vs_predicted(
            plot_df,
            title=f"Actual vs. XGBoost Forecast ({meter_choice} | {split_choice} | {window_preset})",
        ),
        width="stretch",
        config=PLOTLY_MODEBAR_CONFIG,
    )
    render_chart_toolbar("Hourly (1h right-endpoint)", point_count=len(plot_df), scope_note=scope_note)

    res_fig, abs_fig = plot_residual_and_abs_error(plot_df)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(res_fig, width="stretch", config=PLOTLY_MODEBAR_CONFIG)
    with c2:
        st.plotly_chart(abs_fig, width="stretch", config=PLOTLY_MODEBAR_CONFIG)

    render_section_header("Error Diagnostics & Matching-Scope Baselines", "Evaluated on full selected observations")
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(plot_predicted_vs_actual_scatter(preds_df), width="stretch", config=PLOTLY_MODEBAR_CONFIG)
    with c4:
        base_m = data["baseline_metrics"]
        if base_m is not None:
            fair = base_m["fair_comparison_all_eligible"]
            labels = ["Persistence\n(lag_1h)", "Daily\n(lag_24h*)", "Weekly\n(lag_168h*)", "XGBoost"]
            vals = [
                float(fair["persistence_lag_1h"]["mae_kw"]),
                float(fair["daily_seasonal_lag_24h"]["mae_kw"]),
                float(fair["weekly_seasonal_lag_168h"]["mae_kw"]),
                float(m["mae_kw"]),
            ]
            st.plotly_chart(
                plot_baseline_comparison(
                    labels,
                    vals,
                    "MAE (kW)",
                    f"Matching-Scope Baseline MAE (n={m['total_observations']:,})",
                ),
                width="stretch",
                config=PLOTLY_MODEBAR_CONFIG,
            )
        else:
            st.plotly_chart(
                plot_residual_distribution(preds_df["residual_kw"], "Filtered Residual Distribution"),
                width="stretch",
                config=PLOTLY_MODEBAR_CONFIG,
            )

    if data["baseline_metrics"] is not None:
        st.plotly_chart(
            plot_residual_distribution(preds_df["residual_kw"], "Filtered Signed Residual Distribution (kW)"),
            width="stretch",
            config=PLOTLY_MODEBAR_CONFIG,
        )

    if len(data["meter_metrics"]) > 1:
        render_section_header("Meter-Wise Performance (Selected Scope)", "WAPE vs. unweighted MAPE")
        st.plotly_chart(
            plot_meter_comparison_bar(
                data["meter_metrics"],
                x_col="meter_id",
                y_col="wape_pct",
                title="Meter-Wise WAPE (%) on Selected Scope",
                y_title="WAPE (%)",
            ),
            width="stretch",
            config=PLOTLY_MODEBAR_CONFIG,
        )
        render_data_table(data["meter_metrics"])

    render_dataframe_download(
        preds_df.drop(columns=["lag_1h", "lag_24h", "lag_168h"], errors="ignore"),
        filename=f"forecast_predictions_{meter_choice}_{split_choice}.csv",
        label="Download Full Filtered Forecast Predictions CSV",
        key="dl_forecast_preds",
    )

    # Upgraded Historical Forecast Replay & Client-Side Sequence Playback
    render_section_header(
        "Historical Forecast Replay & Sequence Playback",
        "Client-side saved playback separated from fresh XGBoost causal inference",
    )
    replay_meter = meter_choice if meter_choice != "All Meters" else available_meters[3]
    meter_preds = preds_df.loc[preds_df["meter_id"] == replay_meter].sort_values("timestamp")
    meter_ts_options = meter_preds["timestamp"].tail(200).tolist()

    if not meter_preds.empty:
        tab_anim, tab_inf = st.tabs(
            [
                "1. Saved Prediction Sequence Playback (Client-Side Animated)",
                "2. Fresh XGBoost Model Inference Replay (Leakage-Safe)",
            ]
        )

        with tab_anim:
            st.info(
                "**Playback Disclosure:** Play, Pause, Restart, Speed, and Timeline Scrubber operate client-side over previously "
                "saved predictions (`forecast_predictions`). This does not execute fresh model inference or query PostgreSQL per frame."
            )
            p_ctrl1, p_ctrl2 = st.columns(2)
            with p_ctrl1:
                horizon_hours = st.radio(
                    "Sequence Horizon",
                    options=[48, 96, 168],
                    index=1,
                    horizontal=True,
                    key="playback_horizon_hours",
                    format_func=lambda h: f"Last {h} Hours",
                )
            with p_ctrl2:
                speed_label = st.radio(
                    "Playback Speed",
                    options=["0.5x", "1x", "2x"],
                    index=1,
                    horizontal=True,
                    key="playback_speed_label",
                )
            speed_mult = {"0.5x": 0.5, "1x": 1.0, "2x": 2.0}[speed_label]
            seq_df = meter_preds.tail(int(horizon_hours))
            st.plotly_chart(
                plot_historical_playback_sequence(seq_df, replay_meter, speed_multiplier=speed_mult),
                width="stretch",
                config=PLOTLY_MODEBAR_CONFIG,
            )

        with tab_inf:
            st.caption(
                f"Queries PostgreSQL strictly for `{replay_meter}` with `timestamp < target_ts` (168h causal lookback), "
                "recomputes all 34 predictors without current `load_kw`, and runs `models/xgboost_forecast.json`."
            )
            chosen_ts = st.selectbox(
                f"Select Historical Replay Timestamp for {replay_meter} (Latest 200 in Filter)",
                options=meter_ts_options,
                index=len(meter_ts_options) - 1,
                format_func=lambda ts: str(ts),
            )
            if st.button("Run Historical Forecast Replay", key="btn_replay", type="primary"):
                try:
                    with st.spinner("Executing causal 168h SQL lookback and XGBoost inference..."):
                        replay_res = run_historical_forecast_replay(replay_meter, chosen_ts)
                    render_kpi_row(
                        [
                            {"label": "Fresh XGBoost Prediction", "value": format_metric_value(replay_res["replay_predicted_kw"], 4, " kW"), "accent": "teal"},
                            {"label": "Saved DB Prediction", "value": format_metric_value(replay_res["saved_predicted_kw"], 4, " kW"), "accent": "blue"},
                            {"label": "Replay vs. Saved Diff", "value": format_metric_value(replay_res["replay_vs_saved_abs_diff_kw"], 6, " kW"), "accent": "success"},
                            {"label": "Retrospective Actual", "value": format_metric_value(replay_res["actual_load_kw_retrospective"], 4, " kW"), "accent": "violet"},
                        ]
                    )
                    st.caption(
                        f"best_iteration={replay_res['best_iteration_used']} • "
                        f"DB lookback={replay_res['db_ms']} ms • Model inference={replay_res['inference_ms']} ms"
                    )
                    with st.expander("Inspect Exact 34 Causal Input Features (Current Load Excluded)"):
                        render_data_table(replay_res["features_used"])
                except Exception as exc:
                    render_error_state("Replay failed", sanitize_error_message(exc))

    st.caption(
        f"Query timing — PostgreSQL execution: `{timing['db_execution_ms']} ms` | "
        f"Total service response: `{timing['total_response_ms']} ms`"
    )
