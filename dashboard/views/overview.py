"""Page 1: Executive Overview — Enterprise Operations Command Center (Module 07D)."""

from __future__ import annotations

import streamlit as st

from dashboard.charts import (
    plot_baseline_comparison,
    plot_hourly_profile,
    plot_monthly_trends,
)
from dashboard.components import (
    render_chart_toolbar,
    render_compact_alert_card,
    render_composition_doughnut,
    render_data_quality_ring,
    render_data_table,
    render_error_state,
    render_kpi_row,
    render_page_header,
    render_progress_indicator,
    render_section_header,
)
from dashboard.services import fetch_overview_snapshot
from dashboard.theme import COLORS, PLOTLY_MODEBAR_CONFIG
from dashboard.utils import (
    build_alert_composition_items,
    format_metric_value,
    sanitize_error_message,
)
from src.targets import (
    REVISED_DEMONSTRATION_TARGETS,
    evaluate_revised_targets,
)


def render() -> None:
    """Render Executive Overview command center from live PostgreSQL snapshot."""
    render_page_header(
        title="Executive Overview",
        subtitle="System-Wide Operational Telemetry, Demand Profile, and Frozen ML Benchmarks",
        scope_label="Full PostgreSQL archive snapshot (2011–2014)",
        badges=[
            ("15 Customer Meters", "teal"),
            ("Frozen ML Snapshot", "violet"),
        ],
    )

    try:
        with st.spinner("Loading PostgreSQL operational snapshot..."):
            snapshot, timing = fetch_overview_snapshot()
    except Exception as exc:
        render_error_state("Failed to load Executive Overview from PostgreSQL", sanitize_error_message(exc))
        return

    summary = snapshot["summary"]
    alert_sum = snapshot["alert_summary"]
    quality = snapshot["quality_breakdown"]
    metrics_by_id = snapshot["metrics_by_id"]

    xgb_test = metrics_by_id.get("xgboost_test", {})
    anom_final = metrics_by_id.get("anomaly_benchmark_final", {})
    anom_cal = metrics_by_id.get("anomaly_benchmark_calibration", {})

    # Programmatic evaluation against centralized post-evaluation demonstration targets
    has_eval_records = bool(xgb_test and anom_final)
    if has_eval_records:
        # Adapt snapshot DB metric documents to evaluator expected shape
        fc_doc = {"test_metrics": xgb_test}
        am_doc = {
            "final_benchmark_results": anom_final,
            "calibration_benchmark_results": anom_cal if anom_cal else anom_final,
        }
        revised_eval = evaluate_revised_targets(fc_doc, am_doc)
        checks_by_id = {c["id"]: c for c in revised_eval["checks"]}
        mape_check = checks_by_id["forecast_mape"]
        prec_check = checks_by_id["anomaly_precision"]
        far_check = checks_by_id["false_alarm_reduction"]
        mape_delta_text = (
            f"Revised Target ≤ {int(REVISED_DEMONSTRATION_TARGETS.forecasting_mape_max_pct)}%: Achieved"
            if mape_check["achieved"]
            else f"Revised Target ≤ {int(REVISED_DEMONSTRATION_TARGETS.forecasting_mape_max_pct)}%: Not Achieved"
        )
        mape_delta_tone = "success" if mape_check["achieved"] else "warning"
        mape_accent = "success" if mape_check["achieved"] else "warning"
    else:
        checks_by_id = {}
        mape_check = None
        prec_check = None
        far_check = None
        mape_delta_text = "Evaluation artifact unavailable"
        mape_delta_tone = "neutral"
        mape_accent = "blue"

    anom_opt = anom_final.get("optimized_two_stage", {})
    opt_prec_pct = (anom_opt.get("precision") or 0.0) * 100.0 if anom_opt.get("precision") is not None else None
    opt_rec_pct = (anom_opt.get("recall") or 0.0) * 100.0 if anom_opt.get("recall") is not None else None
    far_pct = anom_final.get("false_alarm_reduction_pct")

    render_kpi_row(
        [
            {
                "label": "Registered Meters",
                "value": format_metric_value(summary["total_meters"], 0),
                "subtext": "UCI MT_001–MT_015",
                "accent": "teal",
            },
            {
                "label": "Valid Hourly Targets",
                "value": format_metric_value(summary["valid_hourly_observations"], 0),
                "subtext": f"Of {int(summary['hourly_energy_rows']):,} grid slots",
                "accent": "blue",
            },
            {
                "label": "XGBoost Test WAPE",
                "value": format_metric_value(xgb_test.get("wape_pct"), 4, "%"),
                "delta": f"MAE {format_metric_value(xgb_test.get('mae_kw'), 4, ' kW')} • R² {format_metric_value(xgb_test.get('r2'), 4)}",
                "delta_tone": "teal",
                "subtext": f"Jul–Dec 2014 (n={int(xgb_test.get('total_observations', 0)):,})",
                "accent": "teal",
            },
            {
                "label": "XGBoost Test MAPE (y > 0)",
                "value": format_metric_value(xgb_test.get("mape_pct"), 4, "%"),
                "delta": mape_delta_text,
                "delta_tone": mape_delta_tone,
                "subtext": f"Pos. actuals only (n={int(xgb_test.get('mape_evaluated_count', 0)):,})",
                "accent": mape_accent,
            },
            {
                "label": "Benchmark FAR (Stage-2)",
                "value": format_metric_value(far_pct, 2, "%"),
                "delta": f"Prec {format_metric_value(opt_prec_pct, 2, '%')} • Rec {format_metric_value(opt_rec_pct, 2, '%')} (1% inject)",
                "delta_tone": "success" if (far_check and far_check["achieved"]) else "violet",
                "subtext": "Semi-synthetic eval (n=65,865)",
                "accent": "violet",
            },
        ]
    )

    with st.expander("Secondary Snapshot Telemetry & Revised Target Progress", expanded=False):
        st.caption(REVISED_DEMONSTRATION_TARGETS.disclosure)
        render_kpi_row(
            [
                {"label": "Forecast Predictions Stored", "value": format_metric_value(summary["forecast_prediction_rows"], 0), "accent": "blue"},
                {"label": "Monitored Rows (Jul–Dec 2014)", "value": format_metric_value(summary["anomaly_monitoring_rows"], 0), "accent": "blue"},
                {"label": "Stage-1 Candidates (Unverified)", "value": format_metric_value(alert_sum["candidate_alerts"], 0), "subtext": "Original data IF ≥ p97", "accent": "warning"},
                {"label": "Stage-2 Retained (Unverified)", "value": format_metric_value(alert_sum["validated_alerts"], 0), "subtext": "|Robust Z| ≥ 4.0 validated", "accent": "danger"},
                {
                    "label": f"{snapshot.get('server_version_short', 'PostgreSQL')} Storage",
                    "value": str(summary["database_size_pretty"]),
                    "subtext": (
                        "Hosted Neon Cloud footprint"
                        if snapshot.get("deployment_mode") == "hosted"
                        else "Local DB footprint"
                    ),
                    "accent": "violet",
                },
            ]
        )
        p1, p2 = st.columns(2)
        with p1:
            far_status = far_check["status_text"].title() if far_check else "Pending"
            render_progress_indicator(
                f"Semi-Synthetic False Alarm Reduction (Revised Target ≥ {int(REVISED_DEMONSTRATION_TARGETS.anomaly_far_min_pct)}%)",
                pct=float(far_pct or 0.0),
                display_value=f"{format_metric_value(far_pct, 2, '%')} ({far_status})",
                tone="success" if (far_check and far_check["achieved"]) else "warning",
                target_note="False positives reduced from 3,060 to 1,548 across 65,865 Jul–Dec 2014 benchmark observations.",
            )
        with p2:
            prec_status = prec_check["status_text"].title() if prec_check else "Pending"
            render_progress_indicator(
                f"Semi-Synthetic Anomaly Precision (Revised Target ≥ {int(REVISED_DEMONSTRATION_TARGETS.anomaly_precision_min_pct)}%)",
                pct=float(opt_prec_pct or 0.0),
                display_value=f"{format_metric_value(opt_prec_pct, 2, '%')} ({prec_status})",
                tone="success" if (prec_check and prec_check["achieved"]) else "warning",
                target_note="Evaluated at 1% injected anomaly prevalence (original inception target ≥ 89% remains unachieved).",
            )

    render_section_header("Demand Profile & Grid Completeness", "Full valid historical observations (2012–2014)")
    c1, c2 = st.columns([1.45, 1.0])
    with c1:
        st.plotly_chart(
            plot_hourly_profile(
                snapshot["hourly_profile"],
                "24-Hour System Mean Demand Profile (All Valid Observations)",
            ),
            width="stretch",
            config=PLOTLY_MODEBAR_CONFIG,
        )
        render_chart_toolbar("24 hourly buckets", len(snapshot["hourly_profile"]), "Live PostgreSQL aggregation")
        st.plotly_chart(
            plot_monthly_trends(snapshot["monthly_trends"], "Monthly Mean Consumption (2012–2014)"),
            width="stretch",
            config=PLOTLY_MODEBAR_CONFIG,
        )
    with c2:
        render_data_quality_ring(
            valid_count=int(quality["valid_rows"]),
            total_count=int(quality["total_rows"]),
            label="Hourly Grid Valid Target Rate",
        )
        quality_items = [
            ("Valid Forecasting Targets", int(quality["valid_rows"]), COLORS["teal"]),
            ("Pre-Activation Slots (NULL)", int(quality["pre_activation_rows"]), COLORS["text_muted"]),
            ("Portuguese DST Transitions Excluded", int(quality["active_dst_rows"]), COLORS["danger"]),
            ("Incomplete Quarter-Hours (<4)", int(quality["active_incomplete_rows"]), COLORS["warning"]),
        ]
        render_composition_doughnut(
            title="Hourly Grid Record Classification",
            subtitle="Complete 15-meter hourly timeline (2011–2014)",
            items=quality_items,
            center_label="Total Grid Slots",
            chart_key="overview_grid_quality",
            badge_text="SQL Verified",
            badge_tone="teal",
            height=210,
        )

    render_section_header("Forecasting Gain & Alert Pool Composition", "Held-out Jul–Dec 2014 scope")
    c3, c4 = st.columns([1.2, 1.0])
    with c3:
        base_test = metrics_by_id.get("baselines_test", {}).get("fair_comparison_all_eligible", {})
        if base_test and xgb_test:
            labels = ["Persistence\n(lag_1h)", "Daily\n(lag_24h*)", "Weekly\n(lag_168h*)", "XGBoost\n(Selected)"]
            vals = [
                float(base_test["persistence_lag_1h"]["mae_kw"]),
                float(base_test["daily_seasonal_lag_24h"]["mae_kw"]),
                float(base_test["weekly_seasonal_lag_168h"]["mae_kw"]),
                float(xgb_test["mae_kw"]),
            ]
            st.plotly_chart(
                plot_baseline_comparison(
                    labels,
                    vals,
                    "Test MAE (kW)",
                    f"Held-Out Test MAE: Baselines vs. XGBoost (n={int(xgb_test['total_observations']):,})",
                ),
                width="stretch",
                config=PLOTLY_MODEBAR_CONFIG,
            )
    with c4:
        alert_items = build_alert_composition_items(
            filtered_candidate_count=int(alert_sum["candidate_only"]),
            high_severity_count=int(alert_sum["high_severity"]),
            medium_severity_count=int(alert_sum["medium_severity"]),
        )
        render_composition_doughnut(
            title="Stage-1 Alert Pool Composition (Unverified)",
            subtitle="Full Jul–Dec 2014 monitoring scope • Original unlabelled data",
            items=alert_items,
            center_label="Stage-1 Candidates",
            chart_key="overview_alert_pool",
            badge_text=f"{int(alert_sum['validated_alerts']):,} Retained Stage 2",
            badge_tone="warning",
            height=220,
        )

    render_section_header("Latest Unverified Historical Alerts & Customer Meter Directory", "Requires human review — not confirmed faults")
    c5, c6 = st.columns([1.05, 1.0])
    with c5:
        recent_alerts = snapshot.get("recent_alerts")
        if recent_alerts is not None and not recent_alerts.empty:
            for _, row in recent_alerts.head(4).iterrows():
                render_compact_alert_card(
                    meter_id=str(row["meter_id"]),
                    timestamp=str(row["timestamp"]),
                    severity=str(row["severity"]),
                    z_score=float(row["robust_z_score"]),
                    if_score=float(row["isolation_forest_score"]),
                    observed_kw=float(row["observed_load_kw"]),
                    predicted_kw=float(row["predicted_load_kw"]),
                    reason=str(row["suggested_review_reason"]),
                )
    with c6:
        meter_summary = snapshot.get("meter_summary")
        if meter_summary is not None and not meter_summary.empty:
            display_df = meter_summary[["meter_id", "valid_hours", "avg_load_kw", "min_load_kw", "max_load_kw"]].copy()
            render_data_table(
                display_df,
                height=440,
                column_config={
                    "meter_id": st.column_config.TextColumn("Meter"),
                    "valid_hours": st.column_config.NumberColumn("Valid Hrs", format="%d"),
                    "avg_load_kw": st.column_config.NumberColumn("Mean (kW)", format="%.2f"),
                    "min_load_kw": st.column_config.NumberColumn("Min (kW)", format="%.2f"),
                    "max_load_kw": st.column_config.NumberColumn("Max (kW)", format="%.2f"),
                },
            )

    st.caption(
        f"Query timing — PostgreSQL execution: `{timing['db_execution_ms']} ms` | "
        f"Total service response: `{timing['total_response_ms']} ms`"
    )
