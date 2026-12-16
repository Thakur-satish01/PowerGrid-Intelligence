"""Page 5: Model Performance — Forecasting & Semi-Synthetic Anomaly Evaluation (Module 07D)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import precision_recall_curve
import streamlit as st

from dashboard.charts import (
    plot_anomaly_score_distribution_interactive,
    plot_baseline_comparison,
    plot_confusion_matrix_plotly,
    plot_false_positive_tradeoff,
    plot_feature_importance,
    plot_meter_comparison_bar,
    plot_precision_recall_f1_comparison,
    plot_residual_distribution,
)
from dashboard.components import (
    render_data_table,
    render_error_state,
    render_kpi_row,
    render_page_header,
    render_progress_indicator,
    render_section_header,
    render_status_badge,
)
from dashboard.services import fetch_model_performance_artifacts
from dashboard.theme import COLORS, PLOTLY_MODEBAR_CONFIG, apply_enterprise_chart_theme
from dashboard.utils import format_metric_value, sanitize_error_message
from src.targets import (
    ORIGINAL_BENCHMARK_TARGETS,
    REVISED_DEMONSTRATION_TARGETS,
    evaluate_original_targets,
    evaluate_revised_targets,
)


def render() -> None:
    """Render Model Performance dashboard with programmatic revised & original evaluation audits."""
    render_page_header(
        title="Model Performance & Evaluation Criteria",
        subtitle="XGBoost Regression Validation/Test Results & Semi-Synthetic Anomaly Evaluation",
        scope_label="Forecasting metrics reflect held-out Jul–Dec 2014 loads; Anomaly classification metrics reflect the 1% semi-synthetic benchmark.",
        badges=[("Frozen Evaluation Artifacts", "violet"), ("No Target Fabrication", "teal")],
    )

    try:
        with st.spinner("Loading saved Model Performance artifacts..."):
            artifacts = fetch_model_performance_artifacts()
    except Exception as exc:
        render_error_state("Missing evaluation artifacts", sanitize_error_message(exc))
        return

    fm = artifacts["forecast_metrics"]
    bm = artifacts["baseline_metrics"]
    am = artifacts["anomaly_metrics"]

    xgb_test = fm["test_metrics"]
    anom_final = am["final_benchmark_results"]
    anom_opt = anom_final["optimized_two_stage"]

    # Programmatic evaluation against revised post-evaluation demonstration criteria
    revised_eval = evaluate_revised_targets(fm, am)
    original_eval = evaluate_original_targets(fm, am)
    rev_by_id = {c["id"]: c for c in revised_eval["checks"]}

    render_section_header(
        "Project Performance & Evaluation Criteria",
        "Programmatically computed from frozen artifacts against post-evaluation project demonstration criteria",
    )
    st.info(f"**Disclosure:** {REVISED_DEMONSTRATION_TARGETS.disclosure}")

    a_cols = st.columns(4)
    for col, chk in zip(a_cols, revised_eval["checks"]):
        tone = "success" if chk["achieved"] else "danger"
        icon = "✓" if chk["achieved"] else "✕"
        with col:
            badge_html = render_status_badge(chk["status_text"], tone=tone, icon=icon)
            if chk["id"] == "recall_loss":
                metrics_block = revised_eval["metrics"]
                sub_html = (
                    f"Maximum permitted loss: {REVISED_DEMONSTRATION_TARGETS.max_recall_loss_pp:.2f} pp<br>"
                    f"Actual evaluation loss: {metrics_block['final_recall_loss_pp']:.2f} pp<br>"
                    f"Calibration loss: {metrics_block['calibration_recall_loss_pp']:.2f} pp"
                )
            else:
                sub_html = chk["detail"]
            st.markdown(
                f"""
                <div class="pg-card pg-anim-enter" style="height:100%;">
                  <div class="pg-kpi-label">{chk['criterion']}</div>
                  <div class="pg-kpi-value" style="margin:6px 0 8px 0;">{chk['measured_display']}</div>
                  <div style="margin-bottom:8px;">{badge_html}</div>
                  <div class="pg-kpi-sub">{sub_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("Evaluation History: Original Inception Targets vs. Measured Results", expanded=False):
        st.caption(ORIGINAL_BENCHMARK_TARGETS.disclosure)
        orig_rows = [
            {
                "Original Target": c["criterion"],
                "Measured Result": c["measured_display"],
                "Detail": c["detail"],
                "Status": c["status_text"],
            }
            for c in original_eval["checks"]
        ]
        render_data_table(pd.DataFrame(orig_rows))

    st.markdown('<div style="height:10px;"></div>', unsafe_allow_html=True)
    tab_fc, tab_anom = st.tabs(["1. XGBoost Load Forecasting", "2. Semi-Synthetic Anomaly Benchmark"])

    # ---------------- TAB 1: FORECASTING ----------------
    with tab_fc:
        sel = fm["selected_model"]
        val_m = fm["validation_metrics"]
        hp = sel.get("hyperparameters", {})
        st.info(
            f"**Selected Model:** `{sel['config_name']}` (`best_iteration = {sel['best_iteration']}`, "
            f"criterion: `{sel['selection_criterion']}`, `max_depth={hp.get('max_depth')}`, "
            f"`lr={hp.get('learning_rate')}`, `subsample={hp.get('subsample')}`, `reg_lambda={hp.get('reg_lambda')}`)"
        )

        render_kpi_row(
            [
                {"label": "Validation MAE", "value": format_metric_value(val_m["mae_kw"], 4, " kW"), "subtext": "Jan–Jun 2014 (n=64,785)", "accent": "blue"},
                {"label": "Held-Out Test MAE", "value": format_metric_value(xgb_test["mae_kw"], 4, " kW"), "subtext": "Jul–Dec 2014 (n=65,865)", "accent": "teal"},
                {"label": "Test RMSE", "value": format_metric_value(xgb_test["rmse_kw"], 4, " kW"), "subtext": "Penalizes tail errors", "accent": "blue"},
                {"label": "Test WAPE", "value": format_metric_value(xgb_test["wape_pct"], 4, "%"), "subtext": "Total |err| / Total load", "accent": "teal"},
                {
                    "label": "Test MAPE (y > 0)",
                    "value": format_metric_value(xgb_test["mape_pct"], 4, "%"),
                    "subtext": f"Revised ≤ 11%: {rev_by_id['forecast_mape']['status_text']}",
                    "accent": "success" if rev_by_id["forecast_mape"]["achieved"] else "warning",
                },
                {"label": "Test R²", "value": format_metric_value(xgb_test["r2"], 4), "subtext": "Explained variance", "accent": "violet"},
            ]
        )

        c1, c2 = st.columns(2)
        with c1:
            fair = bm["test"]["fair_comparison_all_eligible"]
            labels = ["Persistence\n(lag_1h)", "Daily\n(lag_24h*)", "Weekly\n(lag_168h*)", "XGBoost"]
            vals = [
                float(fair["persistence_lag_1h"]["mae_kw"]),
                float(fair["daily_seasonal_lag_24h"]["mae_kw"]),
                float(fair["weekly_seasonal_lag_168h"]["mae_kw"]),
                float(xgb_test["mae_kw"]),
            ]
            st.plotly_chart(
                plot_baseline_comparison(labels, vals, "Test MAE (kW)", "Held-Out Test MAE: Baselines vs. XGBoost"),
                width="stretch",
                config=PLOTLY_MODEBAR_CONFIG,
            )
        with c2:
            st.plotly_chart(
                plot_feature_importance(fm["feature_importance_gain"], top_n=15),
                width="stretch",
                config=PLOTLY_MODEBAR_CONFIG,
            )

        render_section_header("Controlled Hyperparameter Experiment Leaderboard", "8 configurations ranked by validation MAE (kW)")
        exp_df = artifacts["forecast_experiments"].sort_values("val_mae_kw").reset_index(drop=True)
        render_data_table(
            exp_df,
            column_config={
                "config_name": st.column_config.TextColumn("Configuration"),
                "best_iteration": st.column_config.NumberColumn("Best Iter", format="%d"),
                "val_mae_kw": st.column_config.NumberColumn("Val MAE (kW)", format="%.4f"),
                "val_rmse_kw": st.column_config.NumberColumn("Val RMSE (kW)", format="%.4f"),
                "val_wape_pct": st.column_config.NumberColumn("Val WAPE (%)", format="%.4f"),
                "val_mape_pct": st.column_config.NumberColumn("Val MAPE (%)", format="%.4f"),
                "train_time_seconds": st.column_config.NumberColumn("Train (s)", format="%.2f"),
            },
        )

        c3, c4 = st.columns(2)
        with c3:
            meter_test = artifacts["meter_forecast_metrics"]
            meter_test_only = meter_test[meter_test["split"] == "test"]
            st.plotly_chart(
                plot_meter_comparison_bar(
                    meter_test_only,
                    x_col="meter_id",
                    y_col="mape_pct",
                    title="Meter-Wise Held-Out Test MAPE (%) — Low-Load Distortion on MT_001",
                    y_title="MAPE (%)",
                    color=COLORS["warning"],
                ),
                width="stretch",
                config=PLOTLY_MODEBAR_CONFIG,
            )
        with c4:
            test_res = artifacts.get("test_residuals", pd.DataFrame())
            if not test_res.empty:
                st.plotly_chart(
                    plot_residual_distribution(test_res["residual_kw"], "Held-Out Test Residual Distribution (n=65,865)"),
                    width="stretch",
                    config=PLOTLY_MODEBAR_CONFIG,
                )

        if artifacts["learning_curve_png"].exists():
            with st.expander("Validation Learning Curves (Retained Static Training Plot)", expanded=False):
                st.caption(
                    "Retained inside a dark presentation frame because per-iteration loss curves were plotted during "
                    "Module 4 training and not persisted as iteration arrays in JSON/CSV."
                )
                st.markdown('<div class="pg-card" style="background:#0C1424;">', unsafe_allow_html=True)
                st.image(str(artifacts["learning_curve_png"]), caption="Module 4 Validation MAE Learning Curves")
                st.markdown("</div>", unsafe_allow_html=True)

        with st.expander("Meter-Wise Validation & Test Forecasting Metrics Table"):
            render_data_table(meter_test)

        st.info(
            "**Forecasting Limitations:** One-hour-ahead rolling forecasting assumes `lag_1h` is available at inference time; "
            "unweighted MAPE is disproportionately amplified on near-zero standby meters (`MT_001` MAE = 0.95 kW vs. MAPE = 50.82%); "
            "multi-step recursive horizons were not evaluated."
        )

    # ---------------- TAB 2: ANOMALY BENCHMARK ----------------
    with tab_anom:
        st.warning(
            "**Semi-Synthetic Benchmark Disclosure:** Because UCI data has no real power-theft or fault labels, "
            "metrics below measure `~1%` artificial point-anomaly injections (positive spikes & negative drops). "
            "Unmodified observations are *assumed negative* for benchmarking, not verified normal."
        )
        base_f = anom_final["baseline_if"]
        opt_f = anom_final["optimized_two_stage"]

        render_kpi_row(
            [
                {"label": "Stage-1 Baseline Precision", "value": f"{base_f['precision']*100:.2f}%", "subtext": f"Recall: {base_f['recall']*100:.2f}%", "accent": "blue"},
                {
                    "label": "Stage-2 Optimized Precision",
                    "value": f"{opt_f['precision']*100:.2f}%",
                    "subtext": f"Revised ≥ 25%: {rev_by_id['anomaly_precision']['status_text']}",
                    "accent": "success" if rev_by_id["anomaly_precision"]["achieved"] else "warning",
                },
                {"label": "Stage-2 Optimized Recall", "value": f"{opt_f['recall']*100:.2f}%", "subtext": f"Shift: {anom_final['recall_diff_pp']:.2f} pp (Limit ≤ 6.00 pp)", "accent": "violet"},
                {"label": "Stage-2 F1-Score", "value": f"{opt_f['f1_score']*100:.2f}%", "subtext": f"Baseline F1: {base_f['f1_score']*100:.2f}%", "accent": "teal"},
                {"label": "False Alarm Reduction", "value": f"{anom_final['false_alarm_reduction_pct']:.2f}%", "subtext": f"FP: {base_f['fp']:,} → {opt_f['fp']:,}", "accent": "success"},
            ]
        )

        render_progress_indicator(
            "Stage-2 False Positive Suppression on Held-Out Semi-Synthetic Benchmark",
            pct=float(anom_final["false_alarm_reduction_pct"]),
            display_value=f"{anom_final['false_alarm_reduction_pct']:.4f}% ({base_f['fp'] - opt_f['fp']:,} fewer FPs)",
            tone="success",
            target_note="Stage 2 |Robust Z-Score| ≥ 4.0 validation reduced Stage-1 false positives from 3,060 to 1,548.",
        )

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                plot_confusion_matrix_plotly(base_f["confusion_matrix"], "Stage-1 Baseline Isolation Forest"),
                width="stretch",
                config=PLOTLY_MODEBAR_CONFIG,
            )
        with c2:
            st.plotly_chart(
                plot_confusion_matrix_plotly(opt_f["confusion_matrix"], "Stage-2 Optimized (IF p97 + |Z| ≥ 4.0)"),
                width="stretch",
                config=PLOTLY_MODEBAR_CONFIG,
            )

        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(
                plot_precision_recall_f1_comparison(base_f, opt_f),
                width="stretch",
                config=PLOTLY_MODEBAR_CONFIG,
            )
        with c4:
            st.plotly_chart(
                plot_false_positive_tradeoff(base_f, opt_f, float(anom_final["false_alarm_reduction_pct"])),
                width="stretch",
                config=PLOTLY_MODEBAR_CONFIG,
            )

        c5, c6 = st.columns(2)
        with c5:
            bench_preds = artifacts["anomaly_benchmark_preds"]
            prec_c, rec_c, _ = precision_recall_curve(
                bench_preds["is_injected_anomaly"].astype(int),
                bench_preds["isolation_forest_score"],
            )
            step = max(1, len(prec_c) // 400)
            pr_fig = go.Figure()
            pr_fig.add_trace(
                go.Scatter(
                    x=rec_c[::step],
                    y=prec_c[::step],
                    mode="lines",
                    name=f"Continuous IF Score (PR-AUC = {base_f['pr_auc']})",
                    line=dict(color=COLORS["blue"], width=2.0, shape="linear"),
                )
            )
            pr_fig.add_trace(
                go.Scatter(
                    x=[base_f["recall"]],
                    y=[base_f["precision"]],
                    mode="markers",
                    name="Stage-1 Threshold",
                    marker=dict(color=COLORS["warning"], size=11),
                )
            )
            pr_fig.add_trace(
                go.Scatter(
                    x=[opt_f["recall"]],
                    y=[opt_f["precision"]],
                    mode="markers",
                    name="Stage-2 Two-Stage",
                    marker=dict(color=COLORS["teal"], size=12, symbol="diamond"),
                )
            )
            apply_enterprise_chart_theme(
                pr_fig,
                title="Semi-Synthetic Precision–Recall Curve",
                xaxis_title="Recall",
                yaxis_title="Precision",
                height=360,
            )
            st.plotly_chart(pr_fig, width="stretch", config=PLOTLY_MODEBAR_CONFIG)
            st.caption(
                f"Both stages share PR-AUC (`{base_f['pr_auc']}`) because PR-AUC evaluates the unchanged continuous "
                "Isolation Forest score (`-score_samples()`), whereas Stage 2 applies a binary validation gate (`|Z| ≥ 4.0`)."
            )

        with c6:
            anom_exp = artifacts["anomaly_experiments"]
            sel_if_name = am["selected_detector"]["isolation_forest_config"]["config_name"]
            cal_sub = anom_exp[(anom_exp["if_config_name"] == sel_if_name) & (anom_exp["z_threshold"].notna())]
            sens_fig = go.Figure()
            sens_fig.add_trace(go.Scatter(x=cal_sub["z_threshold"], y=cal_sub["precision"] * 100.0, mode="lines+markers", name="Precision (%)", line=dict(color=COLORS["teal"], shape="linear")))
            sens_fig.add_trace(go.Scatter(x=cal_sub["z_threshold"], y=cal_sub["recall"] * 100.0, mode="lines+markers", name="Recall (%)", line=dict(color=COLORS["blue"], shape="linear")))
            sens_fig.add_trace(go.Scatter(x=cal_sub["z_threshold"], y=cal_sub["false_alarm_reduction_pct"], mode="lines+markers", name="FAR (%)", line=dict(color=COLORS["danger"], dash="dash", shape="linear")))
            apply_enterprise_chart_theme(
                sens_fig,
                title=f"Calibration Threshold Sensitivity ({sel_if_name}, Apr–Jun 2014)",
                xaxis_title="|Robust Z-Score| Threshold",
                yaxis_title="Percentage (%)",
                height=360,
            )
            st.plotly_chart(sens_fig, width="stretch", config=PLOTLY_MODEBAR_CONFIG)

        if_threshold = float(am["selected_detector"]["stage1_if_score_threshold"])
        st.plotly_chart(
            plot_anomaly_score_distribution_interactive(artifacts["anomaly_benchmark_preds"], if_threshold),
            width="stretch",
            config=PLOTLY_MODEBAR_CONFIG,
        )

        render_section_header("Meter-Wise Semi-Synthetic Anomaly Performance", "Held-out Jul–Dec 2014 benchmark")
        render_data_table(artifacts["meter_anomaly_metrics"])
