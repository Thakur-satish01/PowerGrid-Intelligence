"""Page 7: About & Documentation — Visual Architecture, Stack, Results & Scope."""

from __future__ import annotations

import streamlit as st

from dashboard.components import (
    render_dataset_disclaimer_banner,
    render_kpi_row,
    render_page_header,
    render_section_header,
    render_status_badge,
)
from dashboard.services import fetch_model_performance_artifacts, fetch_runtime_db_summary


def render() -> None:
    """Render clean, structured About & Documentation hub."""
    render_page_header(
        title="About PowerGrid Intelligence",
        subtitle="AI-Based Electricity Load Forecasting and Intelligent Anomaly Detection System",
        scope_label="Independent Final-Year B.Tech Mathematics & Computing Prototype — Delhi Technological University (DTU)",
        badges=[("Academic Prototype", "blue"), ("UCI Public Dataset", "teal"), ("DTU 2026", "violet")],
    )
    render_dataset_disclaimer_banner()

    # Hero Problem & Attribution Summary Cards
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
            <div class="pg-card pg-anim-enter" style="height:100%;">
              <div class="pg-page-eyebrow">Problem &amp; Approach</div>
              <h3 style="margin:0 0 8px 0;font-size:1.05rem;color:#F1F5F9;">Why Coupled Forecasting + Residual Validation?</h3>
              <p style="font-size:0.86rem;color:#94A3B8;line-height:1.55;margin:0;">
                Raw electricity demand varies dramatically across hours, weekdays, seasons, and customer scales, causing naive thresholding
                to generate high false-alarm volume. <strong>PowerGrid Intelligence</strong> forecasts expected 1-hour-ahead demand using a
                regularized <strong>XGBoost</strong> regressor and monitors signed residuals (<em>r<sub>t</sub> = y<sub>t</sub> − ŷ<sub>t</sub></em>)
                through a <strong>Two-Stage Anomaly Pipeline</strong> (Isolation Forest + per-meter Median/MAD Robust Z-score filtering).
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        badge_attr = render_status_badge("Not DTL Operational Data", tone="warning", icon="▲")
        st.markdown(
            f"""
            <div class="pg-card pg-anim-enter" style="height:100%;">
              <div class="pg-page-eyebrow">Dataset Source &amp; Integrity</div>
              <h3 style="margin:0 0 8px 0;font-size:1.05rem;color:#F1F5F9;">UCI ElectricityLoadDiagrams20112014 (ID: 321)</h3>
              <div style="margin-bottom:8px;">{badge_attr}</div>
              <p style="font-size:0.86rem;color:#94A3B8;line-height:1.55;margin:0;">
                Uses 15 public smart-meter customer series (<code>MT_001</code>–<code>MT_015</code>) recorded in Portuguese local time
                (WET/WEST, 2011–2014) aggregated over right-closed hourly intervals <code>(t−1h, t]</code>. These customer series do
                <strong>not</strong> represent Delhi Transco Limited (DTL) substations and were built independently outside historical internship work.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Visual End-to-End 6-Stage Architecture Flow
    db_meta = fetch_runtime_db_summary()
    pg_version_label = db_meta["version_short"]
    pg_storage_note = f", {db_meta['storage_pretty']}" if db_meta.get("storage_pretty") not in ("", "N/A") else ""
    render_section_header("End-to-End System Architecture", "Modular Python, ML, PostgreSQL & Streamlit pipeline")
    stages = [
        ("Stage 01", "Ingestion & Quality", "Selective float32 loading, pre-activation NULL masking, right-closed hourly aggregation, conservative DST flagging."),
        ("Stage 02", "Causal Features", "34 strict historical predictors: cyclical sin/cos time, 1–168h lags, shift(1) rolling mean/std/min/max."),
        ("Stage 03", "XGBoost Forecasting", "cfg_03_deep_d8_reg selected by Val MAE (4.6422 kW); Test MAE 4.5578 kW, WAPE 6.1462%, R² 0.9891."),
        ("Stage 04", "IF + Robust MAD", "Isolation Forest fitted Jan–Mar 2014; Stage-2 |Z| ≥ 4.0 calibrated Apr–Jun 2014 achieving 49.41% benchmark FAR."),
        ("Stage 05", pg_version_label, f"5 normalized tables (722,496 rows{pg_storage_note}), COPY + ON CONFLICT upserts, partial B-tree indexes, READ ONLY queries."),
        ("Stage 06", "Enterprise UI", "7-page dark command center with Plotly theme, bounded caching, historical sequence playback & live model replay."),
    ]
    nodes_html = "".join(
        f'<div class="pg-arch-node"><div class="pg-arch-step">{s}</div>'
        f'<div style="font-weight:600;color:#F1F5F9;font-size:0.9rem;margin-bottom:4px;">{t}</div>'
        f'<div style="font-size:0.78rem;color:#94A3B8;line-height:1.4;">{d}</div></div>'
        for s, t, d in stages
    )
    st.markdown(f'<div class="pg-arch-grid">{nodes_html}</div>', unsafe_allow_html=True)

    # Technology Stack Cards
    render_section_header("Technology Stack", "Verified runtime components")
    render_kpi_row(
        [
            {"label": "Forecasting Engine", "value": "XGBoost", "subtext": "Gradient boosted trees (hist)", "accent": "teal"},
            {"label": "Anomaly Detector", "value": "Isolation Forest + MAD", "subtext": "Scikit-learn + Robust Z-score", "accent": "danger"},
            {"label": "Relational Store", "value": pg_version_label, "subtext": f"{db_meta['env_label']} • SQLAlchemy 2 + Psycopg 3", "accent": "blue"},
            {"label": "Interactive Frontend", "value": "Streamlit + Plotly", "subtext": "Responsive dark enterprise theme", "accent": "violet"},
        ]
    )

    # Dynamic Summary of Key Measured Results (never hardcoded if artifacts present)
    render_section_header("Measured Experimental Snapshot", "Retrieved dynamically from saved evaluation artifacts")
    try:
        art = fetch_model_performance_artifacts()
        fm_test = art["forecast_metrics"]["test_metrics"]
        am_final = art["anomaly_metrics"]["final_benchmark_results"]
        am_opt = am_final["optimized_two_stage"]
        render_kpi_row(
            [
                {"label": "Held-Out Test MAE", "value": f"{fm_test['mae_kw']:.4f} kW", "subtext": "vs 8.0707 kW persistence", "accent": "teal"},
                {"label": "Held-Out Test WAPE", "value": f"{fm_test['wape_pct']:.4f}%", "subtext": f"MAPE (y>0): {fm_test['mape_pct']:.4f}%", "accent": "blue"},
                {"label": "Held-Out Test R²", "value": f"{fm_test['r2']:.4f}", "subtext": "65,865 test predictions", "accent": "violet"},
                {"label": "Benchmark FAR", "value": f"{am_final['false_alarm_reduction_pct']:.2f}%", "subtext": f"Prec {am_opt['precision']*100:.2f}% • Rec {am_opt['recall']*100:.2f}%", "accent": "success"},
            ]
        )
    except Exception:
        st.caption("Evaluation JSON artifacts unavailable in current working directory.")

    with st.expander("Mathematical Methodology Summary"):
        st.markdown(
            """
- **Residual Target:** $r_t = y_t - \\hat{y}_t$ where $\\hat{y}_t = \\max(0, f_{\\text{XGB}}(x_{<t}))$ uses strictly causal lags (`1..168h`), trailing `shift(1)` rolling windows, and cyclical time encodings.
- **Robust Statistical Gate (Stage 2):** $Z_t = 0.6745 \\cdot (r_t - \\text{median}_m) / \\max(\\text{MAD}_m, \\epsilon_m)$ computed strictly from the `Jan–Mar 2014` fitting window. Candidate alerts ($s_t \\ge s_{0.97}$) are validated only when $|Z_t| \\ge 4.0$.
- **Coverage-Aware Energy:** Because hourly intervals span $1.0\\text{ h}$, observed energy equals $\\sum_{t \\in \\text{valid}} \\text{load\\_kw}_t \\times 1.0\\text{ kWh}$ while reporting valid slot coverage explicitly.
            """
        )

    with st.expander("Honest Project Limitations"):
        st.markdown(
            """
1. **Unlabelled Real Data:** UCI smart meter series contain no theft or fault ground-truth labels; the `1,565` validated alerts on original data are unverified statistical outliers.
2. **Post-Evaluation Revised Criteria vs. Original Inception Targets:** Using revised demonstration criteria (`MAPE <= 11%`, `Precision >= 25%`, `FAR >= 35%`, `Recall Loss <= 6.00 pp`), all four checks pass on held-out test (`10.5069%`, `27.53%`, `49.4118%`, `5.46 pp`). Original inception targets (`MAPE <= 6.2%`, `Precision >= 89%`, `Recall Loss <= 5.00 pp`) remain unachieved on unweighted/low-base-rate pools and are retained for transparent historical comparison.
3. **One-Hour-Ahead Horizon:** Model assumes `lag_1h` is available prior to prediction; multi-day recursive forecasting was not evaluated.
4. **Local Database Security Posture:** Check Database Analytics for live SCRAM password enforcement, least-privilege `powergrid_reader` verification, and TLS status prior to any hosted deployment.
            """
        )

    render_section_header("Local Reproduction Commands", "Run pipeline & launch enterprise dashboard")
    st.code(
        "\n".join(
            [
                "cd PowerGrid-Intelligence && source .venv/bin/activate",
                "python -m src.inspect_data --file data/raw/LD2011_2014.txt --num-meters 15",
                "python -m src.preprocessing && python -m src.eda && python -m src.feature_engineering",
                "python -m src.forecasting && python -m src.optimization",
                "python -m src.database_ingestion && python -m src.database_queries",
                "pytest -v",
                "streamlit run app.py --server.address 127.0.0.1 --server.port 8501",
            ]
        ),
        language="bash",
    )
