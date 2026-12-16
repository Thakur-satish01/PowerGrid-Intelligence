"""Unit tests for enterprise theme, Plotly chart suite, UI security, and filters."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dashboard.charts import (
    plot_alert_detection_funnel,
    plot_anomaly_score_distribution_interactive,
    plot_data_quality_donut,
    plot_db_benchmark_timings,
    plot_db_storage_composition,
    plot_false_positive_tradeoff,
    plot_historical_playback_sequence,
    plot_hour_weekday_heatmap,
    plot_load_time_series,
    plot_precision_recall_f1_comparison,
    plot_residual_distribution,
    plot_severity_distribution,
)
from dashboard.components import render_status_badge
from dashboard.theme import (
    COLORS,
    apply_enterprise_chart_theme,
    load_brand_mark_svg,
    load_stylesheet,
)
from dashboard.utils import (
    apply_time_window_preset,
    build_alert_composition_items,
    build_composition_breakdown,
    filter_alerts_by_search,
    parse_pg_size_to_mb,
)


def test_design_system_tokens_css_and_brand_mark() -> None:
    """Module 07C design tokens, CSS with reduced-motion + dark Plotly buttons, and SVG mark load cleanly."""
    assert COLORS["bg_app"] == "#0B111D"
    assert COLORS["bg_sidebar"] == "#0F1725"
    assert COLORS["bg_card"] == "#121F30"
    assert COLORS["border"] == "#27384D"
    assert COLORS["teal"] == "#2DD4BF"

    css = load_stylesheet()
    assert "prefers-reduced-motion: no-preference" in css
    assert "padding-top: 4.1rem !important;" in css
    assert "scroll-margin-top: 76px;" in css
    assert ".updatemenu-button rect" in css
    assert "@media (max-width: 1024px)" in css
    assert "@media (max-width: 768px)" in css
    assert "@media (max-width: 430px)" in css

    svg = load_brand_mark_svg()
    assert "<svg" in svg and "#2DD4BF" in svg


def test_alert_composition_math_zero_total_and_non_overlapping_doughnuts() -> None:
    """Alert pool categories sum to 100.00% without hidden-slice desync and handle 0 totals."""
    items = build_alert_composition_items(
        filtered_candidate_count=1526,
        high_severity_count=1017,
        medium_severity_count=548,
    )
    comp = build_composition_breakdown(items)
    assert comp["total"] == 3091
    assert comp["raw_pct_sum"] == pytest.approx(100.0, abs=1e-9)

    pcts = {row["label"]: row["pct_display"] for row in comp["items"]}
    assert pcts["Filtered Candidates (|Z| < 4.0, Excluded Stage 2)"] == pytest.approx(49.37)
    assert pcts["High Severity (Retained, |Z| >= 5.0)"] == pytest.approx(32.90)
    assert pcts["Medium Severity (Retained, 4.0 <= |Z| < 5.0)"] == pytest.approx(17.73)

    # Zero-total / empty handling
    empty_comp = build_composition_breakdown([("A", 0, "#fff"), ("B", 0, "#000")])
    assert empty_comp["total"] == 0
    assert all(r["pct_display"] == 0.0 for r in empty_comp["items"])
    empty_fig = plot_severity_distribution({"candidate_only": 0, "high": 0, "medium": 0})
    assert len(empty_fig.layout.annotations) == 1


def test_status_badge_accessibility_and_xss_escaping() -> None:
    """Status badges never use color alone and safely HTML-escape text."""
    badge = render_status_badge("<script>alert(1)</script>", tone="danger", icon="●")
    assert "<script>" not in badge
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in badge
    assert "●" in badge


def test_time_window_preset_and_search_filtering() -> None:
    """Window presets slice cleanly without mutating full df; literal search avoids regex issues."""
    ts = pd.date_range("2014-12-01 01:00:00", periods=24 * 40, freq="1h")
    df = pd.DataFrame({"timestamp": ts, "load_kw": np.arange(len(ts), dtype=float)})

    w24 = apply_time_window_preset(df, "24 Hours")
    w7d = apply_time_window_preset(df, "7 Days")
    w_full = apply_time_window_preset(df, "Full Selected Period")

    assert len(w24) == 25  # inclusive cutoff [max_ts - 24h, max_ts]
    assert len(w7d) == 24 * 7 + 1
    assert len(w_full) == len(df)

    with pytest.raises(ValueError, match="Unsupported time window preset"):
        apply_time_window_preset(df, "invalid_window")

    alerts = pd.DataFrame(
        {
            "timestamp": ["2014-10-01 12:00:00", "2014-10-02 18:00:00"],
            "meter_id": ["MT_001", "MT_004"],
            "severity": ["high", "medium"],
            "suggested_review_reason": ["Positive spike (+5.8 sigma)", "Load drop [check]"],
        }
    )
    assert len(filter_alerts_by_search(alerts, "MT_004")) == 1
    # Literal brackets shouldn't fail regex compilation
    assert len(filter_alerts_by_search(alerts, "[check]")) == 1
    assert len(filter_alerts_by_search(alerts, "")) == 2


def test_pg_size_parser() -> None:
    """Verify PostgreSQL size strings parse accurately to MB."""
    assert parse_pg_size_to_mb("248 MB") == pytest.approx(248.0)
    assert parse_pg_size_to_mb("1024 kB") == pytest.approx(1.0)
    assert parse_pg_size_to_mb("2 GB") == pytest.approx(2048.0)
    assert parse_pg_size_to_mb(None) == 0.0


def test_charts_preserve_missing_gaps_and_build_enterprise_figures() -> None:
    """Plotly figures apply transparent backgrounds, connectgaps=False, and valid frames."""
    ts = pd.date_range("2014-07-01 01:00:00", periods=48, freq="1h")
    series_df = pd.DataFrame(
        {
            "timestamp": ts,
            "meter_id": ["MT_004"] * 48,
            "load_kw": [10.0 if i % 10 != 5 else np.nan for i in range(48)],
        }
    )
    ts_fig = plot_load_time_series(series_df)
    assert ts_fig.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert ts_fig.data[0].connectgaps is False
    assert ts_fig.data[0].line.shape == "linear"

    # Empty data produces clean empty notice figure instead of raising
    empty_hm = plot_hour_weekday_heatmap(pd.DataFrame())
    assert len(empty_hm.layout.annotations) == 1

    # Valid heatmap
    hm_df = pd.DataFrame(
        {
            "isodow": [1, 1, 7],
            "hour": [0, 12, 18],
            "mean_load_kw": [20.0, 55.0, 32.0],
        }
    )
    hm_fig = plot_hour_weekday_heatmap(hm_df)
    assert hm_fig.data[0].type == "heatmap"

    # Data quality & severity doughnuts disable internal text/legend to prevent overlap
    dq_fig = plot_data_quality_donut({"valid_rows": 100, "pre_activation_rows": 50, "active_dst_rows": 5, "active_incomplete_rows": 2})
    assert dq_fig.data[0].hole == pytest.approx(0.72)
    assert dq_fig.data[0].sort is False
    assert dq_fig.data[0].textinfo == "none"
    assert dq_fig.layout.showlegend is False

    funnel_fig = plot_alert_detection_funnel(monitored=65865, candidate=3091, validated=1565)
    assert funnel_fig.data[0].type == "bar"

    sev_fig = plot_severity_distribution({"high": 1017, "medium": 548, "candidate_only": 1526})
    assert sev_fig.data[0].hole == pytest.approx(0.72)
    assert sev_fig.data[0].sort is False
    assert sev_fig.data[0].textinfo == "none"
    assert sev_fig.layout.showlegend is False

    # Model benchmark charts
    base_m = {"precision": 0.1694, "recall": 0.9469, "f1_score": 0.2874, "fp": 3060, "tp": 624, "fn": 35}
    opt_m = {"precision": 0.2753, "recall": 0.8923, "f1_score": 0.4208, "fp": 1548, "tp": 588, "fn": 71}
    assert len(plot_precision_recall_f1_comparison(base_m, opt_m).data) == 2
    assert len(plot_false_positive_tradeoff(base_m, opt_m, 49.41).data) == 2

    bench_df = pd.DataFrame(
        {
            "is_injected_anomaly": [False] * 40 + [True] * 10,
            "isolation_forest_score": np.concatenate([np.linspace(0.4, 0.6, 40), np.linspace(0.58, 0.72, 10)]),
        }
    )
    score_fig = plot_anomaly_score_distribution_interactive(bench_df, threshold=0.589059)
    assert len(score_fig.data) == 2

    res_hist = plot_residual_distribution(pd.Series([-2.5, 0.0, 1.2, 3.1]))
    assert res_hist.data[0].type == "histogram"

    # Database storage & benchmark plots
    tables_df = pd.DataFrame({"table_name": ["hourly_energy"], "table_size": ["162 MB"], "indexes_size": ["53 MB"]})
    db_store_fig = plot_db_storage_composition(tables_df)
    assert db_store_fig.layout.barmode == "stack"

    db_bench_df = pd.DataFrame({"query_name": ["q1"], "execution_time_ms_median": [0.062]})
    db_bench_fig = plot_db_benchmark_timings(db_bench_df)
    assert db_bench_fig.data[0].type == "bar"

    # Historical sequence playback generates Play/Pause/Restart buttons, speed durations, stable axes, and HUD annotations
    seq_df = pd.DataFrame(
        {
            "timestamp": ts,
            "actual_load_kw": np.linspace(40.0, 60.0, len(ts)),
            "predicted_load_kw": np.linspace(39.5, 59.5, len(ts)),
        }
    )
    play_fig_1x = plot_historical_playback_sequence(seq_df, meter_id="MT_004", speed_multiplier=1.0)
    play_fig_2x = plot_historical_playback_sequence(seq_df, meter_id="MT_004", speed_multiplier=2.0)
    assert len(play_fig_1x.frames) > 0
    assert len(play_fig_1x.frames[0].layout.annotations) == 1
    assert float(play_fig_1x.layout.legend.y) > float(play_fig_1x.frames[0].layout.annotations[0].y) > 1.0
    assert play_fig_1x.layout.margin.t >= 140
    assert play_fig_1x.layout.margin.b >= 115
    assert play_fig_1x.layout.yaxis.autorange is False
    assert play_fig_1x.layout.xaxis.autorange is False
    assert len(play_fig_1x.layout.updatemenus[0].buttons) == 3  # Play, Pause, Restart
    assert len(play_fig_1x.layout.sliders) == 1
    assert (
        play_fig_2x.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"]
        < play_fig_1x.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"]
    )
    apply_enterprise_chart_theme(play_fig_1x, "Test")
