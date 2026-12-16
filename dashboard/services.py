"""Application service layer separating UI from PostgreSQL and ML inference.

Security & Performance Guarantees:
1. Reuses `src/database.py` and `src/database_queries.py`; never logs passwords.
2. Runs all dashboard SQL inside explicit `SET TRANSACTION READ ONLY` sessions.
3. Uses `@st.cache_resource` for the pooled SQLAlchemy Engine and trusted local
   XGBoost model artifact (`models/xgboost_forecast.json`).
4. Uses `@st.cache_data` with bounded entries (`max_entries`) and TTL (`300s`).
5. Never loads the full 525,960-row CSV or 140 MB `features.csv` on UI changes.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import time
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine
import streamlit as st
import xgboost as xgb

from dashboard.utils import (
    consumption_date_range_to_timestamps,
    format_postgres_version_short,
    validate_meter_selection,
)
from src.baseline import evaluate_baselines, postprocess_nonnegative
from src.database import (
    DatabaseConfig,
    check_database_connectivity,
    create_db_engine,
    get_safe_connection_info,
    load_database_config,
    verify_database_security,
)
from src.database_queries import (
    get_anomaly_alert_summary,
    get_anomaly_alerts,
    get_available_meters,
    get_consumption_trends,
    get_daily_anomaly_alert_counts,
    get_database_summary,
    get_forecast_history,
    get_meter_statistics,
    get_model_metrics,
)
from src.evaluation import compute_meter_wise_metrics, compute_regression_metrics
from src.feature_engineering import (
    LAG_HOURS,
    MODEL_FEATURE_ALLOWLIST,
    ROLLING_MEAN_WINDOWS,
    ROLLING_STATS_WINDOWS,
    add_calendar_features,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRUSTED_XGBOOST_MODEL_PATH = PROJECT_ROOT / "models/xgboost_forecast.json"
TRUSTED_FORECAST_METADATA_PATH = PROJECT_ROOT / "models/forecast_metadata.json"
RESULTS_DIR = PROJECT_ROOT / "results"

# Static whitelist of read-only SQL demonstration queries for Page 6.
PREDEFINED_READONLY_QUERIES: dict[str, dict[str, str]] = {
    "Count Table Records": {
        "description": "Counts total stored rows across all five PostgreSQL tables.",
        "sql": (
            "SELECT\n"
            "    (SELECT COUNT(*) FROM meters) AS meters_rows,\n"
            "    (SELECT COUNT(*) FROM hourly_energy) AS hourly_energy_rows,\n"
            "    (SELECT COUNT(*) FROM forecast_predictions) AS forecast_prediction_rows,\n"
            "    (SELECT COUNT(*) FROM anomaly_monitoring) AS anomaly_monitoring_rows,\n"
            "    (SELECT COUNT(*) FROM model_metrics) AS model_metric_rows;"
        ),
    },
    "Average Consumption Per Meter": {
        "description": "Computes valid hourly observations, mean, min, and max kW per meter.",
        "sql": (
            "SELECT\n"
            "    m.meter_id,\n"
            "    COUNT(*) FILTER (WHERE h.is_valid_target) AS valid_hours,\n"
            "    ROUND((AVG(h.load_kw) FILTER (WHERE h.is_valid_target))::numeric, 4) AS avg_load_kw,\n"
            "    ROUND((MIN(h.load_kw) FILTER (WHERE h.is_valid_target))::numeric, 4) AS min_load_kw,\n"
            "    ROUND((MAX(h.load_kw) FILTER (WHERE h.is_valid_target))::numeric, 4) AS max_load_kw\n"
            "FROM meters m\n"
            "JOIN hourly_energy h ON h.meter_id = m.meter_id\n"
            "GROUP BY m.meter_id\n"
            "ORDER BY m.meter_id;"
        ),
    },
    "Forecasting MAE & RMSE by Split": {
        "description": "Computes validation and held-out test MAE, RMSE, and WAPE directly in SQL.",
        "sql": (
            "SELECT\n"
            "    split,\n"
            "    COUNT(*) AS observations,\n"
            "    ROUND(AVG(absolute_error_kw)::numeric, 4) AS mae_kw,\n"
            "    ROUND(SQRT(AVG(POWER(residual_kw, 2)))::numeric, 4) AS rmse_kw,\n"
            "    ROUND((SUM(absolute_error_kw) / NULLIF(SUM(actual_load_kw), 0) * 100.0)::numeric, 4) AS wape_pct\n"
            "FROM forecast_predictions\n"
            "GROUP BY split\n"
            "ORDER BY split;"
        ),
    },
    "Top 20 High-Severity Alerts (Unverified)": {
        "description": "Retrieves top 20 high-severity unverified statistical alerts ordered by |robust_z_score|.",
        "sql": (
            "SELECT\n"
            "    timestamp, meter_id, observed_load_kw, predicted_load_kw,\n"
            "    residual_kw, ROUND(robust_z_score::numeric, 3) AS robust_z_score,\n"
            "    ROUND(isolation_forest_score::numeric, 4) AS if_score, severity\n"
            "FROM anomaly_monitoring\n"
            "WHERE validated_alert = TRUE AND severity = 'high'\n"
            "ORDER BY ABS(robust_z_score) DESC\n"
            "LIMIT 20;"
        ),
    },
}


@contextmanager
def read_only_connection(engine: Engine, statement_timeout_ms: int = 15000) -> Iterator[Any]:
    """Open a SQLAlchemy connection locked to READ ONLY + bounded statement timeout."""
    safe_timeout = max(1000, int(statement_timeout_ms))
    with engine.connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        conn.execute(text(f"SET LOCAL statement_timeout = {safe_timeout}"))
        try:
            yield conn
        finally:
            conn.rollback()


def load_dashboard_database_config() -> DatabaseConfig:
    """Load dashboard DB config from `.env` (or PG_ENV_FILE), env vars, or Streamlit secrets."""
    import os

    secrets_obj = None
    try:
        secrets_obj = st.secrets
    except Exception:
        secrets_obj = None
    custom_env = os.getenv("PG_ENV_FILE", "").strip()
    env_target = Path(custom_env) if custom_env else (PROJECT_ROOT / ".env")
    return load_database_config(
        env_path=env_target,
        override_env=bool(custom_env),
        require_password=True,
        secrets=secrets_obj,
    )


@st.cache_resource
def get_cached_db_engine() -> Engine:
    """Create and cache a bounded pooled SQLAlchemy Engine enforcing passworded auth."""
    cfg = load_dashboard_database_config()
    is_hosted = cfg.deployment_mode == "hosted"
    engine = create_db_engine(
        cfg,
        pool_size=3 if is_hosted else 5,
        max_overflow=2 if is_hosted else 5,
    )
    check_database_connectivity(engine, retries=2 if is_hosted else 1, retry_delay_s=0.6)
    return engine


@st.cache_resource
def get_cached_xgboost_bundle() -> tuple[xgb.XGBRegressor, dict[str, Any]]:
    """Load the trusted local XGBoost JSON model and metadata once."""
    if not TRUSTED_XGBOOST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Saved XGBoost model missing at '{TRUSTED_XGBOOST_MODEL_PATH}'."
        )
    if not TRUSTED_FORECAST_METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Forecast metadata missing at '{TRUSTED_FORECAST_METADATA_PATH}'."
        )

    metadata = json.loads(TRUSTED_FORECAST_METADATA_PATH.read_text(encoding="utf-8"))
    model = xgb.XGBRegressor()
    model.load_model(TRUSTED_XGBOOST_MODEL_PATH)
    return model, metadata


def clear_dashboard_caches() -> None:
    """Clear bounded data caches cleanly without recreating DB pool."""
    st.cache_data.clear()


@st.cache_data(ttl=300, max_entries=8)
def _fetch_runtime_db_summary_cached(scope_key: str) -> dict[str, str]:
    """Cached helper returning concise active PostgreSQL engine version, mode, and size."""
    engine = get_cached_db_engine()
    conn_status = check_database_connectivity(engine, retries=1)
    summary = get_database_summary(engine)
    deployment_mode = scope_key.split(":", 1)[0]
    return {
        "version_short": format_postgres_version_short(conn_status.get("server_version")),
        "deployment_mode": deployment_mode,
        "env_label": "Neon Cloud" if deployment_mode == "hosted" else "Local Loopback",
        "storage_pretty": str(summary.get("database_size_pretty", "N/A")),
    }


def fetch_runtime_db_summary() -> dict[str, str]:
    """Return dynamic active database engine label cleanly with graceful fallback when disconnected."""
    try:
        cfg = load_dashboard_database_config()
        return _fetch_runtime_db_summary_cached(f"{cfg.deployment_mode}:{cfg.host}:{cfg.database}")
    except Exception:
        return {
            "version_short": "PostgreSQL",
            "deployment_mode": "unknown",
            "env_label": "Managed / Local",
            "storage_pretty": "N/A",
        }


@st.cache_data(ttl=300, max_entries=8)
def fetch_overview_snapshot(data_source: str = "postgres") -> tuple[dict[str, Any], dict[str, float]]:
    """Fetch full-dataset KPIs, trends, and model summaries from PostgreSQL + results."""
    t0 = time.perf_counter()
    cfg = load_dashboard_database_config()
    engine = get_cached_db_engine()

    t_db0 = time.perf_counter()
    summary = get_database_summary(engine)
    monthly_df = get_consumption_trends(engine, granularity="month")
    alert_summary = get_anomaly_alert_summary(engine)
    metrics_df = get_model_metrics(engine)
    meter_summary_df = get_meter_statistics(engine)

    with read_only_connection(engine) as conn:
        server_version_raw = str(conn.execute(text("SELECT version()")).scalar() or "")
        hourly_profile_df = pd.read_sql_query(
            text(
                """
                SELECT
                    EXTRACT(HOUR FROM (timestamp - INTERVAL '1 hour'))::int AS hour,
                    ROUND(AVG(load_kw)::numeric, 4) AS mean_load_kw,
                    COUNT(*) AS observation_count
                FROM hourly_energy
                WHERE is_valid_target = TRUE
                GROUP BY 1
                ORDER BY 1
                """
            ),
            conn,
        )
        quality_df = pd.read_sql_query(
            text(
                """
                SELECT
                    COUNT(*) AS total_rows,
                    COUNT(*) FILTER (WHERE is_valid_target) AS valid_rows,
                    COUNT(*) FILTER (WHERE NOT is_active) AS pre_activation_rows,
                    COUNT(*) FILTER (WHERE is_active AND is_dst_affected) AS active_dst_rows,
                    COUNT(*) FILTER (WHERE is_active AND NOT is_dst_affected AND valid_readings < 4) AS active_incomplete_rows
                FROM hourly_energy
                """
            ),
            conn,
        )
        recent_alerts_df = pd.read_sql_query(
            text(
                """
                SELECT
                    timestamp,
                    meter_id,
                    observed_load_kw,
                    predicted_load_kw,
                    residual_kw,
                    robust_z_score,
                    isolation_forest_score,
                    severity,
                    suggested_review_reason
                FROM anomaly_monitoring
                WHERE validated_alert = TRUE
                ORDER BY timestamp DESC, ABS(robust_z_score) DESC
                LIMIT 6
                """
            ),
            conn,
        )
    db_ms = round((time.perf_counter() - t_db0) * 1000.0, 2)

    # Parse JSONB metric records cleanly.
    metrics_by_id: dict[str, dict[str, Any]] = {}
    for _, row in metrics_df.iterrows():
        val = row["metrics"]
        metrics_by_id[str(row["metric_id"])] = json.loads(val) if isinstance(val, str) else val

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return (
        {
            "summary": summary,
            "deployment_mode": cfg.deployment_mode,
            "server_version_short": format_postgres_version_short(server_version_raw),
            "hourly_profile": hourly_profile_df,
            "monthly_trends": monthly_df,
            "alert_summary": alert_summary,
            "quality_breakdown": quality_df.iloc[0].to_dict(),
            "metrics_by_id": metrics_by_id,
            "meter_summary": meter_summary_df,
            "recent_alerts": recent_alerts_df,
        },
        {"db_execution_ms": db_ms, "total_response_ms": total_ms},
    )


@st.cache_data(ttl=300, max_entries=8)
def fetch_meter_directory(data_source: str = "postgres") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return registered meters and per-meter summary stats from PostgreSQL."""
    engine = get_cached_db_engine()
    return get_available_meters(engine), get_meter_statistics(engine)


@st.cache_data(ttl=300, max_entries=64)
def fetch_electricity_analytics(
    selected_meters: tuple[str, ...],
    start_date_iso: str,
    end_date_iso: str,
    aggregation: str,
    available_meters: tuple[str, ...],
    data_source: str = "postgres",
) -> tuple[dict[str, Any], dict[str, float]]:
    """Query bounded SQL load series, profiles, and statistics for Page 2."""
    t0 = time.perf_counter()
    meters = validate_meter_selection(selected_meters, available_meters)
    start_ts, end_ts = consumption_date_range_to_timestamps(start_date_iso, end_date_iso)
    expected_hours_per_meter = int(((end_ts - start_ts).total_seconds() / 3600.0)) + 1

    if aggregation not in ("Hourly", "Daily", "Monthly"):
        raise ValueError(f"Unsupported aggregation: {aggregation!r}")

    engine = get_cached_db_engine()
    params = {"meters": list(meters), "start_ts": start_ts, "end_ts": end_ts}

    t_db0 = time.perf_counter()
    with read_only_connection(engine) as conn:
        if aggregation == "Hourly":
            series_sql = text(
                """
                SELECT
                    meter_id,
                    timestamp,
                    load_kw,
                    valid_readings,
                    is_active,
                    is_dst_affected,
                    is_valid_target
                FROM hourly_energy
                WHERE meter_id = ANY(:meters)
                  AND timestamp BETWEEN :start_ts AND :end_ts
                ORDER BY meter_id, timestamp
                LIMIT 100000
                """
            )
        elif aggregation == "Daily":
            series_sql = text(
                """
                SELECT
                    meter_id,
                    (timestamp - INTERVAL '1 hour')::date AS timestamp,
                    AVG(load_kw) FILTER (WHERE is_valid_target) AS load_kw,
                    COUNT(*) FILTER (WHERE is_valid_target) AS valid_hours,
                    COUNT(*) AS total_hours
                FROM hourly_energy
                WHERE meter_id = ANY(:meters)
                  AND timestamp BETWEEN :start_ts AND :end_ts
                GROUP BY meter_id, (timestamp - INTERVAL '1 hour')::date
                ORDER BY meter_id, timestamp
                """
            )
        else:
            series_sql = text(
                """
                SELECT
                    meter_id,
                    DATE_TRUNC('month', timestamp - INTERVAL '1 hour')::date AS timestamp,
                    AVG(load_kw) FILTER (WHERE is_valid_target) AS load_kw,
                    COUNT(*) FILTER (WHERE is_valid_target) AS valid_hours,
                    COUNT(*) AS total_hours
                FROM hourly_energy
                WHERE meter_id = ANY(:meters)
                  AND timestamp BETWEEN :start_ts AND :end_ts
                GROUP BY meter_id, DATE_TRUNC('month', timestamp - INTERVAL '1 hour')::date
                ORDER BY meter_id, timestamp
                """
            )
        series_df = pd.read_sql_query(series_sql, conn, params=params)

        stats_df = pd.read_sql_query(
            text(
                """
                SELECT
                    meter_id,
                    COUNT(*) AS total_hours,
                    COUNT(*) FILTER (WHERE is_valid_target) AS valid_hours,
                    AVG(load_kw) FILTER (WHERE is_valid_target) AS mean_kw,
                    MIN(load_kw) FILTER (WHERE is_valid_target) AS min_kw,
                    MAX(load_kw) FILTER (WHERE is_valid_target) AS max_kw,
                    STDDEV_SAMP(load_kw) FILTER (WHERE is_valid_target) AS std_kw,
                    SUM(load_kw) FILTER (WHERE is_valid_target) AS total_kwh
                FROM hourly_energy
                WHERE meter_id = ANY(:meters)
                  AND timestamp BETWEEN :start_ts AND :end_ts
                GROUP BY meter_id
                ORDER BY meter_id
                """
            ),
            conn,
            params=params,
        )

        hourly_prof = pd.read_sql_query(
            text(
                """
                SELECT
                    EXTRACT(HOUR FROM (timestamp - INTERVAL '1 hour'))::int AS hour,
                    AVG(load_kw) FILTER (WHERE is_valid_target) AS mean_load_kw
                FROM hourly_energy
                WHERE meter_id = ANY(:meters)
                  AND timestamp BETWEEN :start_ts AND :end_ts
                GROUP BY 1
                ORDER BY 1
                """
            ),
            conn,
            params=params,
        )

        wk_df = pd.read_sql_query(
            text(
                """
                SELECT
                    (EXTRACT(ISODOW FROM (timestamp - INTERVAL '1 hour')) >= 6) AS is_weekend,
                    EXTRACT(HOUR FROM (timestamp - INTERVAL '1 hour'))::int AS hour,
                    AVG(load_kw) FILTER (WHERE is_valid_target) AS mean_load_kw
                FROM hourly_energy
                WHERE meter_id = ANY(:meters)
                  AND timestamp BETWEEN :start_ts AND :end_ts
                GROUP BY 1, 2
                ORDER BY 1, 2
                """
            ),
            conn,
            params=params,
        )

        monthly_prof = pd.read_sql_query(
            text(
                """
                SELECT
                    DATE_TRUNC('month', timestamp - INTERVAL '1 hour')::date AS consumption_period,
                    AVG(load_kw) FILTER (WHERE is_valid_target) AS mean_load_kw
                FROM hourly_energy
                WHERE meter_id = ANY(:meters)
                  AND timestamp BETWEEN :start_ts AND :end_ts
                GROUP BY 1
                ORDER BY 1
                """
            ),
            conn,
            params=params,
        )

        hist_sample = pd.read_sql_query(
            text(
                """
                SELECT load_kw
                FROM hourly_energy
                WHERE meter_id = ANY(:meters)
                  AND timestamp BETWEEN :start_ts AND :end_ts
                  AND is_valid_target = TRUE
                ORDER BY timestamp
                LIMIT 50000
                """
            ),
            conn,
            params=params,
        )

        heatmap_df = pd.read_sql_query(
            text(
                """
                SELECT
                    EXTRACT(ISODOW FROM (timestamp - INTERVAL '1 hour'))::int AS isodow,
                    EXTRACT(HOUR FROM (timestamp - INTERVAL '1 hour'))::int AS hour,
                    AVG(load_kw) FILTER (WHERE is_valid_target) AS mean_load_kw,
                    COUNT(*) FILTER (WHERE is_valid_target) AS valid_count
                FROM hourly_energy
                WHERE meter_id = ANY(:meters)
                  AND timestamp BETWEEN :start_ts AND :end_ts
                GROUP BY 1, 2
                ORDER BY 1, 2
                """
            ),
            conn,
            params=params,
        )
    db_ms = round((time.perf_counter() - t_db0) * 1000.0, 2)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return (
        {
            "series": series_df,
            "meter_stats": stats_df,
            "hourly_profile": hourly_prof,
            "weekday_weekend": wk_df,
            "monthly_trends": monthly_prof,
            "hour_weekday_heatmap": heatmap_df,
            "histogram_values": hist_sample["load_kw"] if not hist_sample.empty else pd.Series(dtype=float),
            "expected_hours_per_meter": expected_hours_per_meter,
        },
        {"db_execution_ms": db_ms, "total_response_ms": total_ms},
    )


@st.cache_data(ttl=300, max_entries=64)
def fetch_forecast_scope(
    meter_selection: str,
    start_date_iso: str,
    end_date_iso: str,
    split_filter: str,
    available_meters: tuple[str, ...],
    data_source: str = "postgres",
) -> tuple[dict[str, Any], dict[str, float]]:
    """Fetch filtered forecast_predictions plus matching-scope lag baselines from PostgreSQL."""
    t0 = time.perf_counter()
    start_ts, end_ts = consumption_date_range_to_timestamps(start_date_iso, end_date_iso)
    if split_filter not in ("All (Val + Test)", "validation", "test"):
        raise ValueError(f"Invalid split filter: {split_filter!r}")

    target_meters = (
        list(available_meters)
        if meter_selection == "All Meters"
        else validate_meter_selection(meter_selection, available_meters)
    )

    engine = get_cached_db_engine()
    t_db0 = time.perf_counter()

    # Fetch predictions + matching causal lags computed directly from hourly_energy!
    lag_start_ts = start_ts - pd.Timedelta(hours=168)
    where_clauses = [
        "f.meter_id = ANY(:meters)",
        "f.timestamp BETWEEN :start_ts AND :end_ts",
    ]
    params: dict[str, Any] = {
        "meters": target_meters,
        "lag_start_ts": lag_start_ts,
        "start_ts": start_ts,
        "end_ts": end_ts,
    }
    if split_filter in ("validation", "test"):
        where_clauses.append("f.split = :split")
        params["split"] = split_filter

    where_sql = " AND ".join(where_clauses)
    sql = text(
        f"""
        WITH lagged_hourly AS (
            SELECT
                meter_id,
                timestamp,
                LAG(CASE WHEN is_valid_target THEN load_kw END, 1) OVER (
                    PARTITION BY meter_id ORDER BY timestamp
                ) AS lag_1h,
                LAG(CASE WHEN is_valid_target THEN load_kw END, 24) OVER (
                    PARTITION BY meter_id ORDER BY timestamp
                ) AS lag_24h,
                LAG(CASE WHEN is_valid_target THEN load_kw END, 168) OVER (
                    PARTITION BY meter_id ORDER BY timestamp
                ) AS lag_168h
            FROM hourly_energy
            WHERE meter_id = ANY(:meters)
              AND timestamp BETWEEN :lag_start_ts AND :end_ts
        )
        SELECT
            f.timestamp,
            f.meter_id,
            f.split,
            f.actual_load_kw,
            f.predicted_load_kw,
            f.residual_kw,
            f.absolute_error_kw,
            l.lag_1h,
            l.lag_24h,
            l.lag_168h
        FROM forecast_predictions f
        JOIN lagged_hourly l
          ON f.meter_id = l.meter_id AND f.timestamp = l.timestamp
        WHERE {where_sql}
        ORDER BY f.meter_id, f.timestamp
        LIMIT 140000
        """
    )

    with read_only_connection(engine) as conn:
        df = pd.read_sql_query(sql, conn, params=params)
    db_ms = round((time.perf_counter() - t_db0) * 1000.0, 2)

    if df.empty:
        return (
            {
                "predictions": df,
                "xgb_metrics": None,
                "baseline_metrics": None,
                "meter_metrics": pd.DataFrame(),
            },
            {"db_execution_ms": db_ms, "total_response_ms": round((time.perf_counter() - t0) * 1000.0, 2)},
        )

    xgb_metrics = compute_regression_metrics(df["actual_load_kw"], df["predicted_load_kw"])
    meter_metrics = compute_meter_wise_metrics(df)

    # Matching-scope baseline evaluation on exact filtered observations
    baseline_input = df[["actual_load_kw", "lag_1h", "lag_24h", "lag_168h"]].rename(
        columns={"actual_load_kw": "load_kw"}
    )
    baseline_metrics = (
        evaluate_baselines(baseline_input)
        if baseline_input["lag_1h"].notna().all()
        else None
    )

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return (
        {
            "predictions": df,
            "xgb_metrics": xgb_metrics,
            "baseline_metrics": baseline_metrics,
            "meter_metrics": meter_metrics,
        },
        {"db_execution_ms": db_ms, "total_response_ms": total_ms},
    )


def run_historical_forecast_replay(
    meter_id: str,
    target_timestamp: str | pd.Timestamp,
) -> dict[str, Any]:
    """Replay a single historical one-hour-ahead prediction using the saved XGBoost model.

    Strictly queries historical `hourly_energy` observations with
    `timestamp < target_timestamp` (168-hour lookback) so current observed load
    at `target_timestamp` NEVER enters model input features.
    """
    target_ts = pd.Timestamp(target_timestamp)
    engine = get_cached_db_engine()
    model, metadata = get_cached_xgboost_bundle()

    feature_order: list[str] = list(metadata["feature_order"])
    if feature_order != list(MODEL_FEATURE_ALLOWLIST):
        raise RuntimeError("Saved model feature_order diverges from MODEL_FEATURE_ALLOWLIST.")

    meter_mapping: dict[str, int] = metadata.get("meter_identifier_mapping", {})
    if meter_id not in meter_mapping:
        raise ValueError(f"Meter '{meter_id}' missing from saved model metadata mapping.")

    hist_start = target_ts - pd.Timedelta(hours=168)
    hist_end = target_ts - pd.Timedelta(hours=1)

    t_db0 = time.perf_counter()
    with read_only_connection(engine) as conn:
        hist_df = pd.read_sql_query(
            text(
                """
                SELECT timestamp, load_kw, is_valid_target
                FROM hourly_energy
                WHERE meter_id = :meter_id
                  AND timestamp BETWEEN :hist_start AND :hist_end
                ORDER BY timestamp
                """
            ),
            conn,
            params={"meter_id": meter_id, "hist_start": hist_start, "hist_end": hist_end},
        )
        saved_row = conn.execute(
            text(
                """
                SELECT actual_load_kw, predicted_load_kw, residual_kw, split
                FROM forecast_predictions
                WHERE meter_id = :meter_id AND timestamp = :target_ts
                """
            ),
            {"meter_id": meter_id, "target_ts": target_ts},
        ).mappings().first()
    db_ms = round((time.perf_counter() - t_db0) * 1000.0, 2)

    if len(hist_df) != 168:
        raise ValueError(
            f"Expected 168 prior grid hours before {target_ts}, found {len(hist_df)}."
        )

    # Mask invalid historical loads strictly prior to target_ts.
    hist_df["valid_load"] = np.where(
        hist_df["is_valid_target"], hist_df["load_kw"], np.nan
    )
    # Build indexed series offset by hours prior to target_ts (1..168).
    hist_df["lag_offset"] = (
        (target_ts - pd.to_datetime(hist_df["timestamp"])).dt.total_seconds() / 3600.0
    ).round().astype(int)
    lag_lookup = hist_df.set_index("lag_offset")["valid_load"]

    if pd.isna(lag_lookup.get(1)):
        raise ValueError(f"Target {target_ts} lacks valid lag_1h and is not model-eligible.")

    # Build calendar features for target_ts using right-endpoint convention.
    cal_df = add_calendar_features(pd.DataFrame({"timestamp": [target_ts]}))
    row_dict: dict[str, Any] = {
        "meter_code": float(meter_mapping[meter_id]),
        "hour": float(cal_df.loc[0, "hour"]),
        "day_of_week": float(cal_df.loc[0, "day_of_week"]),
        "day_of_month": float(cal_df.loc[0, "day_of_month"]),
        "day_of_year": float(cal_df.loc[0, "day_of_year"]),
        "month": float(cal_df.loc[0, "month"]),
        "quarter": float(cal_df.loc[0, "quarter"]),
        "is_weekend": float(cal_df.loc[0, "is_weekend"]),
        "hour_sin": float(cal_df.loc[0, "hour_sin"]),
        "hour_cos": float(cal_df.loc[0, "hour_cos"]),
        "weekday_sin": float(cal_df.loc[0, "weekday_sin"]),
        "weekday_cos": float(cal_df.loc[0, "weekday_cos"]),
        "month_sin": float(cal_df.loc[0, "month_sin"]),
        "month_cos": float(cal_df.loc[0, "month_cos"]),
    }

    for lag in LAG_HOURS:
        val = lag_lookup.get(lag, np.nan)
        row_dict[f"lag_{lag}h"] = float(val) if pd.notna(val) else np.nan

    # Trailing windows over strictly prior hours [1..window].
    for w in ROLLING_MEAN_WINDOWS:
        min_p = max(2, w // 2) if w >= 3 else 1
        vals = hist_df.loc[hist_df["lag_offset"] <= w, "valid_load"].dropna()
        row_dict[f"rolling_mean_{w}h"] = float(vals.mean()) if len(vals) >= min_p else np.nan

    for w in ROLLING_STATS_WINDOWS:
        min_p = max(2, w // 2)
        vals = hist_df.loc[hist_df["lag_offset"] <= w, "valid_load"].dropna()
        if len(vals) >= min_p:
            row_dict[f"rolling_std_{w}h"] = float(vals.std(ddof=1))
            row_dict[f"rolling_min_{w}h"] = float(vals.min())
            row_dict[f"rolling_max_{w}h"] = float(vals.max())
        else:
            row_dict[f"rolling_std_{w}h"] = np.nan
            row_dict[f"rolling_min_{w}h"] = np.nan
            row_dict[f"rolling_max_{w}h"] = np.nan

    X_replay = pd.DataFrame([[row_dict[f] for f in feature_order]], columns=feature_order).astype(np.float32)

    t_inf0 = time.perf_counter()
    raw_pred = model.predict(X_replay)
    replay_pred = float(postprocess_nonnegative(raw_pred)[0])
    inf_ms = round((time.perf_counter() - t_inf0) * 1000.0, 3)

    saved_pred = float(saved_row["predicted_load_kw"]) if saved_row else None
    actual_kw = float(saved_row["actual_load_kw"]) if saved_row else None

    return {
        "meter_id": meter_id,
        "target_timestamp": str(target_ts),
        "split": str(saved_row["split"]) if saved_row else "unknown",
        "replay_predicted_kw": round(replay_pred, 6),
        "saved_predicted_kw": round(saved_pred, 6) if saved_pred is not None else None,
        "replay_vs_saved_abs_diff_kw": (
            round(abs(replay_pred - saved_pred), 6) if saved_pred is not None else None
        ),
        "actual_load_kw_retrospective": round(actual_kw, 6) if actual_kw is not None else None,
        "best_iteration_used": int(getattr(model, "best_iteration", metadata["best_iteration"])),
        "db_ms": db_ms,
        "inference_ms": inf_ms,
        "features_used": X_replay,
    }


@st.cache_data(ttl=300, max_entries=64)
def fetch_anomaly_monitoring(
    meter_selection: str,
    start_date_iso: str,
    end_date_iso: str,
    severity_filter: str,
    alert_mode: str,
    limit: int,
    available_meters: tuple[str, ...],
    data_source: str = "postgres",
) -> tuple[dict[str, Any], dict[str, float]]:
    """Query unverified original-data alerts and contextual load series from PostgreSQL."""
    t0 = time.perf_counter()
    start_ts, end_ts = consumption_date_range_to_timestamps(start_date_iso, end_date_iso)
    meter_param = (
        None
        if meter_selection == "All Meters"
        else validate_meter_selection(meter_selection, available_meters)[0]
    )
    sev_param = None if severity_filter == "All" else severity_filter
    validated_only = alert_mode == "Validated Alerts Only"

    engine = get_cached_db_engine()
    t_db0 = time.perf_counter()

    alerts_df = get_anomaly_alerts(
        engine=engine,
        meter_id=meter_param,
        start_date=start_ts,
        end_date=end_ts,
        severity=sev_param,
        validated_only=validated_only,
        limit=limit,
    )

    where_clauses = ["timestamp BETWEEN :start_ts AND :end_ts"]
    params: dict[str, Any] = {"start_ts": start_ts, "end_ts": end_ts}
    if meter_param is not None:
        where_clauses.append("meter_id = :meter_id")
        params["meter_id"] = meter_param
    if sev_param is not None:
        where_clauses.append("severity = :severity")
        params["severity"] = sev_param

    where_sql = " AND ".join(where_clauses)
    with read_only_connection(engine) as conn:
        scope_counts = conn.execute(
            text(
                f"""
                SELECT
                    COUNT(*) AS monitored_in_scope,
                    COUNT(*) FILTER (WHERE candidate_alert) AS candidate_in_scope,
                    COUNT(*) FILTER (WHERE validated_alert) AS validated_in_scope,
                    COUNT(*) FILTER (WHERE severity = 'high') AS high_in_scope,
                    COUNT(*) FILTER (WHERE severity = 'medium') AS medium_in_scope,
                    COUNT(*) FILTER (WHERE severity = 'candidate_only') AS candidate_only_in_scope
                FROM anomaly_monitoring
                WHERE {where_sql}
                """
            ),
            params,
        ).mappings().one()

        daily_trend = pd.read_sql_query(
            text(
                f"""
                SELECT
                    (timestamp - INTERVAL '1 hour')::date AS consumption_date,
                    COUNT(*) FILTER (WHERE candidate_alert) AS candidate_alerts,
                    COUNT(*) FILTER (WHERE validated_alert) AS validated_alerts
                FROM anomaly_monitoring
                WHERE {where_sql}
                GROUP BY 1
                ORDER BY 1
                """
            ),
            conn,
            params=params,
        )

        # For load + anomaly overlay when a single meter is chosen (bounded to <= 5000 hrs)
        overlay_df = pd.DataFrame()
        if meter_param is not None:
            overlay_df = pd.read_sql_query(
                text(
                    """
                    SELECT
                        timestamp, meter_id, observed_load_kw, predicted_load_kw,
                        residual_kw, robust_z_score, isolation_forest_score,
                        candidate_alert, validated_alert, severity
                    FROM anomaly_monitoring
                    WHERE meter_id = :meter_id
                      AND timestamp BETWEEN :start_ts AND :end_ts
                    ORDER BY timestamp
                    LIMIT 5000
                    """
                ),
                conn,
                params={"meter_id": meter_param, "start_ts": start_ts, "end_ts": end_ts},
            )
    db_ms = round((time.perf_counter() - t_db0) * 1000.0, 2)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return (
        {
            "alerts_table": alerts_df,
            "scope_counts": {k: int(v) for k, v in scope_counts.items()},
            "daily_trend": daily_trend,
            "overlay_series": overlay_df,
        },
        {"db_execution_ms": db_ms, "total_response_ms": total_ms},
    )


@st.cache_data(ttl=600, max_entries=4)
def fetch_model_performance_artifacts(results_dir: str = str(RESULTS_DIR)) -> dict[str, Any]:
    """Load saved Module 4 & 5 evaluation artifacts for Page 5."""
    base = Path(results_dir)
    required_files = [
        base / "forecast_metrics.json",
        base / "baseline_metrics.json",
        base / "forecast_experiments.csv",
        base / "meter_wise_forecast_metrics.csv",
        base / "anomaly_metrics.json",
        base / "anomaly_experiments.csv",
        base / "meter_wise_anomaly_metrics.csv",
        base / "anomaly_predictions.csv",
    ]
    missing = [str(p) for p in required_files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Required model evaluation artifact(s) missing: {missing}")

    forecast_preds_path = base / "forecast_predictions.csv"
    test_residuals_df = (
        pd.read_csv(
            forecast_preds_path,
            usecols=["actual_load_kw", "predicted_load_kw", "residual_kw"],
        )
        if forecast_preds_path.exists()
        else pd.DataFrame()
    )

    return {
        "forecast_metrics": json.loads((base / "forecast_metrics.json").read_text(encoding="utf-8")),
        "baseline_metrics": json.loads((base / "baseline_metrics.json").read_text(encoding="utf-8")),
        "forecast_experiments": pd.read_csv(base / "forecast_experiments.csv"),
        "meter_forecast_metrics": pd.read_csv(base / "meter_wise_forecast_metrics.csv"),
        "anomaly_metrics": json.loads((base / "anomaly_metrics.json").read_text(encoding="utf-8")),
        "anomaly_experiments": pd.read_csv(base / "anomaly_experiments.csv"),
        "meter_anomaly_metrics": pd.read_csv(base / "meter_wise_anomaly_metrics.csv"),
        "anomaly_benchmark_preds": pd.read_csv(
            base / "anomaly_predictions.csv",
            usecols=["is_injected_anomaly", "isolation_forest_score", "baseline_alert", "optimized_alert"],
        ),
        "test_residuals": test_residuals_df,
        "learning_curve_png": base / "forecasting" / "04_validation_learning_curves.png",
        "score_dist_png": base / "anomalies" / "05_anomaly_score_distribution.png",
    }


@st.cache_data(ttl=300, max_entries=4)
def fetch_database_analytics(data_source: str = "postgres") -> dict[str, Any]:
    """Fetch live PostgreSQL health, index metadata, security verification, and reports."""
    cfg = load_dashboard_database_config()
    engine = get_cached_db_engine()
    conn_status = check_database_connectivity(engine)
    summary = get_database_summary(engine)
    sec_status = verify_database_security(cfg, engine)

    with read_only_connection(engine) as conn:
        indexes_df = pd.read_sql_query(
            text(
                """
                SELECT
                    tablename AS table_name,
                    indexname AS index_name,
                    pg_size_pretty(pg_relation_size((quote_ident(schemaname) || '.' || quote_ident(indexname))::regclass)) AS index_size,
                    indexdef AS definition
                FROM pg_indexes
                WHERE schemaname = current_schema()
                ORDER BY tablename, indexname
                """
            ),
            conn,
        )
        tables_df = pd.read_sql_query(
            text(
                """
                SELECT
                    c.relname AS table_name,
                    c.reltuples::bigint AS estimated_rows,
                    pg_size_pretty(pg_relation_size(c.oid)) AS table_size,
                    pg_size_pretty(pg_indexes_size(c.oid)) AS indexes_size,
                    pg_size_pretty(pg_total_relation_size(c.oid)) AS total_size
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = current_schema() AND c.relkind = 'r'
                ORDER BY pg_total_relation_size(c.oid) DESC
                """
            ),
            conn,
        )

    db_report_path = RESULTS_DIR / "database_report.json"
    neon_bench_path = RESULTS_DIR / "neon_query_benchmarks.csv"
    local_bench_path = RESULTS_DIR / "database_query_benchmarks.csv"
    use_cloud_bench = cfg.deployment_mode == "hosted" and neon_bench_path.exists()
    bench_csv_path = neon_bench_path if use_cloud_bench else local_bench_path
    db_report = json.loads(db_report_path.read_text(encoding="utf-8")) if db_report_path.exists() else {}
    bench_df = pd.read_csv(bench_csv_path) if bench_csv_path.exists() else pd.DataFrame()

    return {
        "safe_config": get_safe_connection_info(cfg),
        "security_verification": sec_status,
        "server_context": conn_status,
        "server_version_short": format_postgres_version_short(conn_status.get("server_version")),
        "deployment_mode": cfg.deployment_mode,
        "benchmark_source": "neon_cloud" if use_cloud_bench else "local_module6",
        "live_summary": summary,
        "tables": tables_df,
        "indexes": indexes_df,
        "database_report": db_report,
        "benchmarks": bench_df,
    }


def run_predefined_readonly_query(query_key: str) -> tuple[pd.DataFrame, float]:
    """Execute one whitelisted read-only SQL demonstration query inside READ ONLY txn."""
    if query_key not in PREDEFINED_READONLY_QUERIES:
        raise ValueError(f"Unknown predefined query key: {query_key!r}")
    sql_str = PREDEFINED_READONLY_QUERIES[query_key]["sql"]
    engine = get_cached_db_engine()
    t0 = time.perf_counter()
    with read_only_connection(engine) as conn:
        df = pd.read_sql_query(text(sql_str), conn)
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return df, ms
