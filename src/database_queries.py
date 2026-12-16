"""Module 6 (Part C): Parameterized SQL Analytics, Dashboard DAL & Query Benchmarks.

Provides reusable, SQL-injection-safe query functions using SQLAlchemy `text()`
bound parameters for analytics, SQL-level metric verification, and future
Module 7 Streamlit dashboard consumption.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any, Sequence

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.database import create_db_engine, load_database_config


DEFAULT_BENCHMARKS_CSV_PATH = Path("results/database_query_benchmarks.csv")


def get_database_summary(engine: Engine) -> dict[str, Any]:
    """Return high-level row counts, valid observation stats, and DB size."""
    sql = text(
        """
        SELECT
            (SELECT COUNT(*) FROM meters) AS total_meters,
            (SELECT COUNT(*) FROM hourly_energy) AS hourly_energy_rows,
            (SELECT COUNT(*) FROM hourly_energy WHERE is_valid_target = TRUE) AS valid_hourly_observations,
            (SELECT COUNT(*) FROM forecast_predictions) AS forecast_prediction_rows,
            (SELECT COUNT(*) FROM anomaly_monitoring) AS anomaly_monitoring_rows,
            (SELECT COUNT(*) FROM anomaly_monitoring WHERE candidate_alert = TRUE) AS candidate_alerts,
            (SELECT COUNT(*) FROM anomaly_monitoring WHERE validated_alert = TRUE) AS validated_alerts,
            pg_database_size(current_database()) AS database_size_bytes,
            pg_size_pretty(pg_database_size(current_database())) AS database_size_pretty
        """
    )
    with engine.connect() as conn:
        row = conn.execute(sql).mappings().one()
    return {k: (int(v) if isinstance(v, (int,)) else str(v)) for k, v in row.items()}


def get_available_meters(engine: Engine) -> pd.DataFrame:
    """Return all registered meters sorted by meter_id."""
    sql = text(
        """
        SELECT meter_id, estimated_activation_ts, dataset_source, unit, sampling_interval_minutes
        FROM meters
        ORDER BY meter_id
        """
    )
    with engine.connect() as conn:
        return pd.read_sql_query(sql, conn)


def get_meter_statistics(engine: Engine) -> pd.DataFrame:
    """Return per-meter valid observation count and descriptive load summary."""
    sql = text(
        """
        SELECT
            m.meter_id,
            m.estimated_activation_ts,
            COUNT(*) FILTER (WHERE h.is_valid_target) AS valid_hours,
            COUNT(*) FILTER (WHERE NOT h.is_valid_target) AS invalid_hours,
            ROUND((AVG(h.load_kw) FILTER (WHERE h.is_valid_target))::numeric, 4) AS avg_load_kw,
            ROUND((MIN(h.load_kw) FILTER (WHERE h.is_valid_target))::numeric, 4) AS min_load_kw,
            ROUND((MAX(h.load_kw) FILTER (WHERE h.is_valid_target))::numeric, 4) AS max_load_kw
        FROM meters m
        JOIN hourly_energy h ON h.meter_id = m.meter_id
        GROUP BY m.meter_id, m.estimated_activation_ts
        ORDER BY m.meter_id
        """
    )
    with engine.connect() as conn:
        return pd.read_sql_query(sql, conn)


def get_consumption_trends(
    engine: Engine,
    granularity: str = "month",
    meter_id: str | None = None,
) -> pd.DataFrame:
    """Return daily or monthly valid electricity load trends (right-endpoint adjusted)."""
    if granularity not in ("day", "month"):
        raise ValueError(f"Unsupported granularity '{granularity}'; use 'day' or 'month'.")

    trunc_unit = "day" if granularity == "day" else "month"
    where_clauses = ["is_valid_target = TRUE"]
    params: dict[str, Any] = {}
    if meter_id is not None:
        where_clauses.append("meter_id = :meter_id")
        params["meter_id"] = meter_id

    where_sql = " AND ".join(where_clauses)
    sql = text(
        f"""
        SELECT
            DATE_TRUNC('{trunc_unit}', timestamp - INTERVAL '1 hour')::date AS consumption_period,
            COUNT(*) AS valid_observations,
            ROUND(AVG(load_kw)::numeric, 4) AS mean_load_kw,
            ROUND(SUM(load_kw)::numeric, 2) AS total_kwh_equivalent
        FROM hourly_energy
        WHERE {where_sql}
        GROUP BY DATE_TRUNC('{trunc_unit}', timestamp - INTERVAL '1 hour')
        ORDER BY consumption_period
        """
    )
    with engine.connect() as conn:
        return pd.read_sql_query(sql, conn, params=params)


def get_load_history(
    engine: Engine,
    meter_id: str,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    valid_only: bool = False,
    limit: int = 10000,
) -> pd.DataFrame:
    """Return bounded hourly load history for a single meter and optional date range."""
    if limit <= 0 or limit > 100000:
        raise ValueError("`limit` must be between 1 and 100000.")

    where_clauses = ["meter_id = :meter_id"]
    params: dict[str, Any] = {"meter_id": meter_id, "limit": int(limit)}
    if start_date is not None:
        where_clauses.append("timestamp >= :start_ts")
        params["start_ts"] = pd.to_datetime(start_date)
    if end_date is not None:
        where_clauses.append("timestamp <= :end_ts")
        params["end_ts"] = pd.to_datetime(end_date)
    if valid_only:
        where_clauses.append("is_valid_target = TRUE")

    where_sql = " AND ".join(where_clauses)
    sql = text(
        f"""
        SELECT
            meter_id,
            timestamp,
            load_kw,
            valid_readings,
            is_active,
            is_dst_affected,
            is_valid_target
        FROM hourly_energy
        WHERE {where_sql}
        ORDER BY timestamp
        LIMIT :limit
        """
    )
    with engine.connect() as conn:
        return pd.read_sql_query(sql, conn, params=params)


def get_forecast_history(
    engine: Engine,
    meter_id: str,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    split: str | None = None,
    limit: int = 10000,
) -> pd.DataFrame:
    """Return bounded actual vs predicted forecast history for a meter."""
    if split is not None and split not in ("validation", "test"):
        raise ValueError(f"Invalid split: {split!r}")
    if limit <= 0 or limit > 100000:
        raise ValueError("`limit` must be between 1 and 100000.")

    where_clauses = ["meter_id = :meter_id"]
    params: dict[str, Any] = {"meter_id": meter_id, "limit": int(limit)}
    if split is not None:
        where_clauses.append("split = :split")
        params["split"] = split
    if start_date is not None:
        where_clauses.append("timestamp >= :start_ts")
        params["start_ts"] = pd.to_datetime(start_date)
    if end_date is not None:
        where_clauses.append("timestamp <= :end_ts")
        params["end_ts"] = pd.to_datetime(end_date)

    where_sql = " AND ".join(where_clauses)
    sql = text(
        f"""
        SELECT
            meter_id,
            timestamp,
            split,
            actual_load_kw,
            predicted_load_kw,
            residual_kw,
            absolute_error_kw,
            model_version
        FROM forecast_predictions
        WHERE {where_sql}
        ORDER BY timestamp
        LIMIT :limit
        """
    )
    with engine.connect() as conn:
        return pd.read_sql_query(sql, conn, params=params)


def get_sql_forecast_metrics(
    engine: Engine,
    split: str | None = None,
) -> pd.DataFrame:
    """Compute MAE, RMSE, WAPE, and mean signed error directly inside PostgreSQL."""
    if split is not None and split not in ("validation", "test"):
        raise ValueError(f"Invalid split: {split!r}")

    where_sql = "WHERE split = :split" if split is not None else ""
    params: dict[str, Any] = {"split": split} if split is not None else {}
    sql = text(
        f"""
        SELECT
            split,
            COUNT(*) AS total_observations,
            ROUND(AVG(absolute_error_kw)::numeric, 4) AS mae_kw,
            ROUND(SQRT(AVG(POWER(residual_kw, 2)))::numeric, 4) AS rmse_kw,
            ROUND((SUM(absolute_error_kw) / NULLIF(SUM(actual_load_kw), 0) * 100.0)::numeric, 4) AS wape_pct,
            ROUND(AVG(residual_kw)::numeric, 4) AS mean_signed_error_kw
        FROM forecast_predictions
        {where_sql}
        GROUP BY split
        ORDER BY split
        """
    )
    with engine.connect() as conn:
        return pd.read_sql_query(sql, conn, params=params)


def get_meter_wise_forecast_metrics_sql(
    engine: Engine,
    split: str = "test",
) -> pd.DataFrame:
    """Compute per-meter MAE, RMSE, and WAPE in PostgreSQL for a given split."""
    if split not in ("validation", "test"):
        raise ValueError(f"Invalid split: {split!r}")

    sql = text(
        """
        SELECT
            meter_id,
            COUNT(*) AS total_observations,
            ROUND(AVG(absolute_error_kw)::numeric, 4) AS mae_kw,
            ROUND(SQRT(AVG(POWER(residual_kw, 2)))::numeric, 4) AS rmse_kw,
            ROUND((SUM(absolute_error_kw) / NULLIF(SUM(actual_load_kw), 0) * 100.0)::numeric, 4) AS wape_pct
        FROM forecast_predictions
        WHERE split = :split
        GROUP BY meter_id
        ORDER BY meter_id
        """
    )
    with engine.connect() as conn:
        return pd.read_sql_query(sql, conn, params={"split": split})


def get_anomaly_alerts(
    engine: Engine,
    meter_id: str | None = None,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
    severity: str | None = None,
    validated_only: bool = True,
    limit: int = 1000,
) -> pd.DataFrame:
    """Return bounded, filtered unverified anomaly alerts for dashboard & investigation."""
    if severity is not None and severity not in ("none", "candidate_only", "low", "medium", "high"):
        raise ValueError(f"Invalid severity filter: {severity!r}")
    if limit <= 0 or limit > 50000:
        raise ValueError("`limit` must be between 1 and 50000.")

    where_clauses = ["validated_alert = TRUE" if validated_only else "candidate_alert = TRUE"]
    params: dict[str, Any] = {"limit": int(limit)}
    if meter_id is not None:
        where_clauses.append("meter_id = :meter_id")
        params["meter_id"] = meter_id
    if start_date is not None:
        where_clauses.append("timestamp >= :start_ts")
        params["start_ts"] = pd.to_datetime(start_date)
    if end_date is not None:
        where_clauses.append("timestamp <= :end_ts")
        params["end_ts"] = pd.to_datetime(end_date)
    if severity is not None:
        where_clauses.append("severity = :severity")
        params["severity"] = severity

    where_sql = " AND ".join(where_clauses)
    sql = text(
        f"""
        SELECT
            timestamp,
            meter_id,
            observed_load_kw,
            predicted_load_kw,
            residual_kw,
            robust_z_score,
            isolation_forest_score,
            candidate_alert,
            validated_alert,
            severity,
            suggested_review_reason
        FROM anomaly_monitoring
        WHERE {where_sql}
        ORDER BY timestamp DESC, meter_id
        LIMIT :limit
        """
    )
    with engine.connect() as conn:
        return pd.read_sql_query(sql, conn, params=params)


def get_anomaly_alert_summary(engine: Engine) -> dict[str, Any]:
    """Return aggregate candidate/validated/severity counts from anomaly_monitoring."""
    sql = text(
        """
        SELECT
            COUNT(*) AS total_monitored,
            COUNT(*) FILTER (WHERE candidate_alert) AS candidate_alerts,
            COUNT(*) FILTER (WHERE validated_alert) AS validated_alerts,
            COUNT(*) FILTER (WHERE severity = 'high') AS high_severity,
            COUNT(*) FILTER (WHERE severity = 'medium') AS medium_severity,
            COUNT(*) FILTER (WHERE severity = 'low') AS low_severity,
            COUNT(*) FILTER (WHERE severity = 'candidate_only') AS candidate_only
        FROM anomaly_monitoring
        """
    )
    with engine.connect() as conn:
        row = conn.execute(sql).mappings().one()
    return {k: int(v) for k, v in row.items()}


def get_top_residual_observations(
    engine: Engine,
    limit: int = 25,
) -> pd.DataFrame:
    """Return top observations ordered by absolute residual magnitude."""
    if limit <= 0 or limit > 1000:
        raise ValueError("`limit` must be between 1 and 1000.")
    sql = text(
        """
        SELECT
            timestamp,
            meter_id,
            observed_load_kw,
            predicted_load_kw,
            residual_kw,
            robust_z_score,
            isolation_forest_score,
            validated_alert,
            severity
        FROM anomaly_monitoring
        ORDER BY ABS(residual_kw) DESC
        LIMIT :limit
        """
    )
    with engine.connect() as conn:
        return pd.read_sql_query(sql, conn, params={"limit": int(limit)})


def get_daily_anomaly_alert_counts(engine: Engine, limit: int = 365) -> pd.DataFrame:
    """Return daily candidate and validated alert counts across monitored days."""
    sql = text(
        """
        SELECT
            (timestamp - INTERVAL '1 hour')::date AS consumption_date,
            COUNT(*) FILTER (WHERE candidate_alert) AS candidate_alerts,
            COUNT(*) FILTER (WHERE validated_alert) AS validated_alerts
        FROM anomaly_monitoring
        WHERE candidate_alert = TRUE
        GROUP BY (timestamp - INTERVAL '1 hour')::date
        ORDER BY consumption_date
        LIMIT :limit
        """
    )
    with engine.connect() as conn:
        return pd.read_sql_query(sql, conn, params={"limit": int(limit)})


def get_model_metrics(engine: Engine) -> pd.DataFrame:
    """Return persisted JSONB model evaluation metrics and provenance."""
    sql = text(
        """
        SELECT metric_id, model_name, evaluation_scope, metrics, provenance, recorded_at
        FROM model_metrics
        ORDER BY metric_id
        """
    )
    with engine.connect() as conn:
        return pd.read_sql_query(sql, conn)


def _extract_scan_nodes(plan_node: dict[str, Any]) -> list[str]:
    """Recursively collect physical PostgreSQL scan/access node types from EXPLAIN JSON."""
    nodes = [str(plan_node.get("Node Type", ""))]
    for child in plan_node.get("Plans", []):
        nodes.extend(_extract_scan_nodes(child))
    return nodes


def explain_analyze_query(
    engine: Engine,
    query_name: str,
    sql_text: str,
    params: dict[str, Any] | None = None,
    repeats: int = 3,
    phase: str = "indexed",
) -> dict[str, Any]:
    """Run EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) over `repeats` warmed runs."""
    exec_times: list[float] = []
    plan_times: list[float] = []
    scan_nodes: list[str] = []
    actual_rows = 0

    explain_sql = text(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {sql_text}")
    bound = params or {}

    with engine.connect() as conn:
        for _ in range(repeats):
            raw_plan = conn.execute(explain_sql, bound).scalar_one()
            # Psycopg 3 returns parsed JSON list or string depending on driver adapter
            plan_doc = raw_plan[0] if isinstance(raw_plan, list) else raw_plan
            plan_times.append(float(plan_doc["Planning Time"]))
            exec_times.append(float(plan_doc["Execution Time"]))
            actual_rows = int(plan_doc["Plan"].get("Actual Rows", 0))
            scan_nodes = _extract_scan_nodes(plan_doc["Plan"])

    return {
        "query_name": query_name,
        "phase": phase,
        "repeats": repeats,
        "planning_time_ms_median": round(float(pd.Series(plan_times).median()), 4),
        "execution_time_ms_min": round(min(exec_times), 4),
        "execution_time_ms_median": round(float(pd.Series(exec_times).median()), 4),
        "execution_time_ms_mean": round(float(pd.Series(exec_times).mean()), 4),
        "actual_rows_returned": actual_rows,
        "plan_nodes": " -> ".join(scan_nodes),
    }


def run_representative_query_benchmarks(
    engine: Engine,
    output_csv_path: str | Path = DEFAULT_BENCHMARKS_CSV_PATH,
    repeats: int = 3,
    phase: str = "indexed",
    append_to_csv: bool = False,
) -> pd.DataFrame:
    """Benchmark representative Module 6 analytical and dashboard queries with EXPLAIN ANALYZE."""
    queries = [
        (
            "q1_meter_date_range_pk_lookup",
            """
            SELECT timestamp, load_kw, is_valid_target
            FROM hourly_energy
            WHERE meter_id = :meter_id
              AND timestamp BETWEEN :start_ts AND :end_ts
            ORDER BY timestamp
            """,
            {
                "meter_id": "MT_008",
                "start_ts": pd.Timestamp("2014-07-01 01:00:00"),
                "end_ts": pd.Timestamp("2014-07-31 23:00:00"),
            },
        ),
        (
            "q2_cross_meter_timestamp_aggregation",
            """
            SELECT DATE_TRUNC('day', timestamp - INTERVAL '1 hour')::date AS day,
                   AVG(load_kw) AS mean_kw
            FROM hourly_energy
            WHERE is_valid_target = TRUE
              AND timestamp BETWEEN :start_ts AND :end_ts
            GROUP BY 1
            ORDER BY 1
            """,
            {
                "start_ts": pd.Timestamp("2014-01-01 01:00:00"),
                "end_ts": pd.Timestamp("2014-06-30 23:00:00"),
            },
        ),
        (
            "q3_test_split_forecast_metrics",
            """
            SELECT meter_id, AVG(absolute_error_kw) AS mae_kw
            FROM forecast_predictions
            WHERE split = :split
            GROUP BY meter_id
            ORDER BY meter_id
            """,
            {"split": "test"},
        ),
        (
            "q4_validated_high_severity_alerts",
            """
            SELECT timestamp, meter_id, observed_load_kw, predicted_load_kw, robust_z_score
            FROM anomaly_monitoring
            WHERE validated_alert = TRUE
              AND severity = :severity
            ORDER BY timestamp DESC
            LIMIT 100
            """,
            {"severity": "high"},
        ),
    ]

    rows = [
        explain_analyze_query(
            engine=engine,
            query_name=name,
            sql_text=sql_txt,
            params=params,
            repeats=repeats,
            phase=phase,
        )
        for name, sql_txt, params in queries
    ]
    df = pd.DataFrame(rows)
    out_p = Path(output_csv_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if append_to_csv and out_p.exists():
        existing = pd.read_csv(out_p)
        df = pd.concat([existing, df], ignore_index=True)
    df.to_csv(out_p, index=False)
    return df


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to run representative analytics & EXPLAIN ANALYZE benchmarks."""
    parser = argparse.ArgumentParser(
        description="Run SQL analytics summary and EXPLAIN ANALYZE benchmarks."
    )
    parser.add_argument("--benchmarks-csv", type=Path, default=DEFAULT_BENCHMARKS_CSV_PATH)
    args = parser.parse_args(argv)

    cfg = load_database_config()
    engine = create_db_engine(cfg)
    try:
        summary = get_database_summary(engine)
        bench_df = run_representative_query_benchmarks(
            engine, output_csv_path=args.benchmarks_csv, repeats=3, phase="indexed"
        )
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return 1
    finally:
        engine.dispose()

    print("=" * 78)
    print("PowerGrid Intelligence — Module 6: SQL Analytics & Benchmarks")
    print("=" * 78)
    print(f"Summary: {summary}")
    print(bench_df.to_string(index=False))
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
