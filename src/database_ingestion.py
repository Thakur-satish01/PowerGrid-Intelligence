"""Module 6 (Part B): Idempotent PostgreSQL Ingestion & Integrity Verification.

Imports Module 2–5 outputs into PostgreSQL using:
1. Pre-import schema, count, and referential validation.
2. Fast Psycopg 3 `COPY FROM STDIN` into transaction-scoped `TEMP` staging tables.
3. Idempotent `ON CONFLICT (...) DO UPDATE` merges into production tables
   (never destructive `if_exists='replace'`).
4. Automatic rollback on any error.
5. Full post-ingestion integrity and SQL-vs-Python metric parity verification.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.anomaly_detection import validate_residuals_dataframe
from src.database import (
    DEFAULT_INDEXES_SQL_PATH,
    DEFAULT_SCHEMA_SQL_PATH,
    check_database_connectivity,
    create_db_engine,
    get_safe_connection_info,
    initialize_schema_and_indexes,
    load_database_config,
)
from src.feature_engineering import parse_strict_bool_series


DEFAULT_PREPROCESSING_REPORT_PATH = Path("results/preprocessing_report.json")
DEFAULT_HOURLY_CSV_PATH = Path("data/processed/hourly_energy.csv")
DEFAULT_VAL_PREDICTIONS_PATH = Path("results/validation_predictions.csv")
DEFAULT_TEST_PREDICTIONS_PATH = Path("results/forecast_predictions.csv")
DEFAULT_ALERTS_CSV_PATH = Path("results/anomaly_alerts.csv")
DEFAULT_FORECAST_METRICS_PATH = Path("results/forecast_metrics.json")
DEFAULT_BASELINE_METRICS_PATH = Path("results/baseline_metrics.json")
DEFAULT_ANOMALY_METRICS_PATH = Path("results/anomaly_metrics.json")
DEFAULT_DATABASE_REPORT_PATH = Path("results/database_report.json")


def _copy_df_to_temp_and_upsert(
    raw_conn: Any,
    df: pd.DataFrame,
    columns: Sequence[str],
    temp_table_sql: str,
    temp_table_name: str,
    upsert_sql: str,
) -> int:
    """Stream `df[columns]` via Psycopg 3 COPY into a TEMP table and upsert."""
    buf = io.StringIO()
    df[list(columns)].to_csv(buf, index=False, header=False, na_rep="\\N")
    payload = buf.getvalue()

    col_list = ", ".join(columns)
    with raw_conn.cursor() as cur:
        cur.execute(temp_table_sql)
        with cur.copy(
            f"COPY {temp_table_name} ({col_list}) FROM STDIN WITH (FORMAT csv, NULL '\\N')"
        ) as copy:
            copy.write(payload)
        cur.execute(upsert_sql)
    return int(len(df))


def load_and_validate_ingestion_sources(
    preprocessing_report_path: str | Path = DEFAULT_PREPROCESSING_REPORT_PATH,
    hourly_csv_path: str | Path = DEFAULT_HOURLY_CSV_PATH,
    val_predictions_path: str | Path = DEFAULT_VAL_PREDICTIONS_PATH,
    test_predictions_path: str | Path = DEFAULT_TEST_PREDICTIONS_PATH,
    alerts_csv_path: str | Path = DEFAULT_ALERTS_CSV_PATH,
    forecast_metrics_path: str | Path = DEFAULT_FORECAST_METRICS_PATH,
    baseline_metrics_path: str | Path = DEFAULT_BASELINE_METRICS_PATH,
    anomaly_metrics_path: str | Path = DEFAULT_ANOMALY_METRICS_PATH,
) -> dict[str, Any]:
    """Read and validate all Module 2–5 source files before touching PostgreSQL."""
    for p in (
        preprocessing_report_path,
        hourly_csv_path,
        val_predictions_path,
        test_predictions_path,
        alerts_csv_path,
        forecast_metrics_path,
        baseline_metrics_path,
        anomaly_metrics_path,
    ):
        if not Path(p).exists():
            raise FileNotFoundError(f"Required ingestion source file missing: '{p}'")

    prep_json = json.loads(Path(preprocessing_report_path).read_text(encoding="utf-8"))
    forecast_json = json.loads(Path(forecast_metrics_path).read_text(encoding="utf-8"))
    baseline_json = json.loads(Path(baseline_metrics_path).read_text(encoding="utf-8"))
    anomaly_json = json.loads(Path(anomaly_metrics_path).read_text(encoding="utf-8"))

    # 1. Meters DataFrame
    activation_map: dict[str, str | None] = prep_json.get("meter_activation_timestamps", {})
    if not activation_map:
        raise ValueError("`meter_activation_timestamps` missing from preprocessing_report.json")

    meters_df = pd.DataFrame(
        [
            {
                "meter_id": meter_id,
                "estimated_activation_ts": ts,
                "dataset_source": "UCI ElectricityLoadDiagrams20112014",
                "unit": "kW",
                "sampling_interval_minutes": 15,
                "notes": "Public UCI customer smart meter (not Delhi Transco substation).",
            }
            for meter_id, ts in sorted(activation_map.items())
        ]
    )

    # 2. Hourly Energy DataFrame (strict booleans, SQL NULL preserved for NaNs)
    hourly_df = pd.read_csv(
        hourly_csv_path,
        dtype={
            "timestamp": "string",
            "meter_id": "string",
            "load_kw": "float64",
            "valid_readings": "int16",
            "is_active": "string",
            "is_dst_affected": "string",
            "is_valid_target": "string",
        },
        keep_default_na=True,
    )
    hourly_df["timestamp"] = pd.to_datetime(hourly_df["timestamp"], errors="coerce")
    if hourly_df["timestamp"].isna().any():
        raise ValueError("Invalid timestamps detected in hourly_energy.csv")
    for bcol in ("is_active", "is_dst_affected", "is_valid_target"):
        hourly_df[bcol] = parse_strict_bool_series(hourly_df[bcol], bcol)
    if hourly_df.duplicated(subset=["meter_id", "timestamp"]).any():
        raise ValueError("Duplicate (meter_id, timestamp) in hourly_energy.csv")
    if (hourly_df["load_kw"].dropna() < 0).any():
        raise ValueError("Negative load_kw detected in hourly_energy.csv")

    # 3. Forecast Predictions (validation + test)
    val_preds = validate_residuals_dataframe(pd.read_csv(val_predictions_path), str(val_predictions_path))
    test_preds = validate_residuals_dataframe(pd.read_csv(test_predictions_path), str(test_predictions_path))
    forecasts_df = pd.concat([val_preds, test_preds], ignore_index=True)
    if forecasts_df.duplicated(subset=["meter_id", "timestamp"]).any():
        raise ValueError("Duplicate (meter_id, timestamp) across validation and test forecasts.")
    forecasts_df["model_version"] = str(
        forecast_json.get("selected_model", {}).get("config_name", "cfg_03_deep_d8_reg")
    )

    # 4. Anomaly Monitoring Alerts (original unlabelled Jul–Dec 2014)
    alerts_df = pd.read_csv(
        alerts_csv_path,
        dtype={
            "timestamp": "string",
            "meter_id": "string",
            "observed_load_kw": "float64",
            "predicted_load_kw": "float64",
            "residual_kw": "float64",
            "robust_z_score": "float64",
            "isolation_forest_score": "float64",
            "candidate_alert": "string",
            "validated_alert": "string",
            "severity": "string",
            "suggested_review_reason": "string",
        },
    )
    alerts_df["timestamp"] = pd.to_datetime(alerts_df["timestamp"], errors="coerce")
    if alerts_df["timestamp"].isna().any():
        raise ValueError("Invalid timestamps detected in anomaly_alerts.csv")
    for bcol in ("candidate_alert", "validated_alert"):
        alerts_df[bcol] = parse_strict_bool_series(alerts_df[bcol], bcol)
    if (alerts_df["validated_alert"] & (~alerts_df["candidate_alert"])).any():
        raise ValueError("Validated alerts must be a subset of candidate alerts.")
    if alerts_df.duplicated(subset=["meter_id", "timestamp"]).any():
        raise ValueError("Duplicate (meter_id, timestamp) in anomaly_alerts.csv")

    det_cfg = anomaly_json.get("selected_detector", {})
    if_name = det_cfg.get("isolation_forest_config", {}).get("config_name", "if_alt_200_512_p97")
    z_thr = det_cfg.get("stage2_abs_robust_z_threshold", 4.0)
    alerts_df["detector_version"] = f"{if_name}_z{z_thr}"

    # Verify referential key alignment prior to DB commit
    hourly_keys = pd.MultiIndex.from_frame(hourly_df[["meter_id", "timestamp"]].astype({"meter_id": str}))
    forecast_keys = pd.MultiIndex.from_frame(forecasts_df[["meter_id", "timestamp"]].astype({"meter_id": str}))
    alert_keys = pd.MultiIndex.from_frame(alerts_df[["meter_id", "timestamp"]].astype({"meter_id": str}))

    if not forecast_keys.isin(hourly_keys).all():
        raise ValueError("Foreign key mismatch: some forecast_predictions keys absent from hourly_energy.")
    if not alert_keys.isin(forecast_keys).all():
        raise ValueError("Foreign key mismatch: some anomaly_monitoring keys absent from forecast_predictions.")

    # 5. Model Metrics JSONB rows
    metric_rows = [
        {
            "metric_id": "xgboost_validation",
            "model_name": forecast_json["selected_model"]["config_name"],
            "evaluation_scope": "validation_jan_jun_2014",
            "metrics": forecast_json["validation_metrics"],
            "provenance": forecast_json["selected_model"],
        },
        {
            "metric_id": "xgboost_test",
            "model_name": forecast_json["selected_model"]["config_name"],
            "evaluation_scope": "test_jul_dec_2014",
            "metrics": forecast_json["test_metrics"],
            "provenance": {
                "selected_model": forecast_json["selected_model"],
                "improvements_vs_baselines": forecast_json["test_improvements_vs_baselines"],
            },
        },
        {
            "metric_id": "baselines_validation",
            "model_name": "lag_baselines",
            "evaluation_scope": "validation_jan_jun_2014",
            "metrics": baseline_json["validation"],
            "provenance": {"task": baseline_json["evaluation_task"]},
        },
        {
            "metric_id": "baselines_test",
            "model_name": "lag_baselines",
            "evaluation_scope": "test_jul_dec_2014",
            "metrics": baseline_json["test"],
            "provenance": {"task": baseline_json["evaluation_task"]},
        },
        {
            "metric_id": "anomaly_benchmark_final",
            "model_name": if_name,
            "evaluation_scope": "semi_synthetic_benchmark_jul_dec_2014",
            "metrics": anomaly_json["final_benchmark_results"],
            "provenance": anomaly_json["methodology_and_disclosure"],
        },
        {
            "metric_id": "anomaly_monitoring_original",
            "model_name": if_name,
            "evaluation_scope": "original_unlabelled_jul_dec_2014",
            "metrics": anomaly_json["original_unlabelled_monitoring_jul_dec_2014"],
            "provenance": anomaly_json["selected_detector"],
        },
    ]

    return {
        "meters_df": meters_df,
        "hourly_df": hourly_df,
        "forecasts_df": forecasts_df,
        "alerts_df": alerts_df,
        "metric_rows": metric_rows,
        "source_counts": {
            "meters": int(len(meters_df)),
            "hourly_energy": int(len(hourly_df)),
            "forecast_validation": int(len(val_preds)),
            "forecast_test": int(len(test_preds)),
            "forecast_predictions_total": int(len(forecasts_df)),
            "anomaly_monitoring": int(len(alerts_df)),
            "model_metrics": int(len(metric_rows)),
        },
        "expected_python_metrics": {
            "test_mae_kw": forecast_json["test_metrics"]["mae_kw"],
            "test_rmse_kw": forecast_json["test_metrics"]["rmse_kw"],
            "candidate_alerts": anomaly_json["original_unlabelled_monitoring_jul_dec_2014"]["candidate_alert_count"],
            "validated_alerts": anomaly_json["original_unlabelled_monitoring_jul_dec_2014"]["validated_alert_count"],
            "high_severity_alerts": anomaly_json["original_unlabelled_monitoring_jul_dec_2014"]["severity_breakdown"].get("high", 0),
            "medium_severity_alerts": anomaly_json["original_unlabelled_monitoring_jul_dec_2014"]["severity_breakdown"].get("medium", 0),
        },
    }


def ingest_snapshot_to_postgres(
    engine: Engine,
    sources: dict[str, Any],
) -> dict[str, Any]:
    """Execute idempotent staged COPY + ON CONFLICT ingestion inside one transaction."""
    t0 = time.perf_counter()

    meters_df: pd.DataFrame = sources["meters_df"]
    hourly_df: pd.DataFrame = sources["hourly_df"]
    forecasts_df: pd.DataFrame = sources["forecasts_df"]
    alerts_df: pd.DataFrame = sources["alerts_df"]
    metric_rows: list[dict[str, Any]] = sources["metric_rows"]

    raw_conn = engine.raw_connection()
    try:
        # Step 1: meters
        _copy_df_to_temp_and_upsert(
            raw_conn=raw_conn,
            df=meters_df,
            columns=("meter_id", "estimated_activation_ts", "dataset_source", "unit", "sampling_interval_minutes", "notes"),
            temp_table_sql="""
                CREATE TEMP TABLE tmp_meters (
                    meter_id TEXT,
                    estimated_activation_ts TIMESTAMP WITHOUT TIME ZONE,
                    dataset_source TEXT,
                    unit TEXT,
                    sampling_interval_minutes SMALLINT,
                    notes TEXT
                ) ON COMMIT DROP
            """,
            temp_table_name="tmp_meters",
            upsert_sql="""
                INSERT INTO meters (meter_id, estimated_activation_ts, dataset_source, unit, sampling_interval_minutes, notes)
                SELECT meter_id, estimated_activation_ts, dataset_source, unit, sampling_interval_minutes, notes
                FROM tmp_meters
                ON CONFLICT (meter_id) DO UPDATE SET
                    estimated_activation_ts = EXCLUDED.estimated_activation_ts,
                    dataset_source = EXCLUDED.dataset_source,
                    unit = EXCLUDED.unit,
                    sampling_interval_minutes = EXCLUDED.sampling_interval_minutes,
                    notes = EXCLUDED.notes
            """,
        )

        # Step 2: hourly_energy
        _copy_df_to_temp_and_upsert(
            raw_conn=raw_conn,
            df=hourly_df,
            columns=("meter_id", "timestamp", "load_kw", "valid_readings", "is_active", "is_dst_affected", "is_valid_target"),
            temp_table_sql="""
                CREATE TEMP TABLE tmp_hourly_energy (
                    meter_id TEXT,
                    timestamp TIMESTAMP WITHOUT TIME ZONE,
                    load_kw DOUBLE PRECISION,
                    valid_readings SMALLINT,
                    is_active BOOLEAN,
                    is_dst_affected BOOLEAN,
                    is_valid_target BOOLEAN
                ) ON COMMIT DROP
            """,
            temp_table_name="tmp_hourly_energy",
            upsert_sql="""
                INSERT INTO hourly_energy (meter_id, timestamp, load_kw, valid_readings, is_active, is_dst_affected, is_valid_target)
                SELECT meter_id, timestamp, load_kw, valid_readings, is_active, is_dst_affected, is_valid_target
                FROM tmp_hourly_energy
                ON CONFLICT (meter_id, timestamp) DO UPDATE SET
                    load_kw = EXCLUDED.load_kw,
                    valid_readings = EXCLUDED.valid_readings,
                    is_active = EXCLUDED.is_active,
                    is_dst_affected = EXCLUDED.is_dst_affected,
                    is_valid_target = EXCLUDED.is_valid_target
            """,
        )

        # Step 3: forecast_predictions
        _copy_df_to_temp_and_upsert(
            raw_conn=raw_conn,
            df=forecasts_df,
            columns=("meter_id", "timestamp", "split", "actual_load_kw", "predicted_load_kw", "residual_kw", "absolute_error_kw", "model_version"),
            temp_table_sql="""
                CREATE TEMP TABLE tmp_forecast_predictions (
                    meter_id TEXT,
                    timestamp TIMESTAMP WITHOUT TIME ZONE,
                    split TEXT,
                    actual_load_kw DOUBLE PRECISION,
                    predicted_load_kw DOUBLE PRECISION,
                    residual_kw DOUBLE PRECISION,
                    absolute_error_kw DOUBLE PRECISION,
                    model_version TEXT
                ) ON COMMIT DROP
            """,
            temp_table_name="tmp_forecast_predictions",
            upsert_sql="""
                INSERT INTO forecast_predictions (meter_id, timestamp, split, actual_load_kw, predicted_load_kw, residual_kw, absolute_error_kw, model_version)
                SELECT meter_id, timestamp, split, actual_load_kw, predicted_load_kw, residual_kw, absolute_error_kw, model_version
                FROM tmp_forecast_predictions
                ON CONFLICT (meter_id, timestamp) DO UPDATE SET
                    split = EXCLUDED.split,
                    actual_load_kw = EXCLUDED.actual_load_kw,
                    predicted_load_kw = EXCLUDED.predicted_load_kw,
                    residual_kw = EXCLUDED.residual_kw,
                    absolute_error_kw = EXCLUDED.absolute_error_kw,
                    model_version = EXCLUDED.model_version
            """,
        )

        # Step 4: anomaly_monitoring
        _copy_df_to_temp_and_upsert(
            raw_conn=raw_conn,
            df=alerts_df,
            columns=(
                "meter_id",
                "timestamp",
                "observed_load_kw",
                "predicted_load_kw",
                "residual_kw",
                "robust_z_score",
                "isolation_forest_score",
                "candidate_alert",
                "validated_alert",
                "severity",
                "suggested_review_reason",
                "detector_version",
            ),
            temp_table_sql="""
                CREATE TEMP TABLE tmp_anomaly_monitoring (
                    meter_id TEXT,
                    timestamp TIMESTAMP WITHOUT TIME ZONE,
                    observed_load_kw DOUBLE PRECISION,
                    predicted_load_kw DOUBLE PRECISION,
                    residual_kw DOUBLE PRECISION,
                    robust_z_score DOUBLE PRECISION,
                    isolation_forest_score DOUBLE PRECISION,
                    candidate_alert BOOLEAN,
                    validated_alert BOOLEAN,
                    severity TEXT,
                    suggested_review_reason TEXT,
                    detector_version TEXT
                ) ON COMMIT DROP
            """,
            temp_table_name="tmp_anomaly_monitoring",
            upsert_sql="""
                INSERT INTO anomaly_monitoring (
                    meter_id, timestamp, observed_load_kw, predicted_load_kw, residual_kw,
                    robust_z_score, isolation_forest_score, candidate_alert, validated_alert,
                    severity, suggested_review_reason, detector_version
                )
                SELECT
                    meter_id, timestamp, observed_load_kw, predicted_load_kw, residual_kw,
                    robust_z_score, isolation_forest_score, candidate_alert, validated_alert,
                    severity, suggested_review_reason, detector_version
                FROM tmp_anomaly_monitoring
                ON CONFLICT (meter_id, timestamp) DO UPDATE SET
                    observed_load_kw = EXCLUDED.observed_load_kw,
                    predicted_load_kw = EXCLUDED.predicted_load_kw,
                    residual_kw = EXCLUDED.residual_kw,
                    robust_z_score = EXCLUDED.robust_z_score,
                    isolation_forest_score = EXCLUDED.isolation_forest_score,
                    candidate_alert = EXCLUDED.candidate_alert,
                    validated_alert = EXCLUDED.validated_alert,
                    severity = EXCLUDED.severity,
                    suggested_review_reason = EXCLUDED.suggested_review_reason,
                    detector_version = EXCLUDED.detector_version
            """,
        )

        # Step 5: model_metrics (JSONB)
        with raw_conn.cursor() as cur:
            for row in metric_rows:
                cur.execute(
                    """
                    INSERT INTO model_metrics (metric_id, model_name, evaluation_scope, metrics, provenance)
                    VALUES (%s, %s, %s, %s::jsonb, %s::jsonb)
                    ON CONFLICT (metric_id) DO UPDATE SET
                        model_name = EXCLUDED.model_name,
                        evaluation_scope = EXCLUDED.evaluation_scope,
                        metrics = EXCLUDED.metrics,
                        provenance = EXCLUDED.provenance,
                        recorded_at = NOW()
                    """,
                    (
                        row["metric_id"],
                        row["model_name"],
                        row["evaluation_scope"],
                        json.dumps(row["metrics"]),
                        json.dumps(row["provenance"]),
                    ),
                )

        raw_conn.commit()
    except Exception:
        raw_conn.rollback()
        raise
    finally:
        raw_conn.close()

    return {
        "ingestion_seconds": round(time.perf_counter() - t0, 4),
        "rows_processed": sources["source_counts"],
    }


def verify_database_integrity(
    engine: Engine,
    sources: dict[str, Any],
) -> dict[str, Any]:
    """Verify table counts, NULL preservation, FK consistency, alerts, and SQL/Python parity."""
    with engine.connect() as conn:
        counts = conn.execute(
            text(
                """
                SELECT
                    (SELECT COUNT(*) FROM meters) AS meters,
                    (SELECT COUNT(*) FROM hourly_energy) AS hourly_energy,
                    (SELECT COUNT(*) FROM forecast_predictions) AS forecast_predictions,
                    (SELECT COUNT(*) FROM anomaly_monitoring) AS anomaly_monitoring,
                    (SELECT COUNT(*) FROM model_metrics) AS model_metrics
                """
            )
        ).mappings().one()

        hourly_checks = conn.execute(
            text(
                """
                SELECT
                    COUNT(*) FILTER (WHERE is_valid_target) AS valid_hourly,
                    COUNT(*) FILTER (WHERE load_kw IS NULL) AS null_load_rows,
                    COUNT(*) FILTER (WHERE load_kw = 0.0 AND NOT is_active) AS pre_active_zero_rows
                FROM hourly_energy
                """
            )
        ).mappings().one()

        split_counts = {
            row["split"]: int(row["cnt"])
            for row in conn.execute(
                text("SELECT split, COUNT(*) AS cnt FROM forecast_predictions GROUP BY split")
            ).mappings()
        }

        sql_test_metrics = conn.execute(
            text(
                """
                SELECT
                    ROUND(AVG(absolute_error_kw)::numeric, 4) AS mae_kw,
                    ROUND(SQRT(AVG(POWER(residual_kw, 2)))::numeric, 4) AS rmse_kw
                FROM forecast_predictions
                WHERE split = 'test'
                """
            )
        ).mappings().one()

        alert_checks = conn.execute(
            text(
                """
                SELECT
                    COUNT(*) FILTER (WHERE candidate_alert) AS candidate_alerts,
                    COUNT(*) FILTER (WHERE validated_alert) AS validated_alerts,
                    COUNT(*) FILTER (WHERE severity = 'high') AS high_severity,
                    COUNT(*) FILTER (WHERE severity = 'medium') AS medium_severity,
                    COUNT(*) FILTER (WHERE validated_alert AND NOT candidate_alert) AS subset_violations
                FROM anomaly_monitoring
                """
            )
        ).mappings().one()

        orphan_checks = conn.execute(
            text(
                """
                SELECT
                    (SELECT COUNT(*) FROM hourly_energy h LEFT JOIN meters m ON h.meter_id = m.meter_id WHERE m.meter_id IS NULL) AS orphan_hourly,
                    (SELECT COUNT(*) FROM forecast_predictions f LEFT JOIN hourly_energy h ON f.meter_id = h.meter_id AND f.timestamp = h.timestamp WHERE h.meter_id IS NULL) AS orphan_forecasts,
                    (SELECT COUNT(*) FROM anomaly_monitoring a LEFT JOIN forecast_predictions f ON a.meter_id = f.meter_id AND a.timestamp = f.timestamp WHERE f.meter_id IS NULL) AS orphan_anomalies
                """
            )
        ).mappings().one()

        storage_row = conn.execute(
            text(
                """
                SELECT
                    pg_database_size(current_database()) AS db_bytes,
                    pg_size_pretty(pg_database_size(current_database())) AS db_pretty
                """
            )
        ).mappings().one()

        table_sizes = [
            {
                "table_name": str(r["relname"]),
                "total_bytes": int(r["total_bytes"]),
                "table_bytes": int(r["table_bytes"]),
                "index_bytes": int(r["index_bytes"]),
                "total_pretty": str(r["total_pretty"]),
                "index_pretty": str(r["index_pretty"]),
            }
            for r in conn.execute(
                text(
                    """
                    SELECT
                        c.relname,
                        pg_total_relation_size(c.oid) AS total_bytes,
                        pg_relation_size(c.oid) AS table_bytes,
                        pg_indexes_size(c.oid) AS index_bytes,
                        pg_size_pretty(pg_total_relation_size(c.oid)) AS total_pretty,
                        pg_size_pretty(pg_indexes_size(c.oid)) AS index_pretty
                    FROM pg_class c
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    WHERE n.nspname = current_schema() AND c.relkind = 'r'
                    ORDER BY pg_total_relation_size(c.oid) DESC
                    """
                )
            ).mappings()
        ]

        index_sizes = [
            {
                "table_name": str(r["tablename"]),
                "index_name": str(r["indexname"]),
                "index_bytes": int(r["idx_bytes"]),
                "index_pretty": str(r["idx_pretty"]),
            }
            for r in conn.execute(
                text(
                    """
                    SELECT
                        tablename,
                        indexname,
                        pg_relation_size((quote_ident(schemaname) || '.' || quote_ident(indexname))::regclass) AS idx_bytes,
                        pg_size_pretty(pg_relation_size((quote_ident(schemaname) || '.' || quote_ident(indexname))::regclass)) AS idx_pretty
                    FROM pg_indexes
                    WHERE schemaname = current_schema()
                    ORDER BY pg_relation_size((quote_ident(schemaname) || '.' || quote_ident(indexname))::regclass) DESC
                    """
                )
            ).mappings()
        ]

    src_counts = sources["source_counts"]
    exp_py = sources["expected_python_metrics"]

    sql_mae = float(sql_test_metrics["mae_kw"])
    sql_rmse = float(sql_test_metrics["rmse_kw"])
    mae_diff = round(abs(sql_mae - float(exp_py["test_mae_kw"])), 6)
    rmse_diff = round(abs(sql_rmse - float(exp_py["test_rmse_kw"])), 6)

    checks_passed = (
        int(counts["meters"]) == src_counts["meters"]
        and int(counts["hourly_energy"]) == src_counts["hourly_energy"]
        and int(counts["forecast_predictions"]) == src_counts["forecast_predictions_total"]
        and int(counts["anomaly_monitoring"]) == src_counts["anomaly_monitoring"]
        and int(counts["model_metrics"]) == src_counts["model_metrics"]
        and int(hourly_checks["pre_active_zero_rows"]) == 0
        and int(alert_checks["subset_violations"]) == 0
        and int(orphan_checks["orphan_hourly"]) == 0
        and int(orphan_checks["orphan_forecasts"]) == 0
        and int(orphan_checks["orphan_anomalies"]) == 0
        and int(alert_checks["candidate_alerts"]) == exp_py["candidate_alerts"]
        and int(alert_checks["validated_alerts"]) == exp_py["validated_alerts"]
        and int(alert_checks["high_severity"]) == exp_py["high_severity_alerts"]
        and int(alert_checks["medium_severity"]) == exp_py["medium_severity_alerts"]
        and mae_diff <= 1e-3
        and rmse_diff <= 1e-3
    )

    return {
        "all_integrity_checks_passed": bool(checks_passed),
        "table_counts": {k: int(v) for k, v in counts.items()},
        "hourly_integrity": {k: int(v) for k, v in hourly_checks.items()},
        "forecast_split_counts": split_counts,
        "anomaly_alert_checks": {k: int(v) for k, v in alert_checks.items()},
        "orphan_foreign_keys": {k: int(v) for k, v in orphan_checks.items()},
        "sql_vs_python_test_metric_parity": {
            "python_test_mae_kw": exp_py["test_mae_kw"],
            "sql_test_mae_kw": sql_mae,
            "mae_abs_diff_kw": mae_diff,
            "python_test_rmse_kw": exp_py["test_rmse_kw"],
            "sql_test_rmse_kw": sql_rmse,
            "rmse_abs_diff_kw": rmse_diff,
        },
        "storage": {
            "database_size_bytes": int(storage_row["db_bytes"]),
            "database_size_pretty": str(storage_row["db_pretty"]),
            "tables": table_sizes,
            "indexes": index_sizes,
        },
    }


def run_ingestion_pipeline(
    verify_idempotency: bool = True,
    report_json_path: str | Path = DEFAULT_DATABASE_REPORT_PATH,
) -> dict[str, Any]:
    """Connect, create schema/indexes, ingest, verify idempotency, and write report."""
    cfg = load_database_config(role="ingest")
    engine = create_db_engine(cfg)
    try:
        conn_info = check_database_connectivity(engine)
        ddl_info = initialize_schema_and_indexes(
            engine,
            schema_sql_path=DEFAULT_SCHEMA_SQL_PATH,
            indexes_sql_path=DEFAULT_INDEXES_SQL_PATH,
        )
        sources = load_and_validate_ingestion_sources()
        first_run = ingest_snapshot_to_postgres(engine, sources)
        verification_after_first = verify_database_integrity(engine, sources)

        idempotency_info: dict[str, Any] = {"tested": False}
        if verify_idempotency:
            second_run = ingest_snapshot_to_postgres(engine, sources)
            verification_after_second = verify_database_integrity(engine, sources)
            idempotency_info = {
                "tested": True,
                "second_ingestion_seconds": second_run["ingestion_seconds"],
                "counts_identical": (
                    verification_after_first["table_counts"]
                    == verification_after_second["table_counts"]
                ),
                "table_counts_after_second_run": verification_after_second["table_counts"],
            }

        report = {
            "connection_summary": get_safe_connection_info(cfg),
            "server_context": conn_info,
            "ddl_execution": ddl_info,
            "first_ingestion": first_run,
            "idempotency_verification": idempotency_info,
            "integrity_verification": verification_after_first,
        }
        out_p = Path(report_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        engine.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Module 6 PostgreSQL ingestion & verification."""
    parser = argparse.ArgumentParser(
        description="Ingest PowerGrid Intelligence snapshot into PostgreSQL."
    )
    parser.add_argument(
        "--skip-idempotency-recheck",
        action="store_true",
        help="Skip running the second ingestion pass for idempotency verification.",
    )
    args = parser.parse_args(argv)

    try:
        report = run_ingestion_pipeline(
            verify_idempotency=not args.skip_idempotency_recheck
        )
    except (ConnectionError, FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    iv = report["integrity_verification"]
    print("=" * 78)
    print("PowerGrid Intelligence — Module 6: PostgreSQL Ingestion & Verification")
    print("=" * 78)
    print(f"Database / User     : {report['server_context']['current_database']} / {report['server_context']['current_user']}")
    print(f"Table Counts        : {iv['table_counts']}")
    print(f"Ingestion Time (s)  : {report['first_ingestion']['ingestion_seconds']}")
    print(f"Idempotent Re-run   : {report['idempotency_verification'].get('counts_identical')}")
    print(f"SQL vs Py Test MAE  : {iv['sql_vs_python_test_metric_parity']['sql_test_mae_kw']} vs "
          f"{iv['sql_vs_python_test_metric_parity']['python_test_mae_kw']} kW")
    print(f"Integrity Checks OK : {iv['all_integrity_checks_passed']}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
