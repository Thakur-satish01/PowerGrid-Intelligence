"""Unit and isolated-schema integration tests for Module 6 (`src/database_ingestion.py`)."""

import json
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from src.database import (
    DEFAULT_INDEXES_SQL_PATH,
    DEFAULT_SCHEMA_SQL_PATH,
    check_database_connectivity,
    create_db_engine,
    initialize_schema_and_indexes,
    load_database_config,
)
from src.database_ingestion import (
    ingest_snapshot_to_postgres,
    load_and_validate_ingestion_sources,
    verify_database_integrity,
)


TEST_SCHEMA = "test_powergrid_ingest_mod6"


def _create_mini_source_files(tmp_path: Path) -> dict[str, Path]:
    """Create consistent mini source files matching Module 2–5 schemas."""
    prep_json = tmp_path / "preprocessing_report.json"
    prep_json.write_text(
        json.dumps(
            {
                "meter_activation_timestamps": {
                    "MT_001": "2014-01-01T00:15:00",
                    "MT_002": None,
                }
            }
        ),
        encoding="utf-8",
    )

    hourly_csv = tmp_path / "hourly_energy.csv"
    pd.DataFrame(
        {
            "timestamp": [
                "2014-01-01 01:00:00",
                "2014-07-01 01:00:00",
                "2014-07-01 02:00:00",
                "2014-01-01 01:00:00",
            ],
            "meter_id": ["MT_001", "MT_001", "MT_001", "MT_002"],
            "load_kw": [20.0, 30.0, 40.0, None],
            "valid_readings": [4, 4, 4, 0],
            "is_active": ["True", "True", "True", "False"],
            "is_dst_affected": ["False", "False", "False", "False"],
            "is_valid_target": ["True", "True", "True", "False"],
        }
    ).to_csv(hourly_csv, index=False)

    val_csv = tmp_path / "validation_predictions.csv"
    pd.DataFrame(
        {
            "timestamp": ["2014-01-01 01:00:00"],
            "meter_id": ["MT_001"],
            "split": ["validation"],
            "actual_load_kw": [20.0],
            "predicted_load_kw": [18.0],
            "residual_kw": [2.0],
            "absolute_error_kw": [2.0],
        }
    ).to_csv(val_csv, index=False)

    test_csv = tmp_path / "forecast_predictions.csv"
    pd.DataFrame(
        {
            "timestamp": ["2014-07-01 01:00:00", "2014-07-01 02:00:00"],
            "meter_id": ["MT_001", "MT_001"],
            "split": ["test", "test"],
            "actual_load_kw": [30.0, 40.0],
            "predicted_load_kw": [27.0, 44.0],
            "residual_kw": [3.0, -4.0],
            "absolute_error_kw": [3.0, 4.0],
        }
    ).to_csv(test_csv, index=False)

    alerts_csv = tmp_path / "anomaly_alerts.csv"
    pd.DataFrame(
        {
            "timestamp": ["2014-07-01 01:00:00", "2014-07-01 02:00:00"],
            "meter_id": ["MT_001", "MT_001"],
            "observed_load_kw": [30.0, 40.0],
            "predicted_load_kw": [27.0, 44.0],
            "residual_kw": [3.0, -4.0],
            "robust_z_score": [1.5, -5.2],
            "isolation_forest_score": [0.40, 0.65],
            "candidate_alert": ["False", "True"],
            "validated_alert": ["False", "True"],
            "severity": ["none", "high"],
            "suggested_review_reason": ["No statistical anomaly flagged.", "Unverified high Z"],
        }
    ).to_csv(alerts_csv, index=False)

    forecast_json = tmp_path / "forecast_metrics.json"
    forecast_json.write_text(
        json.dumps(
            {
                "selected_model": {"config_name": "cfg_test"},
                "validation_metrics": {"mae_kw": 2.0, "rmse_kw": 2.0},
                "test_metrics": {"mae_kw": 3.5, "rmse_kw": 3.5355},
                "test_improvements_vs_baselines": {},
            }
        ),
        encoding="utf-8",
    )

    baseline_json = tmp_path / "baseline_metrics.json"
    baseline_json.write_text(
        json.dumps({"evaluation_task": "test", "validation": {}, "test": {}}),
        encoding="utf-8",
    )

    anomaly_json = tmp_path / "anomaly_metrics.json"
    anomaly_json.write_text(
        json.dumps(
            {
                "selected_detector": {
                    "isolation_forest_config": {"config_name": "if_test"},
                    "stage2_abs_robust_z_threshold": 4.0,
                },
                "methodology_and_disclosure": {},
                "final_benchmark_results": {},
                "original_unlabelled_monitoring_jul_dec_2014": {
                    "candidate_alert_count": 1,
                    "validated_alert_count": 1,
                    "severity_breakdown": {"high": 1, "medium": 0, "none": 1},
                },
            }
        ),
        encoding="utf-8",
    )

    return {
        "prep": prep_json,
        "hourly": hourly_csv,
        "val": val_csv,
        "test": test_csv,
        "alerts": alerts_csv,
        "forecast_json": forecast_json,
        "baseline_json": baseline_json,
        "anomaly_json": anomaly_json,
    }


def test_source_validation_rejects_bad_booleans_and_subset_violations(tmp_path: Path) -> None:
    """Validation catches 'validated_alert=True & candidate_alert=False' before DB write."""
    paths = _create_mini_source_files(tmp_path)
    sources = load_and_validate_ingestion_sources(
        preprocessing_report_path=paths["prep"],
        hourly_csv_path=paths["hourly"],
        val_predictions_path=paths["val"],
        test_predictions_path=paths["test"],
        alerts_csv_path=paths["alerts"],
        forecast_metrics_path=paths["forecast_json"],
        baseline_metrics_path=paths["baseline_json"],
        anomaly_metrics_path=paths["anomaly_json"],
    )
    assert sources["source_counts"]["hourly_energy"] == 4
    assert bool(sources["hourly_df"].loc[3, "is_active"]) is False

    # Inject subset violation into alerts CSV
    bad_alerts = pd.read_csv(paths["alerts"])
    bad_alerts.loc[0, "candidate_alert"] = False
    bad_alerts.loc[0, "validated_alert"] = True
    bad_alerts.to_csv(paths["alerts"], index=False)

    with pytest.raises(ValueError, match="subset of candidate alerts"):
        load_and_validate_ingestion_sources(
            preprocessing_report_path=paths["prep"],
            hourly_csv_path=paths["hourly"],
            val_predictions_path=paths["val"],
            test_predictions_path=paths["test"],
            alerts_csv_path=paths["alerts"],
            forecast_metrics_path=paths["forecast_json"],
            baseline_metrics_path=paths["baseline_json"],
            anomaly_metrics_path=paths["anomaly_json"],
        )


@pytest.fixture()
def isolated_ingest_engine():
    try:
        cfg = load_database_config(role="ingest")
        admin_engine = create_db_engine(cfg)
        check_database_connectivity(admin_engine)
    except Exception as exc:
        pytest.skip(f"PostgreSQL unavailable for integration tests: {exc}")

    with admin_engine.begin() as conn:
        conn.execute(text(f'DROP SCHEMA IF EXISTS "{TEST_SCHEMA}" CASCADE'))
        conn.execute(text(f'CREATE SCHEMA "{TEST_SCHEMA}"'))

    scoped = create_db_engine(cfg, schema=TEST_SCHEMA)
    try:
        initialize_schema_and_indexes(scoped, DEFAULT_SCHEMA_SQL_PATH, DEFAULT_INDEXES_SQL_PATH)
        yield scoped
    finally:
        scoped.dispose()
        with admin_engine.begin() as conn:
            conn.execute(text(f'DROP SCHEMA IF EXISTS "{TEST_SCHEMA}" CASCADE'))
        admin_engine.dispose()


@pytest.mark.integration
def test_batch_ingestion_idempotency_and_rollback(
    isolated_ingest_engine, tmp_path: Path
) -> None:
    """Verify COPY ingestion, SQL NULLs, idempotency on repeat, and atomic rollback."""
    paths = _create_mini_source_files(tmp_path)
    sources = load_and_validate_ingestion_sources(
        preprocessing_report_path=paths["prep"],
        hourly_csv_path=paths["hourly"],
        val_predictions_path=paths["val"],
        test_predictions_path=paths["test"],
        alerts_csv_path=paths["alerts"],
        forecast_metrics_path=paths["forecast_json"],
        baseline_metrics_path=paths["baseline_json"],
        anomaly_metrics_path=paths["anomaly_json"],
    )

    ingest_snapshot_to_postgres(isolated_ingest_engine, sources)
    v1 = verify_database_integrity(isolated_ingest_engine, sources)
    assert v1["all_integrity_checks_passed"] is True
    assert v1["hourly_integrity"]["null_load_rows"] == 1

    # Idempotent second run must not duplicate rows
    ingest_snapshot_to_postgres(isolated_ingest_engine, sources)
    v2 = verify_database_integrity(isolated_ingest_engine, sources)
    assert v1["table_counts"] == v2["table_counts"]

    # Rollback test: corrupting a constraint inside a multi-statement transaction leaves DB intact
    with pytest.raises(IntegrityError):
        with isolated_ingest_engine.begin() as conn:
            conn.execute(text("INSERT INTO meters (meter_id) VALUES ('MT_TEMP_ROLLBACK')"))
            conn.execute(
                text(
                    "INSERT INTO hourly_energy "
                    "(meter_id, timestamp, load_kw, valid_readings, is_active, is_dst_affected, is_valid_target) "
                    "VALUES ('MT_TEMP_ROLLBACK', '2014-01-01 01:00:00', -10.0, 4, TRUE, FALSE, FALSE)"
                )
            )

    with isolated_ingest_engine.connect() as conn:
        count_temp = conn.execute(
            text("SELECT COUNT(*) FROM meters WHERE meter_id = 'MT_TEMP_ROLLBACK'")
        ).scalar_one()
        assert count_temp == 0
