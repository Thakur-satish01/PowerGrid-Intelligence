"""Unit and isolated-schema integration tests for Module 6 (`src/database_queries.py`)."""

from pathlib import Path

import pytest
from sqlalchemy import text

from src.database import (
    DEFAULT_INDEXES_SQL_PATH,
    DEFAULT_SCHEMA_SQL_PATH,
    check_database_connectivity,
    create_db_engine,
    initialize_schema_and_indexes,
    load_database_config,
)
from src.database_ingestion import ingest_snapshot_to_postgres, load_and_validate_ingestion_sources
from src.database_queries import (
    explain_analyze_query,
    get_anomaly_alert_summary,
    get_anomaly_alerts,
    get_available_meters,
    get_consumption_trends,
    get_database_summary,
    get_forecast_history,
    get_load_history,
    get_meter_statistics,
    get_model_metrics,
    get_sql_forecast_metrics,
)
from tests.test_database_ingestion import _create_mini_source_files


TEST_SCHEMA = "test_powergrid_queries_mod6"


def test_query_input_guardrails_reject_invalid_parameters() -> None:
    """Validate query helper parameter guards before executing SQL."""
    cfg = load_database_config(env_path=None)
    engine = create_db_engine(cfg)
    try:
        with pytest.raises(ValueError, match="Unsupported granularity"):
            get_consumption_trends(engine, granularity="year")
        with pytest.raises(ValueError, match="limit"):
            get_load_history(engine, meter_id="MT_001", limit=0)
        with pytest.raises(ValueError, match="Invalid split"):
            get_forecast_history(engine, meter_id="MT_001", split="train")
        with pytest.raises(ValueError, match="Invalid severity"):
            get_anomaly_alerts(engine, severity="extreme")
    finally:
        engine.dispose()


@pytest.fixture()
def populated_query_engine(tmp_path: Path):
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
        ingest_snapshot_to_postgres(scoped, sources)
        yield scoped
    finally:
        scoped.dispose()
        with admin_engine.begin() as conn:
            conn.execute(text(f'DROP SCHEMA IF EXISTS "{TEST_SCHEMA}" CASCADE'))
        admin_engine.dispose()


@pytest.mark.integration
def test_parameterized_queries_sql_metrics_and_injection_safety(populated_query_engine) -> None:
    """Verify parameterized SQL analytics, SQL injection safety, and metric parity."""
    summary = get_database_summary(populated_query_engine)
    assert summary["total_meters"] == 2
    assert summary["hourly_energy_rows"] == 4
    assert summary["valid_hourly_observations"] == 3

    meters = get_available_meters(populated_query_engine)
    assert list(meters["meter_id"]) == ["MT_001", "MT_002"]

    # SQL injection attempt in meter_id returns 0 rows safely rather than executing SQL
    malicious = get_load_history(
        populated_query_engine, meter_id="MT_001' OR '1'='1"
    )
    assert len(malicious) == 0

    sql_metrics = get_sql_forecast_metrics(populated_query_engine, split="test")
    assert float(sql_metrics.loc[0, "mae_kw"]) == pytest.approx(3.5)
    assert float(sql_metrics.loc[0, "rmse_kw"]) == pytest.approx(3.5355, abs=1e-4)

    alert_summary = get_anomaly_alert_summary(populated_query_engine)
    assert alert_summary["candidate_alerts"] == 1
    assert alert_summary["validated_alerts"] == 1
    assert alert_summary["high_severity"] == 1

    alerts = get_anomaly_alerts(populated_query_engine, severity="high", validated_only=True)
    assert len(alerts) == 1
    assert alerts.loc[0, "meter_id"] == "MT_001"

    m_stats = get_meter_statistics(populated_query_engine)
    assert len(m_stats) == 2
    assert len(get_model_metrics(populated_query_engine)) == 6

    plan_res = explain_analyze_query(
        populated_query_engine,
        query_name="test_plan",
        sql_text="SELECT * FROM hourly_energy WHERE meter_id = :m",
        params={"m": "MT_001"},
        repeats=2,
    )
    assert plan_res["actual_rows_returned"] == 3
