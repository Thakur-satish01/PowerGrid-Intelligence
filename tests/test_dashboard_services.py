"""Unit and integration tests for `dashboard/services.py`."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from sqlalchemy import text

from dashboard.services import (
    PREDEFINED_READONLY_QUERIES,
    fetch_anomaly_monitoring,
    fetch_electricity_analytics,
    fetch_forecast_scope,
    fetch_meter_directory,
    fetch_model_performance_artifacts,
    fetch_overview_snapshot,
    get_cached_db_engine,
    read_only_connection,
    run_historical_forecast_replay,
    run_predefined_readonly_query,
)


def test_missing_artifacts_raises_clear_error(tmp_path: Path) -> None:
    """fetch_model_performance_artifacts raises FileNotFoundError when artifacts are absent."""
    fetch_model_performance_artifacts.clear()
    with pytest.raises(FileNotFoundError, match="Required model evaluation artifact"):
        fetch_model_performance_artifacts(results_dir=str(tmp_path))


def test_predefined_query_rejects_unknown_key() -> None:
    """Only whitelisted predefined SQL keys may execute."""
    with pytest.raises(ValueError, match="Unknown predefined query key"):
        run_predefined_readonly_query("DROP TABLE meters")
    assert len(PREDEFINED_READONLY_QUERIES) == 4


def test_zero_load_mape_and_empty_query_handling_in_forecast_scope() -> None:
    """Empty DB responses and invalid filters are handled safely without crashes."""
    with patch("dashboard.services.get_cached_db_engine") as mock_eng:
        # Mock an empty DataFrame returned by pd.read_sql_query
        with patch("dashboard.services.pd.read_sql_query", return_value=pd.DataFrame()):
            fetch_forecast_scope.clear()
            data, timing = fetch_forecast_scope(
                meter_selection="MT_001",
                start_date_iso="2014-07-01",
                end_date_iso="2014-07-02",
                split_filter="test",
                available_meters=("MT_001",),
            )
            assert data["predictions"].empty
            assert data["xgb_metrics"] is None
            assert timing["db_execution_ms"] >= 0.0
        mock_eng.assert_called()


@pytest.mark.integration
def test_readonly_transaction_enforced_and_sql_consistency() -> None:
    """Dashboard sessions enforce READ ONLY and return consistent live PostgreSQL stats."""
    engine = get_cached_db_engine()
    with pytest.raises(Exception, match="read-only"):
        with read_only_connection(engine) as conn:
            conn.execute(text("CREATE TEMP TABLE should_fail (x INT)"))

    snap, _ = fetch_overview_snapshot()
    assert snap["summary"]["total_meters"] == 15
    assert snap["summary"]["hourly_energy_rows"] == 525960
    assert snap["alert_summary"]["candidate_alerts"] == 3091
    assert snap["alert_summary"]["validated_alerts"] == 1565

    meters_df, _ = fetch_meter_directory()
    avail = tuple(meters_df["meter_id"].astype(str).tolist())

    # Verify alert filtering consistency matches Overview snapshot on identical Jul–Dec 2014 scope
    full_anom, _ = fetch_anomaly_monitoring(
        meter_selection="All Meters",
        start_date_iso="2014-07-01",
        end_date_iso="2014-12-31",
        severity_filter="All",
        alert_mode="All Candidate Alerts",
        limit=100,
        available_meters=avail,
    )
    sc = full_anom["scope_counts"]
    assert sc["monitored_in_scope"] == 65865
    assert sc["candidate_in_scope"] == snap["alert_summary"]["candidate_alerts"] == 3091
    assert sc["validated_in_scope"] == snap["alert_summary"]["validated_alerts"] == 1565
    assert sc["high_in_scope"] == snap["alert_summary"]["high_severity"] == 1017
    assert sc["medium_in_scope"] == snap["alert_summary"]["medium_severity"] == 548
    assert sc["candidate_only_in_scope"] == snap["alert_summary"]["candidate_only"] == 1526

    anom_data, _ = fetch_anomaly_monitoring(
        meter_selection="All Meters",
        start_date_iso="2014-07-01",
        end_date_iso="2014-12-31",
        severity_filter="high",
        alert_mode="Validated Alerts Only",
        limit=2000,
        available_meters=avail,
    )
    assert len(anom_data["alerts_table"]) == 1017
    assert (anom_data["alerts_table"]["severity"] == "high").all()

    # Verify empty date-range behavior gracefully returns 0 valid hours
    elec_2011, _ = fetch_electricity_analytics(
        selected_meters=("MT_001",),
        start_date_iso="2011-01-01",
        end_date_iso="2011-01-05",
        aggregation="Hourly",
        available_meters=avail,
    )
    assert int(elec_2011["meter_stats"].loc[0, "valid_hours"]) == 0


@pytest.mark.integration
def test_historical_forecast_replay_parity_with_saved_prediction() -> None:
    """Replay prediction using only < target_ts features must match saved DB prediction."""
    res = run_historical_forecast_replay(
        meter_id="MT_004",
        target_timestamp="2014-10-15 12:00:00",
    )
    assert res["saved_predicted_kw"] is not None
    assert res["replay_vs_saved_abs_diff_kw"] <= 1e-4
    assert res["best_iteration_used"] == 944
    assert "load_kw" not in res["features_used"].columns
