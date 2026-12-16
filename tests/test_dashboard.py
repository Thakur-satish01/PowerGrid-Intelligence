"""Unit tests for dashboard utilities and Streamlit AppTest smoke/navigation tests."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.utils import (
    compute_energy_kwh_with_coverage,
    consumption_date_range_to_timestamps,
    dataframe_to_csv_bytes,
    format_metric_value,
    sanitize_error_message,
    validate_meter_selection,
)


def test_consumption_date_range_right_endpoint_and_validation() -> None:
    """Inclusive consumption dates must map to (start 01:00, next-day 00:00)."""
    start_ts, end_ts = consumption_date_range_to_timestamps(
        date(2014, 7, 1), date(2014, 12, 31)
    )
    assert start_ts == pd.Timestamp("2014-07-01 01:00:00")
    assert end_ts == pd.Timestamp("2015-01-01 00:00:00")

    # Single day 2014-01-01 -> 2014-01-01 01:00 to 2014-01-02 00:00 (24 hours)
    s1, e1 = consumption_date_range_to_timestamps("2014-01-01", "2014-01-01")
    assert s1 == pd.Timestamp("2014-01-01 01:00:00")
    assert e1 == pd.Timestamp("2014-01-02 00:00:00")

    with pytest.raises(ValueError, match="cannot be after end date"):
        consumption_date_range_to_timestamps(date(2014, 5, 10), date(2014, 5, 1))


def test_meter_selection_and_metric_formatting() -> None:
    """Validate meter checks, deduplication, and explicit undefined metric formatting."""
    avail = ["MT_001", "MT_002", "MT_003"]
    assert validate_meter_selection(["MT_002", "MT_001", "MT_002"], avail) == ["MT_002", "MT_001"]
    assert validate_meter_selection(None, avail, allow_empty=True) == []

    with pytest.raises(ValueError, match="At least one meter"):
        validate_meter_selection([], avail)
    with pytest.raises(ValueError, match="Unknown meter"):
        validate_meter_selection(["MT_999"], avail)

    assert format_metric_value(None, 2, "%") == "Undefined (N/A)"
    assert format_metric_value(float("nan"), 2, " kW") == "Undefined (N/A)"
    assert format_metric_value(4.5578, 4, " kW") == "4.5578 kW"
    assert format_metric_value(525960, 0) == "525,960"


def test_energy_kwh_conversion_preserves_missing_hours_and_coverage() -> None:
    """Missing hours remain excluded (never coerced to 0.0) and coverage % is reported."""
    s = pd.Series([10.0, np.nan, 20.0, 30.0])
    res = compute_energy_kwh_with_coverage(s, expected_hours=4)
    assert res["total_kwh"] == pytest.approx(60.0)
    assert res["mean_kw"] == pytest.approx(20.0)
    assert res["valid_hours"] == 3
    assert res["coverage_pct"] == pytest.approx(75.0)

    empty_res = compute_energy_kwh_with_coverage(pd.Series([np.nan, np.nan]), expected_hours=2)
    assert empty_res["total_kwh"] is None
    assert empty_res["coverage_pct"] == 0.0

    csv_bytes = dataframe_to_csv_bytes(pd.DataFrame({"a": [1, 2]}))
    assert b"a\n1\n2" in csv_bytes

    safe_err = sanitize_error_message(RuntimeError("postgresql+psycopg://user:secret@host/db"))
    assert "secret" not in safe_err


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.mark.integration
def test_streamlit_apptest_all_seven_pages_and_widgets() -> None:
    """Smoke-test all 7 redesigned pages via Streamlit AppTest against live PostgreSQL."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception, f"Overview exception: {at.exception}"
    assert any("Executive Overview" in m.value for m in at.markdown)

    nav_keys = [
        ("nav_btn_electricity", "Electricity Analytics"),
        ("nav_btn_forecasting", "Load Forecasting"),
        ("nav_btn_anomalies", "Anomaly Monitoring"),
        ("nav_btn_performance", "Model Performance"),
        ("nav_btn_database", "Database Analytics"),
        ("nav_btn_about", "About PowerGrid Intelligence"),
    ]
    for btn_key, expected_heading in nav_keys:
        at.sidebar.button(key=btn_key).click().run()
        assert not at.exception, f"Exception on {btn_key}: {at.exception}"
        assert any(expected_heading in m.value for m in at.markdown)

    # Verify Database Analytics predefined SQL button executes cleanly
    at.sidebar.button(key="nav_btn_database").click().run()
    at.button(key="btn_run_predefined_sql").click().run()
    assert not at.exception

    # Verify Load Forecasting Historical Replay button & playback speed toggle work cleanly
    at.sidebar.button(key="nav_btn_forecasting").click().run()
    at.radio(key="playback_speed_label").set_value("2x").run()
    at.button(key="btn_replay").click().run()
    assert not at.exception

    # Verify Animation toggle in sidebar works without error or SQL writes
    at.sidebar.toggle(key="ui_animations_enabled").set_value(False).run()
    assert not at.exception


def test_apptest_handles_database_failure_gracefully() -> None:
    """Verify AppTest renders friendly error message rather than crashing when DB is down."""
    import streamlit as st

    st.cache_resource.clear()
    st.cache_data.clear()
    with patch(
        "dashboard.services.create_db_engine",
        side_effect=ConnectionError("Simulated PostgreSQL outage"),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=20)
        at.run()
        assert not at.exception
        assert len(at.error) >= 1
    st.cache_resource.clear()
    st.cache_data.clear()
