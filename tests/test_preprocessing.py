"""Reproducible unit tests for Module 2 (`src/preprocessing.py`).

All tests construct small, deterministic synthetic DataFrames or temporary UCI
files so they execute fast and independently of the full 678 MB raw dataset.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    get_portuguese_dst_dates,
    preprocess_dataframe,
    run_preprocessing_pipeline,
    validate_and_prepare_15min_data,
)


def test_hourly_aggregation_mean_and_right_closed_boundaries() -> None:
    """Verify right-closed (HH:00, HH+1:00] binning and hourly mean kW (not sum)."""
    timestamps = pd.to_datetime(
        [
            "2012-01-02 00:15:00",
            "2012-01-02 00:30:00",
            "2012-01-02 00:45:00",
            "2012-01-02 01:00:00",  # belongs to 01:00 bucket
            "2012-01-02 01:15:00",
            "2012-01-02 01:30:00",
            "2012-01-02 01:45:00",
            "2012-01-02 02:00:00",  # belongs to 02:00 bucket
        ]
    )
    raw_df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "MT_001": [10.0, 20.0, 30.0, 40.0, 100.0, 100.0, 100.0, 100.0],
        }
    )

    long_df, report = preprocess_dataframe(raw_df)

    assert len(long_df) == 2
    assert list(long_df["timestamp"]) == list(
        pd.to_datetime(["2012-01-02 01:00:00", "2012-01-02 02:00:00"])
    )
    # Mean of [10, 20, 30, 40] is 25.0 (sum would be 100.0)
    assert long_df.loc[0, "load_kw"] == pytest.approx(25.0)
    assert long_df.loc[1, "load_kw"] == pytest.approx(100.0)
    assert list(long_df["valid_readings"]) == [4, 4]
    assert report.valid_hourly_observations == 2


def test_pre_activation_zeros_vs_legitimate_post_activation_zeros() -> None:
    """Pre-activation zeros become NaN; legitimate zeros after activation remain 0.0."""
    # Hour 1 (01:00): all zeros -> pre-activation
    # Hour 2 (02:00): [10, 20, 30, 40] -> activation at 01:15, mean = 25.0
    # Hour 3 (03:00): [0, 0, 0, 0] -> legitimate post-activation zero outage/idle
    timestamps = pd.date_range("2012-01-02 00:15:00", periods=12, freq="15min")
    raw_df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "MT_001": [0.0, 0.0, 0.0, 0.0, 10.0, 20.0, 30.0, 40.0, 0.0, 0.0, 0.0, 0.0],
        }
    )

    long_df, report = preprocess_dataframe(raw_df)

    assert report.meter_activation_timestamps["MT_001"] == "2012-01-02T01:15:00"
    assert report.pre_activation_15min_observations == 4
    assert report.pre_activation_hourly_observations == 1
    assert report.post_activation_zero_15min_readings == 4
    assert report.post_activation_zero_hourly_readings == 1

    # Hour 1: pre-activation -> inactive & unavailable
    assert not bool(long_df.loc[0, "is_active"])
    assert pd.isna(long_df.loc[0, "load_kw"])
    assert long_df.loc[0, "valid_readings"] == 0
    assert not bool(long_df.loc[0, "is_valid_target"])

    # Hour 2: active positive demand
    assert bool(long_df.loc[1, "is_active"])
    assert long_df.loc[1, "load_kw"] == pytest.approx(25.0)
    assert bool(long_df.loc[1, "is_valid_target"])

    # Hour 3: legitimate zero demand preserved
    assert bool(long_df.loc[2, "is_active"])
    assert long_df.loc[2, "load_kw"] == pytest.approx(0.0)
    assert long_df.loc[2, "valid_readings"] == 4
    assert bool(long_df.loc[2, "is_valid_target"])


def test_all_zero_meter_handled_gracefully() -> None:
    """An all-zero meter must have activation=None and all hourly rows unavailable."""
    timestamps = pd.date_range("2012-01-02 00:15:00", periods=8, freq="15min")
    raw_df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "MT_001": [10.0] * 8,
            "MT_DEAD": [0.0] * 8,
        }
    )

    long_df, report = preprocess_dataframe(raw_df)

    assert report.meter_activation_timestamps["MT_DEAD"] is None
    dead_rows = long_df[long_df["meter_id"] == "MT_DEAD"]
    assert len(dead_rows) == 2
    assert not dead_rows["is_active"].any()
    assert not dead_rows["is_valid_target"].any()
    assert dead_rows["load_kw"].isna().all()


def test_missing_negative_non_finite_and_incomplete_hours() -> None:
    """Missing, negative, and infinite readings are sanitized and invalidate <4 buckets."""
    timestamps = pd.date_range("2012-01-02 00:15:00", periods=12, freq="15min")
    raw_df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "MT_001": [
                10.0, 10.0, 10.0, 10.0,      # Hour 1: 4 valid -> 10.0
                12.0, np.nan, 14.0, 16.0,    # Hour 2: 1 NaN -> 3 valid -> invalid
                20.0, -5.0, np.inf, 30.0,    # Hour 3: 1 negative, 1 inf -> 2 valid -> invalid
            ],
        }
    )

    long_df, report = preprocess_dataframe(raw_df)

    assert report.missing_readings_raw == 1
    assert report.negative_readings_sanitized == 1
    assert report.non_finite_readings_sanitized == 1
    assert report.incomplete_hourly_intervals == 2

    assert list(long_df["valid_readings"]) == [4, 3, 2]
    assert long_df.loc[0, "load_kw"] == pytest.approx(10.0)
    assert pd.isna(long_df.loc[1, "load_kw"])
    assert pd.isna(long_df.loc[2, "load_kw"])
    assert list(long_df["is_valid_target"]) == [True, False, False]


def test_duplicate_timestamps_identical_vs_conflicting() -> None:
    """Identical duplicates resolve deterministically; conflicting duplicates raise."""
    timestamps = pd.to_datetime(
        [
            "2012-01-02 00:15:00",
            "2012-01-02 00:15:00",  # identical duplicate
            "2012-01-02 00:30:00",
            "2012-01-02 00:45:00",
            "2012-01-02 01:00:00",
        ]
    )
    identical_df = pd.DataFrame(
        {"timestamp": timestamps, "MT_001": [10.0, 10.0, 20.0, 30.0, 40.0]}
    )

    grid_df, _, summary = validate_and_prepare_15min_data(identical_df)
    assert summary.duplicate_timestamps_detected == 1
    assert summary.duplicate_timestamps_resolved == 1
    assert len(grid_df) == 4

    conflicting_df = pd.DataFrame(
        {"timestamp": timestamps, "MT_001": [10.0, 99.0, 20.0, 30.0, 40.0]}
    )
    with pytest.raises(ValueError, match="Conflicting duplicate timestamps"):
        validate_and_prepare_15min_data(conflicting_df)


def test_daylight_saving_exclusion_and_activation_guard() -> None:
    """Portuguese DST dates are excluded from activation estimation and valid targets."""
    dst_dates = get_portuguese_dst_dates([2014])
    assert [d.isoformat() for d in dst_dates] == ["2014-03-30", "2014-10-26"]

    # Build continuous 15-min timestamps from 2014-03-30 00:15 to 2014-03-31 01:00
    all_ts = pd.date_range("2014-03-30 00:15:00", "2014-03-31 01:00:00", freq="15min")
    values = [50.0] * len(all_ts)  # positive even on DST day

    raw_df = pd.DataFrame({"timestamp": all_ts, "MT_001": values})
    long_df, report = preprocess_dataframe(raw_df)

    # Activation must ignore DST date (2014-03-30) and pick 2014-03-31 00:00:00
    assert report.meter_activation_timestamps["MT_001"] == "2014-03-31T00:00:00"
    dst_rows = long_df[long_df["is_dst_affected"]]
    assert not dst_rows.empty
    assert not dst_rows["is_valid_target"].any()

    # The clean hour on 2014-03-31 01:00:00 remains a valid target
    clean_row = long_df[long_df["timestamp"] == pd.Timestamp("2014-03-31 01:00:00")]
    assert len(clean_row) == 1
    assert bool(clean_row["is_valid_target"].iloc[0])


def test_dst_report_excludes_dates_outside_dataset_range() -> None:
    """Dataset ending on 2015-01-01 00:00 must not report 2015 DST dates."""
    timestamps = pd.date_range("2014-12-31 20:15:00", "2015-01-01 00:00:00", freq="15min")
    raw_df = pd.DataFrame({"timestamp": timestamps, "MT_001": [10.0] * len(timestamps)})
    _, report = preprocess_dataframe(raw_df)
    assert report.dst_transition_dates == []
    assert report.dst_excluded_hourly_observations == 0


def test_wide_to_long_schema_composite_key_and_timeline_preservation() -> None:
    """Missing 15-min gaps still preserve full hourly grid, unique keys, and sorting."""
    # Omit 01:15..02:00 completely so raw input has an entire missing hour!
    timestamps = pd.to_datetime(
        [
            "2012-01-02 00:15:00",
            "2012-01-02 00:30:00",
            "2012-01-02 00:45:00",
            "2012-01-02 01:00:00",
            # gap: 01:15, 01:30, 01:45, 02:00 missing
            "2012-01-02 02:15:00",
            "2012-01-02 02:30:00",
            "2012-01-02 02:45:00",
            "2012-01-02 03:00:00",
        ]
    )
    raw_df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "MT_002": [20.0] * 8,
            "MT_001": [10.0] * 8,
        }
    )

    long_df, report = preprocess_dataframe(raw_df)

    expected_cols = [
        "timestamp",
        "meter_id",
        "load_kw",
        "valid_readings",
        "is_active",
        "is_dst_affected",
        "is_valid_target",
    ]
    assert list(long_df.columns) == expected_cols
    assert report.missing_15min_grid_slots == 4

    # Timeline preserved: 3 hours (01:00, 02:00, 03:00) x 2 meters = 6 rows
    assert len(long_df) == 6
    assert report.output_grid_dimensions["hours_per_meter"] == 3

    # Composite key uniqueness and sorting by meter_id, timestamp
    assert not long_df.duplicated(subset=["meter_id", "timestamp"]).any()
    assert list(long_df["meter_id"]) == ["MT_001"] * 3 + ["MT_002"] * 3

    # Middle gap hour (02:00) is retained with valid_readings=0 and load_kw=NaN
    gap_rows = long_df[long_df["timestamp"] == pd.Timestamp("2012-01-02 02:00:00")]
    assert list(gap_rows["valid_readings"]) == [0, 0]
    assert gap_rows["load_kw"].isna().all()
    assert not gap_rows["is_valid_target"].any()


def test_end_to_end_pipeline_persists_csv_and_json_report(tmp_path: Path) -> None:
    """Verify full file-based pipeline creates CSV and JSON report without mutating raw file."""
    timestamps = pd.date_range("2012-01-02 00:15:00", periods=8, freq="15min")
    lines = ['"";"MT_001";"MT_002"']
    for i, ts in enumerate(timestamps):
        v1 = f"{10 + i},5".replace(".", ",")
        v2 = "0" if i < 4 else "25,0"
        lines.append(f'"{ts.strftime("%Y-%m-%d %H:%M:%S")}";{v1};{v2}')

    raw_file = tmp_path / "raw_sample.txt"
    raw_content = "\n".join(lines)
    raw_file.write_text(raw_content, encoding="utf-8")

    out_csv = tmp_path / "processed" / "hourly_energy.csv"
    out_json = tmp_path / "results" / "preprocessing_report.json"

    long_df, report = run_preprocessing_pipeline(
        input_path=raw_file,
        output_csv_path=out_csv,
        report_json_path=out_json,
        num_meters=2,
    )

    assert out_csv.exists()
    assert out_json.exists()
    assert raw_file.read_text(encoding="utf-8") == raw_content
    assert len(long_df) == 4
    assert report.matches_expected_uci_grid is False  # 2 hours != 35,064 UCI hours
