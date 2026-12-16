"""Reproducible unit tests for Module 1 (`src/inspect_data.py`).

These tests create small synthetic semicolon-delimited files with European
comma decimals inside pytest's `tmp_path`, so they run cleanly without
requiring the full 700+ MB UCI dataset download.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.inspect_data import (
    inspect_dataset,
    inspect_header,
    load_selected_columns,
    main,
    select_meter_columns,
)


@pytest.fixture()
def sample_uci_file(tmp_path: Path) -> Path:
    """Create a synthetic UCI-formatted file with 20 meters and 8 intervals."""
    meters = [f"MT_{i:03d}" for i in range(1, 21)]
    header = '""' + ";" + ";".join(f'"{m}"' for m in meters)

    timestamps = pd.date_range("2011-01-01 00:15:00", periods=8, freq="15min")
    rows = [header]

    for row_idx, ts in enumerate(timestamps):
        values = []
        for meter_idx in range(len(meters)):
            if meter_idx == 0 and row_idx < 2:
                # Simulate initial zero readings (common in UCI dataset).
                values.append("0")
            elif meter_idx == 1 and row_idx == 3:
                # Simulate a missing value.
                values.append("")
            else:
                # Simulate European decimal comma formatting.
                val = f"{10.5 + row_idx + meter_idx * 0.25:.4f}".replace(".", ",")
                values.append(val)
        rows.append(f'"{ts.strftime("%Y-%m-%d %H:%M:%S")}";' + ";".join(values))

    file_path = tmp_path / "sample_LD2011_2014.txt"
    file_path.write_text("\n".join(rows), encoding="utf-8")
    return file_path


def test_inspect_header_reads_all_meter_names(sample_uci_file: Path) -> None:
    timestamp_col, meters = inspect_header(sample_uci_file)
    assert timestamp_col == "Unnamed: 0"
    assert len(meters) == 20
    assert meters[0] == "MT_001"
    assert meters[-1] == "MT_020"


def test_select_meter_columns_defaults_and_validation() -> None:
    available = [f"MT_{i:03d}" for i in range(1, 21)]
    selected = select_meter_columns(available, num_meters=15)
    assert len(selected) == 15
    assert selected == available[:15]

    with pytest.raises(ValueError, match="must be positive"):
        select_meter_columns(available, num_meters=0)

    with pytest.raises(ValueError, match="not found"):
        select_meter_columns(available, meter_columns=["MT_001", "MT_999"])


def test_selective_loading_and_inspection_metrics(sample_uci_file: Path) -> None:
    report = inspect_dataset(sample_uci_file, num_meters=15)

    assert report.total_available_meters == 20
    assert len(report.selected_meters) == 15
    assert report.shape == (8, 16)  # 1 timestamp + 15 meters
    assert report.columns[0] == "timestamp"
    assert report.dtypes["MT_001"] == "float32"

    # 8 rows * 15 min = 2 hours * 15 meters = 30 potential hourly records
    assert report.inferred_interval_minutes == 15.0
    assert report.potential_hourly_records == 30

    assert report.zero_readings_per_meter["MT_001"] == 2
    assert report.zero_percentage_per_meter["MT_001"] == 25.0
    assert report.missing_values_per_column["MT_002"] == 1
    assert report.total_missing_values == 1
    assert report.negative_readings_count == 0
    assert report.memory_usage_bytes > 0


def test_float32_uses_less_memory_than_float64(sample_uci_file: Path) -> None:
    df32, _, _ = load_selected_columns(sample_uci_file, num_meters=15, float_dtype="float32")
    df64, _, _ = load_selected_columns(sample_uci_file, num_meters=15, float_dtype="float64")
    assert df32.memory_usage(deep=True).sum() < df64.memory_usage(deep=True).sum()


def test_missing_file_raises_helpful_error(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.txt"
    with pytest.raises(FileNotFoundError, match="archive.ics.uci.edu"):
        inspect_dataset(missing)

    exit_code = main(["--file", str(missing)])
    assert exit_code == 1


def test_empty_file_raises_value_error(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        inspect_header(empty_file)
