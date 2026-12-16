"""Module 1: Selective Dataset Loading and Initial Inspection.

This module inspects the UCI ElectricityLoadDiagrams20112014 dataset
(`LD2011_2014.txt`) without loading all 370 customer meter columns into memory.
Instead, it uses a two-pass selective loading strategy:
1. Read only the header row (`nrows=0`) to discover available columns.
2. Load only the timestamp column plus the target 15 customer meters via `usecols`.

Note:
    The selected 15 columns (`MT_001`..`MT_015` by default) are individual
    customer smart-meter readings in kW from the public UCI dataset and are
    never represented as Delhi Transco substations.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd


DEFAULT_RAW_DATA_PATH = Path("data/raw/LD2011_2014.txt")
DEFAULT_NUM_METERS = 15
UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014"
)


@dataclass(frozen=True)
class InspectionReport:
    """Structured summary produced by inspecting the raw load dataset."""

    file_path: str
    total_available_meters: int
    selected_meters: list[str]
    shape: tuple[int, int]
    columns: list[str]
    dtypes: dict[str, str]
    timestamp_min: pd.Timestamp
    timestamp_max: pd.Timestamp
    inferred_interval_minutes: float | None
    potential_hourly_records: int | None
    missing_values_per_column: dict[str, int]
    total_missing_values: int
    zero_readings_per_meter: dict[str, int]
    zero_percentage_per_meter: dict[str, float]
    total_zero_readings: int
    negative_readings_count: int
    memory_usage_bytes: int
    memory_usage_mb: float


def inspect_header(file_path: str | Path, sep: str = ";") -> tuple[str, list[str]]:
    """Read only the header row to identify the timestamp and meter columns.

    Args:
        file_path: Path to the delimited dataset file.
        sep: Column delimiter used in the file (UCI dataset uses ';').

    Returns:
        A tuple of `(timestamp_column_name, available_meter_columns)`.

    Raises:
        FileNotFoundError: If `file_path` does not exist.
        ValueError: If the file is empty or has fewer than 2 columns.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at '{path}'.\n"
            f"Please download the official UCI ElectricityLoadDiagrams20112014 "
            f"dataset from:\n  {UCI_DATASET_URL}\n"
            f"Extract LD2011_2014.txt and place it at '{DEFAULT_RAW_DATA_PATH}'."
        )

    if path.stat().st_size == 0:
        raise ValueError(f"Dataset file '{path}' is empty (0 bytes).")

    try:
        # nrows=0 reads only the header line, avoiding loading hundreds of MB.
        header_df = pd.read_csv(path, sep=sep, nrows=0)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset file '{path}' contains no header row.") from exc

    columns = list(header_df.columns)
    if len(columns) < 2:
        raise ValueError(
            f"Expected at least 2 columns (timestamp + >=1 meter), "
            f"found {len(columns)} using separator '{sep}'."
        )

    timestamp_col = columns[0]
    meter_cols = columns[1:]
    return timestamp_col, meter_cols


def select_meter_columns(
    available_meters: Sequence[str],
    num_meters: int = DEFAULT_NUM_METERS,
    meter_columns: Sequence[str] | None = None,
) -> list[str]:
    """Choose which customer meter columns to load from the dataset.

    Args:
        available_meters: All meter column names discovered in the header.
        num_meters: Number of leading meter columns to select when
            `meter_columns` is not explicitly specified.
        meter_columns: Optional explicit list of meter column names.

    Returns:
        Ordered list of validated meter column names.

    Raises:
        ValueError: If `num_meters` is invalid or requested meters are missing.
    """
    if meter_columns is not None:
        requested = list(meter_columns)
        if not requested:
            raise ValueError("`meter_columns` must contain at least one meter.")
        available_set = set(available_meters)
        missing = [col for col in requested if col not in available_set]
        if missing:
            raise ValueError(
                f"Requested meter columns not found in dataset: {missing}"
            )
        return requested

    if num_meters <= 0:
        raise ValueError(f"`num_meters` must be positive, got {num_meters}.")
    if num_meters > len(available_meters):
        raise ValueError(
            f"Requested {num_meters} meters, but dataset only has "
            f"{len(available_meters)} meter columns."
        )
    return list(available_meters[:num_meters])


def load_selected_columns(
    file_path: str | Path,
    num_meters: int = DEFAULT_NUM_METERS,
    meter_columns: Sequence[str] | None = None,
    sep: str = ";",
    decimal: str = ",",
    float_dtype: str = "float32",
) -> tuple[pd.DataFrame, int, list[str]]:
    """Load only the timestamp column and selected meter columns into memory.

    Args:
        file_path: Path to the raw dataset file.
        num_meters: Number of meter columns to load if `meter_columns` is None.
        meter_columns: Optional explicit meter names to load.
        sep: Column delimiter (default ';' for UCI LD2011_2014.txt).
        decimal: Decimal separator (default ',' for European UCI formatting).
        float_dtype: Floating-point dtype for meter values ('float32' cuts RAM
            usage in half compared to 'float64').

    Returns:
        Tuple of `(dataframe, total_available_meters, selected_meter_names)`.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
        ValueError: If column selection or timestamp parsing fails.
    """
    timestamp_col, available_meters = inspect_header(file_path, sep=sep)
    selected_meters = select_meter_columns(
        available_meters=available_meters,
        num_meters=num_meters,
        meter_columns=meter_columns,
    )

    cols_to_load = [timestamp_col, *selected_meters]
    dtype_map = {meter: float_dtype for meter in selected_meters}

    df = pd.read_csv(
        file_path,
        sep=sep,
        decimal=decimal,
        usecols=cols_to_load,
        dtype=dtype_map,
        na_values=["", "NA", "null", "NaN"],
    )

    if df.empty:
        raise ValueError(f"Dataset file '{file_path}' has a header but 0 data rows.")

    # Standardize the first column name (often 'Unnamed: 0' in LD2011_2014.txt).
    df = df.rename(columns={timestamp_col: "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

    if df["timestamp"].isna().all():
        raise ValueError(
            "Failed to parse any valid timestamps in the first column."
        )

    # Preserve column order: ['timestamp', meter_1, meter_2, ...].
    df = df[["timestamp", *selected_meters]]
    return df, len(available_meters), selected_meters


def analyze_dataset(
    df: pd.DataFrame,
    file_path: str | Path,
    total_available_meters: int,
    selected_meters: Sequence[str],
) -> InspectionReport:
    """Compute shape, missingness, zeros, timestamp coverage, and memory stats.

    Args:
        df: Loaded DataFrame containing a 'timestamp' column and meter columns.
        file_path: Source file path for reporting.
        total_available_meters: Total meter count present in the raw file header.
        selected_meters: List of loaded meter column names.

    Returns:
        Populated `InspectionReport` dataclass instance.
    """
    meters = list(selected_meters)
    missing_per_col = {col: int(df[col].isna().sum()) for col in df.columns}
    total_missing = sum(missing_per_col.values())

    zero_counts = {meter: int((df[meter] == 0).sum()) for meter in meters}
    n_rows = len(df)
    zero_pcts = {
        meter: round((count / n_rows) * 100.0, 2) if n_rows > 0 else 0.0
        for meter, count in zero_counts.items()
    }
    total_zeros = sum(zero_counts.values())

    negative_count = int((df[meters] < 0).sum().sum())

    valid_ts = df["timestamp"].dropna().sort_values()
    ts_min = valid_ts.iloc[0]
    ts_max = valid_ts.iloc[-1]

    # Infer sampling interval in minutes from consecutive timestamp differences.
    diffs_minutes = valid_ts.diff().dropna().dt.total_seconds() / 60.0
    inferred_interval = (
        float(diffs_minutes.median()) if not diffs_minutes.empty else None
    )

    potential_hourly_records: int | None = None
    if inferred_interval is not None and inferred_interval > 0:
        total_hours = (len(valid_ts) * inferred_interval) / 60.0
        potential_hourly_records = round(total_hours * len(meters))

    memory_bytes = int(df.memory_usage(deep=True).sum())
    memory_mb = round(memory_bytes / (1024.0 ** 2), 4)

    return InspectionReport(
        file_path=str(file_path),
        total_available_meters=total_available_meters,
        selected_meters=meters,
        shape=df.shape,
        columns=list(df.columns),
        dtypes={col: str(dtype) for col, dtype in df.dtypes.items()},
        timestamp_min=ts_min,
        timestamp_max=ts_max,
        inferred_interval_minutes=inferred_interval,
        potential_hourly_records=potential_hourly_records,
        missing_values_per_column=missing_per_col,
        total_missing_values=total_missing,
        zero_readings_per_meter=zero_counts,
        zero_percentage_per_meter=zero_pcts,
        total_zero_readings=total_zeros,
        negative_readings_count=negative_count,
        memory_usage_bytes=memory_bytes,
        memory_usage_mb=memory_mb,
    )


def format_report(report: InspectionReport) -> str:
    """Format an `InspectionReport` into a readable terminal summary."""
    lines = [
        "=" * 70,
        "PowerGrid Intelligence — Module 1: Raw Dataset Inspection Report",
        "=" * 70,
        f"File Path                : {report.file_path}",
        f"Available Meters in File : {report.total_available_meters}",
        f"Selected Meters Loaded   : {len(report.selected_meters)} "
        f"({report.selected_meters[0]} .. {report.selected_meters[-1]})",
        f"Loaded DataFrame Shape   : {report.shape[0]:,} rows x {report.shape[1]} columns",
        f"Timestamp Range          : {report.timestamp_min} -> {report.timestamp_max}",
        f"Inferred Interval        : {report.inferred_interval_minutes} minutes",
        f"Potential Hourly Records : {report.potential_hourly_records:,} "
        f"(across {len(report.selected_meters)} meters before cleaning)"
        if report.potential_hourly_records is not None
        else "Potential Hourly Records : N/A",
        f"Total Missing Values     : {report.total_missing_values:,}",
        f"Total Zero Readings      : {report.total_zero_readings:,}",
        f"Negative Readings        : {report.negative_readings_count:,}",
        f"Memory Usage (deep)      : {report.memory_usage_mb:.4f} MB "
        f"({report.memory_usage_bytes:,} bytes)",
        "-" * 70,
        "Per-Column Details (Missing | Zeros | Dtype):",
    ]

    for col in report.columns:
        missing = report.missing_values_per_column[col]
        dtype = report.dtypes[col]
        if col == "timestamp":
            lines.append(f"  {col:<12} | missing: {missing:>6,} | dtype: {dtype}")
        else:
            zeros = report.zero_readings_per_meter[col]
            zero_pct = report.zero_percentage_per_meter[col]
            lines.append(
                f"  {col:<12} | missing: {missing:>6,} | "
                f"zeros: {zeros:>7,} ({zero_pct:>5.2f}%) | dtype: {dtype}"
            )

    lines.append("=" * 70)
    return "\n".join(lines)


def inspect_dataset(
    file_path: str | Path = DEFAULT_RAW_DATA_PATH,
    num_meters: int = DEFAULT_NUM_METERS,
    meter_columns: Sequence[str] | None = None,
    sep: str = ";",
    decimal: str = ",",
    float_dtype: str = "float32",
) -> InspectionReport:
    """End-to-end helper to selectively load and inspect the dataset."""
    df, total_available, selected = load_selected_columns(
        file_path=file_path,
        num_meters=num_meters,
        meter_columns=meter_columns,
        sep=sep,
        decimal=decimal,
        float_dtype=float_dtype,
    )
    return analyze_dataset(
        df=df,
        file_path=file_path,
        total_available_meters=total_available,
        selected_meters=selected,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for dataset inspection."""
    parser = argparse.ArgumentParser(
        description="Inspect UCI ElectricityLoadDiagrams20112014 using selective loading."
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=DEFAULT_RAW_DATA_PATH,
        help=f"Path to LD2011_2014.txt (default: {DEFAULT_RAW_DATA_PATH})",
    )
    parser.add_argument(
        "--num-meters",
        type=int,
        default=DEFAULT_NUM_METERS,
        help=f"Number of customer meters to load (default: {DEFAULT_NUM_METERS})",
    )
    parser.add_argument(
        "--float-dtype",
        choices=["float32", "float64"],
        default="float32",
        help="Floating-point precision for loaded meter readings (default: float32)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Module 1 inspection."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        report = inspect_dataset(
            file_path=args.file,
            num_meters=args.num_meters,
            float_dtype=args.float_dtype,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
