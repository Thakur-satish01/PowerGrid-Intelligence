"""Module 2: Data Validation, Activation-Aware Cleaning, and Hourly Aggregation.

This module transforms raw 15-minute smart-meter readings from the UCI
ElectricityLoadDiagrams20112014 dataset (`LD2011_2014.txt`) into a tidy,
leakage-free hourly panel dataset ready for downstream feature engineering
and forecasting.

Key Design Principles:
1. Reuse Module 1's selective loading (`load_selected_columns`) so only the
   target 15 customer meters are loaded into memory.
2. Validate schema, numeric types, timestamp ordering, duplicate timestamps,
   negative/non-finite values, and 15-minute grid continuity.
3. Estimate each meter's activation timestamp independently using its first
   positive reading outside known Portuguese Daylight Saving Time (DST) dates.
4. Distinguish pre-activation zeros (unavailable) from valid post-activation
   zeros (preserved as 0.0 kW).
5. Aggregate to hourly mean power in kW using right-closed, right-labeled
   intervals (`resample("1h", closed="right", label="right")`) and mark hours
   with fewer than 4 valid quarter-hour readings as unavailable (`NaN`).
6. Flag Portuguese DST transition dates conservatively (`is_dst_affected=True`,
   `is_valid_target=False`) while preserving the full chronological grid.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import date
import json
from pathlib import Path
import time
from typing import Sequence

import numpy as np
import pandas as pd

from src.inspect_data import (
    DEFAULT_NUM_METERS,
    DEFAULT_RAW_DATA_PATH,
    load_selected_columns,
)


DEFAULT_OUTPUT_CSV_PATH = Path("data/processed/hourly_energy.csv")
DEFAULT_REPORT_JSON_PATH = Path("results/preprocessing_report.json")
EXPECTED_UCI_HOURS_PER_METER = 35_064
EXPECTED_UCI_NUM_METERS = 15
EXPECTED_UCI_TOTAL_ROWS = EXPECTED_UCI_HOURS_PER_METER * EXPECTED_UCI_NUM_METERS


@dataclass(frozen=True)
class ValidationSummary:
    """Summary of raw 15-minute data validation and grid checks."""

    input_rows: int
    input_columns: int
    selected_meters: list[str]
    duplicate_timestamps_detected: int
    duplicate_timestamps_resolved: int
    missing_readings_raw: int
    negative_readings_sanitized: int
    non_finite_readings_sanitized: int
    grid_rows_after_reindex: int
    missing_15min_grid_slots: int
    non_15min_intervals_detected: int


@dataclass(frozen=True)
class PreprocessingReport:
    """Comprehensive preprocessing quality report serialized to JSON."""

    source_file: str
    output_csv: str
    input_dimensions: dict[str, int]
    output_grid_dimensions: dict[str, int]
    matches_expected_uci_grid: bool
    valid_hourly_observations: int
    invalid_hourly_observations: int
    pre_activation_15min_observations: int
    pre_activation_hourly_observations: int
    post_activation_zero_15min_readings: int
    post_activation_zero_hourly_readings: int
    missing_readings_raw: int
    negative_readings_sanitized: int
    non_finite_readings_sanitized: int
    incomplete_hourly_intervals: int
    duplicate_timestamps_detected: int
    duplicate_timestamps_resolved: int
    missing_15min_grid_slots: int
    non_15min_intervals_detected: int
    dst_transition_dates: list[str]
    dst_excluded_hourly_observations: int
    exclusion_overlap_breakdown: dict[str, int]
    meter_activation_timestamps: dict[str, str | None]
    output_memory_usage_bytes: int
    output_memory_usage_mb: float
    execution_time_seconds: float


def _last_sunday_of_month(year: int, month: int) -> date:
    """Return the last Sunday for a given year and month (e.g. March or October)."""
    month_end = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    # weekday(): Monday=0 ... Sunday=6. Subtract (weekday + 1) % 7 days to get Sunday.
    offset_days = (month_end.weekday() + 1) % 7
    return (month_end - pd.Timedelta(days=offset_days)).date()


def get_portuguese_dst_dates(years: Sequence[int]) -> list[date]:
    """Compute Portuguese DST transition dates (last Sunday of March & October).

    In Portugal (Europe/Lisbon, WET/WEST), clocks spring forward on the last
    Sunday of March and fall back on the last Sunday of October.
    """
    unique_years = sorted({int(y) for y in years})
    dst_dates: list[date] = []
    for year in unique_years:
        dst_dates.append(_last_sunday_of_month(year, 3))
        dst_dates.append(_last_sunday_of_month(year, 10))
    return sorted(dst_dates)


def validate_and_prepare_15min_data(
    df: pd.DataFrame,
    meter_columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, list[str], ValidationSummary]:
    """Validate raw 15-minute data, resolve identical duplicates, and align grid.

    Args:
        df: Raw wide DataFrame containing 'timestamp' and meter load columns.
        meter_columns: Optional explicit ordered list of meter columns. If None,
            all columns except 'timestamp' are treated as meter columns.

    Returns:
        Tuple of `(grid_df, meters, ValidationSummary)` where `grid_df` has a
        regular 15-minute chronological `timestamp` column and sanitized
        `float32` meter columns (negatives and non-finite values converted to NaN).

    Raises:
        ValueError: On missing columns, empty input, unparseable timestamps,
            non-numeric meter columns, or conflicting duplicate timestamps.
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty; cannot preprocess 0 rows.")

    if "timestamp" not in df.columns:
        raise ValueError("Input DataFrame must contain a 'timestamp' column.")

    meters = (
        list(meter_columns)
        if meter_columns is not None
        else [col for col in df.columns if col != "timestamp"]
    )
    if not meters:
        raise ValueError("Input DataFrame must contain at least one meter column.")

    missing_cols = [col for col in meters if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Expected meter columns missing from DataFrame: {missing_cols}")

    if len(set(meters)) != len(meters):
        raise ValueError("Duplicate meter column names provided.")

    input_rows, input_cols = df.shape
    work_df = df[["timestamp", *meters]].copy()

    # Validate timestamp parsing without mutating caller's DataFrame.
    parsed_ts = pd.to_datetime(work_df["timestamp"], errors="coerce")
    invalid_ts_count = int(parsed_ts.isna().sum())
    if invalid_ts_count > 0:
        raise ValueError(
            f"Found {invalid_ts_count} invalid/NaT timestamp(s) in input data."
        )
    work_df["timestamp"] = parsed_ts

    # Validate numerical dtypes for all meter columns.
    for meter in meters:
        if not pd.api.types.is_numeric_dtype(work_df[meter]):
            raise ValueError(
                f"Meter column '{meter}' must have numeric dtype, got "
                f"'{work_df[meter].dtype}'."
            )

    # Sort chronologically before checking duplicates and grid spacing.
    work_df = work_df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)

    # Detect duplicate timestamps: allow identical duplicates, reject conflicts.
    dup_ts_mask = work_df["timestamp"].duplicated(keep=False)
    dup_extra_count = int(work_df["timestamp"].duplicated(keep="first").sum())
    resolved_dups = 0

    if dup_ts_mask.any():
        dup_subset = work_df.loc[dup_ts_mask]
        # Treat NaN == NaN as identical across duplicate timestamps.
        dedup_by_ts = dup_subset.drop_duplicates(subset=["timestamp"], keep="first")
        dedup_by_all = dup_subset.drop_duplicates(
            subset=["timestamp", *meters], keep="first"
        )
        if len(dedup_by_ts) != len(dedup_by_all):
            has_conflict = (
                dup_subset.groupby("timestamp")[meters]
                .nunique(dropna=False)
                .gt(1)
                .any(axis=1)
            )
            conflicting_ts = [str(ts) for ts in has_conflict[has_conflict].index]
            raise ValueError(
                "Conflicting duplicate timestamps detected with unequal meter "
                f"readings at: {conflicting_ts[:5]}"
            )

        work_df = work_df.drop_duplicates(subset=["timestamp"], keep="first").reset_index(
            drop=True
        )
        resolved_dups = dup_extra_count

    # Inspect raw 15-minute intervals prior to grid alignment.
    diffs = work_df["timestamp"].diff().dropna()
    non_15min_intervals = int((diffs != pd.Timedelta(minutes=15)).sum())

    # Count missing, non-finite, and negative readings before sanitizing.
    meter_values = work_df[meters].to_numpy(dtype=np.float64, copy=False)
    missing_raw = int(np.isnan(meter_values).sum())
    non_finite_count = int(np.isinf(meter_values).sum())
    negative_count = int((np.isfinite(meter_values) & (meter_values < 0)).sum())

    # Convert negative and non-finite (+/-inf) readings to NaN and cast to float32.
    for meter in meters:
        col_vals = work_df[meter].astype(np.float32)
        invalid_mask = ~np.isfinite(col_vals) | (col_vals < 0)
        if invalid_mask.any():
            col_vals = col_vals.mask(invalid_mask, np.nan)
        work_df[meter] = col_vals

    # Align to a complete 15-minute chronological grid so missing slots become NaN
    # instead of silently vanishing from the timeline.
    ts_min = work_df["timestamp"].iloc[0]
    ts_max = work_df["timestamp"].iloc[-1]
    expected_grid = pd.date_range(start=ts_min, end=ts_max, freq="15min")
    grid_df = (
        work_df.set_index("timestamp")
        .reindex(expected_grid)
        .rename_axis("timestamp")
        .reset_index()
    )
    missing_grid_slots = int(len(expected_grid) - len(work_df))

    summary = ValidationSummary(
        input_rows=input_rows,
        input_columns=input_cols,
        selected_meters=meters,
        duplicate_timestamps_detected=dup_extra_count,
        duplicate_timestamps_resolved=resolved_dups,
        missing_readings_raw=missing_raw,
        negative_readings_sanitized=negative_count,
        non_finite_readings_sanitized=non_finite_count,
        grid_rows_after_reindex=len(grid_df),
        missing_15min_grid_slots=missing_grid_slots,
        non_15min_intervals_detected=non_15min_intervals,
    )
    return grid_df, meters, summary


def estimate_meter_activations_and_mask_pre_activation(
    grid_df: pd.DataFrame,
    meters: Sequence[str],
    dst_dates: Sequence[date],
) -> tuple[pd.DataFrame, dict[str, pd.Timestamp | None], int, int]:
    """Estimate each meter's activation timestamp and mask pre-activation zeros.

    For each meter independently, the activation timestamp is the earliest
    chronological timestamp with a strictly positive (> 0), finite reading that
    does not fall on a Portuguese DST transition date.

    Readings strictly before that activation timestamp are set to NaN (unavailable),
    while legitimate zero readings at or after activation are preserved as 0.0.
    Completely inactive meters (no positive non-DST readings) receive None and all
    their readings are marked unavailable.
    """
    cleaned_df = grid_df.copy()
    dst_date_set = set(dst_dates)
    is_dst_row = cleaned_df["timestamp"].dt.date.isin(dst_date_set)

    activation_map: dict[str, pd.Timestamp | None] = {}
    pre_activation_15min_count = 0
    post_activation_zero_15min_count = 0

    for meter in meters:
        series = cleaned_df[meter]
        valid_positive_mask = series.notna() & (series > 0) & (~is_dst_row)

        if not valid_positive_mask.any():
            activation_map[meter] = None
            pre_activation_15min_count += int(len(cleaned_df))
            cleaned_df[meter] = np.float32(np.nan)
            continue

        activation_ts = cleaned_df.loc[valid_positive_mask, "timestamp"].iloc[0]
        activation_map[meter] = pd.Timestamp(activation_ts)

        pre_mask = cleaned_df["timestamp"] < activation_ts
        post_mask = ~pre_mask

        pre_activation_15min_count += int(pre_mask.sum())
        post_activation_zero_15min_count += int((series[post_mask] == 0).sum())

        # Replace pre-activation readings (including pre-activation zeros) with NaN.
        cleaned_df.loc[pre_mask, meter] = np.float32(np.nan)

    return (
        cleaned_df,
        activation_map,
        pre_activation_15min_count,
        post_activation_zero_15min_count,
    )


def aggregate_to_hourly(
    cleaned_15min_df: pd.DataFrame,
    meters: Sequence[str],
    min_valid_readings: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Aggregate 15-minute kW data into right-closed hourly mean kW and counts.

    Uses `resample("1h", closed="right", label="right")` so intervals
    `(HH:00, HH+1:00]` map to hour-ending timestamp `HH+1:00`. Any hourly bucket
    with fewer than `min_valid_readings` (default 4) valid 15-minute readings is
    marked unavailable (`NaN`).
    """
    indexed = cleaned_15min_df.set_index("timestamp")[list(meters)]
    resampler = indexed.resample("1h", closed="right", label="right")

    hourly_counts = resampler.count().astype(np.int8)
    hourly_mean = resampler.mean().astype(np.float32)

    incomplete_mask = hourly_counts < min_valid_readings
    incomplete_count = int(incomplete_mask.sum().sum())
    hourly_mean = hourly_mean.where(~incomplete_mask, np.float32(np.nan))

    return hourly_mean, hourly_counts, incomplete_count


def build_long_hourly_dataset(
    hourly_mean: pd.DataFrame,
    hourly_counts: pd.DataFrame,
    activation_map: dict[str, pd.Timestamp | None],
    dst_dates: Sequence[date],
) -> pd.DataFrame:
    """Melt wide hourly tables into a tidy long-format DataFrame."""
    load_long = (
        hourly_mean.reset_index()
        .rename(columns={"index": "timestamp"})
        .melt(id_vars="timestamp", var_name="meter_id", value_name="load_kw")
    )
    counts_long = (
        hourly_counts.reset_index()
        .rename(columns={"index": "timestamp"})
        .melt(id_vars="timestamp", var_name="meter_id", value_name="valid_readings")
    )

    if not (
        load_long["timestamp"].equals(counts_long["timestamp"])
        and load_long["meter_id"].equals(counts_long["meter_id"])
    ):
        raise RuntimeError("Timestamp/meter alignment mismatch during wide-to-long melt.")

    long_df = load_long
    long_df["load_kw"] = long_df["load_kw"].astype(np.float32)
    long_df["valid_readings"] = counts_long["valid_readings"].astype(np.int8)

    # Determine hourly active status from each meter's independent activation timestamp.
    activation_series = pd.to_datetime(long_df["meter_id"].map(activation_map))
    long_df["is_active"] = (
        activation_series.notna() & (long_df["timestamp"] >= activation_series)
    ).astype(bool)

    dst_date_set = set(dst_dates)
    long_df["is_dst_affected"] = long_df["timestamp"].dt.date.isin(dst_date_set).astype(
        bool
    )

    long_df["is_valid_target"] = (
        long_df["is_active"]
        & (~long_df["is_dst_affected"])
        & (long_df["valid_readings"] == 4)
        & long_df["load_kw"].notna()
    ).astype(bool)

    # Sort deterministically by composite key and convert meter_id to category for RAM efficiency.
    long_df = long_df.sort_values(
        ["meter_id", "timestamp"], kind="mergesort"
    ).reset_index(drop=True)
    long_df["meter_id"] = long_df["meter_id"].astype("category")

    if long_df.duplicated(subset=["meter_id", "timestamp"]).any():
        raise RuntimeError(
            "Composite key uniqueness violated for (meter_id, timestamp)."
        )

    return long_df[
        [
            "timestamp",
            "meter_id",
            "load_kw",
            "valid_readings",
            "is_active",
            "is_dst_affected",
            "is_valid_target",
        ]
    ]


def preprocess_dataframe(
    raw_df: pd.DataFrame,
    meter_columns: Sequence[str] | None = None,
    source_file: str = "<in-memory>",
    output_csv: str = str(DEFAULT_OUTPUT_CSV_PATH),
) -> tuple[pd.DataFrame, PreprocessingReport]:
    """Run the complete Module 2 pipeline on an already-loaded DataFrame."""
    start_time = time.perf_counter()

    grid_df, meters, val_summary = validate_and_prepare_15min_data(
        raw_df, meter_columns=meter_columns
    )

    ts_min_date = grid_df["timestamp"].iloc[0].date()
    ts_max_date = grid_df["timestamp"].iloc[-1].date()
    years = grid_df["timestamp"].dt.year.unique().tolist()
    dst_dates = [
        d for d in get_portuguese_dst_dates(years) if ts_min_date <= d <= ts_max_date
    ]

    (
        cleaned_15min_df,
        activation_map,
        pre_active_15m,
        post_zero_15m,
    ) = estimate_meter_activations_and_mask_pre_activation(
        grid_df=grid_df,
        meters=meters,
        dst_dates=dst_dates,
    )

    hourly_mean, hourly_counts, incomplete_hourly = aggregate_to_hourly(
        cleaned_15min_df=cleaned_15min_df,
        meters=meters,
        min_valid_readings=4,
    )

    long_df = build_long_hourly_dataset(
        hourly_mean=hourly_mean,
        hourly_counts=hourly_counts,
        activation_map=activation_map,
        dst_dates=dst_dates,
    )

    elapsed = round(time.perf_counter() - start_time, 4)

    n_hours_per_meter = int(long_df["timestamp"].nunique())
    n_meters = len(meters)
    total_rows = int(len(long_df))
    matches_expected_uci = (
        n_meters == EXPECTED_UCI_NUM_METERS
        and n_hours_per_meter == EXPECTED_UCI_HOURS_PER_METER
        and total_rows == EXPECTED_UCI_TOTAL_ROWS
    )

    valid_hourly = int(long_df["is_valid_target"].sum())
    invalid_hourly = int(total_rows - valid_hourly)
    pre_active_hourly = int((~long_df["is_active"]).sum())
    post_zero_hourly = int(
        (long_df["is_active"] & (long_df["load_kw"] == 0)).sum()
    )
    dst_excluded_hourly = int(long_df["is_dst_affected"].sum())
    overlap_pre_active_and_dst = int(
        ((~long_df["is_active"]) & long_df["is_dst_affected"]).sum()
    )
    pre_active_non_dst = int(
        ((~long_df["is_active"]) & (~long_df["is_dst_affected"])).sum()
    )
    active_incomplete_non_dst = int(
        (
            long_df["is_active"]
            & (~long_df["is_dst_affected"])
            & (long_df["valid_readings"] < 4)
        ).sum()
    )
    active_dst_only = int((long_df["is_active"] & long_df["is_dst_affected"]).sum())
    exclusion_breakdown = {
        "pre_activation_non_dst_hourly": pre_active_non_dst,
        "pre_activation_and_dst_overlap_hourly": overlap_pre_active_and_dst,
        "active_incomplete_non_dst_hourly": active_incomplete_non_dst,
        "active_dst_excluded_hourly": active_dst_only,
    }

    mem_bytes = int(long_df.memory_usage(deep=True).sum())
    mem_mb = round(mem_bytes / (1024.0 ** 2), 4)

    report = PreprocessingReport(
        source_file=source_file,
        output_csv=output_csv,
        input_dimensions={
            "rows": val_summary.input_rows,
            "columns": val_summary.input_columns,
            "meters": n_meters,
        },
        output_grid_dimensions={
            "total_rows": total_rows,
            "columns": int(long_df.shape[1]),
            "hours_per_meter": n_hours_per_meter,
            "meters": n_meters,
        },
        matches_expected_uci_grid=matches_expected_uci,
        valid_hourly_observations=valid_hourly,
        invalid_hourly_observations=invalid_hourly,
        pre_activation_15min_observations=pre_active_15m,
        pre_activation_hourly_observations=pre_active_hourly,
        post_activation_zero_15min_readings=post_zero_15m,
        post_activation_zero_hourly_readings=post_zero_hourly,
        missing_readings_raw=val_summary.missing_readings_raw,
        negative_readings_sanitized=val_summary.negative_readings_sanitized,
        non_finite_readings_sanitized=val_summary.non_finite_readings_sanitized,
        incomplete_hourly_intervals=incomplete_hourly,
        duplicate_timestamps_detected=val_summary.duplicate_timestamps_detected,
        duplicate_timestamps_resolved=val_summary.duplicate_timestamps_resolved,
        missing_15min_grid_slots=val_summary.missing_15min_grid_slots,
        non_15min_intervals_detected=val_summary.non_15min_intervals_detected,
        dst_transition_dates=[d.isoformat() for d in dst_dates],
        dst_excluded_hourly_observations=dst_excluded_hourly,
        exclusion_overlap_breakdown=exclusion_breakdown,
        meter_activation_timestamps={
            m: (ts.isoformat() if ts is not None else None)
            for m, ts in activation_map.items()
        },
        output_memory_usage_bytes=mem_bytes,
        output_memory_usage_mb=mem_mb,
        execution_time_seconds=elapsed,
    )
    return long_df, report


def run_preprocessing_pipeline(
    input_path: str | Path = DEFAULT_RAW_DATA_PATH,
    output_csv_path: str | Path = DEFAULT_OUTPUT_CSV_PATH,
    report_json_path: str | Path = DEFAULT_REPORT_JSON_PATH,
    num_meters: int = DEFAULT_NUM_METERS,
    meter_columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, PreprocessingReport]:
    """Load raw UCI data selectively, preprocess, and persist CSV + JSON report."""
    total_start = time.perf_counter()

    raw_df, _, selected_meters = load_selected_columns(
        file_path=input_path,
        num_meters=num_meters,
        meter_columns=meter_columns,
        float_dtype="float32",
    )

    long_df, report = preprocess_dataframe(
        raw_df=raw_df,
        meter_columns=selected_meters,
        source_file=str(input_path),
        output_csv=str(output_csv_path),
    )

    out_csv = Path(output_csv_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    long_df.to_csv(out_csv, index=False)

    out_report = Path(report_json_path)
    out_report.parent.mkdir(parents=True, exist_ok=True)

    total_elapsed = round(time.perf_counter() - total_start, 4)
    report_dict = asdict(report)
    report_dict["execution_time_seconds"] = total_elapsed
    out_report.write_text(json.dumps(report_dict, indent=2), encoding="utf-8")

    # Reflect end-to-end execution time (load + transform + save) in returned dataclass.
    final_report = PreprocessingReport(**report_dict)
    return long_df, final_report


def format_preprocessing_summary(report: PreprocessingReport) -> str:
    """Format a readable terminal summary of Module 2 execution results."""
    lines = [
        "=" * 74,
        "PowerGrid Intelligence — Module 2: Preprocessing & Hourly Aggregation",
        "=" * 74,
        f"Source File                     : {report.source_file}",
        f"Output CSV                      : {report.output_csv}",
        f"Input Dimensions                : {report.input_dimensions['rows']:,} rows x "
        f"{report.input_dimensions['columns']} cols ({report.input_dimensions['meters']} meters)",
        f"Output Grid Dimensions          : {report.output_grid_dimensions['total_rows']:,} rows x "
        f"{report.output_grid_dimensions['columns']} cols "
        f"({report.output_grid_dimensions['hours_per_meter']:,} hrs/meter)",
        f"Matches Expected UCI Grid       : {report.matches_expected_uci_grid}",
        f"Valid Hourly Observations       : {report.valid_hourly_observations:,}",
        f"Invalid Hourly Observations     : {report.invalid_hourly_observations:,}",
        f"Pre-Activation 15m / Hourly     : {report.pre_activation_15min_observations:,} / "
        f"{report.pre_activation_hourly_observations:,}",
        f"Post-Activation Zeros (15m/Hr)  : {report.post_activation_zero_15min_readings:,} / "
        f"{report.post_activation_zero_hourly_readings:,}",
        f"Missing / Negative / Non-Finite : {report.missing_readings_raw:,} / "
        f"{report.negative_readings_sanitized:,} / {report.non_finite_readings_sanitized:,}",
        f"Incomplete Hourly Buckets (<4)  : {report.incomplete_hourly_intervals:,}",
        f"Duplicates Detected / Resolved  : {report.duplicate_timestamps_detected:,} / "
        f"{report.duplicate_timestamps_resolved:,}",
        f"DST Dates Flagged               : {', '.join(report.dst_transition_dates)}",
        f"DST Excluded Hourly Rows        : {report.dst_excluded_hourly_observations:,}",
        f"Output Memory Usage             : {report.output_memory_usage_mb:.4f} MiB "
        f"({report.output_memory_usage_bytes:,} bytes)",
        f"Execution Time                  : {report.execution_time_seconds:.4f} seconds",
        "-" * 74,
        "Estimated Meter Activation Timestamps (excluding DST dates):",
    ]
    for meter, ts in report.meter_activation_timestamps.items():
        lines.append(f"  {meter:<10} -> {ts if ts is not None else 'INACTIVE (all-zero/NaN)'}")
    lines.append("=" * 74)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Module 2 preprocessing."""
    parser = argparse.ArgumentParser(
        description="Preprocess UCI 15-minute meter loads into tidy hourly data."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_RAW_DATA_PATH,
        help=f"Path to raw LD2011_2014.txt (default: {DEFAULT_RAW_DATA_PATH})",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV_PATH,
        help=f"Path to output hourly CSV (default: {DEFAULT_OUTPUT_CSV_PATH})",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=DEFAULT_REPORT_JSON_PATH,
        help=f"Path to output JSON quality report (default: {DEFAULT_REPORT_JSON_PATH})",
    )
    parser.add_argument(
        "--num-meters",
        type=int,
        default=DEFAULT_NUM_METERS,
        help=f"Number of customer meters to process (default: {DEFAULT_NUM_METERS})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Module 2 preprocessing."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        _, report = run_preprocessing_pipeline(
            input_path=args.input,
            output_csv_path=args.output_csv,
            report_json_path=args.report_json,
            num_meters=args.num_meters,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    print(format_preprocessing_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
