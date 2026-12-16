"""Module 3 (Part B): Leakage-Free Feature Engineering & Chronological Splitting.

This module loads `data/processed/hourly_energy.csv`, validates strict schema,
boolean parsing, composite key uniqueness, and hourly timeline continuity, and
produces an ML-ready dataset (`data/processed/features.csv`) for one-hour-ahead
rolling forecasting.

Timestamp & Split Convention:
    Every row's `timestamp` is the right endpoint of `(timestamp - 1h, timestamp]`.
    To attribute every interval to the calendar period in which electricity was
    consumed, calendar features and chronological splits use:
        `consumption_ts = timestamp - 1 hour` (equivalently interval start).
    Thus, an interval ending at `2014-01-01 00:00:00` represents consumption on
    `2013-12-31 23:00–24:00` and belongs to December 2013 (`train`), not `validation`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Sequence

import numpy as np
import pandas as pd


DEFAULT_HOURLY_INPUT_PATH = Path("data/processed/hourly_energy.csv")
DEFAULT_FEATURES_OUTPUT_PATH = Path("data/processed/features.csv")
DEFAULT_FE_REPORT_PATH = Path("results/feature_engineering_report.json")

LAG_HOURS: tuple[int, ...] = (1, 2, 3, 6, 12, 24, 48, 72, 168)
ROLLING_MEAN_WINDOWS: tuple[int, ...] = (3, 6, 12, 24, 168)
ROLLING_STATS_WINDOWS: tuple[int, ...] = (24, 168)

# Chronological boundaries defined on consumption start time (timestamp - 1h).
TRAIN_START = pd.Timestamp("2012-01-01 00:00:00")
VAL_START = pd.Timestamp("2014-01-01 00:00:00")
TEST_START = pd.Timestamp("2014-07-01 00:00:00")
TEST_END_EXCLUSIVE = pd.Timestamp("2015-01-01 00:00:00")

# Explicit allowlist of leakage-free predictors permitted for future ML models.
MODEL_FEATURE_ALLOWLIST: tuple[str, ...] = (
    "meter_code",
    "hour",
    "day_of_week",
    "day_of_month",
    "day_of_year",
    "month",
    "quarter",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "month_sin",
    "month_cos",
    "lag_1h",
    "lag_2h",
    "lag_3h",
    "lag_6h",
    "lag_12h",
    "lag_24h",
    "lag_48h",
    "lag_72h",
    "lag_168h",
    "rolling_mean_3h",
    "rolling_mean_6h",
    "rolling_mean_12h",
    "rolling_mean_24h",
    "rolling_mean_168h",
    "rolling_std_24h",
    "rolling_min_24h",
    "rolling_max_24h",
    "rolling_std_168h",
    "rolling_min_168h",
    "rolling_max_168h",
)

FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "timestamp",
        "meter_id",
        "load_kw",
        "valid_readings",
        "is_active",
        "is_dst_affected",
        "is_valid_target",
        "split",
        "is_model_eligible",
    }
)


@dataclass(frozen=True)
class FeatureEngineeringReport:
    """Audit report for Module 3 feature engineering and dataset splitting."""

    source_file: str
    output_csv: str
    forecasting_paradigm: str
    timestamp_convention: str
    minimum_history_requirement: str
    rolling_min_periods_policy: dict[str, int]
    input_rows: int
    output_rows: int
    output_columns: int
    num_meters: int
    meter_id_mapping: dict[str, int]
    feature_allowlist: list[str]
    split_total_rows: dict[str, int]
    split_eligible_rows: dict[str, int]
    meter_split_eligible_rows: dict[str, dict[str, int]]
    total_model_eligible_rows: int
    missing_feature_counts: dict[str, int]
    missing_feature_counts_eligible_rows: dict[str, int]
    output_memory_usage_bytes: int
    output_memory_usage_mb: float
    execution_time_seconds: float


def parse_strict_bool_series(series: pd.Series, column_name: str) -> pd.Series:
    """Parse boolean values safely so string 'False' is never coerced to True."""
    if pd.api.types.is_bool_dtype(series):
        if series.isna().any():
            raise ValueError(f"Boolean column '{column_name}' contains missing values.")
        return series.astype(bool)

    if pd.api.types.is_integer_dtype(series):
        unique_vals = set(series.dropna().unique().tolist())
        if series.isna().any() or not unique_vals.issubset({0, 1}):
            raise ValueError(
                f"Integer boolean column '{column_name}' has invalid values: {unique_vals}"
            )
        return series.astype(bool)

    normalized = series.astype(str).str.strip().str.lower()
    mapping = {"true": True, "false": False, "1": True, "0": False}
    mapped = normalized.map(mapping)
    if mapped.isna().any():
        bad_vals = sorted(normalized[mapped.isna()].unique().tolist())[:5]
        raise ValueError(
            f"Column '{column_name}' contains unparseable boolean values: {bad_vals}"
        )
    return mapped.astype(bool)


def load_and_validate_hourly_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load preprocessed hourly CSV with strict dtypes, booleans, and grid checks."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Preprocessed hourly CSV not found at '{path}'. "
            "Run Module 2 (`python -m src.preprocessing`) first."
        )

    required_cols = [
        "timestamp",
        "meter_id",
        "load_kw",
        "valid_readings",
        "is_active",
        "is_dst_affected",
        "is_valid_target",
    ]
    # Read boolean flags as strings first so "False" is explicitly mapped, never cast via bool().
    raw = pd.read_csv(
        path,
        dtype={
            "timestamp": "string",
            "meter_id": "string",
            "load_kw": "float32",
            "valid_readings": "int8",
            "is_active": "string",
            "is_dst_affected": "string",
            "is_valid_target": "string",
        },
        keep_default_na=True,
    )

    missing_cols = [col for col in required_cols if col not in raw.columns]
    if missing_cols:
        raise ValueError(f"Hourly CSV missing required columns: {missing_cols}")

    if raw.empty:
        raise ValueError(f"Hourly CSV '{path}' is empty.")

    return validate_hourly_dataframe(raw)


def validate_hourly_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate schema, booleans, composite key uniqueness, and hourly continuity."""
    required_cols = [
        "timestamp",
        "meter_id",
        "load_kw",
        "valid_readings",
        "is_active",
        "is_dst_affected",
        "is_valid_target",
    ]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"DataFrame missing required columns: {missing_cols}")

    if df.empty:
        raise ValueError("Input hourly DataFrame is empty.")

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    if work["timestamp"].isna().any():
        raise ValueError("Found invalid/NaT timestamp(s) in hourly input.")

    if work["meter_id"].isna().any():
        raise ValueError("Found missing meter_id values in hourly input.")
    work["meter_id"] = work["meter_id"].astype(str)

    if not pd.api.types.is_numeric_dtype(work["load_kw"]):
        raise ValueError("Column 'load_kw' must be numeric.")
    work["load_kw"] = work["load_kw"].astype(np.float32)

    if not pd.api.types.is_numeric_dtype(work["valid_readings"]):
        raise ValueError("Column 'valid_readings' must be numeric.")
    work["valid_readings"] = work["valid_readings"].astype(np.int8)

    for bool_col in ("is_active", "is_dst_affected", "is_valid_target"):
        work[bool_col] = parse_strict_bool_series(work[bool_col], bool_col)

    # Check composite key uniqueness before sorting.
    if work.duplicated(subset=["timestamp", "meter_id"]).any():
        raise ValueError("Duplicate (timestamp, meter_id) composite keys detected.")

    work = work.sort_values(["meter_id", "timestamp"], kind="mergesort").reset_index(
        drop=True
    )

    # Verify complete 1-hour spacing within every meter without gaps.
    diffs = work.groupby("meter_id", sort=False)["timestamp"].diff().dropna()
    bad_spacing = diffs[diffs != pd.Timedelta(hours=1)]
    if not bad_spacing.empty:
        raise ValueError(
            "Incomplete or non-hourly spacing detected per meter; "
            f"first unexpected delta: {bad_spacing.iloc[0]}"
        )

    # Verify all meters share identical start/end timestamps (complete panel grid).
    bounds = work.groupby("meter_id")["timestamp"].agg(["min", "max", "count"])
    if bounds["min"].nunique() != 1 or bounds["max"].nunique() != 1 or bounds["count"].nunique() != 1:
        raise ValueError("Meters do not share a uniform aligned hourly grid.")

    work["meter_id"] = work["meter_id"].astype("category")
    return work


def create_meter_encoding(
    df: pd.DataFrame,
) -> tuple[pd.Series, dict[str, int]]:
    """Create a deterministic integer encoding sorted alphabetically by meter_id."""
    unique_meters = sorted(df["meter_id"].astype(str).unique().tolist())
    mapping = {meter: idx for idx, meter in enumerate(unique_meters)}
    encoded = df["meter_id"].astype(str).map(mapping).astype(np.int16)

    if encoded.isna().any() or len(mapping) != len(unique_meters):
        raise RuntimeError("Meter encoding failed bijection validation.")

    return encoded, mapping


def assign_chronological_splits(timestamps: pd.Series) -> pd.Series:
    """Assign chronological splits using consumption start time (timestamp - 1h).

    Because each hourly timestamp `t` represents `(t - 1h, t]`, `t = 2014-01-01 00:00`
    captures `2013-12-31 23:00–24:00` and belongs to `train` (Jan 2012 – Dec 2013).
    """
    consumption_ts = timestamps - pd.Timedelta(hours=1)
    splits = np.full(len(timestamps), "post_test", dtype=object)

    pre_mask = consumption_ts < TRAIN_START
    train_mask = (consumption_ts >= TRAIN_START) & (consumption_ts < VAL_START)
    val_mask = (consumption_ts >= VAL_START) & (consumption_ts < TEST_START)
    test_mask = (consumption_ts >= TEST_START) & (consumption_ts < TEST_END_EXCLUSIVE)

    splits[pre_mask] = "pre_train"
    splits[train_mask] = "train"
    splits[val_mask] = "validation"
    splits[test_mask] = "test"
    return pd.Series(splits, index=timestamps.index, dtype="category")


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar and cyclical time features derived from consumption start time."""
    out = df.copy()
    # Consistent right-endpoint convention: subtract 1h so 00:00 maps to previous day hour 23.
    consumption_ts = out["timestamp"] - pd.Timedelta(hours=1)

    out["hour"] = consumption_ts.dt.hour.astype(np.int8)
    out["day_of_week"] = consumption_ts.dt.day_of_week.astype(np.int8)
    out["day_of_month"] = consumption_ts.dt.day.astype(np.int8)
    out["day_of_year"] = consumption_ts.dt.day_of_year.astype(np.int16)
    out["month"] = consumption_ts.dt.month.astype(np.int8)
    out["quarter"] = consumption_ts.dt.quarter.astype(np.int8)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(np.int8)

    # Cyclical unit-circle encodings preserve wrap-around continuity (e.g. 23:00 -> 00:00).
    out["hour_sin"] = np.sin(2.0 * np.pi * out["hour"] / 24.0).astype(np.float32)
    out["hour_cos"] = np.cos(2.0 * np.pi * out["hour"] / 24.0).astype(np.float32)

    out["weekday_sin"] = np.sin(2.0 * np.pi * out["day_of_week"] / 7.0).astype(np.float32)
    out["weekday_cos"] = np.cos(2.0 * np.pi * out["day_of_week"] / 7.0).astype(np.float32)

    out["month_sin"] = np.sin(2.0 * np.pi * (out["month"] - 1) / 12.0).astype(np.float32)
    out["month_cos"] = np.cos(2.0 * np.pi * (out["month"] - 1) / 12.0).astype(np.float32)

    return out


def add_lag_and_rolling_features(
    df: pd.DataFrame,
    lag_hours: Sequence[int] = LAG_HOURS,
    rolling_mean_windows: Sequence[int] = ROLLING_MEAN_WINDOWS,
    rolling_stats_windows: Sequence[int] = ROLLING_STATS_WINDOWS,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Compute strictly historical lag and rolling features from valid-only loads.

    Steps preventing cross-meter and target leakage:
    1. Mask all invalid target observations (`~is_valid_target`) to NaN before any shift.
    2. Group strictly by `meter_id` before calling `shift()`.
    3. Shift by 1 hour (`shift(1)`) prior to every rolling calculation so current
       `load_kw[t]` never enters any rolling window.
    """
    out = df.copy()
    # Mask invalid historical loads (pre-activation, incomplete <4, and DST rows) to NaN.
    masked_load = out["load_kw"].where(out["is_valid_target"], np.float32(np.nan))
    out["_masked_load"] = masked_load

    grouped_load = out.groupby("meter_id", observed=True, sort=False)["_masked_load"]

    for lag in lag_hours:
        if lag <= 0:
            raise ValueError(f"Lag hours must be positive to prevent leakage, got {lag}.")
        out[f"lag_{lag}h"] = grouped_load.shift(lag).astype(np.float32)

    # Shift by 1 hour per meter before computing any rolling window statistics.
    out["_shifted_1h"] = grouped_load.shift(1)
    grouped_shifted = out.groupby("meter_id", observed=True, sort=False)["_shifted_1h"]

    min_periods_policy: dict[str, int] = {}

    for window in rolling_mean_windows:
        min_p = max(2, window // 2) if window >= 3 else 1
        min_periods_policy[f"window_{window}h_mean"] = min_p
        rolled = (
            grouped_shifted.rolling(window=window, min_periods=min_p)
            .mean()
            .reset_index(level=0, drop=True)
        )
        out[f"rolling_mean_{window}h"] = rolled.astype(np.float32)

    for window in rolling_stats_windows:
        min_p = max(2, window // 2)
        min_periods_policy[f"window_{window}h_std_min_max"] = min_p
        roller = grouped_shifted.rolling(window=window, min_periods=min_p)
        out[f"rolling_std_{window}h"] = (
            roller.std(ddof=1).reset_index(level=0, drop=True).astype(np.float32)
        )
        out[f"rolling_min_{window}h"] = (
            roller.min().reset_index(level=0, drop=True).astype(np.float32)
        )
        out[f"rolling_max_{window}h"] = (
            roller.max().reset_index(level=0, drop=True).astype(np.float32)
        )

    out = out.drop(columns=["_masked_load", "_shifted_1h"])
    return out, min_periods_policy


def validate_feature_allowlist(
    feature_allowlist: Sequence[str] = MODEL_FEATURE_ALLOWLIST,
) -> list[str]:
    """Ensure the model feature allowlist contains zero target or leakage columns."""
    features = list(feature_allowlist)
    overlap = set(features).intersection(FORBIDDEN_LEAKAGE_COLUMNS)
    if overlap:
        raise ValueError(
            f"Leakage columns detected in MODEL_FEATURE_ALLOWLIST: {sorted(overlap)}"
        )
    if len(set(features)) != len(features):
        raise ValueError("Duplicate feature names detected in MODEL_FEATURE_ALLOWLIST.")
    return features


def engineer_features_dataframe(
    hourly_df: pd.DataFrame,
    source_file: str = "<in-memory>",
    output_csv: str = str(DEFAULT_FEATURES_OUTPUT_PATH),
) -> tuple[pd.DataFrame, FeatureEngineeringReport]:
    """Run complete Module 3 validation, feature generation, and splitting."""
    start_time = time.perf_counter()

    allowlist = validate_feature_allowlist(MODEL_FEATURE_ALLOWLIST)
    validated = validate_hourly_dataframe(hourly_df)
    input_rows = int(len(validated))

    meter_code, meter_mapping = create_meter_encoding(validated)
    validated["meter_code"] = meter_code

    featured = add_calendar_features(validated)
    featured, min_periods_policy = add_lag_and_rolling_features(featured)
    featured["split"] = assign_chronological_splits(featured["timestamp"])

    # Minimum history requirement: target must be valid in train/val/test AND have >=1h prior load (lag_1h).
    featured["is_model_eligible"] = (
        featured["split"].isin(["train", "validation", "test"])
        & featured["is_valid_target"]
        & featured["lag_1h"].notna()
    ).astype(bool)

    ordered_cols = [
        "timestamp",
        "meter_id",
        "load_kw",
        "valid_readings",
        "is_active",
        "is_dst_affected",
        "is_valid_target",
        "split",
        "is_model_eligible",
        *allowlist,
    ]
    featured = featured[ordered_cols]

    missing_all = {col: int(featured[col].isna().sum()) for col in allowlist}
    eligible_df = featured[featured["is_model_eligible"]]
    missing_eligible = {col: int(eligible_df[col].isna().sum()) for col in allowlist}

    split_order = ["pre_train", "train", "validation", "test", "post_test"]
    split_total_counts = {
        sp: int((featured["split"] == sp).sum())
        for sp in split_order
        if (featured["split"] == sp).any()
    }
    split_eligible_counts = {
        sp: int(((featured["split"] == sp) & featured["is_model_eligible"]).sum())
        for sp in split_order
        if (featured["split"] == sp).any()
    }

    meter_split_eligible: dict[str, dict[str, int]] = {}
    for meter in sorted(meter_mapping.keys()):
        m_sub = featured[featured["meter_id"].astype(str) == meter]
        meter_split_eligible[meter] = {
            sp: int(((m_sub["split"] == sp) & m_sub["is_model_eligible"]).sum())
            for sp in ("train", "validation", "test")
        }

    mem_bytes = int(featured.memory_usage(deep=True).sum())
    mem_mb = round(mem_bytes / (1024.0 ** 2), 4)
    elapsed = round(time.perf_counter() - start_time, 4)

    report = FeatureEngineeringReport(
        source_file=source_file,
        output_csv=output_csv,
        forecasting_paradigm=(
            "One-hour-ahead rolling forecasting using strictly causal historical "
            "loads and known calendar attributes."
        ),
        timestamp_convention=(
            "Right-endpoint hourly timestamps (t-1h, t]; calendar features and "
            "chronological splits use consumption start time (timestamp - 1h)."
        ),
        minimum_history_requirement=(
            "Eligible rows require split in {train, validation, test}, "
            "is_valid_target == True, and lag_1h non-missing (at least 1 hour "
            "of valid immediate history). Longer missing lags/rolling features "
            "are retained as NaN for native XGBoost split handling."
        ),
        rolling_min_periods_policy=min_periods_policy,
        input_rows=input_rows,
        output_rows=int(len(featured)),
        output_columns=int(featured.shape[1]),
        num_meters=len(meter_mapping),
        meter_id_mapping=meter_mapping,
        feature_allowlist=allowlist,
        split_total_rows=split_total_counts,
        split_eligible_rows=split_eligible_counts,
        meter_split_eligible_rows=meter_split_eligible,
        total_model_eligible_rows=int(featured["is_model_eligible"].sum()),
        missing_feature_counts=missing_all,
        missing_feature_counts_eligible_rows=missing_eligible,
        output_memory_usage_bytes=mem_bytes,
        output_memory_usage_mb=mem_mb,
        execution_time_seconds=elapsed,
    )
    return featured, report


def run_feature_engineering_pipeline(
    input_csv_path: str | Path = DEFAULT_HOURLY_INPUT_PATH,
    output_csv_path: str | Path = DEFAULT_FEATURES_OUTPUT_PATH,
    report_json_path: str | Path = DEFAULT_FE_REPORT_PATH,
) -> tuple[pd.DataFrame, FeatureEngineeringReport]:
    """Load preprocessed hourly CSV, build features, and save CSV + JSON report."""
    total_start = time.perf_counter()
    hourly_df = load_and_validate_hourly_csv(input_csv_path)

    featured_df, report = engineer_features_dataframe(
        hourly_df=hourly_df,
        source_file=str(input_csv_path),
        output_csv=str(output_csv_path),
    )

    out_csv = Path(output_csv_path)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    featured_df.to_csv(out_csv, index=False)

    out_report = Path(report_json_path)
    out_report.parent.mkdir(parents=True, exist_ok=True)

    total_elapsed = round(time.perf_counter() - total_start, 4)
    report_dict = asdict(report)
    report_dict["execution_time_seconds"] = total_elapsed
    out_report.write_text(json.dumps(report_dict, indent=2), encoding="utf-8")

    return featured_df, FeatureEngineeringReport(**report_dict)


def format_fe_summary(report: FeatureEngineeringReport) -> str:
    """Format a readable terminal summary of Module 3 feature engineering."""
    lines = [
        "=" * 74,
        "PowerGrid Intelligence — Module 3: Feature Engineering Report",
        "=" * 74,
        f"Source File               : {report.source_file}",
        f"Output CSV                : {report.output_csv}",
        f"Output Dimensions         : {report.output_rows:,} rows x {report.output_columns} cols",
        f"Model Feature Count       : {len(report.feature_allowlist)} features",
        f"Total Model-Eligible Rows : {report.total_model_eligible_rows:,}",
        f"Split Total Rows          : {report.split_total_rows}",
        f"Split Eligible Rows       : {report.split_eligible_rows}",
        f"Output Memory Usage       : {report.output_memory_usage_mb:.4f} MiB "
        f"({report.output_memory_usage_bytes:,} bytes)",
        f"Execution Time            : {report.execution_time_seconds:.4f} seconds",
        "=" * 74,
    ]
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Module 3 feature engineering."""
    parser = argparse.ArgumentParser(
        description="Generate leakage-free calendar, lag, and rolling features."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_HOURLY_INPUT_PATH,
        help=f"Path to hourly_energy.csv (default: {DEFAULT_HOURLY_INPUT_PATH})",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_FEATURES_OUTPUT_PATH,
        help=f"Path to features.csv (default: {DEFAULT_FEATURES_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=DEFAULT_FE_REPORT_PATH,
        help=f"Path to feature engineering JSON report (default: {DEFAULT_FE_REPORT_PATH})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Module 3 feature engineering."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        _, report = run_feature_engineering_pipeline(
            input_csv_path=args.input,
            output_csv_path=args.output_csv,
            report_json_path=args.report_json,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] {exc}")
        return 1
    print(format_fe_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
