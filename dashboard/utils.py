"""Pure, testable utility helpers for the PowerGrid Intelligence dashboard."""

from __future__ import annotations

from datetime import date, datetime
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd

from dashboard.theme import COLORS


# Valid UCI dataset consumption date bounds (consumption_ts = timestamp - 1h).
UCI_MIN_CONSUMPTION_DATE = date(2011, 1, 1)
UCI_MAX_CONSUMPTION_DATE = date(2014, 12, 31)

COLOR_TEAL = COLORS["teal"]
COLOR_BLUE = COLORS["blue"]
COLOR_AMBER = COLORS["warning"]
COLOR_RED = COLORS["danger"]
COLOR_SLATE = COLORS["text_secondary"]
COLOR_PURPLE = COLORS["violet"]
COLOR_GREEN = COLORS["success"]

TIME_WINDOW_PRESETS: dict[str, pd.Timedelta | None] = {
    "24 Hours": pd.Timedelta(hours=24),
    "7 Days": pd.Timedelta(days=7),
    "30 Days": pd.Timedelta(days=30),
    "Full Selected Period": None,
}


def consumption_date_range_to_timestamps(
    start_date: date | datetime | str,
    end_date: date | datetime | str,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Convert inclusive local consumption dates to right-endpoint timestamps.

    Because hourly timestamps represent `(t - 1h, t]`:
    - First hour of `start_date` ends at `start_date 01:00:00`.
    - Last hour of `end_date` ends at `(end_date + 1 day) 00:00:00`.
    """
    start_ts_day = pd.Timestamp(start_date).normalize()
    end_ts_day = pd.Timestamp(end_date).normalize()

    if pd.isna(start_ts_day) or pd.isna(end_ts_day):
        raise ValueError("Start date and end date must be valid calendar dates.")
    if start_ts_day > end_ts_day:
        raise ValueError(
            f"Start date ({start_ts_day.date()}) cannot be after end date ({end_ts_day.date()})."
        )

    right_start = start_ts_day + pd.Timedelta(hours=1)
    right_end = end_ts_day + pd.Timedelta(days=1)
    return right_start, right_end


def validate_meter_selection(
    selected_meters: Sequence[str] | str | None,
    available_meters: Sequence[str],
    allow_empty: bool = False,
) -> list[str]:
    """Validate selected meter ID(s) against the registered meter list."""
    avail_set = set(available_meters)
    if selected_meters is None:
        if allow_empty:
            return []
        raise ValueError("At least one meter must be selected.")

    meters = [selected_meters] if isinstance(selected_meters, str) else list(selected_meters)
    if not meters:
        if allow_empty:
            return []
        raise ValueError("At least one meter must be selected.")

    invalid = [m for m in meters if m not in avail_set]
    if invalid:
        raise ValueError(f"Unknown meter ID(s) selected: {invalid}")
    return list(dict.fromkeys(meters))


def format_metric_value(
    value: float | int | None,
    decimals: int = 2,
    suffix: str = "",
) -> str:
    """Format numeric metric cleanly; render None/NaN as 'Undefined (N/A)'."""
    if value is None:
        return "Undefined (N/A)"
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return "Undefined (N/A)"
    if not np.isfinite(fval):
        return "Undefined (N/A)"
    if decimals == 0:
        return f"{int(round(fval)):,}{suffix}"
    return f"{fval:,.{decimals}f}{suffix}"


def compute_energy_kwh_with_coverage(
    load_kw_series: pd.Series,
    expected_hours: int,
) -> dict[str, float | int | None]:
    """Convert hourly average kW readings into energy (kWh) with data coverage.

    Over 1-hour intervals (`dt = 1.0 h`), each valid hourly mean kW reading
    equals `load_kw * 1.0 kWh`. Missing (`NaN`) hours are excluded rather than
    converted to 0.0, and coverage percentage is reported explicitly.
    """
    valid = load_kw_series.dropna().astype(np.float64)
    valid_hours = int(len(valid))
    coverage_pct = (
        round(float(valid_hours / expected_hours * 100.0), 2)
        if expected_hours > 0
        else 0.0
    )
    if valid_hours == 0:
        return {
            "total_kwh": None,
            "mean_kw": None,
            "min_kw": None,
            "max_kw": None,
            "std_kw": None,
            "valid_hours": 0,
            "expected_hours": int(expected_hours),
            "coverage_pct": coverage_pct,
        }

    return {
        "total_kwh": round(float(valid.sum()), 2),
        "mean_kw": round(float(valid.mean()), 4),
        "min_kw": round(float(valid.min()), 4),
        "max_kw": round(float(valid.max()), 4),
        "std_kw": round(float(valid.std(ddof=1)), 4) if valid_hours >= 2 else 0.0,
        "valid_hours": valid_hours,
        "expected_hours": int(expected_hours),
        "coverage_pct": coverage_pct,
    }


def apply_time_window_preset(
    df: pd.DataFrame,
    preset: str,
    timestamp_col: str = "timestamp",
) -> pd.DataFrame:
    """Return a visualization-window slice for `24 Hours`, `7 Days`, `30 Days`, or full span.

    Does not modify the full-resolution DataFrame used for evaluation metrics or CSV exports.
    """
    if preset not in TIME_WINDOW_PRESETS:
        raise ValueError(f"Unsupported time window preset: {preset!r}")
    delta = TIME_WINDOW_PRESETS[preset]
    if df.empty or delta is None or timestamp_col not in df.columns:
        return df

    ts = pd.to_datetime(df[timestamp_col])
    max_ts = ts.max()
    if pd.isna(max_ts):
        return df
    cutoff = max_ts - delta
    return df.loc[ts >= cutoff].copy()


def filter_alerts_by_search(df: pd.DataFrame, search_query: str) -> pd.DataFrame:
    """Safely filter alerts DataFrame using literal substring matching."""
    q = (search_query or "").strip().lower()
    if df.empty or not q:
        return df

    search_cols = [c for c in ("meter_id", "severity", "suggested_review_reason", "timestamp") if c in df.columns]
    if not search_cols:
        return df

    mask = pd.Series(False, index=df.index)
    for col in search_cols:
        mask = mask | df[col].astype(str).str.lower().str.contains(q, regex=False, na=False)
    return df.loc[mask].copy()


def format_postgres_version_short(server_version: str | None) -> str:
    """Extract concise engine label (e.g. 'PostgreSQL 18.7' or 'PostgreSQL 17.12') from version()."""
    if not server_version:
        return "PostgreSQL"
    match = re.search(r"PostgreSQL\s+\d+(?:\.\d+)?", str(server_version))
    return match.group(0) if match else "PostgreSQL"


def parse_pg_size_to_mb(size_str: str | float | int | None) -> float:
    """Convert PostgreSQL `pg_size_pretty` strings (e.g. '162 MB', '32 kB') into MB."""
    if size_str is None:
        return 0.0
    if isinstance(size_str, (int, float)):
        return float(size_str)
    match = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*([a-zA-Z]+)\s*$", str(size_str))
    if not match:
        return 0.0
    val = float(match.group(1))
    unit = match.group(2).lower()
    if unit in ("bytes", "byte", "b"):
        return val / (1024.0 * 1024.0)
    if unit in ("kb",):
        return val / 1024.0
    if unit in ("mb",):
        return val
    if unit in ("gb",):
        return val * 1024.0
    return val


def build_composition_breakdown(
    items: Sequence[tuple[str, int, str]],
) -> dict[str, Any]:
    """Compute consistent exact counts and unrounded/2-decimal percentages for fixed doughnuts.

    Returns total count, raw percentage sum, and ordered category rows preserving zero-total handling.
    """
    cleaned: list[dict[str, Any]] = []
    total = 0
    for label, count, color in items:
        c_int = max(0, int(count))
        total += c_int
        cleaned.append({"label": str(label), "count": c_int, "color": str(color)})

    raw_pct_sum = 0.0
    for row in cleaned:
        raw_pct = (row["count"] / total * 100.0) if total > 0 else 0.0
        raw_pct_sum += raw_pct
        row["pct_raw"] = raw_pct
        row["pct_display"] = round(raw_pct, 2)

    return {
        "total": total,
        "raw_pct_sum": raw_pct_sum,
        "items": cleaned,
    }


def build_alert_composition_items(
    filtered_candidate_count: int,
    high_severity_count: int,
    medium_severity_count: int,
) -> list[tuple[str, int, str]]:
    """Build canonical Stage-1 alert pool categories aligned with `src/anomaly_detection.py`.

    Actual frozen rules (`classify_unverified_alert_metadata` + Stage-2 `|Z| >= 4.0` gate):
    - Filtered Stage-1 Candidates: `|Robust Z| < 4.0` (unverified statistical candidates excluded at Stage 2)
    - High Severity (Retained Stage 2): `|Robust Z| >= 5.0`
    - Medium Severity (Retained Stage 2): `4.0 <= |Robust Z| < 5.0`
    """
    return [
        ("Filtered Candidates (|Z| < 4.0, Excluded Stage 2)", int(filtered_candidate_count), COLORS["blue"]),
        ("High Severity (Retained, |Z| >= 5.0)", int(high_severity_count), COLORS["danger"]),
        ("Medium Severity (Retained, 4.0 <= |Z| < 5.0)", int(medium_severity_count), COLORS["warning"]),
    ]


MAX_PUBLIC_CSV_EXPORT_ROWS = 50_000


def dataframe_to_csv_bytes(
    df: pd.DataFrame,
    max_rows: int = MAX_PUBLIC_CSV_EXPORT_ROWS,
) -> bytes:
    """Serialize a bounded DataFrame slice to UTF-8 CSV bytes for Streamlit download buttons."""
    capped = df.head(max(1, int(max_rows))) if len(df) > max_rows else df
    return capped.to_csv(index=False).encode("utf-8")


def sanitize_error_message(exc: Exception) -> str:
    """Return user-safe error text without exposing connection strings, hosts, or secrets."""
    msg = str(exc)
    lowered = msg.lower()
    if (
        ("postgresql" in lowered and "@" in lowered)
        or "password=" in lowered
        or "neon.tech" in lowered
        or "host=" in lowered
        or "connection to server at" in lowered
    ):
        return (
            "Database connection or query failed. Verify database service availability, "
            "TLS certificate configuration, and runtime credential settings."
        )
    return msg
