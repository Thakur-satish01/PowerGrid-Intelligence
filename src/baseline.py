"""Module 4 (Part B): Baseline Load Forecasters.

Implements deterministic, zero-training benchmarks for one-hour-ahead rolling
electricity load forecasting:
1. Persistence (`lag_1h`): y_hat(t) = y(t - 1h)
2. Daily Seasonal (`lag_24h` with `lag_1h` persistence fallback when missing)
3. Weekly Seasonal (`lag_168h` with `lag_1h` persistence fallback when missing)

Also reports standalone seasonal baseline metrics restricted to observations
where the seasonal lag is directly available (clearly labeled with coverage).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation import compute_regression_metrics


def postprocess_nonnegative(predictions: np.ndarray | pd.Series) -> np.ndarray:
    """Clip negative load predictions at 0.0 kW (physical lower bound)."""
    arr = np.asarray(predictions, dtype=np.float32)
    return np.maximum(arr, np.float32(0.0))


def generate_baseline_predictions(
    df: pd.DataFrame,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Generate persistence, daily seasonal, and weekly seasonal predictions.

    Args:
        df: Eligible evaluation DataFrame containing `lag_1h`, `lag_24h`, and
            `lag_168h` columns.

    Returns:
        Tuple of:
        - `predictions`: dict mapping baseline key -> float32 nonnegative array.
        - `coverage_info`: dict with fallback counts and raw coverage stats.

    Raises:
        ValueError: If required lag columns are missing or `lag_1h` contains NaN.
    """
    required = ("lag_1h", "lag_24h", "lag_168h")
    missing_cols = [col for col in required if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Baseline generation missing required lag columns: {missing_cols}")

    lag_1 = df["lag_1h"].to_numpy(dtype=np.float32)
    if not np.isfinite(lag_1).all():
        raise ValueError(
            "Persistence baseline requires all evaluation rows to have finite `lag_1h`."
        )

    persistence_pred = postprocess_nonnegative(lag_1)

    lag_24 = df["lag_24h"].to_numpy(dtype=np.float32)
    lag_24_missing = ~np.isfinite(lag_24)
    daily_pred = postprocess_nonnegative(np.where(lag_24_missing, persistence_pred, lag_24))

    lag_168 = df["lag_168h"].to_numpy(dtype=np.float32)
    lag_168_missing = ~np.isfinite(lag_168)
    weekly_pred = postprocess_nonnegative(np.where(lag_168_missing, persistence_pred, lag_168))

    n_rows = int(len(df))
    coverage_info = {
        "persistence_lag_1h": {
            "fallback_count": 0,
            "fallback_pct": 0.0,
            "direct_coverage_count": n_rows,
            "direct_coverage_pct": 100.0,
        },
        "daily_seasonal_lag_24h": {
            "fallback_count": int(lag_24_missing.sum()),
            "fallback_pct": round(float(lag_24_missing.mean() * 100.0), 4),
            "direct_coverage_count": int((~lag_24_missing).sum()),
            "direct_coverage_pct": round(float((~lag_24_missing).mean() * 100.0), 4),
        },
        "weekly_seasonal_lag_168h": {
            "fallback_count": int(lag_168_missing.sum()),
            "fallback_pct": round(float(lag_168_missing.mean() * 100.0), 4),
            "direct_coverage_count": int((~lag_168_missing).sum()),
            "direct_coverage_pct": round(float((~lag_168_missing).mean() * 100.0), 4),
        },
    }

    predictions = {
        "persistence_lag_1h": persistence_pred,
        "daily_seasonal_lag_24h": daily_pred,
        "weekly_seasonal_lag_168h": weekly_pred,
    }
    return predictions, coverage_info


def evaluate_baselines(
    df: pd.DataFrame,
    target_col: str = "load_kw",
) -> dict[str, Any]:
    """Evaluate all three baselines on identical rows plus standalone seasonal coverage."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' missing from DataFrame.")

    y_true = df[target_col].to_numpy(dtype=np.float64)
    preds, coverage_info = generate_baseline_predictions(df)

    # Fair-comparison evaluation across identical N rows (using persistence fallback).
    fair_metrics: dict[str, Any] = {}
    for name, pred in preds.items():
        metrics = compute_regression_metrics(y_true, pred)
        fair_metrics[name] = {**metrics, **coverage_info[name]}

    # Standalone seasonal evaluation strictly on rows where seasonal lag exists (no fallback).
    standalone_available: dict[str, Any] = {}
    for name, col in (
        ("daily_seasonal_available_only", "lag_24h"),
        ("weekly_seasonal_available_only", "lag_168h"),
    ):
        avail_mask = df[col].notna().to_numpy()
        avail_count = int(avail_mask.sum())
        if avail_count > 0:
            avail_pred = postprocess_nonnegative(df.loc[avail_mask, col].to_numpy(dtype=np.float32))
            metrics = compute_regression_metrics(y_true[avail_mask], avail_pred)
        else:
            metrics = {"total_observations": 0}
        standalone_available[name] = {
            **metrics,
            "coverage_count": avail_count,
            "total_eligible_rows": int(len(df)),
            "coverage_pct": round(float(avail_count / len(df) * 100.0), 4) if len(df) > 0 else 0.0,
        }

    return {
        "fair_comparison_all_eligible": fair_metrics,
        "standalone_seasonal_available_only": standalone_available,
    }
