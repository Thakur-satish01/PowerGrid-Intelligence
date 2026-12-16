"""Module 4 (Part A): Reusable Forecasting Evaluation Metrics.

Implements leak-free, mathematically rigorous regression metrics for load
forecasting without fabricating undefined denominators:
- MAE (kW) and RMSE (kW) over all valid observations (including valid 0.0 kW loads).
- WAPE (%) over all observations when sum(|y_true|) > 0, else None.
- MAPE (%) strictly over positive actual loads (y_true > 0) with NO arbitrary epsilon.
- R-squared when SS_tot > 0 and n >= 2, else None.
- Mean signed error (actual - predicted, kW).
- Explicit zero-load count, zero-load MAE, and positive-load MAPE coverage count.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd


def _validate_prediction_arrays(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and convert target and prediction arrays to finite float64."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    if yt.ndim != 1 or yp.ndim != 1:
        raise ValueError("`y_true` and `y_pred` must be 1-dimensional.")
    if len(yt) != len(yp):
        raise ValueError(
            f"Length mismatch: len(y_true)={len(yt)} != len(y_pred)={len(yp)}."
        )
    if len(yt) == 0:
        raise ValueError("Cannot compute evaluation metrics on empty arrays.")
    if not (np.isfinite(yt).all() and np.isfinite(yp).all()):
        raise ValueError("`y_true` and `y_pred` must contain only finite values.")
    return yt, yp


def compute_mae(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
) -> float:
    """Compute Mean Absolute Error (MAE) in kW across all observations."""
    yt, yp = _validate_prediction_arrays(y_true, y_pred)
    return float(np.mean(np.abs(yt - yp)))


def compute_rmse(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
) -> float:
    """Compute Root Mean Squared Error (RMSE) in kW across all observations."""
    yt, yp = _validate_prediction_arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def compute_mape(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
) -> tuple[float | None, int]:
    """Compute MAPE (%) strictly on positive actuals (y_true > 0) without epsilon.

    Returns:
        `(mape_pct, positive_count)`. If `positive_count == 0`, returns `(None, 0)`
        instead of dividing by zero or adding an arbitrary epsilon.
    """
    yt, yp = _validate_prediction_arrays(y_true, y_pred)
    pos_mask = yt > 0.0
    pos_count = int(pos_mask.sum())
    if pos_count == 0:
        return None, 0
    mape_pct = float(np.mean(np.abs(yt[pos_mask] - yp[pos_mask]) / yt[pos_mask]) * 100.0)
    return mape_pct, pos_count


def compute_wape(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
) -> float | None:
    """Compute Weighted Absolute Percentage Error (WAPE, %).

    Returns `None` when total actual magnitude sum(|y_true|) == 0.
    """
    yt, yp = _validate_prediction_arrays(y_true, y_pred)
    denom = float(np.sum(np.abs(yt)))
    if denom == 0.0:
        return None
    return float(np.sum(np.abs(yt - yp)) / denom * 100.0)


def compute_r2(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
) -> float | None:
    """Compute coefficient of determination (R-squared).

    Returns `None` when fewer than 2 observations exist or SS_tot == 0.
    """
    yt, yp = _validate_prediction_arrays(y_true, y_pred)
    if len(yt) < 2:
        return None
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot == 0.0:
        return None
    ss_res = float(np.sum((yt - yp) ** 2))
    return float(1.0 - (ss_res / ss_tot))


def compute_regression_metrics(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
) -> dict[str, Any]:
    """Compute the complete Module 4 metric suite for a forecast vector."""
    yt, yp = _validate_prediction_arrays(y_true, y_pred)

    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mape, mape_count = compute_mape(yt, yp)
    wape = compute_wape(yt, yp)
    r2 = compute_r2(yt, yp)
    # Sign convention matches residual_kw = actual_load_kw - predicted_load_kw.
    mean_signed_error = float(np.mean(yt - yp))

    zero_mask = yt == 0.0
    zero_count = int(zero_mask.sum())
    zero_mae = float(np.mean(np.abs(yt[zero_mask] - yp[zero_mask]))) if zero_count > 0 else None

    return {
        "total_observations": int(len(yt)),
        "mae_kw": round(mae, 4),
        "rmse_kw": round(rmse, 4),
        "mape_pct": round(mape, 4) if mape is not None else None,
        "mape_evaluated_count": mape_count,
        "wape_pct": round(wape, 4) if wape is not None else None,
        "r2": round(r2, 4) if r2 is not None else None,
        "mean_signed_error_kw": round(mean_signed_error, 4),
        "zero_load_count": zero_count,
        "zero_load_mae_kw": round(zero_mae, 4) if zero_mae is not None else None,
    }


def compute_meter_wise_metrics(
    df: pd.DataFrame,
    actual_col: str = "actual_load_kw",
    pred_col: str = "predicted_load_kw",
    meter_col: str = "meter_id",
) -> pd.DataFrame:
    """Compute evaluation metrics independently for every customer meter."""
    rows: list[dict[str, Any]] = []
    for meter in sorted(df[meter_col].astype(str).unique().tolist()):
        sub = df[df[meter_col].astype(str) == meter]
        metrics = compute_regression_metrics(sub[actual_col], sub[pred_col])
        rows.append({"meter_id": meter, **metrics})
    return pd.DataFrame(rows)


def compute_error_reduction_pct(
    baseline_value: float | None,
    model_value: float | None,
) -> float | None:
    """Compute percentage error reduction: (baseline - model) / baseline * 100."""
    if baseline_value is None or model_value is None or baseline_value <= 0.0:
        return None
    return round(float(((baseline_value - model_value) / baseline_value) * 100.0), 4)
