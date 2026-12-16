"""Reproducible unit tests for Module 4 (`src/evaluation.py`)."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    compute_error_reduction_pct,
    compute_mae,
    compute_mape,
    compute_meter_wise_metrics,
    compute_r2,
    compute_regression_metrics,
    compute_rmse,
    compute_wape,
)


def test_mae_rmse_mape_wape_r2_exact_calculations() -> None:
    """Verify exact numerical metric formulas on known values."""
    y_true = [10.0, 20.0, 30.0]
    y_pred = [12.0, 18.0, 33.0]
    # Errors (actual - pred): [-2, +2, -3]; abs: [2, 2, 3]
    assert compute_mae(y_true, y_pred) == pytest.approx(7.0 / 3.0)
    assert compute_rmse(y_true, y_pred) == pytest.approx(np.sqrt((4 + 4 + 9) / 3.0))

    mape, pos_n = compute_mape(y_true, y_pred)
    expected_mape = (2 / 10 + 2 / 20 + 3 / 30) / 3.0 * 100.0
    assert pos_n == 3
    assert mape == pytest.approx(expected_mape)

    expected_wape = (2 + 2 + 3) / (10 + 20 + 30) * 100.0
    assert compute_wape(y_true, y_pred) == pytest.approx(expected_wape)

    ss_res = 4 + 4 + 9
    ss_tot = (10 - 20) ** 2 + (20 - 20) ** 2 + (30 - 20) ** 2
    assert compute_r2(y_true, y_pred) == pytest.approx(1.0 - ss_res / ss_tot)


def test_zero_load_handling_without_arbitrary_epsilon() -> None:
    """Valid zero loads remain in MAE/RMSE/WAPE and are excluded cleanly from MAPE."""
    y_true = [0.0, 10.0, 20.0]
    y_pred = [3.0, 12.0, 18.0]

    metrics = compute_regression_metrics(y_true, y_pred)
    assert metrics["total_observations"] == 3
    assert metrics["zero_load_count"] == 1
    assert metrics["zero_load_mae_kw"] == pytest.approx(3.0)
    assert metrics["mape_evaluated_count"] == 2

    # MAE includes the zero-load error: (3 + 2 + 2) / 3
    assert metrics["mae_kw"] == pytest.approx(round(7.0 / 3.0, 4))
    # MAPE evaluates strictly on [10, 20] -> (2/10 + 2/20)/2 * 100 = 15.0%
    assert metrics["mape_pct"] == pytest.approx(15.0)
    # WAPE includes the zero-load numerator error: (3 + 2 + 2) / (0 + 10 + 20) * 100
    assert metrics["wape_pct"] == pytest.approx(round(7.0 / 30.0 * 100.0, 4))


def test_undefined_metrics_return_none_and_invalid_inputs_raise() -> None:
    """Zero denominators return None rather than fabricating values or adding epsilon."""
    all_zero_true = [0.0, 0.0, 0.0]
    preds = [1.0, 2.0, 0.0]

    metrics = compute_regression_metrics(all_zero_true, preds)
    assert metrics["mape_pct"] is None
    assert metrics["mape_evaluated_count"] == 0
    assert metrics["wape_pct"] is None
    assert metrics["r2"] is None
    assert metrics["mae_kw"] == pytest.approx(1.0)
    assert metrics["zero_load_count"] == 3
    assert metrics["zero_load_mae_kw"] == pytest.approx(1.0)

    # Constant positive target -> R2 undefined (SS_tot == 0)
    assert compute_r2([5.0, 5.0, 5.0], [4.0, 5.0, 6.0]) is None

    with pytest.raises(ValueError, match="empty"):
        compute_mae([], [])
    with pytest.raises(ValueError, match="Length mismatch"):
        compute_mae([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="finite"):
        compute_mae([1.0, np.nan], [1.0, 1.0])


def test_meter_wise_metrics_and_error_reduction() -> None:
    """Meter-wise aggregation and baseline percentage reduction compute accurately."""
    df = pd.DataFrame(
        {
            "meter_id": ["MT_002", "MT_002", "MT_001", "MT_001"],
            "actual_load_kw": [100.0, 100.0, 10.0, 20.0],
            "predicted_load_kw": [90.0, 110.0, 10.0, 20.0],
        }
    )
    meter_df = compute_meter_wise_metrics(df)
    assert list(meter_df["meter_id"]) == ["MT_001", "MT_002"]
    assert meter_df.loc[0, "mae_kw"] == 0.0
    assert meter_df.loc[1, "mae_kw"] == 10.0

    assert compute_error_reduction_pct(10.0, 7.5) == pytest.approx(25.0)
    assert compute_error_reduction_pct(0.0, 1.0) is None
    assert compute_error_reduction_pct(None, 1.0) is None
