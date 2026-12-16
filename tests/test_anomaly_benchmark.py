"""Reproducible unit tests for Module 5 (`src/anomaly_benchmark.py`)."""

import numpy as np
import pandas as pd
import pytest

from src.anomaly_benchmark import (
    compute_anomaly_classification_metrics,
    compute_false_alarm_reduction_pct,
    compute_recall_difference_pp,
    inject_semi_synthetic_anomalies,
)
from src.anomaly_detection import build_anomaly_features, fit_meter_residual_statistics


def _make_clean_df(n: int = 500) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    ts = pd.date_range("2014-04-01 01:00:00", periods=n, freq="1h")
    pred = rng.uniform(20.0, 100.0, size=n).astype(np.float32)
    res = rng.normal(0.0, 2.0, size=n).astype(np.float32)
    actual = np.maximum(pred + res, 1.0).astype(np.float32)
    res = (actual - pred).astype(np.float32)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "meter_id": ["MT_001" if i % 2 == 0 else "MT_002" for i in range(n)],
            "split": "validation",
            "actual_load_kw": actual,
            "predicted_load_kw": pred,
            "residual_kw": res,
            "absolute_error_kw": np.abs(res).astype(np.float32),
        }
    )


def test_reproducible_anomaly_injection_preserves_original_and_recalculates_features() -> None:
    """Injection preserves original loads, uses distinct seeds, and updates features."""
    df = _make_clean_df(500)
    stats, _ = fit_meter_residual_statistics(df)

    inj_a1 = inject_semi_synthetic_anomalies(df, stats, injection_rate=0.02, seed=101)
    inj_a2 = inject_semi_synthetic_anomalies(df, stats, injection_rate=0.02, seed=101)
    inj_b = inject_semi_synthetic_anomalies(df, stats, injection_rate=0.02, seed=202)

    # Identical seed -> exact reproducibility
    pd.testing.assert_frame_equal(inj_a1, inj_a2)
    # Different seed -> different injected anomaly indices
    assert not np.array_equal(
        inj_a1["is_injected_anomaly"].to_numpy(),
        inj_b["is_injected_anomaly"].to_numpy(),
    )

    # Original uncorrupted load preserved and raw df untouched
    assert (inj_a1["original_actual_load_kw"].to_numpy() == df["actual_load_kw"].to_numpy()).all()
    assert (inj_a1["observed_load_kw"] >= 0.0).all()

    mask = inj_a1["is_injected_anomaly"].to_numpy()
    assert int(mask.sum()) == 10
    assert set(inj_a1.loc[mask, "anomaly_category"]) == {"positive_spike", "negative_drop"}
    assert (inj_a1.loc[mask, "observed_load_kw"] != inj_a1.loc[mask, "original_actual_load_kw"]).all()

    # Recalculated residual & features reflect observed_load_kw, never original_actual_load_kw
    feats = build_anomaly_features(inj_a1, stats)
    expected_res = inj_a1["observed_load_kw"] - inj_a1["predicted_load_kw"]
    assert np.allclose(feats["residual_kw"].to_numpy(), expected_res.to_numpy(), atol=1e-4)


def test_confusion_matrix_undefined_denominators_and_far() -> None:
    """Verify confusion matrix metrics, undefined denominators -> None, and FAR."""
    y_true = np.array([True, True, False, False, False])
    y_pred = np.array([True, False, True, False, False])
    scores = np.array([0.9, 0.4, 0.6, 0.2, 0.1])

    m = compute_anomaly_classification_metrics(y_true, y_pred, scores)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 2, 1)
    assert m["confusion_matrix"] == [[2, 1], [1, 1]]
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1_score"] == pytest.approx(0.5)
    assert m["false_positive_rate"] == pytest.approx(1.0 / 3.0)
    assert m["pr_auc"] is not None

    # Undefined denominators -> None
    zero_alerts = compute_anomaly_classification_metrics(y_true, np.zeros(5, dtype=bool))
    assert zero_alerts["precision"] is None
    assert zero_alerts["f1_score"] is None

    zero_positives = compute_anomaly_classification_metrics(
        np.zeros(5, dtype=bool), np.array([True, False, False, False, False]), scores
    )
    assert zero_positives["recall"] is None
    assert zero_positives["pr_auc"] is None

    assert compute_false_alarm_reduction_pct(10, 6) == pytest.approx(40.0)
    assert compute_false_alarm_reduction_pct(0, 0) is None
    assert compute_recall_difference_pp(0.90, 0.87) == pytest.approx(-3.0)
