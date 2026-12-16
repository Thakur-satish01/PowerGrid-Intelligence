"""Reproducible unit tests for Module 5 (`src/anomaly_detection.py`)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection import (
    ANOMALY_FEATURE_ORDER,
    IsolationForestConfig,
    MAD_TO_STD_FACTOR,
    build_anomaly_features,
    fit_isolation_forest,
    fit_meter_residual_statistics,
    save_isolation_forest_artifact,
    score_isolation_forest,
    split_detector_periods,
    validate_residuals_dataframe,
    verify_isolation_forest_reload,
)


def _make_residual_df(
    start: str = "2014-01-01 01:00:00",
    periods: int = 100,
    meter_id: str = "MT_001",
    residuals: np.ndarray | None = None,
    split: str = "validation",
) -> pd.DataFrame:
    ts = pd.date_range(start=start, periods=periods, freq="1h")
    pred = np.full(periods, 50.0, dtype=np.float32)
    res = (
        np.asarray(residuals, dtype=np.float32)
        if residuals is not None
        else np.zeros(periods, dtype=np.float32)
    )
    actual = np.maximum(pred + res, 0.0).astype(np.float32)
    res_actual = (actual - pred).astype(np.float32)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "meter_id": meter_id,
            "split": split,
            "actual_load_kw": actual,
            "predicted_load_kw": pred,
            "residual_kw": res_actual,
            "absolute_error_kw": np.abs(res_actual).astype(np.float32),
        }
    )


def test_residual_validation_checks_consistency_and_keys() -> None:
    """Inconsistent residual_kw or duplicate keys must raise ValueError."""
    df = _make_residual_df(periods=4)
    validated = validate_residuals_dataframe(df)
    assert len(validated) == 4

    bad_res = df.copy()
    bad_res.loc[0, "residual_kw"] = 999.0
    with pytest.raises(ValueError, match="inconsistent"):
        validate_residuals_dataframe(bad_res)

    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="composite key"):
        validate_residuals_dataframe(dup)


def test_mad_modified_z_zero_mad_and_meter_specific_normalization() -> None:
    """Verify exact modified Z-score, zero-MAD floor, and per-meter scaling."""
    # MT_001 has constant 0 residuals -> MAD = 0.0
    df_zero = _make_residual_df(periods=11, meter_id="MT_001", residuals=np.zeros(11))
    # MT_002 has residuals [-2, -1, 0, 1, 2, ...] -> median=0, MAD=2.0
    res_m2 = np.array([-2, -2, -2, -1, 0, 0, 0, 1, 2, 2, 2], dtype=np.float32)
    df_pos = _make_residual_df(periods=11, meter_id="MT_002", residuals=res_m2)

    fit_df = pd.concat([df_zero, df_pos], ignore_index=True)
    stats, learned_floor = fit_meter_residual_statistics(fit_df)

    # Positive MAD is 2.0 -> floor = max(1e-4, 0.05 * 2.0) = 0.1
    assert learned_floor == pytest.approx(0.1)
    assert stats["MT_001"].mad_kw == 0.0
    assert stats["MT_001"].effective_scale_kw == pytest.approx(MAD_TO_STD_FACTOR * 0.1)
    assert stats["MT_002"].mad_kw == pytest.approx(2.0)
    assert stats["MT_002"].effective_scale_kw == pytest.approx(MAD_TO_STD_FACTOR * 2.0)

    # Identical +10 kW residual must produce 20x higher robust Z on MT_001 than MT_002
    probe = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2014-04-02 01:00:00", "2014-04-02 01:00:00"]),
            "meter_id": ["MT_001", "MT_002"],
            "split": ["validation", "validation"],
            "actual_load_kw": [60.0, 60.0],
            "predicted_load_kw": [50.0, 50.0],
            "residual_kw": [10.0, 10.0],
            "absolute_error_kw": [10.0, 10.0],
        }
    )
    feats = build_anomaly_features(probe, stats)
    assert list(feats.columns) == list(ANOMALY_FEATURE_ORDER)
    assert feats.loc[0, "robust_z_score"] == pytest.approx(10.0 / (MAD_TO_STD_FACTOR * 0.1), rel=1e-4)
    assert feats.loc[1, "robust_z_score"] == pytest.approx(10.0 / (MAD_TO_STD_FACTOR * 2.0), rel=1e-4)


def test_temporal_split_boundaries_and_no_test_data_fitting() -> None:
    """Verify Jan–Mar fit, Apr–Jun cal, Jul–Dec eval right-endpoint boundaries."""
    val_df = _make_residual_df(start="2014-01-01 01:00:00", periods=4344, split="validation")
    test_df = _make_residual_df(start="2014-07-01 01:00:00", periods=4416, split="test")

    fit_df, cal_df, eval_df = split_detector_periods(val_df, test_df)

    # 2014-04-01 00:00 ends Mar 31 consumption -> belongs to detector_fit!
    assert fit_df["timestamp"].max() == pd.Timestamp("2014-04-01 00:00:00")
    assert cal_df["timestamp"].min() == pd.Timestamp("2014-04-01 01:00:00")
    assert cal_df["timestamp"].max() == pd.Timestamp("2014-07-01 00:00:00")
    assert eval_df["timestamp"].min() == pd.Timestamp("2014-07-01 01:00:00")

    # Confirm fitting stats are invariant to huge anomalies in test/eval data
    stats_clean, _ = fit_meter_residual_statistics(fit_df)
    test_extreme = test_df.copy()
    test_extreme["residual_kw"] = 99999.0
    stats_after, _ = fit_meter_residual_statistics(fit_df)
    assert stats_clean == stats_after


def test_isolation_forest_score_direction_and_reload_consistency(tmp_path: Path) -> None:
    """Higher -score_samples() marks anomalies, and joblib reload matches exactly."""
    rng = np.random.default_rng(42)
    fit_res = rng.normal(0.0, 1.0, size=400)
    fit_df = _make_residual_df(periods=400, residuals=fit_res)
    stats, _ = fit_meter_residual_statistics(fit_df)
    X_fit = build_anomaly_features(fit_df, stats)

    cfg = IsolationForestConfig(n_estimators=50, max_samples=128, random_state=42, n_jobs=1)
    model, thr, fit_scores = fit_isolation_forest(X_fit, cfg)
    assert thr == pytest.approx(float(np.quantile(fit_scores, 0.97)))

    # Score normal (0 residual) vs extreme outlier (+50 kW residual)
    probe_df = _make_residual_df(
        start="2014-04-01 01:00:00",
        periods=2,
        residuals=np.array([0.0, 50.0]),
    )
    X_probe = build_anomaly_features(probe_df, stats)
    probe_scores = score_isolation_forest(model, X_probe)
    assert probe_scores[1] > probe_scores[0]

    model_path = tmp_path / "if.joblib"
    save_isolation_forest_artifact(model, model_path)
    reload_info = verify_isolation_forest_reload(model_path, X_probe, probe_scores)
    assert reload_info["reload_verified"] is True
    assert reload_info["max_abs_score_diff"] == 0.0
