"""Reproducible unit tests for Module 4 (`src/baseline.py` & `src/forecasting.py`)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.baseline import evaluate_baselines, generate_baseline_predictions, postprocess_nonnegative
from src.feature_engineering import (
    FORBIDDEN_LEAKAGE_COLUMNS,
    MODEL_FEATURE_ALLOWLIST,
    engineer_features_dataframe,
)
from src.forecasting import (
    XGBoostExperimentConfig,
    _invert_predictions,
    build_predictions_frame,
    prepare_forecast_splits,
    run_forecasting_pipeline,
    train_single_xgboost,
    verify_saved_model_reload,
)


def _build_synthetic_features_df() -> pd.DataFrame:
    """Create a multi-split hourly panel and run Module 3 feature engineering."""
    # Span across train (Dec 2013), validation (Jan 2014), and test (Jul 2014)
    # Using continuous daily chunks per split for a uniform 1h panel:
    # Actually validate_hourly_dataframe requires continuous 1h spacing per meter,
    # so let's build a continuous panel from 2013-12-20 01:00 to 2014-07-15 00:00 (~5000h)
    ts = pd.date_range("2013-12-20 01:00:00", "2014-07-15 00:00:00", freq="1h")
    rng = np.random.default_rng(42)
    rows = []
    for m_idx, meter in enumerate(("MT_001", "MT_002")):
        hour = ((ts - pd.Timedelta(hours=1)).hour).to_numpy()
        base = (m_idx + 1) * 20.0 + 5.0 * np.sin(2.0 * np.pi * hour / 24.0)
        noise = rng.normal(0.0, 0.5, size=len(ts))
        load = np.maximum(base + noise, 0.0)
        for t_i, val in zip(ts, load):
            rows.append(
                {
                    "timestamp": t_i,
                    "meter_id": meter,
                    "load_kw": float(val),
                    "valid_readings": 4,
                    "is_active": True,
                    "is_dst_affected": False,
                    "is_valid_target": True,
                }
            )
    hourly_df = pd.DataFrame(rows)
    featured_df, _ = engineer_features_dataframe(hourly_df)
    return featured_df


def test_persistence_and_seasonal_fallback_baselines() -> None:
    """Persistence uses lag_1h; seasonal baselines fall back to lag_1h when missing."""
    df = pd.DataFrame(
        {
            "load_kw": [10.0, 20.0, 30.0],
            "lag_1h": [9.0, 19.0, 29.0],
            "lag_24h": [np.nan, 18.0, 28.0],
            "lag_168h": [np.nan, np.nan, 25.0],
        }
    )
    preds, cov = generate_baseline_predictions(df)

    assert list(preds["persistence_lag_1h"]) == [9.0, 19.0, 29.0]
    assert list(preds["daily_seasonal_lag_24h"]) == [9.0, 18.0, 28.0]
    assert list(preds["weekly_seasonal_lag_168h"]) == [9.0, 19.0, 25.0]

    assert cov["daily_seasonal_lag_24h"]["fallback_count"] == 1
    assert cov["weekly_seasonal_lag_168h"]["fallback_count"] == 2

    eval_out = evaluate_baselines(df)
    fair = eval_out["fair_comparison_all_eligible"]
    # Identical evaluated observation count across all three baselines
    assert fair["persistence_lag_1h"]["total_observations"] == 3
    assert fair["daily_seasonal_lag_24h"]["total_observations"] == 3
    assert fair["weekly_seasonal_lag_168h"]["total_observations"] == 3

    standalone = eval_out["standalone_seasonal_available_only"]
    assert standalone["daily_seasonal_available_only"]["coverage_count"] == 2
    assert standalone["weekly_seasonal_available_only"]["coverage_count"] == 1


def test_nonnegative_postprocessing_and_residual_calculation() -> None:
    """Negative predictions clip to 0.0 and residual = actual - predicted."""
    clipped = postprocess_nonnegative(np.array([-5.0, 0.0, 12.5], dtype=np.float32))
    assert list(clipped) == [0.0, 0.0, 12.5]

    inv_log = _invert_predictions(np.array([-0.5, 0.0, np.log1p(10.0)], dtype=np.float32), "log1p")
    assert inv_log[0] == 0.0
    assert inv_log[1] == pytest.approx(0.0, abs=1e-6)
    assert inv_log[2] == pytest.approx(10.0, abs=1e-4)

    meta = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2014-07-01 01:00:00", "2014-07-01 02:00:00"]),
            "meter_id": ["MT_001", "MT_001"],
            "split": ["test", "test"],
        }
    )
    res_df = build_predictions_frame(
        meta=meta,
        y_true=np.array([25.0, 10.0], dtype=np.float32),
        y_pred=np.array([20.0, -3.0], dtype=np.float32),
    )
    assert list(res_df["predicted_load_kw"]) == [20.0, 0.0]
    assert list(res_df["residual_kw"]) == [5.0, 10.0]
    assert list(res_df["absolute_error_kw"]) == [5.0, 10.0]


def test_split_preservation_and_leakage_prevention() -> None:
    """prepare_forecast_splits retains chronological order and excludes leakage cols."""
    featured_df = _build_synthetic_features_df()
    splits = prepare_forecast_splits(featured_df)

    assert splits["features"] == list(MODEL_FEATURE_ALLOWLIST)
    for split_name in ("train", "validation", "test"):
        X = splits[split_name]["X"]
        meta = splits[split_name]["meta"]
        assert list(X.columns) == list(MODEL_FEATURE_ALLOWLIST)
        assert set(X.columns).isdisjoint(FORBIDDEN_LEAKAGE_COLUMNS)
        # Verify monotonic timestamp order within each meter
        assert meta.groupby("meter_id", observed=True)["timestamp"].is_monotonic_increasing.all()


def test_xgboost_training_reload_consistency_and_end_to_end_pipeline(tmp_path: Path) -> None:
    """Model reload matches pre-save predictions and full pipeline writes all artifacts."""
    featured_df = _build_synthetic_features_df()
    feat_csv = tmp_path / "features.csv"
    featured_df.to_csv(feat_csv, index=False)

    cfg = XGBoostExperimentConfig(
        config_name="test_cfg_d4",
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1.0,
        reg_alpha=0.1,
        reg_lambda=1.0,
        n_estimators=25,
        early_stopping_rounds=5,
    )

    model_path = tmp_path / "models" / "xgboost_forecast.json"
    meta_path = tmp_path / "models" / "forecast_metadata.json"
    base_path = tmp_path / "results" / "baseline_metrics.json"
    fm_path = tmp_path / "results" / "forecast_metrics.json"
    val_p = tmp_path / "results" / "validation_predictions.csv"
    test_p = tmp_path / "results" / "forecast_predictions.csv"
    exp_p = tmp_path / "results" / "forecast_experiments.csv"
    meter_p = tmp_path / "results" / "meter_wise_forecast_metrics.csv"
    plot_dir = tmp_path / "results" / "forecasting"

    res = run_forecasting_pipeline(
        features_csv_path=feat_csv,
        fe_report_path=tmp_path / "missing_fe_report.json",
        model_path=model_path,
        metadata_path=meta_path,
        baseline_metrics_path=base_path,
        forecast_metrics_path=fm_path,
        val_predictions_path=val_p,
        test_predictions_path=test_p,
        experiments_csv_path=exp_p,
        meter_metrics_csv_path=meter_p,
        plot_dir=plot_dir,
        experiment_configs=[cfg],
    )

    assert model_path.exists()
    assert meta_path.exists()
    assert base_path.exists()
    assert fm_path.exists()
    assert val_p.exists()
    assert test_p.exists()
    assert exp_p.exists()
    assert meter_p.exists()
    assert len(list(plot_dir.glob("*.png"))) == 7

    assert res["metadata"]["reload_verification"]["reload_verified"] is True
    assert res["metadata"]["reload_verification"]["max_abs_prediction_diff_kw"] == 0.0
