"""Reproducible unit tests for Module 5 (`src/optimization.py`)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.anomaly_detection import IsolationForestConfig, apply_two_stage_detector
from src.optimization import calibrate_stage2_z_threshold, run_anomaly_pipeline


def _make_split_csvs(tmp_path: Path) -> tuple[Path, Path]:
    """Build synthetic validation (Jan–Jun 2014) and test (Jul–Dec 2014) residual CSVs."""
    rng = np.random.default_rng(42)

    def _build(start: str, end: str, split_name: str) -> pd.DataFrame:
        ts = pd.date_range(start=start, end=end, freq="1h")
        rows = []
        for meter in ("MT_001", "MT_004"):
            pred = np.full(len(ts), 50.0 if meter == "MT_001" else 120.0, dtype=np.float32)
            res = rng.normal(0.0, 2.0, size=len(ts)).astype(np.float32)
            actual = np.maximum(pred + res, 0.5).astype(np.float32)
            res = (actual - pred).astype(np.float32)
            rows.append(
                pd.DataFrame(
                    {
                        "timestamp": ts,
                        "meter_id": meter,
                        "split": split_name,
                        "actual_load_kw": actual,
                        "predicted_load_kw": pred,
                        "residual_kw": res,
                        "absolute_error_kw": np.abs(res).astype(np.float32),
                    }
                )
            )
        return pd.concat(rows, ignore_index=True)

    val_df = _build("2014-01-01 01:00:00", "2014-07-01 00:00:00", "validation")
    test_df = _build("2014-07-01 01:00:00", "2015-01-01 00:00:00", "test")

    val_csv = tmp_path / "val.csv"
    test_csv = tmp_path / "test.csv"
    val_df.to_csv(val_csv, index=False)
    test_df.to_csv(test_csv, index=False)
    return val_csv, test_csv


def test_stage2_alerts_are_subset_and_calibration_selects_valid_z() -> None:
    """Optimized alerts must be a strict subset of Stage-1 candidate alerts."""
    y_true = np.array([True, True, True, False, False, False, False, False])
    if_scores = np.array([0.8, 0.75, 0.72, 0.78, 0.74, 0.71, 0.3, 0.2])
    abs_z = np.array([5.0, 4.2, 2.1, 1.5, 2.2, 3.8, 0.5, 0.3])

    cand, opt = apply_two_stage_detector(if_scores, abs_z, if_threshold=0.7, z_threshold=3.0)
    assert np.all(opt <= cand)

    best_z, records, satisfied = calibrate_stage2_z_threshold(
        y_true_cal=y_true,
        if_scores_cal=if_scores,
        abs_robust_z_cal=abs_z,
        if_threshold=0.7,
        if_config_name="test_if",
        z_candidates=(2.0, 3.0, 4.0),
        max_recall_loss_pp=5.0,
    )
    # z=2.0 keeps all 3 TPs (0% recall loss) and cuts 1 FP (z=1.5) -> precision 0.5 -> 0.6!
    assert satisfied is True
    assert best_z == pytest.approx(2.0)
    assert len(records) == 4


def test_end_to_end_module5_pipeline_produces_all_artifacts(tmp_path: Path) -> None:
    """Verify full Module 5 pipeline writes joblib model, metadata, metrics, CSVs, and 9 plots."""
    val_csv, test_csv = _make_split_csvs(tmp_path)
    cfg = IsolationForestConfig(
        config_name="if_base_200_256_p97",
        n_estimators=40,
        max_samples=128,
        contamination="auto",
        score_quantile=0.97,
        random_state=42,
        n_jobs=1,
    )

    res = run_anomaly_pipeline(
        val_csv_path=val_csv,
        test_csv_path=test_csv,
        if_model_path=tmp_path / "models" / "isolation_forest.joblib",
        metadata_path=tmp_path / "models" / "anomaly_metadata.json",
        metrics_json_path=tmp_path / "results" / "anomaly_metrics.json",
        bench_predictions_path=tmp_path / "results" / "anomaly_predictions.csv",
        experiments_csv_path=tmp_path / "results" / "anomaly_experiments.csv",
        meter_metrics_csv_path=tmp_path / "results" / "meter_wise_anomaly_metrics.csv",
        alerts_csv_path=tmp_path / "results" / "anomaly_alerts.csv",
        plot_dir=tmp_path / "results" / "anomalies",
        if_candidates=[cfg],
    )

    assert (tmp_path / "models" / "isolation_forest.joblib").exists()
    assert (tmp_path / "models" / "anomaly_metadata.json").exists()
    assert (tmp_path / "results" / "anomaly_metrics.json").exists()
    assert (tmp_path / "results" / "anomaly_predictions.csv").exists()
    assert (tmp_path / "results" / "anomaly_experiments.csv").exists()
    assert (tmp_path / "results" / "meter_wise_anomaly_metrics.csv").exists()
    assert (tmp_path / "results" / "anomaly_alerts.csv").exists()
    assert len(list((tmp_path / "results" / "anomalies").glob("*.png"))) == 9
    assert res["metadata"]["reload_verification"]["reload_verified"] is True
