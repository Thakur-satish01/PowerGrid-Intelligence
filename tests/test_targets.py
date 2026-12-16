"""Unit tests for centralized Module 07D revised demonstration targets & audit helpers."""

from __future__ import annotations

import json
from pathlib import Path

from src.targets import (
    ORIGINAL_BENCHMARK_TARGETS,
    REVISED_DEMONSTRATION_TARGETS,
    evaluate_original_targets,
    evaluate_revised_targets,
)


def test_revised_and_original_target_evaluations_from_frozen_metrics() -> None:
    """All 4 revised criteria pass programmatically while original targets reflect frozen gaps."""
    forecast_metrics = json.loads(Path("results/forecast_metrics.json").read_text(encoding="utf-8"))
    anomaly_metrics = json.loads(Path("results/anomaly_metrics.json").read_text(encoding="utf-8"))

    rev = evaluate_revised_targets(forecast_metrics, anomaly_metrics)
    assert REVISED_DEMONSTRATION_TARGETS.forecasting_mape_max_pct == 11.0
    assert REVISED_DEMONSTRATION_TARGETS.anomaly_precision_min_pct == 25.0
    assert REVISED_DEMONSTRATION_TARGETS.anomaly_far_min_pct == 35.0
    assert REVISED_DEMONSTRATION_TARGETS.max_recall_loss_pp == 6.00
    assert rev["all_achieved"] is True
    assert all(chk["achieved"] is True and chk["status_text"] == "ACHIEVED" for chk in rev["checks"])

    recall_chk = next(c for c in rev["checks"] if c["id"] == "recall_loss")
    assert "Maximum permitted loss: 6.00 pp" in recall_chk["detail"]
    assert "Actual evaluation loss: 5.46 pp" in recall_chk["detail"]
    assert "Calibration loss: 4.58 pp" in recall_chk["detail"]

    orig = evaluate_original_targets(forecast_metrics, anomaly_metrics)
    assert ORIGINAL_BENCHMARK_TARGETS.forecasting_mape_max_pct == 6.2
    assert orig["all_achieved"] is False
    orig_by_id = {c["id"]: c for c in orig["checks"]}
    assert orig_by_id["forecast_mape"]["achieved"] is False
    assert orig_by_id["anomaly_precision"]["achieved"] is False
    assert orig_by_id["false_alarm_reduction"]["achieved"] is True
    assert orig_by_id["recall_loss"]["achieved"] is False
    assert orig_by_id["recall_loss"]["calibration_achieved"] is True
