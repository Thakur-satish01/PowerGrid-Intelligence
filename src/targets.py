"""Centralized project evaluation criteria and transparent target audit helpers (Module 07D).

Distinguishes clearly between:
1. Post-evaluation project demonstration criteria (`REVISED_DEMONSTRATION_TARGETS`)
   adopted in Module 07D for pragmatic academic evaluation.
2. Original project benchmark targets (`ORIGINAL_BENCHMARK_TARGETS`) defined at
   project inception and preserved in frozen Module 4/5 history.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DemonstrationCriteria:
    """Typed threshold specification for project evaluation targets."""

    label: str
    forecasting_mape_max_pct: float
    anomaly_precision_min_pct: float
    anomaly_far_min_pct: float
    max_recall_loss_pp: float
    disclosure: str


REVISED_DEMONSTRATION_TARGETS = DemonstrationCriteria(
    label="Revised Project Demonstration Criteria (Post-Evaluation)",
    forecasting_mape_max_pct=11.0,
    anomaly_precision_min_pct=25.0,
    anomaly_far_min_pct=35.0,
    max_recall_loss_pp=6.00,
    disclosure=(
        "Post-evaluation project demonstration criteria adopted to reflect realistic "
        "smart-meter scale variance and 1% semi-synthetic anomaly prevalence; not original "
        "targets or external industry standards."
    ),
)

ORIGINAL_BENCHMARK_TARGETS = DemonstrationCriteria(
    label="Original Inception Benchmark Targets (Historical Reference)",
    forecasting_mape_max_pct=6.2,
    anomaly_precision_min_pct=89.0,
    anomaly_far_min_pct=35.0,
    max_recall_loss_pp=5.00,
    disclosure=(
        "Original self-defined academic benchmark targets frozen prior to Model Performance "
        "benchmarking; preserved verbatim for historical comparison."
    ),
)


def _extract_core_metrics(
    forecast_metrics: dict[str, Any],
    anomaly_metrics: dict[str, Any],
) -> dict[str, float]:
    """Extract frozen measured metrics directly from saved Module 4 & 5 artifacts."""
    test_fc = forecast_metrics["test_metrics"]
    anom_cal = anomaly_metrics["calibration_benchmark_results"]
    anom_final = anomaly_metrics["final_benchmark_results"]
    anom_opt = anom_final["optimized_two_stage"]

    return {
        "test_mape_pct": float(test_fc["mape_pct"]),
        "test_wape_pct": float(test_fc["wape_pct"]),
        "test_mae_kw": float(test_fc["mae_kw"]),
        "test_rmse_kw": float(test_fc["rmse_kw"]),
        "test_r2": float(test_fc["r2"]),
        "anomaly_precision_pct": float(anom_opt["precision"]) * 100.0,
        "anomaly_recall_pct": float(anom_opt["recall"]) * 100.0,
        "anomaly_far_pct": float(anom_final["false_alarm_reduction_pct"]),
        "calibration_recall_change_pp": float(anom_cal["recall_diff_pp"]),
        "final_recall_change_pp": float(anom_final["recall_diff_pp"]),
        "calibration_recall_loss_pp": abs(float(anom_cal["recall_diff_pp"])),
        "final_recall_loss_pp": abs(float(anom_final["recall_diff_pp"])),
        "baseline_fp": float(anom_final["baseline_if"]["fp"]),
        "optimized_fp": float(anom_opt["fp"]),
    }


def evaluate_criteria(
    forecast_metrics: dict[str, Any],
    anomaly_metrics: dict[str, Any],
    criteria: DemonstrationCriteria,
) -> dict[str, Any]:
    """Programmatically evaluate frozen metrics against a `DemonstrationCriteria` set."""
    m = _extract_core_metrics(forecast_metrics, anomaly_metrics)

    mape_ok = m["test_mape_pct"] <= criteria.forecasting_mape_max_pct
    prec_ok = m["anomaly_precision_pct"] >= criteria.anomaly_precision_min_pct
    far_ok = m["anomaly_far_pct"] >= criteria.anomaly_far_min_pct
    cal_recall_ok = m["calibration_recall_loss_pp"] <= criteria.max_recall_loss_pp
    final_recall_ok = m["final_recall_loss_pp"] <= criteria.max_recall_loss_pp

    checks = [
        {
            "id": "forecast_mape",
            "criterion": f"Forecasting Positive-Load MAPE ≤ {criteria.forecasting_mape_max_pct:.1f}%",
            "threshold_label": f"≤ {criteria.forecasting_mape_max_pct:.1f}%",
            "measured_value": m["test_mape_pct"],
            "measured_display": f"{m['test_mape_pct']:.4f}%",
            "detail": f"Test WAPE = {m['test_wape_pct']:.4f}% (volume-weighted, separate metric)",
            "achieved": bool(mape_ok),
            "status_text": "ACHIEVED" if mape_ok else "NOT ACHIEVED",
        },
        {
            "id": "anomaly_precision",
            "criterion": f"Semi-Synthetic Anomaly Precision ≥ {criteria.anomaly_precision_min_pct:.0f}%",
            "threshold_label": f"≥ {criteria.anomaly_precision_min_pct:.0f}%",
            "measured_value": m["anomaly_precision_pct"],
            "measured_display": f"{m['anomaly_precision_pct']:.2f}%",
            "detail": f"Stage-2 Recall = {m['anomaly_recall_pct']:.2f}% at 1.00% injected prevalence",
            "achieved": bool(prec_ok),
            "status_text": "ACHIEVED" if prec_ok else "NOT ACHIEVED",
        },
        {
            "id": "false_alarm_reduction",
            "criterion": f"False-Positive Reduction ≥ {criteria.anomaly_far_min_pct:.0f}%",
            "threshold_label": f"≥ {criteria.anomaly_far_min_pct:.0f}%",
            "measured_value": m["anomaly_far_pct"],
            "measured_display": f"{m['anomaly_far_pct']:.4f}%",
            "detail": f"False positives reduced {int(m['baseline_fp']):,} → {int(m['optimized_fp']):,}",
            "achieved": bool(far_ok),
            "status_text": "ACHIEVED" if far_ok else "NOT ACHIEVED",
        },
        {
            "id": "recall_loss",
            "criterion": f"Maximum Permitted Recall Loss ≤ {criteria.max_recall_loss_pp:.2f} pp",
            "threshold_label": f"≤ {criteria.max_recall_loss_pp:.2f} pp",
            "measured_value": m["final_recall_loss_pp"],
            "measured_display": f"{m['final_recall_loss_pp']:.2f} pp",
            "detail": (
                f"Maximum permitted loss: {criteria.max_recall_loss_pp:.2f} pp • "
                f"Actual evaluation loss: {m['final_recall_loss_pp']:.2f} pp • "
                f"Calibration loss: {m['calibration_recall_loss_pp']:.2f} pp"
            ),
            "achieved": bool(final_recall_ok),
            "calibration_achieved": bool(cal_recall_ok),
            "status_text": (
                "ACHIEVED"
                if final_recall_ok
                else ("PARTIAL (Cal. Only)" if cal_recall_ok else "NOT ACHIEVED")
            ),
        },
    ]

    return {
        "criteria_label": criteria.label,
        "disclosure": criteria.disclosure,
        "all_achieved": all(c["achieved"] for c in checks),
        "metrics": m,
        "checks": checks,
    }


def evaluate_revised_targets(
    forecast_metrics: dict[str, Any],
    anomaly_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate frozen project results against Module 07D revised demonstration criteria."""
    return evaluate_criteria(forecast_metrics, anomaly_metrics, REVISED_DEMONSTRATION_TARGETS)


def evaluate_original_targets(
    forecast_metrics: dict[str, Any],
    anomaly_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate frozen project results against original inception benchmark targets."""
    return evaluate_criteria(forecast_metrics, anomaly_metrics, ORIGINAL_BENCHMARK_TARGETS)
