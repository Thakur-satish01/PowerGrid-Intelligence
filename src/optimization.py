"""Module 5 (Part C): Multi-Stage Threshold Optimization, Evaluation & Reporting.

Orchestrates the end-to-end Module 5 workflow:
1. Validates Module 4 validation and test residual predictions.
2. Splits chronologically into Jan–Mar 2014 (fitting), Apr–Jun 2014 (calibration),
   and Jul–Dec 2014 (final evaluation & monitoring).
3. Fits per-meter robust statistics and Isolation Forest configurations strictly
   on unmodified Jan–Mar 2014 data.
4. Evaluates predetermined Stage-1 Isolation Forest configs and Stage-2
   |robust_z_score| thresholds (2.0, 2.5, 3.0, 3.5, 4.0) strictly on the
   semi-synthetic Apr–Jun 2014 calibration benchmark (seed=101).
   Selects the Stage-2 threshold maximizing precision/false-positive reduction
   while limiting recall loss to <= 5 percentage points vs the same Stage-1 baseline.
5. Freezes all parameters and evaluates once on the semi-synthetic Jul–Dec 2014
   final benchmark (seed=202), plus runs unmodified original-data monitoring.
6. Generates 9 diagnostic charts in `results/anomalies/`, persists
   `models/isolation_forest.joblib` + `models/anomaly_metadata.json`, and verifies
   reload score parity.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import time
from typing import Any, Sequence

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import precision_recall_curve

from src.anomaly_benchmark import (
    compute_anomaly_classification_metrics,
    compute_anomaly_meter_wise_metrics,
    compute_false_alarm_reduction_pct,
    compute_recall_difference_pp,
    inject_semi_synthetic_anomalies,
)
from src.anomaly_detection import (
    ANOMALY_FEATURE_ORDER,
    DEFAULT_ALERTS_CSV_PATH,
    DEFAULT_ANOMALY_METADATA_PATH,
    DEFAULT_IF_MODEL_PATH,
    DEFAULT_TEST_PREDICTIONS_PATH,
    DEFAULT_VAL_PREDICTIONS_PATH,
    IsolationForestConfig,
    apply_two_stage_detector,
    build_anomaly_features,
    fit_isolation_forest,
    fit_meter_residual_statistics,
    generate_unverified_monitoring_alerts,
    load_and_validate_residuals,
    meter_stats_to_dict,
    save_isolation_forest_artifact,
    score_isolation_forest,
    split_detector_periods,
    verify_isolation_forest_reload,
)


DEFAULT_ANOMALY_METRICS_PATH = Path("results/anomaly_metrics.json")
DEFAULT_ANOMALY_PREDICTIONS_PATH = Path("results/anomaly_predictions.csv")
DEFAULT_ANOMALY_EXPERIMENTS_PATH = Path("results/anomaly_experiments.csv")
DEFAULT_METER_ANOMALY_METRICS_PATH = Path("results/meter_wise_anomaly_metrics.csv")
DEFAULT_ANOMALY_PLOT_DIR = Path("results/anomalies")

CALIBRATION_SEED = 101
FINAL_EVAL_SEED = 202
INJECTION_RATE = 0.01
Z_THRESHOLD_CANDIDATES: tuple[float, ...] = (2.0, 2.5, 3.0, 3.5, 4.0)
MAX_RECALL_LOSS_PP = 5.0
RANDOM_SEED = 42


def get_isolation_forest_candidates() -> list[IsolationForestConfig]:
    """Return initial required IF config plus small predetermined comparison set."""
    return [
        IsolationForestConfig(
            config_name="if_base_200_256_p97",
            n_estimators=200,
            max_samples=256,
            contamination="auto",
            score_quantile=0.97,
            random_state=RANDOM_SEED,
            n_jobs=4,
        ),
        IsolationForestConfig(
            config_name="if_alt_200_512_p97",
            n_estimators=200,
            max_samples=512,
            contamination="auto",
            score_quantile=0.97,
            random_state=RANDOM_SEED,
            n_jobs=4,
        ),
        IsolationForestConfig(
            config_name="if_alt_300_256_p96",
            n_estimators=300,
            max_samples=256,
            contamination="auto",
            score_quantile=0.96,
            random_state=RANDOM_SEED,
            n_jobs=4,
        ),
    ]


def calibrate_stage2_z_threshold(
    y_true_cal: np.ndarray,
    if_scores_cal: np.ndarray,
    abs_robust_z_cal: np.ndarray,
    if_threshold: float,
    if_config_name: str,
    z_candidates: Sequence[float] = Z_THRESHOLD_CANDIDATES,
    max_recall_loss_pp: float = MAX_RECALL_LOSS_PP,
) -> tuple[float | None, list[dict[str, Any]], bool]:
    """Select optimal Stage-2 |robust_z| threshold on calibration data only.

    Enforces:
    1. precision > baseline_precision
    2. fp < baseline_fp
    3. recall loss <= `max_recall_loss_pp` (5 percentage points)
    If no threshold meets all three constraints, returns `None` (retains baseline).
    """
    cand_alerts, _ = apply_two_stage_detector(
        if_scores=if_scores_cal,
        abs_robust_z=abs_robust_z_cal,
        if_threshold=if_threshold,
        z_threshold=None,
    )
    base_metrics = compute_anomaly_classification_metrics(
        y_true_cal, cand_alerts, if_scores_cal
    )

    records: list[dict[str, Any]] = [
        {
            "if_config_name": if_config_name,
            "stage": "stage1_baseline",
            "z_threshold": None,
            **{k: v for k, v in base_metrics.items() if k != "confusion_matrix"},
            "false_alarm_reduction_pct": 0.0,
            "recall_diff_pp": 0.0,
            "meets_constraints": True,
        }
    ]

    satisfying: list[tuple[float, dict[str, Any]]] = []
    base_prec = base_metrics["precision"]
    base_rec = base_metrics["recall"]
    base_fp = base_metrics["fp"]

    for z_thr in z_candidates:
        _, val_alerts = apply_two_stage_detector(
            if_scores=if_scores_cal,
            abs_robust_z=abs_robust_z_cal,
            if_threshold=if_threshold,
            z_threshold=float(z_thr),
        )
        # Subset invariant check
        if not np.all(val_alerts <= cand_alerts):
            raise RuntimeError("Stage-2 alerts violated subset invariant of Stage-1.")

        m = compute_anomaly_classification_metrics(y_true_cal, val_alerts, if_scores_cal)
        far_pct = compute_false_alarm_reduction_pct(base_fp, m["fp"])
        rec_diff_pp = compute_recall_difference_pp(base_rec, m["recall"])

        recall_loss_ok = (
            rec_diff_pp is not None and (-rec_diff_pp) <= max_recall_loss_pp + 1e-9
        )
        prec_improved = (
            m["precision"] is not None
            and base_prec is not None
            and m["precision"] > base_prec
        )
        fp_reduced = m["fp"] < base_fp
        meets = bool(prec_improved and fp_reduced and recall_loss_ok)

        row = {
            "if_config_name": if_config_name,
            "stage": "stage2_validated",
            "z_threshold": float(z_thr),
            **{k: v for k, v in m.items() if k != "confusion_matrix"},
            "false_alarm_reduction_pct": far_pct,
            "recall_diff_pp": rec_diff_pp,
            "meets_constraints": meets,
        }
        records.append(row)
        if meets:
            satisfying.append((float(z_thr), row))

    if not satisfying:
        return None, records, False

    # Choose the threshold achieving highest precision (tie-break: highest F1, highest FAR).
    best_z, _ = max(
        satisfying,
        key=lambda item: (
            item[1]["precision"] or 0.0,
            item[1]["f1_score"] or 0.0,
            item[1]["false_alarm_reduction_pct"] or 0.0,
        ),
    )
    return best_z, records, True


def _plot_confusion_matrix(
    cm: list[list[int]],
    title: str,
    out_path: Path,
) -> None:
    """Render annotated 2x2 confusion matrix."""
    arr = np.asarray(cm, dtype=int)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(arr, cmap="Blues")
    fig.colorbar(im, ax=ax)

    labels = [["TN", "FP"], ["FN", "TP"]]
    thresh = arr.max() / 2.0 if arr.max() > 0 else 0.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{labels[i][j]}\n{arr[i, j]:,}",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color="white" if arr[i, j] > thresh else "black",
            )
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted Normal", "Predicted Anomaly"])
    ax.set_yticklabels(["Actual Normal", "Actual Injected"])
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _generate_anomaly_charts(
    plot_dir: Path,
    base_test_metrics: dict[str, Any],
    opt_test_metrics: dict[str, Any],
    cal_experiments_df: pd.DataFrame,
    selected_if_name: str,
    selected_z_threshold: float | None,
    bench_eval_df: pd.DataFrame,
    if_scores_bench: np.ndarray,
    if_threshold: float,
    orig_alerts_df: pd.DataFrame,
    meter_bench_df: pd.DataFrame,
) -> list[str]:
    """Generate all 9 diagnostic charts in `results/anomalies/`."""
    plot_dir.mkdir(parents=True, exist_ok=True)

    # 1 & 2. Confusion Matrices (Semi-Synthetic Final Benchmark)
    _plot_confusion_matrix(
        base_test_metrics["confusion_matrix"],
        f"Semi-Synthetic Benchmark: Baseline Isolation Forest\n(Jul–Dec 2014, n={base_test_metrics['total_observations']:,})",
        plot_dir / "01_baseline_confusion_matrix.png",
    )
    _plot_confusion_matrix(
        opt_test_metrics["confusion_matrix"],
        f"Semi-Synthetic Benchmark: Optimized Two-Stage (|Z|>={selected_z_threshold})\n(Jul–Dec 2014, n={opt_test_metrics['total_observations']:,})",
        plot_dir / "02_optimized_confusion_matrix.png",
    )

    # 3. Precision, Recall, and F1 Comparison
    metrics_names = ["Precision", "Recall", "F1-Score"]
    base_vals = [
        (base_test_metrics["precision"] or 0.0) * 100.0,
        (base_test_metrics["recall"] or 0.0) * 100.0,
        (base_test_metrics["f1_score"] or 0.0) * 100.0,
    ]
    opt_vals = [
        (opt_test_metrics["precision"] or 0.0) * 100.0,
        (opt_test_metrics["recall"] or 0.0) * 100.0,
        (opt_test_metrics["f1_score"] or 0.0) * 100.0,
    ]
    x = np.arange(len(metrics_names))
    fig, ax = plt.subplots(figsize=(8.5, 5))
    b1 = ax.bar(x - 0.18, base_vals, width=0.35, label="Baseline IF", color="#8d99ae")
    b2 = ax.bar(x + 0.18, opt_vals, width=0.35, label="Optimized Two-Stage", color="#2a9d8f")
    ax.bar_label(b1, fmt="%.1f%%", padding=3)
    ax.bar_label(b2, fmt="%.1f%%", padding=3)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)")
    ax.set_title("Semi-Synthetic Final Benchmark: Precision, Recall & F1 Comparison")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "03_precision_recall_f1_comparison.png", dpi=150)
    plt.close(fig)

    # 4. False Positives Before vs After Optimization
    fig, ax = plt.subplots(figsize=(7, 5))
    fp_bars = ax.bar(
        ["Baseline IF\n(Stage 1)", "Optimized Two-Stage\n(Stage 1 + Robust Z)"],
        [base_test_metrics["fp"], opt_test_metrics["fp"]],
        color=["#e76f51", "#2a9d8f"],
        width=0.5,
    )
    ax.bar_label(fp_bars, fmt="%d", padding=3)
    far = compute_false_alarm_reduction_pct(base_test_metrics["fp"], opt_test_metrics["fp"])
    far_txt = f"{far:.2f}%" if far is not None else "N/A"
    ax.set_ylabel("False Positives (Count)")
    ax.set_title(f"Semi-Synthetic Benchmark: False Positives Before vs. After (FAR = {far_txt})")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(plot_dir / "04_false_positives_before_after.png", dpi=150)
    plt.close(fig)

    # 5. Anomaly Score Distribution (Normal vs Injected)
    yt = bench_eval_df["is_injected_anomaly"].to_numpy(dtype=bool)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(if_scores_bench[~yt], bins=60, density=True, alpha=0.65, color="#457b9d", label=f"Unmodified Negatives (n={(~yt).sum():,})")
    ax.hist(if_scores_bench[yt], bins=40, density=True, alpha=0.65, color="#e63946", label=f"Injected Anomalies (n={yt.sum():,})")
    ax.axvline(if_threshold, color="black", linestyle="--", linewidth=1.6, label=f"Stage-1 Threshold (p97 = {if_threshold:.4f})")
    ax.set_title("Semi-Synthetic Benchmark: Isolation Forest Score Distribution (-score_samples)")
    ax.set_xlabel("Isolation Forest Anomaly Score (Higher = More Anomalous)")
    ax.set_ylabel("Probability Density")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "05_anomaly_score_distribution.png", dpi=150)
    plt.close(fig)

    # 6. Precision-Recall Curve (Semi-Synthetic Final Benchmark)
    prec_curve, rec_curve, _ = precision_recall_curve(yt.astype(int), if_scores_bench)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.plot(rec_curve, prec_curve, color="#1d3557", linewidth=1.8, label=f"IF Score Curve (PR-AUC = {base_test_metrics['pr_auc']})")
    if base_test_metrics["recall"] is not None and base_test_metrics["precision"] is not None:
        ax.scatter([base_test_metrics["recall"]], [base_test_metrics["precision"]], color="#e76f51", s=70, zorder=5,
                   label=f"Stage-1 Baseline (P={base_test_metrics['precision']:.3f}, R={base_test_metrics['recall']:.3f})")
    if opt_test_metrics["recall"] is not None and opt_test_metrics["precision"] is not None:
        ax.scatter([opt_test_metrics["recall"]], [opt_test_metrics["precision"]], color="#2a9d8f", s=90, marker="D", zorder=6,
                   label=f"Stage-2 Optimized (P={opt_test_metrics['precision']:.3f}, R={opt_test_metrics['recall']:.3f})")
    ax.set_title("Semi-Synthetic Final Benchmark: Precision–Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(plot_dir / "06_precision_recall_curve.png", dpi=150)
    plt.close(fig)

    # 7. Representative Electricity Load Plots with Detected Anomalies (Original Unlabelled Data)
    rep_meters = [m for m in ("MT_001", "MT_004", "MT_008") if m in set(orig_alerts_df["meter_id"])]
    if not rep_meters:
        rep_meters = sorted(orig_alerts_df["meter_id"].unique())[:3]
    fig, axes = plt.subplots(len(rep_meters), 1, figsize=(13, 3.3 * len(rep_meters)), sharex=False)
    if len(rep_meters) == 1:
        axes = [axes]
    for ax, meter in zip(axes, rep_meters):
        sub = orig_alerts_df[orig_alerts_df["meter_id"] == meter].sort_values("timestamp")
        # Focus on a 30-day window around a validated alert if one exists, else first 30 days
        val_hits = sub[sub["validated_alert"]]
        if not val_hits.empty:
            center_ts = val_hits["timestamp"].iloc[len(val_hits) // 2]
            w = sub[(sub["timestamp"] >= center_ts - pd.Timedelta(days=15)) & (sub["timestamp"] <= center_ts + pd.Timedelta(days=15))]
        else:
            w = sub.iloc[:720]
        ax.plot(w["timestamp"], w["observed_load_kw"], color="#1d3557", linewidth=1.1, label="Observed (kW)")
        ax.plot(w["timestamp"], w["predicted_load_kw"], color="#457b9d", linestyle="--", linewidth=1.0, alpha=0.8, label="XGBoost Forecast (kW)")
        cand_w = w[w["candidate_alert"] & (~w["validated_alert"])]
        val_w = w[w["validated_alert"]]
        if not cand_w.empty:
            ax.scatter(cand_w["timestamp"], cand_w["observed_load_kw"], color="#f4a261", s=28, zorder=5, label="Candidate Only (Unverified)")
        if not val_w.empty:
            ax.scatter(val_w["timestamp"], val_w["observed_load_kw"], color="#e63946", s=42, marker="X", zorder=6, label="Validated Alert (Unverified)")
        ax.set_ylabel("Load (kW)")
        ax.set_title(f"Original Unlabelled Data Monitoring: {meter} (30-Day Window, Statistical Alerts)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Timestamp (Hour-Ending)")
    fig.tight_layout()
    fig.savefig(plot_dir / "07_representative_load_with_anomalies.png", dpi=150)
    plt.close(fig)

    # 8. Meter-Wise Alert Distribution (Original Unlabelled Monitoring vs Benchmark)
    orig_meter_counts = (
        orig_alerts_df.groupby("meter_id")[["candidate_alert", "validated_alert"]]
        .sum()
        .reset_index()
        .sort_values("meter_id")
    )
    x_m = np.arange(len(orig_meter_counts))
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(x_m - 0.18, orig_meter_counts["candidate_alert"], width=0.35, color="#f4a261", label="Original Data: Candidate Alerts (Unverified)")
    ax.bar(x_m + 0.18, orig_meter_counts["validated_alert"], width=0.35, color="#e63946", label="Original Data: Validated Alerts (Unverified)")
    ax.set_xticks(x_m)
    ax.set_xticklabels(orig_meter_counts["meter_id"], rotation=45)
    ax.set_ylabel("Unverified Statistical Alert Count")
    ax.set_title("Original Unlabelled Jul–Dec 2014: Meter-Wise Candidate vs. Validated Alerts")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "08_meter_wise_alert_distribution.png", dpi=150)
    plt.close(fig)

    # 9. Calibration Threshold Sensitivity Analysis
    cal_sub = cal_experiments_df[
        (cal_experiments_df["if_config_name"] == selected_if_name)
        & (cal_experiments_df["z_threshold"].notna())
    ].copy()
    fig, ax1 = plt.subplots(figsize=(9.5, 5))
    z_vals = cal_sub["z_threshold"].astype(float).to_numpy()
    ax1.plot(z_vals, cal_sub["precision"].astype(float) * 100.0, marker="o", color="#2a9d8f", linewidth=2, label="Precision (%)")
    ax1.plot(z_vals, cal_sub["recall"].astype(float) * 100.0, marker="s", color="#1d3557", linewidth=2, label="Recall (%)")
    ax1.plot(z_vals, cal_sub["false_alarm_reduction_pct"].astype(float), marker="^", color="#e76f51", linestyle="--", linewidth=2, label="False Alarm Reduction (%)")
    if selected_z_threshold is not None:
        ax1.axvline(selected_z_threshold, color="black", linestyle=":", linewidth=1.6, label=f"Selected |Z| >= {selected_z_threshold}")
    ax1.set_title(f"Calibration Sensitivity Analysis (Apr–Jun 2014 Semi-Synthetic, {selected_if_name})")
    ax1.set_xlabel("Stage-2 |Robust Z-Score| Threshold")
    ax1.set_ylabel("Percentage (%)")
    ax1.set_xticks(z_vals)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "09_calibration_threshold_sensitivity.png", dpi=150)
    plt.close(fig)

    return sorted([p.name for p in plot_dir.glob("*.png")])


def run_anomaly_pipeline(
    val_csv_path: str | Path = DEFAULT_VAL_PREDICTIONS_PATH,
    test_csv_path: str | Path = DEFAULT_TEST_PREDICTIONS_PATH,
    if_model_path: str | Path = DEFAULT_IF_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_ANOMALY_METADATA_PATH,
    metrics_json_path: str | Path = DEFAULT_ANOMALY_METRICS_PATH,
    bench_predictions_path: str | Path = DEFAULT_ANOMALY_PREDICTIONS_PATH,
    experiments_csv_path: str | Path = DEFAULT_ANOMALY_EXPERIMENTS_PATH,
    meter_metrics_csv_path: str | Path = DEFAULT_METER_ANOMALY_METRICS_PATH,
    alerts_csv_path: str | Path = DEFAULT_ALERTS_CSV_PATH,
    plot_dir: str | Path = DEFAULT_ANOMALY_PLOT_DIR,
    if_candidates: Sequence[IsolationForestConfig] | None = None,
    z_candidates: Sequence[float] = Z_THRESHOLD_CANDIDATES,
) -> dict[str, Any]:
    """Execute complete Module 5 fitting, calibration, benchmarking, and monitoring."""
    pipeline_start = time.perf_counter()

    val_df, test_df = load_and_validate_residuals(val_csv_path, test_csv_path)
    fit_df, cal_df, eval_orig_df = split_detector_periods(val_df, test_df)

    # 1. Fit per-meter robust residual stats strictly on Jan–Mar 2014.
    meter_stats, learned_mad_floor = fit_meter_residual_statistics(fit_df)
    X_fit = build_anomaly_features(fit_df, meter_stats)

    # 2. Build semi-synthetic calibration benchmark (Apr–Jun 2014, seed=101).
    cal_bench_df = inject_semi_synthetic_anomalies(
        cal_df, meter_stats, injection_rate=INJECTION_RATE, seed=CALIBRATION_SEED
    )
    X_cal_bench = build_anomaly_features(cal_bench_df, meter_stats)
    y_cal_true = cal_bench_df["is_injected_anomaly"].to_numpy(dtype=bool)
    abs_z_cal = X_cal_bench["abs_robust_z_score"].to_numpy(dtype=np.float64)

    # 3. Fit predetermined IF configurations on unmodified Jan–Mar 2014 and calibrate on Apr–Jun 2014.
    configs = list(if_candidates) if if_candidates is not None else get_isolation_forest_candidates()
    all_cal_experiments: list[dict[str, Any]] = []
    fitted_candidates: list[dict[str, Any]] = []

    for cfg in configs:
        t0 = time.perf_counter()
        model, threshold, _ = fit_isolation_forest(X_fit, cfg)
        fit_time = round(time.perf_counter() - t0, 4)

        cal_scores = score_isolation_forest(model, X_cal_bench)
        z_sel, exp_rows, satisfied = calibrate_stage2_z_threshold(
            y_true_cal=y_cal_true,
            if_scores_cal=cal_scores,
            abs_robust_z_cal=abs_z_cal,
            if_threshold=threshold,
            if_config_name=cfg.config_name,
            z_candidates=z_candidates,
            max_recall_loss_pp=MAX_RECALL_LOSS_PP,
        )
        for row in exp_rows:
            row["fit_time_seconds"] = fit_time
            row["if_score_threshold"] = round(threshold, 6)
        all_cal_experiments.extend(exp_rows)

        # Evaluate selected Stage-2 threshold (or Stage-1 fallback) on calibration for model comparison.
        cand_cal, opt_cal = apply_two_stage_detector(cal_scores, abs_z_cal, threshold, z_sel)
        opt_cal_metrics = compute_anomaly_classification_metrics(y_cal_true, opt_cal, cal_scores)
        base_cal_metrics = compute_anomaly_classification_metrics(y_cal_true, cand_cal, cal_scores)

        fitted_candidates.append(
            {
                "config": cfg,
                "model": model,
                "if_threshold": threshold,
                "z_threshold": z_sel,
                "satisfied_constraints": satisfied,
                "fit_time_seconds": fit_time,
                "cal_baseline_metrics": base_cal_metrics,
                "cal_optimized_metrics": opt_cal_metrics,
            }
        )

    # Prioritize initial required baseline IF config unless an alternative clearly beats F1 while meeting constraints;
    # specifically pick highest calibration optimized F1 among configs (breaking ties toward initial config).
    selected_entry = max(
        fitted_candidates,
        key=lambda item: (
            1 if item["satisfied_constraints"] else 0,
            item["cal_optimized_metrics"]["f1_score"] or 0.0,
            1 if item["config"].config_name == "if_base_200_256_p97" else 0,
        ),
    )

    best_cfg: IsolationForestConfig = selected_entry["config"]
    best_model: IsolationForest = selected_entry["model"]
    best_if_threshold: float = selected_entry["if_threshold"]
    best_z_threshold: float | None = selected_entry["z_threshold"]

    # 4. Freeze detector and evaluate ONCE on semi-synthetic final benchmark (Jul–Dec 2014, seed=202).
    eval_bench_df = inject_semi_synthetic_anomalies(
        eval_orig_df, meter_stats, injection_rate=INJECTION_RATE, seed=FINAL_EVAL_SEED
    )
    X_eval_bench = build_anomaly_features(eval_bench_df, meter_stats)
    y_eval_true = eval_bench_df["is_injected_anomaly"].to_numpy(dtype=bool)
    abs_z_eval = X_eval_bench["abs_robust_z_score"].to_numpy(dtype=np.float64)

    t_inf0 = time.perf_counter()
    eval_bench_scores = score_isolation_forest(best_model, X_eval_bench)
    bench_inf_seconds = round(time.perf_counter() - t_inf0, 4)

    base_eval_alerts, opt_eval_alerts = apply_two_stage_detector(
        if_scores=eval_bench_scores,
        abs_robust_z=abs_z_eval,
        if_threshold=best_if_threshold,
        z_threshold=best_z_threshold,
    )

    base_eval_metrics = compute_anomaly_classification_metrics(
        y_eval_true, base_eval_alerts, eval_bench_scores
    )
    opt_eval_metrics = compute_anomaly_classification_metrics(
        y_eval_true, opt_eval_alerts, eval_bench_scores
    )

    eval_far_pct = compute_false_alarm_reduction_pct(base_eval_metrics["fp"], opt_eval_metrics["fp"])
    eval_recall_diff_pp = compute_recall_difference_pp(
        base_eval_metrics["recall"], opt_eval_metrics["recall"]
    )
    cal_far_pct = compute_false_alarm_reduction_pct(
        selected_entry["cal_baseline_metrics"]["fp"],
        selected_entry["cal_optimized_metrics"]["fp"],
    )
    cal_recall_diff_pp = compute_recall_difference_pp(
        selected_entry["cal_baseline_metrics"]["recall"],
        selected_entry["cal_optimized_metrics"]["recall"],
    )

    meter_bench_df = compute_anomaly_meter_wise_metrics(
        eval_bench_df, base_eval_alerts, opt_eval_alerts, eval_bench_scores
    )

    bench_predictions_df = pd.DataFrame(
        {
            "timestamp": eval_bench_df["timestamp"].to_numpy(),
            "meter_id": eval_bench_df["meter_id"].astype(str).to_numpy(),
            "original_actual_load_kw": eval_bench_df["original_actual_load_kw"].to_numpy(dtype=np.float32),
            "observed_load_kw": eval_bench_df["observed_load_kw"].to_numpy(dtype=np.float32),
            "predicted_load_kw": eval_bench_df["predicted_load_kw"].to_numpy(dtype=np.float32),
            "residual_kw": eval_bench_df["residual_kw"].to_numpy(dtype=np.float32),
            "robust_z_score": X_eval_bench["robust_z_score"].to_numpy(dtype=np.float32),
            "isolation_forest_score": np.round(eval_bench_scores, 6).astype(np.float32),
            "is_injected_anomaly": y_eval_true,
            "anomaly_category": eval_bench_df["anomaly_category"].to_numpy(),
            "anomaly_severity": eval_bench_df["anomaly_severity"].to_numpy(),
            "baseline_alert": base_eval_alerts,
            "optimized_alert": opt_eval_alerts,
        }
    )

    # 5. Run frozen detector on unmodified original Jul–Dec 2014 data (unverified alerts).
    t_mon0 = time.perf_counter()
    orig_alerts_df = generate_unverified_monitoring_alerts(
        eval_original_df=eval_orig_df,
        meter_stats=meter_stats,
        if_model=best_model,
        if_threshold=best_if_threshold,
        z_threshold=best_z_threshold,
    )
    monitoring_inf_seconds = round(time.perf_counter() - t_mon0, 4)

    # 6. Persist artifacts and verify joblib reload parity.
    for out_p in (
        Path(if_model_path),
        Path(metadata_path),
        Path(metrics_json_path),
        Path(bench_predictions_path),
        Path(experiments_csv_path),
        Path(meter_metrics_csv_path),
        Path(alerts_csv_path),
    ):
        out_p.parent.mkdir(parents=True, exist_ok=True)

    save_isolation_forest_artifact(best_model, if_model_path)
    reload_verification = verify_isolation_forest_reload(
        model_path=if_model_path,
        X_sample=X_eval_bench,
        expected_scores=eval_bench_scores,
    )

    cal_experiments_df = pd.DataFrame(all_cal_experiments)
    cal_experiments_df.to_csv(experiments_csv_path, index=False)
    bench_predictions_df.to_csv(bench_predictions_path, index=False)
    meter_bench_df.to_csv(meter_metrics_csv_path, index=False)
    orig_alerts_df.to_csv(alerts_csv_path, index=False)

    # 7. Generate diagnostic charts.
    generated_plots = _generate_anomaly_charts(
        plot_dir=Path(plot_dir),
        base_test_metrics=base_eval_metrics,
        opt_test_metrics=opt_eval_metrics,
        cal_experiments_df=cal_experiments_df,
        selected_if_name=best_cfg.config_name,
        selected_z_threshold=best_z_threshold,
        bench_eval_df=eval_bench_df,
        if_scores_bench=eval_bench_scores,
        if_threshold=best_if_threshold,
        orig_alerts_df=orig_alerts_df,
        meter_bench_df=meter_bench_df,
    )

    orig_candidate_count = int(orig_alerts_df["candidate_alert"].sum())
    orig_validated_count = int(orig_alerts_df["validated_alert"].sum())
    orig_far_pct = compute_false_alarm_reduction_pct(orig_candidate_count, orig_validated_count)

    total_seconds = round(time.perf_counter() - pipeline_start, 4)

    metrics_payload = {
        "methodology_and_disclosure": {
            "benchmark_scope": (
                "Semi-synthetic point-anomaly corruption against fixed Module 4 forecasts; "
                "unmodified rows are assumed negative for benchmarking, not verified normal."
            ),
            "forecast_selection_leakage_note": (
                "Module 4 selected the XGBoost forecasting model using Jan–Jun 2014 validation MAE; "
                "therefore Jan–Jun 2014 residuals are not fully independent of forecasting model selection, "
                "whereas Jul–Dec 2014 remains strictly held-out."
            ),
            "unverified_target_note": (
                "Project targets (anomaly precision >= 89%, false alarm reduction >= 35%) are unverified "
                "benchmarks evaluated on semi-synthetic injections, not confirmed real theft cases."
            ),
        },
        "split_counts": {
            "detector_fitting_jan_mar_2014": int(len(fit_df)),
            "calibration_apr_jun_2014": int(len(cal_df)),
            "final_evaluation_jul_dec_2014": int(len(eval_orig_df)),
        },
        "semi_synthetic_injection_summary": {
            "calibration": {
                "seed": CALIBRATION_SEED,
                "injected_count": int(y_cal_true.sum()),
                "prevalence_pct": round(float(y_cal_true.mean() * 100.0), 4),
                "categories": {
                    str(k): int(v)
                    for k, v in cal_bench_df["anomaly_category"].value_counts().items()
                },
            },
            "final_evaluation": {
                "seed": FINAL_EVAL_SEED,
                "injected_count": int(y_eval_true.sum()),
                "prevalence_pct": round(float(y_eval_true.mean() * 100.0), 4),
                "categories": {
                    str(k): int(v)
                    for k, v in eval_bench_df["anomaly_category"].value_counts().items()
                },
            },
        },
        "selected_detector": {
            "isolation_forest_config": asdict(best_cfg),
            "stage1_if_score_threshold": round(best_if_threshold, 6),
            "stage2_abs_robust_z_threshold": best_z_threshold,
            "calibration_constraints_satisfied": bool(selected_entry["satisfied_constraints"]),
        },
        "calibration_benchmark_results": {
            "baseline_if": selected_entry["cal_baseline_metrics"],
            "optimized_two_stage": selected_entry["cal_optimized_metrics"],
            "false_alarm_reduction_pct": cal_far_pct,
            "recall_diff_pp": cal_recall_diff_pp,
        },
        "final_benchmark_results": {
            "baseline_if": base_eval_metrics,
            "optimized_two_stage": opt_eval_metrics,
            "false_alarm_reduction_pct": eval_far_pct,
            "recall_diff_pp": eval_recall_diff_pp,
        },
        "original_unlabelled_monitoring_jul_dec_2014": {
            "note": "Unverified statistical alerts requiring human review; no precision or confirmed theft/fault claims.",
            "total_observations": int(len(orig_alerts_df)),
            "candidate_alert_count": orig_candidate_count,
            "candidate_alert_rate_pct": round(float(orig_candidate_count / len(orig_alerts_df) * 100.0), 4),
            "validated_alert_count": orig_validated_count,
            "validated_alert_rate_pct": round(float(orig_validated_count / len(orig_alerts_df) * 100.0), 4),
            "stage2_candidate_filtering_reduction_pct": orig_far_pct,
            "severity_breakdown": {
                str(k): int(v)
                for k, v in orig_alerts_df["severity"].value_counts().items()
            },
        },
        "timings": {
            "selected_if_fit_seconds": selected_entry["fit_time_seconds"],
            "final_benchmark_inference_seconds": bench_inf_seconds,
            "original_monitoring_inference_seconds": monitoring_inf_seconds,
            "total_pipeline_seconds": total_seconds,
        },
        "generated_plots": generated_plots,
    }
    Path(metrics_json_path).write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    metadata_payload = {
        "model_path": str(if_model_path),
        "feature_order": list(ANOMALY_FEATURE_ORDER),
        "selected_if_config": asdict(best_cfg),
        "stage1_if_score_threshold": round(best_if_threshold, 6),
        "stage2_abs_robust_z_threshold": best_z_threshold,
        "learned_mad_floor_kw": learned_mad_floor,
        "meter_residual_statistics": meter_stats_to_dict(meter_stats),
        "seeds": {
            "isolation_forest_random_state": best_cfg.random_state,
            "calibration_injection_seed": CALIBRATION_SEED,
            "final_evaluation_injection_seed": FINAL_EVAL_SEED,
        },
        "split_boundaries": {
            "detector_fitting": "2014-01-01 to 2014-03-31 consumption (right-endpoint 2014-01-01 01:00 to 2014-04-01 00:00)",
            "calibration": "2014-04-01 to 2014-06-30 consumption (right-endpoint 2014-04-01 01:00 to 2014-07-01 00:00)",
            "final_evaluation": "2014-07-01 to 2014-12-31 consumption (right-endpoint 2014-07-01 01:00 to 2015-01-01 00:00)",
        },
        "benchmark_methodology": (
            "Isolated current-measurement point-anomaly injection (~1%, balanced positive spikes and "
            "negative drops) against fixed Module 4 forecasts; original unlabelled data monitored separately."
        ),
        "package_versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "reload_verification": reload_verification,
        "trusted_artifact_policy": "Only load locally generated trusted joblib model artifacts.",
    }
    Path(metadata_path).write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    return {
        "metrics": metrics_payload,
        "metadata": metadata_payload,
        "experiments": cal_experiments_df,
        "meter_metrics": meter_bench_df,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Module 5 anomaly detection and validation."""
    parser = argparse.ArgumentParser(
        description="Run Module 5 Isolation Forest anomaly detection & multi-stage validation."
    )
    parser.add_argument("--val-csv", type=Path, default=DEFAULT_VAL_PREDICTIONS_PATH)
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_PREDICTIONS_PATH)
    args = parser.parse_args(argv)

    try:
        res = run_anomaly_pipeline(val_csv_path=args.val_csv, test_csv_path=args.test_csv)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    m = res["metrics"]
    b = m["final_benchmark_results"]["baseline_if"]
    o = m["final_benchmark_results"]["optimized_two_stage"]
    mon = m["original_unlabelled_monitoring_jul_dec_2014"]
    print("=" * 78)
    print("PowerGrid Intelligence — Module 5: Anomaly Detection & Validation Complete")
    print("=" * 78)
    print(f"Selected Detector  : {m['selected_detector']['isolation_forest_config']['config_name']} "
          f"| IF_thr={m['selected_detector']['stage1_if_score_threshold']:.4f} "
          f"| Stage-2 |Z|>={m['selected_detector']['stage2_abs_robust_z_threshold']}")
    print(f"Benchmark Baseline : P={b['precision']} | R={b['recall']} | F1={b['f1_score']} | FP={b['fp']} | PR-AUC={b['pr_auc']}")
    print(f"Benchmark Optimized: P={o['precision']} | R={o['recall']} | F1={o['f1_score']} | FP={o['fp']} | "
          f"FAR={m['final_benchmark_results']['false_alarm_reduction_pct']}% | "
          f"RecallDiff={m['final_benchmark_results']['recall_diff_pp']} pp")
    print(f"Original Monitoring: Candidate={mon['candidate_alert_count']:,} | Validated={mon['validated_alert_count']:,} (unverified)")
    print(f"Pipeline Runtime   : {m['timings']['total_pipeline_seconds']} seconds")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
