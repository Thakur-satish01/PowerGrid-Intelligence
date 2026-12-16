"""Module 5 (Part B): Semi-Synthetic Anomaly Benchmark & Detection Metrics.

Because the public UCI ElectricityLoadDiagrams20112014 dataset contains no
verified ground-truth power theft or equipment fault labels, this module builds
a reproducible, deterministic semi-synthetic point-anomaly benchmark:
1. Preserves original `actual_load_kw` separately.
2. Injects balanced positive load spikes and negative load drops at a predefined
   rate (~1%) using meter-specific residual scales (`1.4826 * MAD`) and
   historical predicted load baselines.
3. Guarantees injected values differ strictly from original values and remain
   physically nonnegative (`>= 0.0 kW`).
4. Recalculates `observed_load_kw` and `residual_kw = observed_load_kw - predicted_load_kw`
   without ever exposing labels or uncorrupted original loads to the detector.

Scope Note:
    This benchmark evaluates isolated current-measurement corruption against a
    fixed precomputed forecast. Downstream lag features are not regenerated, so
    multi-hour persistent/propagated anomaly behavior is outside this benchmark's scope.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.anomaly_detection import MeterResidualStats


def inject_semi_synthetic_anomalies(
    df: pd.DataFrame,
    meter_stats: dict[str, MeterResidualStats],
    injection_rate: float = 0.01,
    seed: int = 101,
) -> pd.DataFrame:
    """Inject reproducible positive spikes and negative drops into a copy of `df`."""
    if not (0.0 < injection_rate < 0.5):
        raise ValueError(f"`injection_rate` must be in (0, 0.5), got {injection_rate}.")
    if df.empty:
        raise ValueError("Cannot inject anomalies into empty DataFrame.")

    rng = np.random.default_rng(seed)
    work = df.copy().reset_index(drop=True)

    n_total = len(work)
    n_inject = max(2, int(round(n_total * injection_rate)))
    # Ensure even split between positive spikes and negative drops when possible.
    n_neg_target = n_inject // 2
    n_pos_target = n_inject - n_neg_target

    orig_actual = work["actual_load_kw"].to_numpy(dtype=np.float64)
    pred = work["predicted_load_kw"].to_numpy(dtype=np.float64)
    meters = work["meter_id"].astype(str).to_numpy()

    # Only select rows with strictly positive original load (> 0.5 kW) for negative drops
    # so subtracting an anomaly delta strictly changes the observed value while staying >= 0.
    neg_eligible = np.where(orig_actual > 0.5)[0]
    if len(neg_eligible) < n_neg_target:
        n_neg = len(neg_eligible)
        n_pos = n_inject - n_neg
    else:
        n_neg = n_neg_target
        n_pos = n_pos_target

    neg_indices = (
        rng.choice(neg_eligible, size=n_neg, replace=False) if n_neg > 0 else np.array([], dtype=int)
    )
    remaining_pool = np.setdiff1d(np.arange(n_total), neg_indices, assume_unique=False)
    pos_indices = rng.choice(remaining_pool, size=n_pos, replace=False)

    observed = orig_actual.copy()
    is_anomaly = np.zeros(n_total, dtype=bool)
    category = np.full(n_total, "normal", dtype=object)
    severity = np.full(n_total, "none", dtype=object)
    injected_delta = np.zeros(n_total, dtype=np.float32)

    def _compute_delta(idx: int) -> tuple[float, str]:
        stats = meter_stats[meters[idx]]
        # Scale anomaly magnitude relative to meter residual spread and typical load.
        base_scale = max(stats.effective_scale_kw, 0.08 * max(stats.median_predicted_load_kw, 1.0))
        tier = rng.random()
        if tier < 0.45:
            mult = float(rng.uniform(4.0, 5.5))
            sev_label = "moderate"
        elif tier < 0.85:
            mult = float(rng.uniform(5.5, 8.0))
            sev_label = "high"
        else:
            mult = float(rng.uniform(8.0, 11.0))
            sev_label = "critical"
        delta = max(0.75, mult * base_scale)
        return float(delta), sev_label

    for idx in pos_indices:
        delta, sev_label = _compute_delta(int(idx))
        new_val = orig_actual[idx] + delta
        observed[idx] = new_val
        is_anomaly[idx] = True
        category[idx] = "positive_spike"
        severity[idx] = sev_label
        injected_delta[idx] = np.float32(new_val - orig_actual[idx])

    for idx in neg_indices:
        delta, sev_label = _compute_delta(int(idx))
        # Ensure drop visibly differs from original load while remaining >= 0.0 kW.
        drop_mag = min(orig_actual[idx], max(delta, 0.35 * orig_actual[idx]))
        new_val = max(0.0, orig_actual[idx] - drop_mag)
        if np.isclose(new_val, orig_actual[idx], atol=1e-4):
            new_val = max(0.0, orig_actual[idx] * 0.5)
        observed[idx] = new_val
        is_anomaly[idx] = True
        category[idx] = "negative_drop"
        severity[idx] = sev_label
        injected_delta[idx] = np.float32(new_val - orig_actual[idx])

    if (observed < 0.0).any():
        raise RuntimeError("Injected load violated physical nonnegativity (< 0.0 kW).")
    if not (np.abs(observed[is_anomaly] - orig_actual[is_anomaly]) > 1e-4).all():
        raise RuntimeError("Injected observation failed difference check against original load.")

    observed_f32 = observed.astype(np.float32)
    recalc_res = (observed_f32 - pred.astype(np.float32)).astype(np.float32)

    work["original_actual_load_kw"] = orig_actual.astype(np.float32)
    work["observed_load_kw"] = observed_f32
    work["actual_load_kw"] = observed_f32
    work["residual_kw"] = recalc_res
    work["absolute_error_kw"] = np.abs(recalc_res).astype(np.float32)
    work["is_injected_anomaly"] = is_anomaly
    work["anomaly_category"] = category
    work["anomaly_severity"] = severity
    work["injected_delta_kw"] = injected_delta

    return work


def compute_anomaly_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    continuous_scores: np.ndarray | pd.Series | None = None,
) -> dict[str, Any]:
    """Compute confusion matrix, precision, recall, F1, FPR, and PR-AUC."""
    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_pred, dtype=bool)
    if len(yt) != len(yp):
        raise ValueError(f"Length mismatch: {len(yt)} != {len(yp)}")
    if len(yt) == 0:
        raise ValueError("Cannot compute anomaly classification metrics on empty arrays.")

    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    tn = int(np.sum((~yt) & (~yp)))
    fn = int(np.sum(yt & (~yp)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision is not None and recall is not None and (precision + recall) > 0.0)
        else None
    )
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else None

    pr_auc: float | None = None
    if continuous_scores is not None:
        scores = np.asarray(continuous_scores, dtype=np.float64)
        if np.unique(yt).size == 2 and np.isfinite(scores).all():
            pr_auc = float(average_precision_score(yt.astype(int), scores))

    total = len(yt)
    anomaly_count = int(yt.sum())
    alert_count = int(yp.sum())

    return {
        "total_observations": int(total),
        "anomaly_count": anomaly_count,
        "anomaly_prevalence_pct": round(float(anomaly_count / total * 100.0), 4),
        "alert_count": alert_count,
        "alert_rate_pct": round(float(alert_count / total * 100.0), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "f1_score": round(f1, 4) if f1 is not None else None,
        "false_positive_rate": round(fpr, 6) if fpr is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
    }


def compute_false_alarm_reduction_pct(fp_baseline: int, fp_optimized: int) -> float | None:
    """Compute false positive reduction percentage; returns None if baseline FP == 0."""
    if fp_baseline <= 0:
        return None
    return round(float(((fp_baseline - fp_optimized) / fp_baseline) * 100.0), 4)


def compute_recall_difference_pp(
    recall_baseline: float | None,
    recall_optimized: float | None,
) -> float | None:
    """Compute recall change in percentage points: (optimized - baseline) * 100."""
    if recall_baseline is None or recall_optimized is None:
        return None
    return round(float((recall_optimized - recall_baseline) * 100.0), 4)


def compute_anomaly_meter_wise_metrics(
    benchmark_df: pd.DataFrame,
    baseline_alerts: np.ndarray,
    optimized_alerts: np.ndarray,
    if_scores: np.ndarray,
) -> pd.DataFrame:
    """Compute baseline vs optimized anomaly metrics independently per meter."""
    rows: list[dict[str, Any]] = []
    y_true_all = benchmark_df["is_injected_anomaly"].to_numpy(dtype=bool)
    meters = benchmark_df["meter_id"].astype(str)

    for meter in sorted(meters.unique().tolist()):
        mask = (meters == meter).to_numpy()
        yt = y_true_all[mask]
        b_m = compute_anomaly_classification_metrics(yt, baseline_alerts[mask], if_scores[mask])
        o_m = compute_anomaly_classification_metrics(yt, optimized_alerts[mask], if_scores[mask])
        far_pct = compute_false_alarm_reduction_pct(b_m["fp"], o_m["fp"])
        rec_diff_pp = compute_recall_difference_pp(b_m["recall"], o_m["recall"])

        rows.append(
            {
                "meter_id": meter,
                "total_observations": b_m["total_observations"],
                "injected_anomalies": b_m["anomaly_count"],
                "baseline_alerts": b_m["alert_count"],
                "baseline_tp": b_m["tp"],
                "baseline_fp": b_m["fp"],
                "baseline_precision": b_m["precision"],
                "baseline_recall": b_m["recall"],
                "baseline_f1": b_m["f1_score"],
                "optimized_alerts": o_m["alert_count"],
                "optimized_tp": o_m["tp"],
                "optimized_fp": o_m["fp"],
                "optimized_precision": o_m["precision"],
                "optimized_recall": o_m["recall"],
                "optimized_f1": o_m["f1_score"],
                "pr_auc": o_m["pr_auc"],
                "false_alarm_reduction_pct": far_pct,
                "recall_diff_pp": rec_diff_pp,
            }
        )
    return pd.DataFrame(rows)
