"""Module 5 (Part A): Residual Validation, Robust Statistics & Isolation Forest.

Implements the core anomaly detection pipeline using out-of-sample forecasting
residuals (`actual_load_kw - predicted_load_kw`):
1. Validates `validation_predictions.csv` and `forecast_predictions.csv`.
2. Splits chronologically using right-endpoint consumption periods:
   - Jan–Mar 2014: Detector fitting (32,025 rows)
   - Apr–Jun 2014: Threshold calibration (32,760 rows)
   - Jul–Dec 2014: Final evaluation & monitoring (65,865 rows)
3. Computes per-meter Median and Median Absolute Deviation (MAD) strictly on
   detector-fitting data, with a learned positive scale floor for zero-MAD cases.
4. Builds 6 interpretable, bounded-denominator anomaly features.
5. Fits scikit-learn `IsolationForest` on unmodified fitting data, computes
   `-score_samples()` scores (higher = more anomalous), and flags candidate alerts
   at the fitting-period 97th percentile.
6. Runs frozen detection on unmodified original July–December 2014 data and
   produces unverified statistical alerts for human review.

Leakage Disclosure:
    Module 4 selected the XGBoost forecasting model using Jan–Jun 2014 validation
    MAE. Therefore, Jan–Jun 2014 forecasting residuals are not fully independent
    of forecasting model selection, whereas Jul–Dec 2014 residuals remain strictly
    held-out from both forecasting and anomaly calibration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


DEFAULT_VAL_PREDICTIONS_PATH = Path("results/validation_predictions.csv")
DEFAULT_TEST_PREDICTIONS_PATH = Path("results/forecast_predictions.csv")
DEFAULT_IF_MODEL_PATH = Path("models/isolation_forest.joblib")
DEFAULT_ANOMALY_METADATA_PATH = Path("models/anomaly_metadata.json")
DEFAULT_ALERTS_CSV_PATH = Path("results/anomaly_alerts.csv")

# Consumption-period boundaries (on timestamp - 1h).
DETECTOR_FIT_START = pd.Timestamp("2014-01-01 00:00:00")
CALIBRATION_START = pd.Timestamp("2014-04-01 00:00:00")
FINAL_EVAL_START = pd.Timestamp("2014-07-01 00:00:00")
FINAL_EVAL_END_EXCLUSIVE = pd.Timestamp("2015-01-01 00:00:00")

# Normalized MAD constant for Gaussian consistency: 1 / Phi^-1(0.75) ≈ 1.4826.
MAD_TO_STD_FACTOR = 1.4826
MODIFIED_Z_FACTOR = 0.67448975

ANOMALY_FEATURE_ORDER: tuple[str, ...] = (
    "residual_kw",
    "abs_residual_kw",
    "robust_z_score",
    "abs_robust_z_score",
    "relative_abs_residual_to_pred",
    "predicted_load_ratio",
)


@dataclass(frozen=True)
class MeterResidualStats:
    """Per-meter robust normalization parameters learned strictly on fitting data."""

    meter_id: str
    fit_count: int
    median_residual_kw: float
    mad_kw: float
    effective_scale_kw: float
    median_predicted_load_kw: float
    pred_denominator_floor_kw: float


@dataclass(frozen=True)
class IsolationForestConfig:
    """Configuration for Isolation Forest baseline anomaly detector."""

    config_name: str = "if_base_200_256_p97"
    n_estimators: int = 200
    max_samples: int | str = 256
    contamination: str | float = "auto"
    score_quantile: float = 0.97
    random_state: int = 42
    n_jobs: int = 4


def validate_residuals_dataframe(df: pd.DataFrame, source_label: str = "<df>") -> pd.DataFrame:
    """Validate prediction/residual DataFrame schema, finiteness, keys, and math."""
    required_cols = (
        "timestamp",
        "meter_id",
        "split",
        "actual_load_kw",
        "predicted_load_kw",
        "residual_kw",
        "absolute_error_kw",
    )
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{source_label} missing required columns: {missing}")

    if df.empty:
        raise ValueError(f"{source_label} is empty.")

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    if work["timestamp"].isna().any():
        raise ValueError(f"{source_label} contains invalid/NaT timestamps.")

    if work["meter_id"].isna().any():
        raise ValueError(f"{source_label} contains missing meter_id values.")
    work["meter_id"] = work["meter_id"].astype(str)
    work["split"] = work["split"].astype(str)

    for num_col in ("actual_load_kw", "predicted_load_kw", "residual_kw", "absolute_error_kw"):
        if not pd.api.types.is_numeric_dtype(work[num_col]):
            raise ValueError(f"{source_label} column '{num_col}' must be numeric.")
        vals = work[num_col].to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError(f"{source_label} column '{num_col}' contains NaN or non-finite values.")
        work[num_col] = work[num_col].astype(np.float32)

    if work.duplicated(subset=["timestamp", "meter_id"]).any():
        raise ValueError(f"{source_label} violates unique (timestamp, meter_id) composite key.")

    expected_res = work["actual_load_kw"].to_numpy(dtype=np.float64) - work["predicted_load_kw"].to_numpy(dtype=np.float64)
    observed_res = work["residual_kw"].to_numpy(dtype=np.float64)
    max_res_diff = float(np.max(np.abs(expected_res - observed_res)))
    if max_res_diff > 1e-2:
        raise ValueError(
            f"{source_label} residual_kw inconsistent with actual - predicted (max diff={max_res_diff})."
        )

    return work.sort_values(["meter_id", "timestamp"], kind="mergesort").reset_index(drop=True)


def load_and_validate_residuals(
    val_csv_path: str | Path = DEFAULT_VAL_PREDICTIONS_PATH,
    test_csv_path: str | Path = DEFAULT_TEST_PREDICTIONS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate Module 4 validation and test residual CSV files."""
    val_p = Path(val_csv_path)
    test_p = Path(test_csv_path)
    if not val_p.exists():
        raise FileNotFoundError(f"Validation predictions CSV not found at '{val_p}'.")
    if not test_p.exists():
        raise FileNotFoundError(f"Test forecast predictions CSV not found at '{test_p}'.")

    val_df = validate_residuals_dataframe(pd.read_csv(val_p), source_label=str(val_p))
    test_df = validate_residuals_dataframe(pd.read_csv(test_p), source_label=str(test_p))
    return val_df, test_df


def split_detector_periods(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split residuals chronologically into fitting, calibration, and final evaluation.

    Uses right-endpoint convention (`consumption_ts = timestamp - 1h`):
    - Jan–Mar 2014: detector fitting
    - Apr–Jun 2014: threshold calibration
    - Jul–Dec 2014: final evaluation
    """
    val_cts = val_df["timestamp"] - pd.Timedelta(hours=1)
    fit_mask = (val_cts >= DETECTOR_FIT_START) & (val_cts < CALIBRATION_START)
    cal_mask = (val_cts >= CALIBRATION_START) & (val_cts < FINAL_EVAL_START)

    fit_df = val_df.loc[fit_mask].reset_index(drop=True)
    cal_df = val_df.loc[cal_mask].reset_index(drop=True)

    test_cts = test_df["timestamp"] - pd.Timedelta(hours=1)
    eval_mask = (test_cts >= FINAL_EVAL_START) & (test_cts < FINAL_EVAL_END_EXCLUSIVE)
    eval_df = test_df.loc[eval_mask].reset_index(drop=True)

    if fit_df.empty or cal_df.empty or eval_df.empty:
        raise ValueError(
            "One or more chronological anomaly periods are empty: "
            f"fit={len(fit_df)}, cal={len(cal_df)}, eval={len(eval_df)}."
        )

    return fit_df, cal_df, eval_df


def fit_meter_residual_statistics(
    fit_df: pd.DataFrame,
    residual_col: str = "residual_kw",
) -> tuple[dict[str, MeterResidualStats], float]:
    """Learn per-meter median residual, MAD, and scale floor strictly on fitting data."""
    if fit_df.empty:
        raise ValueError("Cannot fit meter residual statistics on empty DataFrame.")

    raw_stats: list[tuple[str, int, float, float, float]] = []
    positive_mads: list[float] = []
    positive_preds: list[float] = []

    for meter in sorted(fit_df["meter_id"].astype(str).unique().tolist()):
        sub = fit_df[fit_df["meter_id"].astype(str) == meter]
        res = sub[residual_col].to_numpy(dtype=np.float64)
        preds = sub["predicted_load_kw"].to_numpy(dtype=np.float64)

        med_r = float(np.median(res))
        mad_r = float(np.median(np.abs(res - med_r)))
        med_pred = float(np.median(preds))

        raw_stats.append((meter, len(sub), med_r, mad_r, med_pred))
        if mad_r > 0.0:
            positive_mads.append(mad_r)
        if med_pred > 0.0:
            positive_preds.append(med_pred)

    # Learn positive MAD floor from fitting distribution; fallback 1e-4 if all MADs == 0.
    learned_mad_floor = (
        max(1e-4, 0.05 * min(positive_mads)) if positive_mads else 1e-4
    )
    learned_pred_floor = (
        max(1e-2, 0.10 * min(positive_preds)) if positive_preds else 1.0
    )

    stats_map: dict[str, MeterResidualStats] = {}
    for meter, n_obs, med_r, mad_r, med_pred in raw_stats:
        eff_mad = max(mad_r, learned_mad_floor)
        eff_scale = MAD_TO_STD_FACTOR * eff_mad
        pred_floor = max(learned_pred_floor, 0.10 * max(med_pred, 0.0))

        stats_map[meter] = MeterResidualStats(
            meter_id=meter,
            fit_count=int(n_obs),
            median_residual_kw=round(med_r, 6),
            mad_kw=round(mad_r, 6),
            effective_scale_kw=round(eff_scale, 6),
            median_predicted_load_kw=round(med_pred, 6),
            pred_denominator_floor_kw=round(pred_floor, 6),
        )

    return stats_map, round(learned_mad_floor, 6)


def build_anomaly_features(
    df: pd.DataFrame,
    meter_stats: dict[str, MeterResidualStats],
    residual_col: str = "residual_kw",
) -> pd.DataFrame:
    """Compute bounded, interpretable anomaly features using fitted meter stats only."""
    meters = df["meter_id"].astype(str)
    unknown = set(meters.unique()) - set(meter_stats.keys())
    if unknown:
        raise ValueError(f"Missing fitted statistics for meters: {sorted(unknown)}")

    med_r = meters.map({m: s.median_residual_kw for m, s in meter_stats.items()}).to_numpy(dtype=np.float64)
    eff_scale = meters.map({m: s.effective_scale_kw for m, s in meter_stats.items()}).to_numpy(dtype=np.float64)
    med_pred = meters.map({m: s.median_predicted_load_kw for m, s in meter_stats.items()}).to_numpy(dtype=np.float64)
    pred_floor = meters.map({m: s.pred_denominator_floor_kw for m, s in meter_stats.items()}).to_numpy(dtype=np.float64)

    res = df[residual_col].to_numpy(dtype=np.float64)
    pred = df["predicted_load_kw"].to_numpy(dtype=np.float64)

    abs_res = np.abs(res)
    # Modified Z-score: (r - median_r) / (1.4826 * max(MAD, scale_floor))
    robust_z = (res - med_r) / eff_scale
    abs_robust_z = np.abs(robust_z)

    # Bounded relative residual using predicted load (never actual load) + floor.
    rel_abs_res = abs_res / np.maximum(pred, pred_floor)
    pred_ratio = pred / np.maximum(med_pred, pred_floor)

    feat_df = pd.DataFrame(
        {
            "residual_kw": res.astype(np.float32),
            "abs_residual_kw": abs_res.astype(np.float32),
            "robust_z_score": robust_z.astype(np.float32),
            "abs_robust_z_score": abs_robust_z.astype(np.float32),
            "relative_abs_residual_to_pred": rel_abs_res.astype(np.float32),
            "predicted_load_ratio": pred_ratio.astype(np.float32),
        },
        index=df.index,
    )
    return feat_df[list(ANOMALY_FEATURE_ORDER)]


def fit_isolation_forest(
    X_fit: pd.DataFrame,
    config: IsolationForestConfig = IsolationForestConfig(),
) -> tuple[IsolationForest, float, np.ndarray]:
    """Fit Isolation Forest on unmodified fitting features and derive score threshold."""
    X_ordered = X_fit[list(ANOMALY_FEATURE_ORDER)].astype(np.float32)

    model = IsolationForest(
        n_estimators=config.n_estimators,
        max_samples=config.max_samples,
        contamination=config.contamination,
        random_state=config.random_state,
        n_jobs=config.n_jobs,
    )
    model.fit(X_ordered)

    fit_scores = score_isolation_forest(model, X_ordered)
    threshold = float(np.quantile(fit_scores, config.score_quantile))
    return model, threshold, fit_scores


def score_isolation_forest(
    model: IsolationForest,
    X: pd.DataFrame,
) -> np.ndarray:
    """Compute continuous anomaly score `-score_samples()` (higher = more anomalous)."""
    X_ordered = X[list(ANOMALY_FEATURE_ORDER)].astype(np.float32)
    return (-model.score_samples(X_ordered)).astype(np.float64)


def apply_two_stage_detector(
    if_scores: np.ndarray,
    abs_robust_z: np.ndarray,
    if_threshold: float,
    z_threshold: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate Stage-1 candidate alerts and Stage-2 statistically validated alerts.

    Stage 2 is always a strict subset of Stage 1 (`validated <= candidate`).
    If `z_threshold` is None, validated alerts equal candidate alerts.
    """
    candidate = np.asarray(if_scores, dtype=np.float64) >= float(if_threshold)
    if z_threshold is None:
        validated = candidate.copy()
    else:
        validated = candidate & (np.asarray(abs_robust_z, dtype=np.float64) >= float(z_threshold))
    return candidate.astype(bool), validated.astype(bool)


def classify_unverified_alert_metadata(
    residual_kw: float,
    robust_z_score: float,
    if_score: float,
    candidate_alert: bool,
    validated_alert: bool,
) -> tuple[str, str]:
    """Assign severity and unverified review guidance without claiming confirmed theft/faults."""
    if not candidate_alert:
        return "none", "No statistical anomaly flagged."

    abs_z = abs(robust_z_score)
    direction = "positive load spike" if residual_kw >= 0 else "negative load drop"

    if validated_alert:
        if abs_z >= 5.0:
            severity = "high"
        elif abs_z >= 3.5:
            severity = "medium"
        else:
            severity = "low"
        reason = (
            f"Unverified statistical alert ({direction}): flagged by Isolation Forest "
            f"(score={if_score:.4f}) and validated by |robust_z|={abs_z:.2f}. "
            "Requires human/meter verification."
        )
    else:
        severity = "candidate_only"
        reason = (
            f"Unverified Stage-1 candidate ({direction}): Isolation Forest score={if_score:.4f}, "
            f"filtered by Stage-2 robust Z-score check (|robust_z|={abs_z:.2f})."
        )
    return severity, reason


def generate_unverified_monitoring_alerts(
    eval_original_df: pd.DataFrame,
    meter_stats: dict[str, MeterResidualStats],
    if_model: IsolationForest,
    if_threshold: float,
    z_threshold: float | None,
) -> pd.DataFrame:
    """Run frozen two-stage detector on unmodified Jul–Dec 2014 observations."""
    work = eval_original_df.copy()
    features = build_anomaly_features(work, meter_stats, residual_col="residual_kw")
    if_scores = score_isolation_forest(if_model, features)
    robust_z = features["robust_z_score"].to_numpy(dtype=np.float64)
    abs_robust_z = features["abs_robust_z_score"].to_numpy(dtype=np.float64)

    candidate, validated = apply_two_stage_detector(
        if_scores=if_scores,
        abs_robust_z=abs_robust_z,
        if_threshold=if_threshold,
        z_threshold=z_threshold,
    )

    severities: list[str] = []
    reasons: list[str] = []
    res_arr = work["residual_kw"].to_numpy(dtype=np.float64)
    for r, rz, ifs, cand, val in zip(res_arr, robust_z, if_scores, candidate, validated):
        sev, rsn = classify_unverified_alert_metadata(
            residual_kw=float(r),
            robust_z_score=float(rz),
            if_score=float(ifs),
            candidate_alert=bool(cand),
            validated_alert=bool(val),
        )
        severities.append(sev)
        reasons.append(rsn)

    out = pd.DataFrame(
        {
            "timestamp": work["timestamp"].to_numpy(),
            "meter_id": work["meter_id"].astype(str).to_numpy(),
            "observed_load_kw": work["actual_load_kw"].to_numpy(dtype=np.float32),
            "predicted_load_kw": work["predicted_load_kw"].to_numpy(dtype=np.float32),
            "residual_kw": work["residual_kw"].to_numpy(dtype=np.float32),
            "robust_z_score": features["robust_z_score"].to_numpy(dtype=np.float32),
            "isolation_forest_score": np.round(if_scores, 6).astype(np.float32),
            "candidate_alert": candidate,
            "validated_alert": validated,
            "severity": severities,
            "suggested_review_reason": reasons,
        }
    )
    return out.sort_values(["meter_id", "timestamp"], kind="mergesort").reset_index(drop=True)


def save_isolation_forest_artifact(model: IsolationForest, path: str | Path) -> None:
    """Persist trained IsolationForest model locally via joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path, compress=3)


def verify_isolation_forest_reload(
    model_path: str | Path,
    X_sample: pd.DataFrame,
    expected_scores: np.ndarray,
) -> dict[str, Any]:
    """Reload trusted local joblib IsolationForest and verify exact score parity."""
    reloaded: IsolationForest = joblib.load(model_path)
    reloaded_scores = score_isolation_forest(reloaded, X_sample)
    max_diff = float(np.max(np.abs(reloaded_scores - expected_scores)))
    if max_diff > 1e-9:
        raise RuntimeError(f"Reloaded IsolationForest score mismatch: max_diff={max_diff}")
    return {
        "reload_verified": True,
        "loaded_n_estimators": int(reloaded.n_estimators),
        "max_abs_score_diff": max_diff,
    }


def meter_stats_to_dict(meter_stats: dict[str, MeterResidualStats]) -> dict[str, dict[str, Any]]:
    """Convert MeterResidualStats mapping into JSON-serializable dictionary."""
    return {meter: asdict(stats) for meter, stats in sorted(meter_stats.items())}
