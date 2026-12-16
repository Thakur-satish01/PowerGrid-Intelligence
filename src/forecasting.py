"""Module 4 (Part C): XGBoost Load Forecasting, Controlled Tuning & Evaluation.

Implements one-hour-ahead rolling load forecasting on `data/processed/features.csv`:
1. Loads the engineered dataset with strict dtype & boolean parsing and enforces
   Module 3's explicit `MODEL_FEATURE_ALLOWLIST`.
2. Evaluates deterministic baselines (`lag_1h`, `lag_24h` + fallback, `lag_168h`
   + fallback) on identical validation and held-out test observation sets.
3. Runs a controlled, reproducible set of 8 XGBRegressor configurations (including
   the required initial config and a log1p-target comparison) using training
   data only and validation early stopping.
4. Selects the best model strictly by validation MAE, freezes it, and evaluates
   once on the held-out test set (Jul–Dec 2014).
5. Saves validation and test prediction residuals separately for Module 5 anomaly
   detection, generates 7 diagnostic charts in `results/forecasting/`, persists
   `models/xgboost_forecast.json` + `models/forecast_metadata.json`, and verifies
   exact reload prediction consistency.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform
import time
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb

from src.baseline import evaluate_baselines, postprocess_nonnegative
from src.evaluation import (
    compute_error_reduction_pct,
    compute_meter_wise_metrics,
    compute_regression_metrics,
)
from src.feature_engineering import (
    DEFAULT_FEATURES_OUTPUT_PATH,
    DEFAULT_FE_REPORT_PATH,
    MODEL_FEATURE_ALLOWLIST,
    parse_strict_bool_series,
    validate_feature_allowlist,
)


DEFAULT_MODEL_PATH = Path("models/xgboost_forecast.json")
DEFAULT_METADATA_PATH = Path("models/forecast_metadata.json")
DEFAULT_BASELINE_METRICS_PATH = Path("results/baseline_metrics.json")
DEFAULT_FORECAST_METRICS_PATH = Path("results/forecast_metrics.json")
DEFAULT_VAL_PREDICTIONS_PATH = Path("results/validation_predictions.csv")
DEFAULT_TEST_PREDICTIONS_PATH = Path("results/forecast_predictions.csv")
DEFAULT_EXPERIMENTS_CSV_PATH = Path("results/forecast_experiments.csv")
DEFAULT_METER_METRICS_CSV_PATH = Path("results/meter_wise_forecast_metrics.csv")
DEFAULT_FORECASTING_PLOT_DIR = Path("results/forecasting")

# Predefined representative meters spanning low, medium, and high load regimes
# chosen from Train EDA (never selected using test-period errors).
REPRESENTATIVE_TEST_METERS: tuple[str, ...] = ("MT_001", "MT_004", "MT_008")
RANDOM_SEED = 42


@dataclass(frozen=True)
class XGBoostExperimentConfig:
    """Controlled hyperparameter configuration for Module 4 experiments."""

    config_name: str
    max_depth: int
    learning_rate: float
    subsample: float
    colsample_bytree: float
    min_child_weight: float
    reg_alpha: float
    reg_lambda: float
    target_transform: str = "none"  # "none" or "log1p"
    n_estimators: int = 1000
    early_stopping_rounds: int = 30
    eval_metric: str = "mae"
    tree_method: str = "hist"
    random_state: int = RANDOM_SEED
    n_jobs: int = 4


def get_controlled_experiment_configs() -> list[XGBoostExperimentConfig]:
    """Return 8 predetermined configurations starting with the baseline XGBoost spec."""
    return [
        XGBoostExperimentConfig(
            config_name="cfg_01_initial_d6",
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=1.0,
            reg_alpha=0.1,
            reg_lambda=1.0,
            target_transform="none",
        ),
        XGBoostExperimentConfig(
            config_name="cfg_02_shallow_d4",
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=5.0,
            reg_alpha=0.1,
            reg_lambda=1.0,
            target_transform="none",
        ),
        XGBoostExperimentConfig(
            config_name="cfg_03_deep_d8_reg",
            max_depth=8,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.75,
            min_child_weight=10.0,
            reg_alpha=0.5,
            reg_lambda=2.0,
            target_transform="none",
        ),
        XGBoostExperimentConfig(
            config_name="cfg_04_slow_d6",
            max_depth=6,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.8,
            min_child_weight=5.0,
            reg_alpha=0.5,
            reg_lambda=2.0,
            target_transform="none",
        ),
        XGBoostExperimentConfig(
            config_name="cfg_05_fast_d6",
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=3.0,
            reg_alpha=0.1,
            reg_lambda=1.0,
            target_transform="none",
        ),
        XGBoostExperimentConfig(
            config_name="cfg_06_heavy_reg_d8",
            max_depth=8,
            learning_rate=0.05,
            subsample=0.75,
            colsample_bytree=0.7,
            min_child_weight=15.0,
            reg_alpha=1.0,
            reg_lambda=5.0,
            target_transform="none",
        ),
        XGBoostExperimentConfig(
            config_name="cfg_07_balanced_d7",
            max_depth=7,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=8.0,
            reg_alpha=0.2,
            reg_lambda=1.5,
            target_transform="none",
        ),
        XGBoostExperimentConfig(
            config_name="cfg_08_log1p_d6",
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5.0,
            reg_alpha=0.1,
            reg_lambda=1.0,
            target_transform="log1p",
        ),
    ]


def load_features_dataset(csv_path: str | Path = DEFAULT_FEATURES_OUTPUT_PATH) -> pd.DataFrame:
    """Load `features.csv` efficiently with explicit dtypes and strict boolean parsing."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Engineered feature CSV not found at '{path}'. "
            "Run Module 3 (`python -m src.feature_engineering`) first."
        )

    features = validate_feature_allowlist(MODEL_FEATURE_ALLOWLIST)
    int_features = {
        "meter_code": "int16",
        "hour": "int8",
        "day_of_week": "int8",
        "day_of_month": "int8",
        "day_of_year": "int16",
        "month": "int8",
        "quarter": "int8",
        "is_weekend": "int8",
    }
    dtype_map: dict[str, str] = {
        "timestamp": "string",
        "meter_id": "string",
        "load_kw": "float32",
        "valid_readings": "int8",
        "is_active": "string",
        "is_dst_affected": "string",
        "is_valid_target": "string",
        "split": "string",
        "is_model_eligible": "string",
    }
    for feat in features:
        dtype_map[feat] = int_features.get(feat, "float32")

    df = pd.read_csv(path, dtype=dtype_map, keep_default_na=True)
    if df.empty:
        raise ValueError(f"Features CSV '{path}' is empty.")

    required_cols = [
        "timestamp",
        "meter_id",
        "load_kw",
        "valid_readings",
        "is_active",
        "is_dst_affected",
        "is_valid_target",
        "split",
        "is_model_eligible",
        *features,
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Features CSV missing required columns: {missing_cols}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if df["timestamp"].isna().any():
        raise ValueError("Invalid timestamps found in features CSV.")

    for bool_col in ("is_active", "is_dst_affected", "is_valid_target", "is_model_eligible"):
        df[bool_col] = parse_strict_bool_series(df[bool_col], bool_col)

    df["meter_id"] = df["meter_id"].astype("category")
    df["split"] = df["split"].astype("category")
    return df


def prepare_forecast_splits(
    df: pd.DataFrame,
    feature_allowlist: Sequence[str] = MODEL_FEATURE_ALLOWLIST,
) -> dict[str, Any]:
    """Extract leakage-free X/y splits and metadata DataFrames for train/val/test."""
    features = validate_feature_allowlist(feature_allowlist)

    eligible_mask = df["is_model_eligible"] & df["is_valid_target"] & df["load_kw"].notna()
    eligible_df = df.loc[eligible_mask].copy()
    if eligible_df.empty:
        raise ValueError("No eligible observations found for forecasting.")

    # Preserve chronological order within each meter and overall.
    eligible_df = eligible_df.sort_values(
        ["meter_id", "timestamp"], kind="mergesort"
    ).reset_index(drop=True)

    prepared: dict[str, Any] = {"features": features}
    for split_name in ("train", "validation", "test"):
        sub = eligible_df[eligible_df["split"].astype(str) == split_name].reset_index(drop=True)
        if sub.empty:
            raise ValueError(f"Split '{split_name}' has 0 eligible observations.")

        X = sub[features].astype(np.float32)
        y = sub["load_kw"].to_numpy(dtype=np.float32)
        meta = sub[["timestamp", "meter_id", "split", "lag_1h", "lag_24h", "lag_168h"]].copy()
        prepared[split_name] = {"X": X, "y": y, "meta": meta}

    return prepared


def _transform_target(y: np.ndarray, target_transform: str) -> np.ndarray:
    """Transform target values before training (identity or log1p)."""
    if target_transform == "none":
        return y
    if target_transform == "log1p":
        return np.log1p(np.maximum(y, np.float32(0.0))).astype(np.float32)
    raise ValueError(f"Unsupported target_transform: '{target_transform}'")


def _invert_predictions(raw_preds: np.ndarray, target_transform: str) -> np.ndarray:
    """Invert target transform back to kW and enforce nonnegativity."""
    if target_transform == "none":
        return postprocess_nonnegative(raw_preds)
    if target_transform == "log1p":
        # Clip log-space predictions defensively before expm1 to avoid float overflow.
        safe_log = np.clip(raw_preds, a_min=-1.0, a_max=20.0)
        return postprocess_nonnegative(np.expm1(safe_log))
    raise ValueError(f"Unsupported target_transform: '{target_transform}'")


def train_single_xgboost(
    config: XGBoostExperimentConfig,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> tuple[xgb.XGBRegressor, dict[str, Any], np.ndarray, dict[str, list[float]]]:
    """Train one XGBRegressor on train split using validation data for early stopping."""
    y_train_fit = _transform_target(y_train, config.target_transform)
    y_val_fit = _transform_target(y_val, config.target_transform)

    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        learning_rate=config.learning_rate,
        subsample=config.subsample,
        colsample_bytree=config.colsample_bytree,
        min_child_weight=config.min_child_weight,
        reg_alpha=config.reg_alpha,
        reg_lambda=config.reg_lambda,
        tree_method=config.tree_method,
        eval_metric=config.eval_metric,
        early_stopping_rounds=config.early_stopping_rounds,
        random_state=config.random_state,
        n_jobs=config.n_jobs,
    )

    t0 = time.perf_counter()
    model.fit(
        X_train,
        y_train_fit,
        eval_set=[(X_train, y_train_fit), (X_val, y_val_fit)],
        verbose=False,
    )
    train_seconds = round(time.perf_counter() - t0, 4)

    val_preds = _invert_predictions(model.predict(X_val), config.target_transform)
    val_metrics = compute_regression_metrics(y_val, val_preds)

    evals = model.evals_result()
    learning_curves = {
        "train_mae": [float(v) for v in evals["validation_0"][config.eval_metric]],
        "val_mae": [float(v) for v in evals["validation_1"][config.eval_metric]],
    }

    exp_row = {
        "config_name": config.config_name,
        "max_depth": config.max_depth,
        "learning_rate": config.learning_rate,
        "subsample": config.subsample,
        "colsample_bytree": config.colsample_bytree,
        "min_child_weight": config.min_child_weight,
        "reg_alpha": config.reg_alpha,
        "reg_lambda": config.reg_lambda,
        "target_transform": config.target_transform,
        "best_iteration": int(model.best_iteration),
        "train_time_seconds": train_seconds,
        "val_mae_kw": val_metrics["mae_kw"],
        "val_rmse_kw": val_metrics["rmse_kw"],
        "val_mape_pct": val_metrics["mape_pct"],
        "val_wape_pct": val_metrics["wape_pct"],
        "val_r2": val_metrics["r2"],
        "val_mean_signed_error_kw": val_metrics["mean_signed_error_kw"],
        "val_zero_load_mae_kw": val_metrics["zero_load_mae_kw"],
    }
    return model, exp_row, val_preds, learning_curves


def build_predictions_frame(
    meta: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    """Create standardized prediction & residual table for evaluation and Module 5."""
    actual = np.asarray(y_true, dtype=np.float32)
    predicted = postprocess_nonnegative(y_pred)
    residual = (actual - predicted).astype(np.float32)
    abs_error = np.abs(residual).astype(np.float32)

    out = pd.DataFrame(
        {
            "timestamp": meta["timestamp"].to_numpy(),
            "meter_id": meta["meter_id"].astype(str).to_numpy(),
            "split": meta["split"].astype(str).to_numpy(),
            "actual_load_kw": actual,
            "predicted_load_kw": predicted,
            "residual_kw": residual,
            "absolute_error_kw": abs_error,
        }
    )
    return out.sort_values(["meter_id", "timestamp"], kind="mergesort").reset_index(drop=True)


def verify_saved_model_reload(
    model_path: str | Path,
    X_sample: pd.DataFrame,
    expected_predictions: np.ndarray,
    target_transform: str,
    expected_features: Sequence[str],
    expected_best_iteration: int,
) -> dict[str, Any]:
    """Reload JSON model and verify identical feature order, best_iteration, and outputs."""
    reloaded = xgb.XGBRegressor()
    reloaded.load_model(model_path)

    loaded_features = list(getattr(reloaded, "feature_names_in_", []))
    if loaded_features != list(expected_features):
        raise RuntimeError(
            "Reloaded model feature order mismatch: "
            f"{loaded_features} != {list(expected_features)}"
        )

    loaded_best_iter = int(getattr(reloaded, "best_iteration", -1))
    if loaded_best_iter != expected_best_iteration:
        raise RuntimeError(
            f"Reloaded best_iteration mismatch: {loaded_best_iter} != {expected_best_iteration}"
        )

    reloaded_preds = _invert_predictions(reloaded.predict(X_sample), target_transform)
    max_abs_diff = float(np.max(np.abs(reloaded_preds - expected_predictions)))
    if max_abs_diff > 1e-4:
        raise RuntimeError(
            f"Reloaded prediction drift exceeds tolerance: max_abs_diff={max_abs_diff}"
        )

    return {
        "reload_verified": True,
        "loaded_feature_count": len(loaded_features),
        "loaded_best_iteration": loaded_best_iter,
        "max_abs_prediction_diff_kw": max_abs_diff,
    }


def _generate_forecasting_charts(
    plot_dir: Path,
    test_baseline_metrics: dict[str, Any],
    test_xgb_metrics: dict[str, Any],
    test_preds_df: pd.DataFrame,
    test_meta_with_lags: pd.DataFrame,
    meter_metrics_df: pd.DataFrame,
    learning_curves: dict[str, list[float]],
    best_iteration: int,
    best_config: XGBoostExperimentConfig,
    feature_importance_gain: dict[str, float],
) -> list[str]:
    """Generate and save all 7 Module 4 diagnostic plots to `results/forecasting/`."""
    plot_dir.mkdir(parents=True, exist_ok=True)

    # 1. Baseline vs XGBoost Test Performance
    models = ["Persistence\n(lag_1h)", "Daily Seasonal\n(lag_24h*)", "Weekly Seasonal\n(lag_168h*)", f"XGBoost\n({best_config.config_name})"]
    fair = test_baseline_metrics["fair_comparison_all_eligible"]
    maes = [
        fair["persistence_lag_1h"]["mae_kw"],
        fair["daily_seasonal_lag_24h"]["mae_kw"],
        fair["weekly_seasonal_lag_168h"]["mae_kw"],
        test_xgb_metrics["mae_kw"],
    ]
    wapes = [
        fair["persistence_lag_1h"]["wape_pct"],
        fair["daily_seasonal_lag_24h"]["wape_pct"],
        fair["weekly_seasonal_lag_168h"]["wape_pct"],
        test_xgb_metrics["wape_pct"],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#8d99ae", "#457b9d", "#2a9d8f", "#e76f51"]
    b1 = ax1.bar(models, maes, color=colors)
    ax1.bar_label(b1, fmt="%.2f", padding=3)
    ax1.set_title(f"Held-Out Test MAE (Jul–Dec 2014, n={test_xgb_metrics['total_observations']:,})")
    ax1.set_ylabel("MAE (kW)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)

    b2 = ax2.bar(models, wapes, color=colors)
    ax2.bar_label(b2, fmt="%.2f%%", padding=3)
    ax2.set_title("Held-Out Test WAPE (Jul–Dec 2014)")
    ax2.set_ylabel("WAPE (%)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.suptitle("Module 4: Baselines vs. Selected XGBoost (*with lag_1h fallback)", fontsize=12)
    fig.tight_layout()
    fig.savefig(plot_dir / "01_baseline_vs_xgboost_test.png", dpi=150)
    plt.close(fig)

    # 2. Actual vs Predicted Load for Representative Test Period (predefined meters)
    win_start = pd.Timestamp("2014-10-01 00:00:00")
    win_end = pd.Timestamp("2014-10-15 00:00:00")
    win = test_preds_df[(test_preds_df["timestamp"] >= win_start) & (test_preds_df["timestamp"] < win_end)]
    if win.empty:
        t0 = test_preds_df["timestamp"].min()
        win = test_preds_df[test_preds_df["timestamp"] < t0 + pd.Timedelta(days=14)]

    available_meters = set(test_preds_df["meter_id"].unique())
    rep_meters = [m for m in REPRESENTATIVE_TEST_METERS if m in available_meters]
    if not rep_meters:
        rep_meters = sorted(available_meters)[:3]

    fig, axes = plt.subplots(len(rep_meters), 1, figsize=(13, 3.3 * len(rep_meters)), sharex=True)
    if len(rep_meters) == 1:
        axes = [axes]
    for ax, meter in zip(axes, rep_meters):
        sub = win[win["meter_id"] == meter].sort_values("timestamp")
        ax.plot(sub["timestamp"], sub["actual_load_kw"], label="Actual (kW)", color="#1d3557", linewidth=1.4)
        ax.plot(sub["timestamp"], sub["predicted_load_kw"], label="XGBoost Predicted (kW)", color="#e76f51", linestyle="--", linewidth=1.2)
        ax.set_ylabel("Load (kW)")
        ax.set_title(f"Test Period Actual vs. Predicted: {meter} (2014-10-01 to 2014-10-15)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Timestamp (Hour-Ending)")
    fig.tight_layout()
    fig.savefig(plot_dir / "02_actual_vs_predicted_test_series.png", dpi=150)
    plt.close(fig)

    # 3. Meter-wise Forecasting Errors (XGBoost vs Persistence)
    pers_meta = test_meta_with_lags.copy()
    pers_meta["actual_load_kw"] = test_preds_df["actual_load_kw"].to_numpy()
    pers_meta["predicted_load_kw"] = postprocess_nonnegative(pers_meta["lag_1h"].to_numpy())
    pers_meter_df = compute_meter_wise_metrics(pers_meta)

    merged_m = meter_metrics_df.merge(
        pers_meter_df[["meter_id", "mae_kw", "wape_pct"]],
        on="meter_id",
        suffixes=("_xgb", "_pers"),
    ).sort_values("meter_id")

    x = np.arange(len(merged_m))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    ax1.bar(x - 0.18, merged_m["mae_kw_pers"], width=0.35, label="Persistence (lag_1h)", color="#8d99ae")
    ax1.bar(x + 0.18, merged_m["mae_kw_xgb"], width=0.35, label="XGBoost", color="#e76f51")
    ax1.set_ylabel("MAE (kW)")
    ax1.set_title("Meter-Wise Held-Out Test MAE & WAPE (Jul–Dec 2014)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.bar(x - 0.18, merged_m["wape_pct_pers"], width=0.35, label="Persistence (lag_1h)", color="#8d99ae")
    ax2.bar(x + 0.18, merged_m["wape_pct_xgb"], width=0.35, label="XGBoost", color="#2a9d8f")
    ax2.set_ylabel("WAPE (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(merged_m["meter_id"], rotation=45)
    ax2.set_xlabel("Customer Meter ID")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "03_meter_wise_forecast_errors.png", dpi=150)
    plt.close(fig)

    # 4. Validation Learning Curves
    iters = np.arange(len(learning_curves["train_mae"]))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(iters, learning_curves["train_mae"], label="Train MAE", color="#1d3557", linewidth=1.6)
    ax.plot(iters, learning_curves["val_mae"], label="Validation MAE", color="#e76f51", linewidth=1.6)
    ax.axvline(best_iteration, color="#2a9d8f", linestyle="--", linewidth=1.5, label=f"Best Iteration = {best_iteration}")
    ylabel = "MAE (log1p scale)" if best_config.target_transform == "log1p" else "MAE (kW)"
    ax.set_title(f"XGBoost Learning Curve: {best_config.config_name} (Train 2012–2013 vs. Val Jan–Jun 2014)")
    ax.set_xlabel("Boosting Iteration")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "04_validation_learning_curves.png", dpi=150)
    plt.close(fig)

    # 5. Residual Distribution (Test)
    residuals = test_preds_df["residual_kw"].to_numpy(dtype=np.float64)
    q01, q99 = np.quantile(residuals, [0.005, 0.995])
    clipped_res = residuals[(residuals >= q01) & (residuals <= q99)]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(clipped_res, bins=80, color="#457b9d", edgecolor="white", alpha=0.85)
    ax.axvline(0.0, color="black", linestyle="-", linewidth=1.2, label="Zero Residual")
    ax.axvline(float(np.mean(residuals)), color="#e63946", linestyle="--", linewidth=1.8, label=f"Mean = {np.mean(residuals):.3f} kW")
    ax.axvline(float(np.median(residuals)), color="#f4a261", linestyle="-.", linewidth=1.8, label=f"Median = {np.median(residuals):.3f} kW")
    ax.set_title(f"Test Residual Distribution (actual - predicted, central 99% shown, n={len(residuals):,})")
    ax.set_xlabel("Residual (kW)")
    ax.set_ylabel("Frequency")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "05_test_residual_distribution.png", dpi=150)
    plt.close(fig)

    # 6. Predicted vs Actual Scatter Plot (Test)
    actuals = test_preds_df["actual_load_kw"].to_numpy(dtype=np.float64)
    preds = test_preds_df["predicted_load_kw"].to_numpy(dtype=np.float64)
    max_val = float(max(np.max(actuals), np.max(preds)))
    fig, ax = plt.subplots(figsize=(7.5, 7))
    ax.scatter(actuals, preds, s=3, alpha=0.18, color="#1d3557", rasterized=True)
    ax.plot([0, max_val], [0, max_val], color="#e63946", linestyle="--", linewidth=1.5, label="Ideal (Predicted = Actual)")
    ax.set_title(
        f"Test Predicted vs. Actual Load (Jul–Dec 2014, n={len(actuals):,})\n"
        f"RMSE = {test_xgb_metrics['rmse_kw']:.2f} kW | R² = {test_xgb_metrics['r2']:.4f}"
    )
    ax.set_xlabel("Actual Load (kW)")
    ax.set_ylabel("Predicted Load (kW)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "06_predicted_vs_actual_scatter.png", dpi=150)
    plt.close(fig)

    # 7. XGBoost Feature Importance (Gain)
    sorted_imp = sorted(feature_importance_gain.items(), key=lambda kv: kv[1], reverse=True)[:20]
    feat_names = [k for k, _ in reversed(sorted_imp)]
    feat_vals = [v for _, v in reversed(sorted_imp)]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(feat_names, feat_vals, color="#2a9d8f")
    ax.set_title(f"Top {len(feat_names)} XGBoost Features by Average Gain ({best_config.config_name})")
    ax.set_xlabel("Average Split Gain")
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(plot_dir / "07_xgboost_feature_importance_gain.png", dpi=150)
    plt.close(fig)

    return sorted([p.name for p in plot_dir.glob("*.png")])


def run_forecasting_pipeline(
    features_csv_path: str | Path = DEFAULT_FEATURES_OUTPUT_PATH,
    fe_report_path: str | Path = DEFAULT_FE_REPORT_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
    baseline_metrics_path: str | Path = DEFAULT_BASELINE_METRICS_PATH,
    forecast_metrics_path: str | Path = DEFAULT_FORECAST_METRICS_PATH,
    val_predictions_path: str | Path = DEFAULT_VAL_PREDICTIONS_PATH,
    test_predictions_path: str | Path = DEFAULT_TEST_PREDICTIONS_PATH,
    experiments_csv_path: str | Path = DEFAULT_EXPERIMENTS_CSV_PATH,
    meter_metrics_csv_path: str | Path = DEFAULT_METER_METRICS_CSV_PATH,
    plot_dir: str | Path = DEFAULT_FORECASTING_PLOT_DIR,
    experiment_configs: Sequence[XGBoostExperimentConfig] | None = None,
) -> dict[str, Any]:
    """Execute end-to-end Module 4 baseline evaluation, XGBoost tuning, test eval, and persistence."""
    pipeline_start = time.perf_counter()

    df = load_features_dataset(features_csv_path)
    splits = prepare_forecast_splits(df, MODEL_FEATURE_ALLOWLIST)
    features: list[str] = splits["features"]

    X_train, y_train = splits["train"]["X"], splits["train"]["y"]
    X_val, y_val, meta_val = splits["validation"]["X"], splits["validation"]["y"], splits["validation"]["meta"]
    X_test, y_test, meta_test = splits["test"]["X"], splits["test"]["y"], splits["test"]["meta"]

    # 1. Evaluate deterministic baselines on Validation (before XGBoost selection) and Test.
    val_baseline_df = meta_val.assign(load_kw=y_val)
    test_baseline_df = meta_test.assign(load_kw=y_test)
    val_baselines = evaluate_baselines(val_baseline_df)
    test_baselines = evaluate_baselines(test_baseline_df)

    # 2. Controlled hyperparameter experiments (train only, early stopping + selection on validation).
    configs = list(experiment_configs) if experiment_configs is not None else get_controlled_experiment_configs()
    if not configs:
        raise ValueError("`experiment_configs` must contain at least one configuration.")

    experiment_rows: list[dict[str, Any]] = []
    best_model: xgb.XGBRegressor | None = None
    best_config: XGBoostExperimentConfig | None = None
    best_val_preds: np.ndarray | None = None
    best_curves: dict[str, list[float]] | None = None
    best_val_mae = float("inf")

    for cfg in configs:
        model, exp_row, val_preds, curves = train_single_xgboost(
            config=cfg,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
        )
        experiment_rows.append(exp_row)
        if exp_row["val_mae_kw"] < best_val_mae:
            best_val_mae = exp_row["val_mae_kw"]
            best_model = model
            best_config = cfg
            best_val_preds = val_preds
            best_curves = curves

    assert best_model is not None and best_config is not None and best_val_preds is not None and best_curves is not None

    # 3. Freeze best model and evaluate once on held-out test set.
    val_inf_start = time.perf_counter()
    _ = _invert_predictions(best_model.predict(X_val), best_config.target_transform)
    val_inference_seconds = round(time.perf_counter() - val_inf_start, 4)

    test_inf_start = time.perf_counter()
    test_preds = _invert_predictions(best_model.predict(X_test), best_config.target_transform)
    test_inference_seconds = round(time.perf_counter() - test_inf_start, 4)

    val_xgb_metrics = compute_regression_metrics(y_val, best_val_preds)
    test_xgb_metrics = compute_regression_metrics(y_test, test_preds)

    # 4. Build and persist prediction/residual CSVs for anomaly detection preparation.
    val_preds_df = build_predictions_frame(meta_val, y_val, best_val_preds)
    test_preds_df = build_predictions_frame(meta_test, y_test, test_preds)

    for out_p in (
        Path(model_path),
        Path(metadata_path),
        Path(baseline_metrics_path),
        Path(forecast_metrics_path),
        Path(val_predictions_path),
        Path(test_predictions_path),
        Path(experiments_csv_path),
        Path(meter_metrics_csv_path),
    ):
        out_p.parent.mkdir(parents=True, exist_ok=True)

    val_preds_df.to_csv(val_predictions_path, index=False)
    test_preds_df.to_csv(test_predictions_path, index=False)

    experiments_df = pd.DataFrame(experiment_rows)
    experiments_df.to_csv(experiments_csv_path, index=False)

    meter_test_df = compute_meter_wise_metrics(test_preds_df)
    meter_val_df = compute_meter_wise_metrics(val_preds_df)
    meter_combined_df = meter_test_df.assign(split="test")
    meter_combined_full = pd.concat(
        [meter_val_df.assign(split="validation"), meter_combined_df],
        ignore_index=True,
    )
    meter_combined_full.to_csv(meter_metrics_csv_path, index=False)

    # 5. Compute error reductions vs baselines on held-out test set.
    test_fair_baselines = test_baselines["fair_comparison_all_eligible"]
    improvements_vs_baselines: dict[str, dict[str, float | None]] = {}
    for b_name, b_metrics in test_fair_baselines.items():
        improvements_vs_baselines[b_name] = {
            "mae_reduction_pct": compute_error_reduction_pct(b_metrics["mae_kw"], test_xgb_metrics["mae_kw"]),
            "rmse_reduction_pct": compute_error_reduction_pct(b_metrics["rmse_kw"], test_xgb_metrics["rmse_kw"]),
            "wape_reduction_pct": compute_error_reduction_pct(b_metrics["wape_pct"], test_xgb_metrics["wape_pct"]),
            "mape_reduction_pct": compute_error_reduction_pct(b_metrics["mape_pct"], test_xgb_metrics["mape_pct"]),
        }

    # 6. Save model JSON & verify exact reload parity.
    best_model.save_model(model_path)
    reload_verification = verify_saved_model_reload(
        model_path=model_path,
        X_sample=X_test,
        expected_predictions=test_preds,
        target_transform=best_config.target_transform,
        expected_features=features,
        expected_best_iteration=int(best_model.best_iteration),
    )

    raw_gain = best_model.get_booster().get_score(importance_type="gain")
    gain_importance = {feat: round(float(raw_gain.get(feat, 0.0)), 4) for feat in features}
    gain_importance_sorted = dict(sorted(gain_importance.items(), key=lambda kv: kv[1], reverse=True))

    # 7. Generate diagnostic charts.
    generated_plots = _generate_forecasting_charts(
        plot_dir=Path(plot_dir),
        test_baseline_metrics=test_baselines,
        test_xgb_metrics=test_xgb_metrics,
        test_preds_df=test_preds_df,
        test_meta_with_lags=meta_test.sort_values(["meter_id", "timestamp"], kind="mergesort").reset_index(drop=True),
        meter_metrics_df=meter_test_df,
        learning_curves=best_curves,
        best_iteration=int(best_model.best_iteration),
        best_config=best_config,
        feature_importance_gain=gain_importance_sorted,
    )

    # Load meter mapping from Module 3 report if available.
    meter_mapping: dict[str, int] = {}
    if Path(fe_report_path).exists():
        fe_json = json.loads(Path(fe_report_path).read_text(encoding="utf-8"))
        meter_mapping = fe_json.get("meter_id_mapping", {})

    baseline_payload = {
        "evaluation_task": "One-hour-ahead rolling electricity load forecasting (valid eligible targets).",
        "validation": val_baselines,
        "test": test_baselines,
    }
    Path(baseline_metrics_path).write_text(json.dumps(baseline_payload, indent=2), encoding="utf-8")

    total_seconds = round(time.perf_counter() - pipeline_start, 4)

    forecast_payload = {
        "forecasting_task": "One-hour-ahead rolling forecasting with previously observed electricity load available at inference time.",
        "dataset_dimensions": {
            "total_features_csv_rows": int(len(df)),
            "feature_count": len(features),
            "train_eligible_rows": int(len(X_train)),
            "validation_eligible_rows": int(len(X_val)),
            "test_eligible_rows": int(len(X_test)),
        },
        "selected_model": {
            "config_name": best_config.config_name,
            "selection_criterion": "lowest validation MAE (kW)",
            "best_iteration": int(best_model.best_iteration),
            "hyperparameters": asdict(best_config),
        },
        "validation_metrics": val_xgb_metrics,
        "test_metrics": test_xgb_metrics,
        "test_improvements_vs_baselines": improvements_vs_baselines,
        "unverified_benchmark_note": "Project target MAPE <= 6.2% is an unverified engineering benchmark, not an assumed or forced outcome.",
        "feature_importance_gain": gain_importance_sorted,
        "timings": {
            "total_experiment_train_seconds": round(float(experiments_df["train_time_seconds"].sum()), 4),
            "selected_model_train_seconds": float(experiments_df.loc[experiments_df["config_name"] == best_config.config_name, "train_time_seconds"].iloc[0]),
            "validation_inference_seconds": val_inference_seconds,
            "test_inference_seconds": test_inference_seconds,
            "total_pipeline_seconds": total_seconds,
        },
        "generated_plots": generated_plots,
    }
    Path(forecast_metrics_path).write_text(json.dumps(forecast_payload, indent=2), encoding="utf-8")

    metadata_payload = {
        "model_path": str(model_path),
        "feature_order": features,
        "selected_config": asdict(best_config),
        "best_iteration": int(best_model.best_iteration),
        "random_seed": RANDOM_SEED,
        "post_processing_rule": "Nonnegative load constraint: predicted_load_kw = max(0.0, raw_prediction_kw).",
        "meter_identifier_mapping": meter_mapping,
        "split_boundaries": {
            "train": "2012-01-01 to 2013-12-31 consumption (right-endpoint 2012-01-01 01:00 to 2014-01-01 00:00)",
            "validation": "2014-01-01 to 2014-06-30 consumption (right-endpoint 2014-01-01 01:00 to 2014-07-01 00:00)",
            "test": "2014-07-01 to 2014-12-31 consumption (right-endpoint 2014-07-01 01:00 to 2015-01-01 00:00)",
        },
        "evaluation_definitions": {
            "mae_kw": "mean(|actual - predicted|) over all eligible targets including 0.0 kW",
            "rmse_kw": "sqrt(mean((actual - predicted)^2)) over all eligible targets",
            "mape_pct": "100 * mean(|actual - predicted| / actual) strictly over actual > 0 (no arbitrary epsilon)",
            "wape_pct": "100 * sum(|actual - predicted|) / sum(|actual|)",
            "mean_signed_error_kw": "mean(actual - predicted); positive = under-prediction",
            "residual_kw": "actual_load_kw - predicted_load_kw",
        },
        "anomaly_residual_note": (
            "Module 5 anomaly detection must calibrate on out-of-sample validation residuals "
            "(results/validation_predictions.csv), never on in-sample training residuals which "
            "understate real forecasting error variance."
        ),
        "package_versions": {
            "python": platform.python_version(),
            "xgboost": xgb.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "reload_verification": reload_verification,
        "execution_timings": forecast_payload["timings"],
    }
    Path(metadata_path).write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    return {
        "baseline_metrics": baseline_payload,
        "forecast_metrics": forecast_payload,
        "metadata": metadata_payload,
        "experiments": experiments_df,
        "meter_test_metrics": meter_test_df,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Module 4 forecasting pipeline."""
    parser = argparse.ArgumentParser(
        description="Run Module 4 baseline evaluation, XGBoost tuning, and held-out test evaluation."
    )
    parser.add_argument("--features-csv", type=Path, default=DEFAULT_FEATURES_OUTPUT_PATH)
    args = parser.parse_args(argv)

    try:
        res = run_forecasting_pipeline(features_csv_path=args.features_csv)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    fm = res["forecast_metrics"]
    print("=" * 76)
    print("PowerGrid Intelligence — Module 4: Forecasting & Evaluation Complete")
    print("=" * 76)
    print(f"Selected Model    : {fm['selected_model']['config_name']} (best_iter={fm['selected_model']['best_iteration']})")
    print(f"Validation Metrics: MAE={fm['validation_metrics']['mae_kw']} kW | "
          f"RMSE={fm['validation_metrics']['rmse_kw']} kW | "
          f"WAPE={fm['validation_metrics']['wape_pct']}% | "
          f"MAPE={fm['validation_metrics']['mape_pct']}%")
    print(f"Test Metrics      : MAE={fm['test_metrics']['mae_kw']} kW | "
          f"RMSE={fm['test_metrics']['rmse_kw']} kW | "
          f"WAPE={fm['test_metrics']['wape_pct']}% | "
          f"MAPE={fm['test_metrics']['mape_pct']}% | "
          f"R2={fm['test_metrics']['r2']}")
    print(f"Pipeline Runtime  : {fm['timings']['total_pipeline_seconds']} seconds")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
