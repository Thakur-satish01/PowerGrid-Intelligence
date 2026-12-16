"""Module 3 (Part A): Leakage-Free Exploratory Data Analysis (EDA).

This module performs two strictly separated analyses on `data/processed/hourly_energy.csv`:
1. Full-dataset data quality summary: counts valid vs pre-activation vs DST/incomplete
   observations across the full 4-year grid without exposing test-period demand values.
2. Model-development EDA: strictly uses valid training-period observations
   (`split == "train"` and `is_valid_target == True`, Jan 2012 – Dec 2013) to
   compute descriptive statistics, temporal patterns, cross-meter correlations,
   and grid-aligned autocorrelations.

All 10 figures are saved to `results/eda/` and the quantitative summary is saved
to `results/eda_report.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.feature_engineering import (
    DEFAULT_HOURLY_INPUT_PATH,
    assign_chronological_splits,
    load_and_validate_hourly_csv,
)


DEFAULT_EDA_DIR = Path("results/eda")
DEFAULT_EDA_REPORT_PATH = Path("results/eda_report.json")
ACF_KEY_LAGS: tuple[int, ...] = (1, 24, 48, 168)


def _compute_descriptive_stats(series: pd.Series) -> dict[str, float | int]:
    """Compute sample count, mean, std, min, quartiles, median, and max."""
    clean = series.dropna().astype(np.float64)
    if clean.empty:
        return {
            "count": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "q25": float("nan"),
            "median": float("nan"),
            "q75": float("nan"),
            "max": float("nan"),
        }
    return {
        "count": int(len(clean)),
        "mean": round(float(clean.mean()), 4),
        "std": round(float(clean.std(ddof=1)), 4),
        "min": round(float(clean.min()), 4),
        "q25": round(float(clean.quantile(0.25)), 4),
        "median": round(float(clean.median()), 4),
        "q75": round(float(clean.quantile(0.75)), 4),
        "max": round(float(clean.max()), 4),
    }


def compute_grid_autocorrelation(
    train_grid_df: pd.DataFrame,
    meters: Sequence[str],
    max_lag: int = 168,
) -> dict[str, dict[int, float | None]]:
    """Compute autocorrelation on the complete hourly train grid preserving NaNs.

    Preserving NaNs on the regular 1-hour index ensures `shift(k)` corresponds to
    exactly `k` clock hours rather than jumping over missing or DST rows.
    """
    acf_results: dict[str, dict[int, float | None]] = {}
    for meter in meters:
        m_df = (
            train_grid_df[train_grid_df["meter_id"].astype(str) == meter]
            .sort_values("timestamp")
            .set_index("timestamp")
        )
        # Mask invalid rows to NaN while preserving the complete hourly grid index.
        valid_grid_series = m_df["load_kw"].where(m_df["is_valid_target"], np.nan)
        series_f64 = valid_grid_series.astype(np.float64)

        meter_acf: dict[int, float | None] = {}
        for lag in range(1, max_lag + 1):
            shifted = series_f64.shift(lag)
            pair_valid = series_f64.notna() & shifted.notna()
            if int(pair_valid.sum()) < 30 or float(series_f64[pair_valid].std()) == 0.0:
                meter_acf[lag] = None
            else:
                corr_val = series_f64.corr(shifted)
                meter_acf[lag] = round(float(corr_val), 4) if pd.notna(corr_val) else None
        acf_results[meter] = meter_acf
    return acf_results


def _save_hourly_pattern_chart(train_valid: pd.DataFrame, out_dir: Path) -> dict[int, float]:
    """Plot average hourly consumption across hours 0..23 with IQR shading."""
    grouped = train_valid.groupby("hour")["load_kw"]
    mean_by_hr = grouped.mean()
    q25_by_hr = grouped.quantile(0.25)
    q75_by_hr = grouped.quantile(0.75)

    fig, ax = plt.subplots(figsize=(10, 5))
    hours = mean_by_hr.index.to_numpy()
    ax.plot(hours, mean_by_hr.to_numpy(), marker="o", linewidth=2, color="#1f77b4", label="Mean Load")
    ax.fill_between(hours, q25_by_hr.to_numpy(), q75_by_hr.to_numpy(), alpha=0.2, color="#1f77b4", label="IQR (25th–75th pct)")
    ax.set_title(f"Hourly Average Electricity Consumption (Train 2012–2013, n={len(train_valid):,})")
    ax.set_xlabel("Hour of Day (Consumption Start Hour, 0–23)")
    ax.set_ylabel("Load (kW)")
    ax.set_xticks(range(0, 24))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "01_hourly_average_consumption.png", dpi=150)
    plt.close(fig)

    return {int(h): round(float(v), 4) for h, v in mean_by_hr.items()}


def _save_weekday_vs_weekend_chart(train_valid: pd.DataFrame, out_dir: Path) -> dict[str, float]:
    """Plot weekday vs weekend hourly curves."""
    wkday = train_valid[~train_valid["is_weekend_flag"]]
    wkend = train_valid[train_valid["is_weekend_flag"]]

    wkday_hr = wkday.groupby("hour")["load_kw"].mean()
    wkend_hr = wkend.groupby("hour")["load_kw"].mean()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(wkday_hr.index, wkday_hr.values, marker="o", linewidth=2, label=f"Weekday (n={len(wkday):,})")
    ax.plot(wkend_hr.index, wkend_hr.values, marker="s", linewidth=2, label=f"Weekend (n={len(wkend):,})")
    ax.set_title("Weekday vs. Weekend Hourly Load Profile (Train 2012–2013)")
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Average Load (kW)")
    ax.set_xticks(range(0, 24))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "02_weekday_vs_weekend_consumption.png", dpi=150)
    plt.close(fig)

    return {
        "weekday_mean_kw": round(float(wkday["load_kw"].mean()), 4),
        "weekend_mean_kw": round(float(wkend["load_kw"].mean()), 4),
        "weekday_count": int(len(wkday)),
        "weekend_count": int(len(wkend)),
    }


def _save_monthly_pattern_chart(train_valid: pd.DataFrame, out_dir: Path) -> dict[int, float]:
    """Plot monthly average electricity consumption (Jan–Dec)."""
    monthly = train_valid.groupby("month")["load_kw"].agg(["mean", "count"])
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = monthly.index.to_numpy()
    ax.bar(x, monthly["mean"].to_numpy(), color="#2a9d8f", alpha=0.85)
    ax.set_title(f"Monthly Average Load Pattern (Train 2012–2013, n={len(train_valid):,})")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average Load (kW)")
    ax.set_xticks(x)
    ax.set_xticklabels([month_names[m - 1] for m in x])
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "03_monthly_consumption_pattern.png", dpi=150)
    plt.close(fig)

    return {int(m): round(float(v), 4) for m, v in monthly["mean"].items()}


def _save_meter_average_chart(train_valid: pd.DataFrame, out_dir: Path) -> None:
    """Plot meter-wise mean and median load."""
    stats = (
        train_valid.groupby("meter_id", observed=True)["load_kw"]
        .agg(["mean", "median", "count"])
        .sort_values("mean")
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(stats))
    ax.barh(y - 0.18, stats["mean"].to_numpy(), height=0.35, label="Mean (kW)", color="#264653")
    ax.barh(y + 0.18, stats["median"].to_numpy(), height=0.35, label="Median (kW)", color="#e76f51")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{m} (n={int(c):,})" for m, c in zip(stats.index, stats["count"])])
    ax.set_xlabel("Load (kW)")
    ax.set_title("Meter-Wise Average vs. Median Consumption (Train 2012–2013)")
    ax.grid(True, axis="x", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "04_meter_wise_average_consumption.png", dpi=150)
    plt.close(fig)


def _save_distribution_histogram(train_valid: pd.DataFrame, out_dir: Path) -> None:
    """Plot distribution histogram of valid training load values."""
    vals = train_valid["load_kw"].to_numpy(dtype=np.float64)
    mean_v = float(np.mean(vals))
    med_v = float(np.median(vals))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(vals, bins=60, color="#457b9d", edgecolor="white", alpha=0.85)
    ax.axvline(mean_v, color="#e63946", linestyle="--", linewidth=2, label=f"Mean = {mean_v:.2f} kW")
    ax.axvline(med_v, color="#f4a261", linestyle="-.", linewidth=2, label=f"Median = {med_v:.2f} kW")
    ax.set_title(f"Hourly Load Distribution (Train 2012–2013, n={len(vals):,})")
    ax.set_xlabel("Hourly Mean Load (kW)")
    ax.set_ylabel("Frequency (Hourly Observations)")
    ax.set_yscale("log")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "05_load_distribution_histogram.png", dpi=150)
    plt.close(fig)


def _save_meter_box_plots(train_valid: pd.DataFrame, meters: Sequence[str], out_dir: Path) -> None:
    """Plot per-meter box plots showing spread across heterogeneous customers."""
    data = [
        train_valid.loc[train_valid["meter_id"].astype(str) == m, "load_kw"].to_numpy(dtype=np.float64)
        for m in meters
    ]
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.boxplot(data, tick_labels=list(meters), showfliers=False, patch_artist=True,
               boxprops={"facecolor": "#a8dadc", "color": "#1d3557"},
               medianprops={"color": "#e63946", "linewidth": 1.8})
    ax.set_title(f"Meter-Wise Hourly Load Box Plots (Train 2012–2013, fliers hidden for scale, n={len(train_valid):,})")
    ax.set_xlabel("Customer Meter ID")
    ax.set_ylabel("Hourly Load (kW)")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "06_meter_wise_box_plots.png", dpi=150)
    plt.close(fig)


def _save_representative_time_series(train_valid: pd.DataFrame, meters: Sequence[str], out_dir: Path) -> None:
    """Plot a 2-week training slice for 3 representative meters (low/mid/high load)."""
    means = train_valid.groupby("meter_id", observed=True)["load_kw"].mean().sort_values()
    chosen = [str(means.index[0]), str(means.index[len(means) // 2]), str(means.index[-1])]
    # Deduplicate in case small test has <3 meters
    chosen = list(dict.fromkeys(chosen))

    # Pick a 14-day window late in Train (2013-10-01 to 2013-10-15) when all meters are active
    start_win = pd.Timestamp("2013-10-01 00:00:00")
    end_win = pd.Timestamp("2013-10-15 00:00:00")
    win = train_valid[(train_valid["timestamp"] >= start_win) & (train_valid["timestamp"] < end_win)]
    if win.empty:
        t0 = train_valid["timestamp"].min()
        win = train_valid[train_valid["timestamp"] < t0 + pd.Timedelta(days=14)]

    fig, axes = plt.subplots(len(chosen), 1, figsize=(12, 3.2 * len(chosen)), sharex=True)
    if len(chosen) == 1:
        axes = [axes]

    for ax, meter in zip(axes, chosen):
        sub = win[win["meter_id"].astype(str) == meter].sort_values("timestamp")
        ax.plot(sub["timestamp"], sub["load_kw"], linewidth=1.2, color="#1d3557")
        ax.set_ylabel("Load (kW)")
        ax.set_title(f"Representative 2-Week Load Profile: {meter} (n={len(sub):,} hours)")
        ax.grid(True, linestyle="--", alpha=0.4)

    axes[-1].set_xlabel("Timestamp (Hour-Ending)")
    fig.tight_layout()
    fig.savefig(out_dir / "07_representative_time_series.png", dpi=150)
    plt.close(fig)


def _save_missing_invalid_chart(full_df: pd.DataFrame, meters: Sequence[str], out_dir: Path) -> None:
    """Plot full-dataset quality categories per meter (valid vs pre-active vs DST/incomplete)."""
    rows = []
    for meter in meters:
        sub = full_df[full_df["meter_id"].astype(str) == meter]
        valid_c = int(sub["is_valid_target"].sum())
        pre_c = int((~sub["is_active"]).sum())
        other_invalid_c = int(len(sub) - valid_c - pre_c)
        rows.append((meter, valid_c, pre_c, other_invalid_c))

    q_df = pd.DataFrame(rows, columns=["meter_id", "valid", "pre_activation", "dst_or_incomplete"])
    x = np.arange(len(q_df))

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(x, q_df["valid"], label="Valid Target", color="#2a9d8f")
    ax.bar(x, q_df["pre_activation"], bottom=q_df["valid"], label="Pre-Activation (Unavailable)", color="#adb5bd")
    ax.bar(
        x,
        q_df["dst_or_incomplete"],
        bottom=q_df["valid"] + q_df["pre_activation"],
        label="Active DST / Incomplete (<4)",
        color="#e76f51",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(q_df["meter_id"], rotation=45)
    ax.set_ylabel("Hourly Records (Hours)")
    ax.set_title(f"Full-Dataset Data Quality Distribution Across Meters (Total Grid n={len(full_df):,})")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "08_missing_and_invalid_distribution.png", dpi=150)
    plt.close(fig)


def _save_correlation_heatmap(train_grid_df: pd.DataFrame, meters: Sequence[str], out_dir: Path) -> dict[str, dict[str, float | None]]:
    """Plot Pearson correlation heatmap across meters using valid training observations."""
    masked = train_grid_df.copy()
    masked["valid_load"] = masked["load_kw"].where(masked["is_valid_target"], np.nan)
    pivoted = masked.pivot(index="timestamp", columns="meter_id", values="valid_load")[list(meters)]
    corr = pivoted.corr(method="pearson")

    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr.to_numpy(dtype=np.float64), cmap="coolwarm", vmin=-1.0, vmax=1.0)
    fig.colorbar(im, ax=ax, label="Pearson Correlation (r)")
    ax.set_xticks(np.arange(len(meters)))
    ax.set_yticks(np.arange(len(meters)))
    ax.set_xticklabels(meters, rotation=45, ha="right")
    ax.set_yticklabels(meters)

    mat = corr.to_numpy(dtype=np.float64)
    for i in range(len(meters)):
        for j in range(len(meters)):
            val = mat[i, j]
            text = f"{val:.2f}" if np.isfinite(val) else "NA"
            ax.text(j, i, text, ha="center", va="center", fontsize=7,
                    color="white" if np.isfinite(val) and abs(val) > 0.6 else "black")

    ax.set_title("Cross-Meter Pearson Correlation Heatmap (Valid Train Period 2012–2013)")
    fig.tight_layout()
    fig.savefig(out_dir / "09_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    corr_dict: dict[str, dict[str, float | None]] = {}
    for m1 in meters:
        corr_dict[m1] = {
            m2: (round(float(corr.loc[m1, m2]), 4) if pd.notna(corr.loc[m1, m2]) else None)
            for m2 in meters
        }
    return corr_dict


def _save_autocorrelation_chart(
    acf_results: dict[str, dict[int, float | None]],
    out_dir: Path,
) -> list[str]:
    """Plot grid-aligned ACF up to lag 168h for up to 4 representative meters."""
    available_meters = list(acf_results.keys())
    # Pick 4 meters including first and late-starting meter if present
    preferred = [m for m in ("MT_001", "MT_002", "MT_004", "MT_012") if m in acf_results]
    selected = preferred[:4] if preferred else available_meters[:4]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    axes_flat = axes.ravel()

    for idx, ax in enumerate(axes_flat):
        if idx >= len(selected):
            ax.axis("off")
            continue
        meter = selected[idx]
        lag_map = acf_results[meter]
        lags = sorted(lag_map.keys())
        vals = [lag_map[k] if lag_map[k] is not None else np.nan for k in lags]

        ax.plot(lags, vals, linewidth=1.3, color="#1d3557", label="ACF")
        for key_lag, color in zip(ACF_KEY_LAGS, ("#e63946", "#2a9d8f", "#f4a261", "#9b5de5")):
            if key_lag in lag_map and lag_map[key_lag] is not None:
                ax.scatter([key_lag], [lag_map[key_lag]], color=color, zorder=5,
                           label=f"Lag {key_lag}h: {lag_map[key_lag]:.3f}")
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8)
        ax.set_title(f"Autocorrelation (Grid-Preserved): {meter}")
        ax.set_xlabel("Lag (Hours)")
        ax.set_ylabel("Autocorrelation (r)")
        ax.set_xticks([1, 24, 48, 72, 96, 120, 144, 168])
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8, loc="lower left")

    fig.suptitle("Hourly Load Autocorrelation at Lags 1–168h (Train 2012–2013, NaNs Preserved)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "10_autocorrelation_lags.png", dpi=150)
    plt.close(fig)
    return selected


def run_eda_pipeline(
    input_csv_path: str | Path = DEFAULT_HOURLY_INPUT_PATH,
    eda_output_dir: str | Path = DEFAULT_EDA_DIR,
    report_json_path: str | Path = DEFAULT_EDA_REPORT_PATH,
) -> dict:
    """Execute complete EDA on train-only valid observations + full data quality audit."""
    start_time = time.perf_counter()

    full_df = load_and_validate_hourly_csv(input_csv_path)
    full_df["split"] = assign_chronological_splits(full_df["timestamp"])

    consumption_ts = full_df["timestamp"] - pd.Timedelta(hours=1)
    full_df["hour"] = consumption_ts.dt.hour.astype(np.int8)
    full_df["month"] = consumption_ts.dt.month.astype(np.int8)
    full_df["is_weekend_flag"] = consumption_ts.dt.day_of_week >= 5

    meters = sorted(full_df["meter_id"].astype(str).unique().tolist())

    # 1. Separate full-dataset data quality audit (no test demand pattern inspection).
    quality_summary = {
        "total_rows": int(len(full_df)),
        "num_meters": len(meters),
        "valid_target_rows": int(full_df["is_valid_target"].sum()),
        "invalid_target_rows": int((~full_df["is_valid_target"]).sum()),
        "pre_activation_rows": int((~full_df["is_active"]).sum()),
        "dst_affected_rows": int(full_df["is_dst_affected"].sum()),
        "split_row_counts": {
            sp: int((full_df["split"] == sp).sum())
            for sp in ("pre_train", "train", "validation", "test")
            if (full_df["split"] == sp).any()
        },
        "split_valid_target_counts": {
            sp: int(((full_df["split"] == sp) & full_df["is_valid_target"]).sum())
            for sp in ("pre_train", "train", "validation", "test")
            if (full_df["split"] == sp).any()
        },
    }

    # 2. Strictly isolate Train period (2012-01-01 to 2013-12-31 consumption) for model-development EDA.
    train_grid = full_df[full_df["split"] == "train"].copy()
    train_valid = train_grid[train_grid["is_valid_target"]].copy()
    if train_valid.empty:
        raise ValueError("No valid training-period observations available for EDA.")

    out_dir = Path(eda_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hourly_means = _save_hourly_pattern_chart(train_valid, out_dir)
    weekday_weekend = _save_weekday_vs_weekend_chart(train_valid, out_dir)
    monthly_means = _save_monthly_pattern_chart(train_valid, out_dir)
    _save_meter_average_chart(train_valid, out_dir)
    _save_distribution_histogram(train_valid, out_dir)
    _save_meter_box_plots(train_valid, meters, out_dir)
    _save_representative_time_series(train_valid, meters, out_dir)
    _save_missing_invalid_chart(full_df, meters, out_dir)
    corr_matrix = _save_correlation_heatmap(train_grid, meters, out_dir)

    acf_all = compute_grid_autocorrelation(train_grid, meters, max_lag=168)
    acf_plotted_meters = _save_autocorrelation_chart(acf_all, out_dir)

    acf_key_summary = {
        meter: {str(lag): acf_all[meter][lag] for lag in ACF_KEY_LAGS}
        for meter in meters
    }

    per_meter_stats = {
        meter: _compute_descriptive_stats(
            train_valid.loc[train_valid["meter_id"].astype(str) == meter, "load_kw"]
        )
        for meter in meters
    }

    chart_files = sorted([p.name for p in out_dir.glob("*.png")])
    elapsed = round(time.perf_counter() - start_time, 4)

    report = {
        "source_file": str(input_csv_path),
        "eda_scope": "Model-development EDA strictly restricted to valid Train period (Jan 2012 – Dec 2013).",
        "dataset_quality_summary": quality_summary,
        "train_global_descriptive_stats": _compute_descriptive_stats(train_valid["load_kw"]),
        "train_per_meter_descriptive_stats": per_meter_stats,
        "train_hourly_mean_kw": hourly_means,
        "train_weekday_vs_weekend": weekday_weekend,
        "train_monthly_mean_kw": monthly_means,
        "train_autocorrelation_key_lags": acf_key_summary,
        "train_autocorrelation_plotted_meters": acf_plotted_meters,
        "train_pearson_correlation_matrix": corr_matrix,
        "generated_charts": chart_files,
        "execution_time_seconds": elapsed,
    }

    report_path = Path(report_json_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Module 3 EDA."""
    parser = argparse.ArgumentParser(
        description="Run leakage-free EDA on preprocessed hourly electricity data."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_HOURLY_INPUT_PATH)
    parser.add_argument("--eda-dir", type=Path, default=DEFAULT_EDA_DIR)
    parser.add_argument("--report-json", type=Path, default=DEFAULT_EDA_REPORT_PATH)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Module 3 EDA."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        report = run_eda_pipeline(
            input_csv_path=args.input,
            eda_output_dir=args.eda_dir,
            report_json_path=args.report_json,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] {exc}")
        return 1

    print("=" * 72)
    print("PowerGrid Intelligence — Module 3: EDA Complete (Train Period Only)")
    print("=" * 72)
    print(f"Valid Train Observations : {report['train_global_descriptive_stats']['count']:,}")
    print(f"Global Train Mean / Med  : {report['train_global_descriptive_stats']['mean']} / "
          f"{report['train_global_descriptive_stats']['median']} kW")
    print(f"Generated Charts ({len(report['generated_charts'])})    : {', '.join(report['generated_charts'])}")
    print(f"Execution Time           : {report['execution_time_seconds']} seconds")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
