"""Reproducible unit tests for Module 3 (`src/feature_engineering.py` & `src/eda.py`)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.eda import compute_grid_autocorrelation
from src.feature_engineering import (
    FORBIDDEN_LEAKAGE_COLUMNS,
    MODEL_FEATURE_ALLOWLIST,
    assign_chronological_splits,
    engineer_features_dataframe,
    load_and_validate_hourly_csv,
    parse_strict_bool_series,
    validate_feature_allowlist,
)


def _make_hourly_panel(
    start: str = "2012-01-01 01:00:00",
    periods: int = 200,
    meters: tuple[str, ...] = ("MT_001", "MT_002"),
) -> pd.DataFrame:
    """Create a complete synthetic hourly panel matching Module 2 schema."""
    timestamps = pd.date_range(start=start, periods=periods, freq="1h")
    rows = []
    for m_idx, meter in enumerate(meters):
        for t_idx, ts in enumerate(timestamps):
            rows.append(
                {
                    "timestamp": ts,
                    "meter_id": meter,
                    "load_kw": float((m_idx + 1) * 100.0 + t_idx),
                    "valid_readings": 4,
                    "is_active": True,
                    "is_dst_affected": False,
                    "is_valid_target": True,
                }
            )
    return pd.DataFrame(rows)


def test_boolean_csv_parsing_never_treats_false_string_as_true(tmp_path: Path) -> None:
    """String 'False' in CSV must strictly parse to False, never bool('False') == True."""
    s = pd.Series(["True", "False", " false ", "TRUE", "0", "1"])
    parsed = parse_strict_bool_series(s, "is_valid_target")
    assert list(parsed) == [True, False, False, True, False, True]

    with pytest.raises(ValueError, match="unparseable boolean"):
        parse_strict_bool_series(pd.Series(["True", "maybe"]), "is_active")

    csv_file = tmp_path / "hourly.csv"
    df = _make_hourly_panel(periods=3, meters=("MT_001",))
    df.loc[1, "is_valid_target"] = False
    df.loc[1, "is_dst_affected"] = True
    df.to_csv(csv_file, index=False)

    loaded = load_and_validate_hourly_csv(csv_file)
    assert list(loaded["is_valid_target"]) == [True, False, True]
    assert list(loaded["is_dst_affected"]) == [False, True, False]


def test_calendar_and_cyclical_encoding_with_right_endpoint_convention() -> None:
    """Verify midnight hour attribution and unit-circle cyclical properties."""
    # 2012-01-01 01:00 -> consumption 00:00 (hour=0, Sunday Jan 1, 2012)
    # 2012-01-02 00:00 -> consumption 23:00 (hour=23, Sunday Jan 1, 2012)
    df = _make_hourly_panel(start="2012-01-01 01:00:00", periods=24, meters=("MT_001",))
    featured, _ = engineer_features_dataframe(df)

    first_row = featured.iloc[0]
    last_row = featured.iloc[23]

    assert first_row["hour"] == 0
    assert first_row["day_of_week"] == 6  # 2012-01-01 was Sunday
    assert first_row["is_weekend"] == 1
    assert first_row["month"] == 1
    assert first_row["quarter"] == 1

    assert last_row["timestamp"] == pd.Timestamp("2012-01-02 00:00:00")
    assert last_row["hour"] == 23
    assert last_row["day_of_month"] == 1  # Still Jan 1 consumption!
    assert last_row["day_of_week"] == 6

    # Check sin^2 + cos^2 == 1 across all cyclical pairs
    for prefix in ("hour", "weekday", "month"):
        norm = featured[f"{prefix}_sin"] ** 2 + featured[f"{prefix}_cos"] ** 2
        assert np.allclose(norm.to_numpy(), 1.0, atol=1e-5)

    # Check 23:00 and 00:00 lie at identical Euclidean distance as 00:00 and 01:00
    d_wrap = np.hypot(
        last_row["hour_sin"] - first_row["hour_sin"],
        last_row["hour_cos"] - first_row["hour_cos"],
    )
    second_row = featured.iloc[1]
    d_step = np.hypot(
        second_row["hour_sin"] - first_row["hour_sin"],
        second_row["hour_cos"] - first_row["hour_cos"],
    )
    assert d_wrap == pytest.approx(d_step, abs=1e-5)


def test_lag_calculations_and_no_cross_meter_contamination() -> None:
    """Lags must match exact offsets and reset cleanly at meter boundaries."""
    df = _make_hourly_panel(start="2012-01-01 01:00:00", periods=175, meters=("MT_001", "MT_002"))
    featured, _ = engineer_features_dataframe(df)

    m1 = featured[featured["meter_id"] == "MT_001"].reset_index(drop=True)
    m2 = featured[featured["meter_id"] == "MT_002"].reset_index(drop=True)

    # First row of MT_002 must NOT receive MT_001's last values
    for lag in (1, 2, 3, 6, 12, 24, 48, 72, 168):
        assert pd.isna(m2.loc[0, f"lag_{lag}h"])

    assert pd.isna(m2.loc[0, "rolling_mean_3h"])
    assert pd.isna(m2.loc[0, "rolling_std_24h"])

    # At index 168 of MT_001, lag_1h = load[167], lag_24h = load[144], lag_168h = load[0]
    assert m1.loc[168, "lag_1h"] == pytest.approx(m1.loc[167, "load_kw"])
    assert m1.loc[168, "lag_24h"] == pytest.approx(m1.loc[144, "load_kw"])
    assert m1.loc[168, "lag_168h"] == pytest.approx(m1.loc[0, "load_kw"])


def test_missing_hour_raises_and_invalid_historical_loads_are_masked() -> None:
    """Missing grid rows fail validation; invalid target values stay masked in lags."""
    df_gap = _make_hourly_panel(periods=5, meters=("MT_001",))
    df_gap = df_gap.drop(index=2).reset_index(drop=True)
    with pytest.raises(ValueError, match="non-hourly spacing"):
        engineer_features_dataframe(df_gap)

    # Now keep complete grid, but mark hour index 2 as invalid (e.g. DST spike 9999.0)
    df = _make_hourly_panel(periods=10, meters=("MT_001",))
    df.loc[2, "load_kw"] = 9999.0
    df.loc[2, "is_dst_affected"] = True
    df.loc[2, "is_valid_target"] = False

    featured, _ = engineer_features_dataframe(df)

    # Timeline preserved (10 rows)
    assert len(featured) == 10
    # Row 3's lag_1h must be NaN (never 9999.0!)
    assert pd.isna(featured.loc[3, "lag_1h"])
    assert not bool(featured.loc[3, "is_model_eligible"])
    # Row 4's lag_2h must also be NaN (masked invalid history at index 2)
    assert pd.isna(featured.loc[4, "lag_2h"])
    assert featured.loc[4, "lag_1h"] == pytest.approx(featured.loc[3, "load_kw"])


def test_rolling_statistics_and_target_leakage_prevention() -> None:
    """Rolling stats use shift(1) and altering current load_kw[t] leaves features unchanged."""
    df = _make_hourly_panel(periods=30, meters=("MT_001",))
    featured_a, _ = engineer_features_dataframe(df)

    # At index 25, rolling_mean_3h uses [22, 23, 24] -> loads 122, 123, 124
    expected_mean_3 = np.mean([122.0, 123.0, 124.0])
    assert featured_a.loc[25, "rolling_mean_3h"] == pytest.approx(expected_mean_3)

    # Rolling 24h at index 25 uses indices 1..24 -> loads 101..124
    window_24 = np.arange(101.0, 125.0)
    assert featured_a.loc[25, "rolling_mean_24h"] == pytest.approx(np.mean(window_24))
    assert featured_a.loc[25, "rolling_std_24h"] == pytest.approx(np.std(window_24, ddof=1))
    assert featured_a.loc[25, "rolling_min_24h"] == pytest.approx(np.min(window_24))
    assert featured_a.loc[25, "rolling_max_24h"] == pytest.approx(np.max(window_24))

    # Perturb load_kw at index 25: NO feature in MODEL_FEATURE_ALLOWLIST at row 25 may change!
    df_perturbed = df.copy()
    df_perturbed.loc[25, "load_kw"] = 888888.0
    featured_b, _ = engineer_features_dataframe(df_perturbed)

    row_a = featured_a.loc[25, list(MODEL_FEATURE_ALLOWLIST)]
    row_b = featured_b.loc[25, list(MODEL_FEATURE_ALLOWLIST)]
    pd.testing.assert_series_equal(row_a, row_b)


def test_chronological_split_boundaries_right_endpoint() -> None:
    """Midnight right-endpoint timestamps must belong to the preceding period."""
    ts = pd.to_datetime(
        [
            "2012-01-01 00:00:00",  # 2011-12-31 23:00-24:00 -> pre_train
            "2012-01-01 01:00:00",  # 2012-01-01 00:00-01:00 -> train
            "2014-01-01 00:00:00",  # 2013-12-31 23:00-24:00 -> train
            "2014-01-01 01:00:00",  # 2014-01-01 00:00-01:00 -> validation
            "2014-07-01 00:00:00",  # 2014-06-30 23:00-24:00 -> validation
            "2014-07-01 01:00:00",  # 2014-07-01 00:00-01:00 -> test
            "2015-01-01 00:00:00",  # 2014-12-31 23:00-24:00 -> test
        ]
    )
    splits = list(assign_chronological_splits(pd.Series(ts)))
    assert splits == [
        "pre_train",
        "train",
        "train",
        "validation",
        "validation",
        "test",
        "test",
    ]


def test_feature_allowlist_excludes_forbidden_leakage_columns() -> None:
    """Allowlist must strictly reject targets, split labels, and current validity flags."""
    validated = validate_feature_allowlist(MODEL_FEATURE_ALLOWLIST)
    assert set(validated).isdisjoint(FORBIDDEN_LEAKAGE_COLUMNS)

    for bad_col in ("load_kw", "is_valid_target", "is_active", "split", "timestamp"):
        with pytest.raises(ValueError, match="Leakage columns detected"):
            validate_feature_allowlist([*MODEL_FEATURE_ALLOWLIST, bad_col])


def test_grid_autocorrelation_preserves_nan_spacing() -> None:
    """Grid-preserved ACF must match exact lag offsets even when intermediate hours are invalid."""
    df = _make_hourly_panel(start="2012-01-01 01:00:00", periods=100, meters=("MT_001",))
    # Inject 24-hour periodic cosine wave so lag 24h ACF is ~1.0
    hours = np.arange(100, dtype=np.float64)
    df["load_kw"] = 50.0 + 10.0 * np.cos(2.0 * np.pi * hours / 24.0)
    # Invalidate row 10: lag 24h must still pair row 34 with row 10 (skipped) and row 35 with 11!
    df.loc[10, "is_valid_target"] = False

    acf = compute_grid_autocorrelation(df, ["MT_001"], max_lag=24)
    assert acf["MT_001"][24] == pytest.approx(1.0, abs=1e-3)
