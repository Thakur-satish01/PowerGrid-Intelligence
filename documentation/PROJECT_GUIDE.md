# PowerGrid Intelligence — Complete Project Guide

This guide explains every module, key function, and technology across Modules 1–7 of **PowerGrid Intelligence**.

---

## 1. End-to-End File Map

| Module | File(s) | Primary Purpose | Key Functions / Classes |
| :--- | :--- | :--- | :--- |
| **1. Inspection** | [`src/inspect_data.py`](../src/inspect_data.py) | Two-pass selective loading of 15 meters from 370-column UCI file in `float32`. | `inspect_header`, `select_meter_columns`, `load_selected_columns`, `analyze_dataset`, `inspect_dataset` |
| **2. Preprocessing** | [`src/preprocessing.py`](../src/preprocessing.py) | Validation, duplicate/outlier handling, independent activation timestamps, DST flagging, right-closed `1h` mean aggregation, `melt()`. | `validate_and_prepare_15min_data`, `get_portuguese_dst_dates`, `estimate_meter_activations_and_mask_pre_activation`, `aggregate_to_hourly`, `build_long_hourly_dataset`, `run_preprocessing_pipeline` |
| **3. EDA & Features** | [`src/eda.py`](../src/eda.py), [`src/feature_engineering.py`](../src/feature_engineering.py) | Train-only EDA (10 PNGs) + strict boolean CSV loader, 34 causal features (`calendar`, `cyclical`, `lags`, `shift(1)` rolling), chronological splits. | `compute_grid_autocorrelation`, `run_eda_pipeline`, `parse_strict_bool_series`, `validate_hourly_dataframe`, `assign_chronological_splits`, `add_calendar_features`, `add_lag_and_rolling_features`, `validate_feature_allowlist`, `run_feature_engineering_pipeline` |
| **4. Forecasting** | [`src/evaluation.py`](../src/evaluation.py), [`src/baseline.py`](../src/baseline.py), [`src/forecasting.py`](../src/forecasting.py) | Reusable regression metrics, 3 lag baselines with `lag_1h` fallback, 8 controlled XGBoost runs, held-out test eval, JSON save/reload check, 7 PNGs. | `compute_regression_metrics`, `compute_meter_wise_metrics`, `evaluate_baselines`, `prepare_forecast_splits`, `train_single_xgboost`, `verify_saved_model_reload`, `run_forecasting_pipeline` |
| **5. Anomaly Detection** | [`src/anomaly_detection.py`](../src/anomaly_detection.py), [`src/anomaly_benchmark.py`](../src/anomaly_benchmark.py), [`src/optimization.py`](../src/optimization.py) | Residual validation, Jan–Mar fitting of Median/MAD + `IsolationForest`, Apr–Jun semi-synthetic calibration (`seed=101`), Jul–Dec benchmark (`seed=202`) + unlabelled monitoring, 9 PNGs. *(CLI entrypoint: `python -m src.optimization`)* | `split_detector_periods`, `fit_meter_residual_statistics`, `build_anomaly_features`, `fit_isolation_forest`, `inject_semi_synthetic_anomalies`, `compute_anomaly_classification_metrics`, `calibrate_stage2_z_threshold`, `run_anomaly_pipeline` |
| **6. PostgreSQL** | [`src/database.py`](../src/database.py), [`src/database_ingestion.py`](../src/database_ingestion.py), [`src/database_queries.py`](../src/database_queries.py), `sql/*.sql` | `.env` config, Psycopg 3 + SQLAlchemy pooling, `COPY` into `TEMP` tables + `ON CONFLICT` upserts, parameterized analytics/DAL, `EXPLAIN ANALYZE` benchmarks. | `load_database_config`, `create_db_engine`, `check_database_connectivity`, `load_and_validate_ingestion_sources`, `ingest_snapshot_to_postgres`, `verify_database_integrity`, `get_database_summary`, `get_load_history`, `get_forecast_history`, `get_anomaly_alerts`, `explain_analyze_query` |
| **7. Dashboard** | [`app.py`](../app.py), `dashboard/*.py`, `dashboard/views/*.py` | 7-page dark-navy Streamlit + Plotly UI with `SET TRANSACTION READ ONLY`, caching, CSV exports, and Historical Forecast Replay. | `read_only_connection`, `get_cached_db_engine`, `get_cached_xgboost_bundle`, `fetch_overview_snapshot`, `fetch_electricity_analytics`, `fetch_forecast_scope`, `run_historical_forecast_replay`, `fetch_anomaly_monitoring` |

---

## 2. How the Modules Connect Without Leakage

1. **Right-Endpoint Time Alignment:** Raw UCI 15-minute intervals end at `HH:15, HH:30, HH:45, HH+1:00`. `resample("1h", closed="right", label="right")` maps those 4 readings to `HH+1:00`. All calendar features and chronological split boundaries use `consumption_ts = timestamp - 1h` so midnight `2014-01-01 00:00:00` belongs to Dec 31, 2013 (`train`), not `validation`.
2. **Pre-Activation vs. Post-Activation Zeros:** Pre-activation `0.0` blocks are masked to `NaN` (`SQL NULL`) in Module 2; legitimate post-activation `0.0` readings stay `0.0`.
3. **Allowlist Guardrails:** Module 3's `MODEL_FEATURE_ALLOWLIST` explicitly lists 34 predictors and asserts zero overlap with `FORBIDDEN_LEAKAGE_COLUMNS` (`load_kw`, `split`, `is_valid_target`, etc.).
4. **Out-of-Sample Residual Isolation:** Module 5 fits Isolation Forest and MAD statistics on `Jan–Mar 2014` validation residuals (never training residuals, never Jul–Dec test residuals), calibrates `|robust_z| >= 4.0` on `Apr–Jun 2014`, and evaluates once on `Jul–Dec 2014`.
5. **Read-Only Dashboard Persistence:** Module 7 queries PostgreSQL inside `SET TRANSACTION READ ONLY` sessions and replays single-hour forecasts strictly from `timestamp < target_ts`.

---

## 3. Detailed Module Summaries

For deep per-module walkthroughs, refer to:
- [`documentation/Module_02_Preprocessing.md`](Module_02_Preprocessing.md)
- [`documentation/Module_03_EDA_and_Feature_Engineering.md`](Module_03_EDA_and_Feature_Engineering.md)
- [`documentation/Module_04_Forecasting.md`](Module_04_Forecasting.md)
- [`documentation/Module_05_Anomaly_Detection.md`](Module_05_Anomaly_Detection.md)
- [`documentation/Module_06_PostgreSQL_Integration.md`](Module_06_PostgreSQL_Integration.md)
- [`documentation/Module_07_Dashboard.md`](Module_07_Dashboard.md)
