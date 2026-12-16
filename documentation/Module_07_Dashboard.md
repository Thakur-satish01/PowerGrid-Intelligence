# Module 7: Interactive Streamlit & Plotly Dashboard

**Project:** PowerGrid Intelligence — AI-Based Electricity Load Forecasting and Intelligent Anomaly Detection System  
**Entrypoint:** [`app.py`](../app.py)  
**Configuration:** [`.streamlit/config.toml`](../.streamlit/config.toml)  
**Dashboard Package:** [`dashboard/utils.py`](../dashboard/utils.py), [`dashboard/services.py`](../dashboard/services.py), [`dashboard/components.py`](../dashboard/components.py), [`dashboard/charts.py`](../dashboard/charts.py), and 7 views in `dashboard/views/`  
**Tests & Report:** [`tests/test_dashboard.py`](../tests/test_dashboard.py), [`tests/test_dashboard_services.py`](../tests/test_dashboard_services.py), [`results/dashboard_report.json`](../results/dashboard_report.json)

---

## 1. Layered Architecture & File Responsibilities

We separated UI presentation, application services, database access, and ML inference into four clean layers:

1. **Presentation Entrypoint & Views (`app.py`, `dashboard/views/*.py`, `dashboard/components.py`, `dashboard/charts.py`):**
   - `app.py`: Configures page layout (`wide`), sidebar navigation (`st.radio`), cache-refresh control, DB connection badge, and routes to the 7 views.
   - `overview.py`: Full-dataset KPIs, held-out forecast & semi-synthetic benchmark summary, hourly/monthly load patterns, baseline comparison, severity breakdown, and data quality summary.
   - `electricity_analytics.py`: SQL-aggregated single/multi-meter exploration, Hourly/Daily/Monthly views, coverage-aware kWh accounting, weekday vs weekend curves, histogram, and CSV download.
   - `forecasting.py`: Saved `forecast_predictions`, matching-scope SQL lag baselines, residual/error series, scatter plot, meter-wise WAPE, CSV export, and **Historical Forecast Replay**.
   - `anomalies.py`: Unlabelled `anomaly_monitoring` filterable by meter, date range, severity, and alert stage (`Validated Alerts Only` vs `All Candidate Alerts`), daily trends, load/Z-score/IF overlays, and review-reason export.
   - `model_performance.py`: Separate Forecasting vs Semi-Synthetic Anomaly evaluation tabs, transparent target outcome audit, confusion matrices, PR curve, and calibration threshold sensitivity.
   - `database_analytics.py`: Live PostgreSQL telemetry, table/index sizes, `EXPLAIN ANALYZE` benchmarks, integrity/parity verification, and 4 whitelisted read-only SQL demonstrations.
   - `about.py`: Complete methodology, UCI attribution, honest limitations, and reproduction commands.
2. **Application Service Layer (`dashboard/services.py`):**
   - Manages `@st.cache_resource` DB engine (`get_cached_db_engine`) and trusted XGBoost model bundle (`get_cached_xgboost_bundle`), enforces `SET TRANSACTION READ ONLY` via `read_only_connection()`, bounds queries via `@st.cache_data(ttl=300, max_entries=64)`, executes SQL-side aggregations, and runs `run_historical_forecast_replay()`.
3. **Pure Utilities (`dashboard/utils.py`):**
   - Right-endpoint date conversion (`consumption_date_range_to_timestamps`), meter validation, explicit `Undefined (N/A)` metric formatting, coverage-aware kWh math, CSV serialization, and error-message secret sanitization.
4. **Backend Database & ML Core (`src/`):**
   - Reuses `src/database.py`, `src/database_queries.py`, `src/baseline.py`, `src/evaluation.py`, and `src/feature_engineering.py` with zero pipeline duplication.

---

## 2. Core Engineering Concepts Explained

### A. Streamlit Application Lifecycle & Session State
Unlike traditional single-page SPAs, Streamlit follows a **top-to-bottom script rerun model**: every widget interaction (`st.selectbox`, `st.date_input`, `st.button`) triggers a fresh execution of `app.py` from line 1.
- **`st.session_state`** persists widget values (such as `key="nav_page"`) across reruns for a given user browser session.
- Without caching, every rerun would re-open PostgreSQL connections, reload the 15 MB XGBoost model, and re-run 525k-row queries!

### B. `@st.cache_resource` vs. `@st.cache_data`
- **`@st.cache_resource`** shares unserializable singleton resources across reruns and sessions: our SQLAlchemy `Engine` (connection pool of 5 connections) and loaded `XGBRegressor` (`models/xgboost_forecast.json`).
- **`@st.cache_data(ttl=300, max_entries=64)`** serializes and caches query result DataFrames/dicts keyed by exact filter inputs (`selected_meters`, `start_date_iso`, `end_date_iso`, `aggregation`, `data_source`) with a 5-minute TTL and LRU bound so memory cannot grow unboundedly. Clicking **Refresh Cached Data** invokes `st.cache_data.clear()` without tearing down the DB pool.

### C. Plotly & DataFrames
- Plotly (`plotly.graph_objects` & `plotly.express`) renders interactive WebGL/SVG charts (`Scattergl` for 15k+ scatter points, `connectgaps=False` so `NaN` unavailable periods never draw misleading straight bridges across gaps).
- Pandas DataFrames serve as the clean interchange contract between SQLAlchemy (`pd.read_sql_query`), evaluation helpers, Plotly traces, and `st.download_button` CSV exports.

### D. Right-Endpoint Timestamp & Date Filtering
Every hourly `timestamp` in PostgreSQL is the right endpoint of `(t - 1h, t]`. Selecting consumption dates `[start_date, end_date]` maps to:
$$\text{start\_ts} = \text{start\_date } 01:00:00, \qquad \text{end\_ts} = (\text{end\_date} + 1\text{ day}) \, 00:00:00$$
So selecting `2014-07-01` to `2014-12-31` includes `2014-07-01 01:00:00` through `2015-01-01 00:00:00` (exact `4,416` hours/meter) without attributing midnight `2014-07-01 00:00:00` (which belongs to June 30) to July!

### E. Historical Forecast Replay (Leakage-Free Model Inference)
To verify reproducibility interactively without loading the 140 MB `features.csv`:
1. Query **only** the 168 strictly prior hours (`target_ts - 168h` to `target_ts - 1h`) from `hourly_energy`.
2. Reconstruct all 34 `MODEL_FEATURE_ALLOWLIST` features in exact `forecast_metadata.json` order (using calendar features from `target_ts - 1h` and lags/rolling stats strictly `< target_ts`).
3. Run `model.predict(X_replay)` (`best_iteration = 944`) + `max(0.0, pred)`.
4. Compare `replay_predicted_kw` (`95.349632 kW`) against the saved PostgreSQL prediction (`95.349630 kW`, diff `2e-06 kW`) and reveal `actual_load_kw` (`97.05285 kW`) strictly for retrospective comparison.

### F. Database Security & Local Deployment
- Server binds strictly to `127.0.0.1` with CORS & XSRF protections enabled (`.streamlit/config.toml`).
- All dashboard queries run inside `SET TRANSACTION READ ONLY` sessions with bound SQLAlchemy parameters; Page 6 permits only 4 static whitelisted read-only SQL queries.
- **Security Limitation:** Local `.env` uses `password_configured=false` (local Homebrew trust auth). Before any non-local or multi-user deployment, require SCRAM-SHA-256 passwords, TLS, and a dedicated read-only PostgreSQL role (`GRANT SELECT ON ...`).

### G. Application Testing (`AppTest`)
`streamlit.testing.v1.AppTest` executes `app.py` headlessly in Python, letting automated pytest tests switch `nav_page` across all 7 pages, click buttons (`btn_run_predefined_sql`, `btn_replay`), and assert zero uncaught exceptions—while mocked DB outage tests verify graceful error UI fallback.

---

## 3. Technical Interview & Viva Questions (22 Q&As)

1. **Why separate `@st.cache_resource` from `@st.cache_data` in Streamlit?**  
   *Answer:* `@st.cache_resource` returns the exact shared singleton object (SQLAlchemy `Engine` connection pool, loaded XGBoost model) without copying, whereas `@st.cache_data` copies/hashes immutable data outputs (DataFrames, dicts) per unique filter argument tuple with TTL/LRU eviction.

2. **What happens during a Streamlit widget click, and why does that affect DB performance?**  
   *Answer:* Every widget change reruns `app.py` top-to-bottom. Without connection pooling and `@st.cache_data`, each slider adjustment would re-create DB connections and re-query 525k rows.

3. **Why run SQL aggregations in PostgreSQL instead of loading `hourly_energy.csv` into Pandas on startup?**  
   *Answer:* Loading 525,960 rows into Pandas on startup wastes memory and CPU; PostgreSQL computes `AVG`, `MIN`, `MAX`, `STDDEV_SAMP`, and `DATE_TRUNC` in `~18 ms` over indexed pages and returns only 365 daily rows to the browser.

4. **How do you enforce read-only safety when a dedicated read-only DB user isn't configured yet?**  
   *Answer:* Execute every dashboard query inside a session that immediately issues `SET TRANSACTION READ ONLY` and rolls back on close, causing PostgreSQL itself to reject any `INSERT`/`UPDATE`/`DELETE`/`DDL` attempt (`ReadOnlySqlTransaction`).

5. **Why disable free-form SQL text boxes even in internal dashboards?**  
   *Answer:* Arbitrary SQL inputs create severe privilege-escalation, denial-of-service (`CROSS JOIN` Cartesian bombs), and injection risks. Offering a static whitelist of predefined read-only queries gives transparency with zero attack surface.

6. **How does `consumption_date_range_to_timestamps` handle right-endpoint midnight intervals?**  
   *Answer:* A day `D`'s consumption spans `(D 00:00, D+1 00:00]`, whose hourly timestamps are `D 01:00` through `(D+1) 00:00`. Adding `+1h` to `start_date` and `+1 day` to `end_date` prevents accidentally pulling `D 00:00` (prior day's 23:00–24:00) or missing `D`'s final hour!

7. **Why use `connectgaps=False` on Plotly time-series lines?**  
   *Answer:* If `load_kw` is `NaN` during pre-activation or DST exclusions, `connectgaps=True` draws a fake straight line across days of missing data; `connectgaps=False` visually shows the gap honestly.

8. **How do you convert hourly average power (kW) into energy (kWh) when hours are missing?**  
   *Answer:* Each valid 1-hour average power reading contributes `load_kw * 1h` kWh. Missing (`NaN`) hours must NOT be filled with `0.0`; instead we sum valid hours and explicitly display `coverage_pct = valid_hours / expected_hours * 100`.

9. **In Historical Forecast Replay, why query `timestamp < target_ts` strictly?**  
   *Answer:* To guarantee zero target leakage: `actual_load_kw` at `target_ts` is queried separately *only* for retrospective comparison after `model.predict(X_replay)` finishes.

10. **Why did `replay_predicted_kw` (`95.349632`) differ by `2e-06 kW` from `saved_predicted_kw` (`95.349630`)?**  
    *Answer:* Module 4 saved `forecast_predictions.csv` in `float32` (~7 significant decimal digits), whereas `DOUBLE PRECISION` in PostgreSQL and `float32` formatting round at the 6th decimal place (`0.000002 kW` = 2 millionths of a kW).

11. **Why use `Scattergl` instead of `Scatter` for the 15,000-point Predicted vs Actual plot?**  
    *Answer:* SVG `Scatter` creates 15,000 DOM nodes, lagging the browser; `Scattergl` renders points on a hardware-accelerated WebGL canvas smoothly.

12. **How do you prevent `Undefined` MAPE from crashing or showing fake numbers on zero-load selections?**  
    *Answer:* `compute_mape` evaluates strictly on `y_true > 0` and returns `None` when no positive actuals exist; `format_metric_value(None)` displays `"Undefined (N/A)"` explicitly.

13. **Why separate `db_execution_ms` from `total_response_ms` in `dashboard/services.py`?**  
    *Answer:* Isolates PostgreSQL query latency (`~10–18 ms`) from Pandas transformation, baseline evaluation, and serialization overhead so bottlenecks are diagnosed accurately.

14. **Why must `AppTest.from_file(...)` receive an absolute path from `Path(__file__).resolve().parent.parent / "app.py"`?**  
    *Answer:* Streamlit's `AppTest.from_file` resolves relative paths relative to the caller test file (`tests/`), not the process working directory!

15. **What is the difference between `st.cache_data.clear()` and restarting the Streamlit server?**  
    *Answer:* `st.cache_data.clear()` evicts cached query results on demand while keeping `@st.cache_resource` connection pools and loaded ML models warm in RAM.

16. **Why bind Streamlit to `127.0.0.1` and keep `enableCORS = true` and `enableXsrfProtection = true`?**  
    *Answer:* Binding to `127.0.0.1` prevents unintended LAN/network exposure of a local trust-auth prototype, while CORS and XSRF tokens protect against cross-origin request forgery.

17. **Why must Page 5 explicitly note that Stage-1 and Stage-2 share the same PR-AUC (`0.4953`)?**  
    *Answer:* PR-AUC evaluates the continuous `-score_samples()` ranking across all thresholds. Stage 2 applies a binary Z-score filter (`|Z| >= 4.0`) to Stage-1 alerts rather than re-ranking all 65,865 observations, so continuous PR-AUC remains identical.

18. **Why does Page 4 label `1,565` validated alerts as "unverified statistical alerts" instead of "detected anomalies/theft"?**  
    *Answer:* Because the UCI dataset lacks ground-truth labels, statistical outliers could be legitimate operational spikes, holidays, or meter resets rather than confirmed theft or equipment faults.

19. **How does `validate_meter_selection` prevent SQL/parameter bugs?**  
    *Answer:* It validates selected strings against the registered `available_meters` tuple from PostgreSQL before any query runs, rejecting empty or unknown meter IDs cleanly.

20. **Why does Page 3 compute matching-scope baselines via SQL `LAG()` on `hourly_energy` instead of loading `features.csv`?**  
    *Answer:* Reading `140 MB` `features.csv` on every filter change would add multi-second I/O overhead; SQL `LAG(CASE WHEN is_valid_target THEN load_kw END, k)` computes identical causal lags inside PostgreSQL in milliseconds.

21. **How does `sanitize_error_message` protect security in UI error banners?**  
    *Answer:* Any exception text containing a database URI pattern (`postgresql...@...`) is replaced with a generic connection hint so credentials or internal host strings never render in the browser.

22. **What steps would be required before deploying this prototype to production?**  
    *Answer:* Provision a dedicated read-only PostgreSQL role with SCRAM-SHA-256 password + SSL/TLS, move secrets to a secret manager, add user authentication (SSO/OAuth) in front of Streamlit, add watchdog/metrics logging, and connect to verified ground-truth meter events.
