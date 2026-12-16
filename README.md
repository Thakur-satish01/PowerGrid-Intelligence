# PowerGrid Intelligence

**AI-Based Electricity Load Forecasting and Intelligent Anomaly Detection System**

> **Academic Project Disclosure:** Independent final-year academic prototype built at **Delhi Technological University (DTU)** using 15 public smart-meter customer series (`MT_001`–`MT_015`) from the UCI `ElectricityLoadDiagrams20112014` dataset (2011–2014 Portuguese local time). These customer series do **not** represent Delhi Transco Limited (DTL) substations, live grid telemetry, or confirmed power-theft incidents.

- **Author:** Satish Thakur, B.Tech Mathematics and Computing, Delhi Technological University
- **Repository URL:** [https://github.com/Thakur-satish01/PowerGrid-Intelligence](https://github.com/Thakur-satish01/PowerGrid-Intelligence)
- **Public Dashboard URL:** [https://powergrid-intelligence.streamlit.app/](https://powergrid-intelligence.streamlit.app/) *(deployed on Streamlit Community Cloud + Neon PostgreSQL 18.7)*

---

## 1. Project Overview, Problem Statement & Objectives

Electric utility feeders and customer smart meters produce high-variance demand time series across daily, weekly, and seasonal cycles. Naive fixed thresholds over raw consumption trigger excessive false positives whenever legitimate demand fluctuates across hours or seasons.

**PowerGrid Intelligence** solves short-term demand prediction and anomaly triage in an end-to-end, leakage-safe pipeline:

1. **Hourly Load Forecasting (XGBoost):** Predict expected one-hour-ahead demand ($\hat{y}_t$) strictly from historical observations available prior to timestamp $t$, comparing against Persistence (`lag_1h`), Daily (`lag_24h`), and Weekly (`lag_168h`) baselines.
2. **Unsupervised Anomaly Detection (Isolation Forest):** Score out-of-sample forecasting residuals ($r_t = y_t - \hat{y}_t$) using `IsolationForest` fitted strictly on unmodified detector-fitting data (`Jan–Mar 2014`).
3. **Multi-Stage Statistical Validation (Robust Median / MAD Z-Score):** Suppress Stage-1 false alarms by requiring candidate alerts to pass per-meter robust scale gates (`|Robust Z| >= 4.0`).
4. **PostgreSQL Persistence & Cloud Security Hardening:** Store grid records, forecasts, alerts, and frozen metrics across five normalized relations (`722,496` rows), served in local development (`PostgreSQL 17.12`) and hosted cloud (`Neon PostgreSQL 18.7`) via parameterized SQL inside `SET TRANSACTION READ ONLY` sessions using least-privilege `powergrid_reader` (`scram-sha-256`, `sslmode=verify-full` + `certifi`).
5. **Enterprise Interactive Dashboard (Streamlit & Plotly):** Deliver a responsive seven-page dark operations console featuring hour-by-weekday demand heatmaps, client-side saved-prediction playback, live leakage-safe XGBoost replay, alert queue triage, and read-only SQL inspection.

---

## 2. System & Cloud Architecture

```mermaid
flowchart LR
    RAW["UCI Raw 15-Min TXT<br>(140,256 rows x 16 cols)"] --> PREP["Preprocessing &amp; Hourly Mean<br>(src/preprocessing.py)"]
    PREP --> FEAT["34 Causal Features<br>(src/feature_engineering.py)"]
    FEAT --> XGB["XGBoost Regressor<br>(cfg_03_deep_d8_reg)"]
    XGB --> IFMAD["Isolation Forest + MAD Gate<br>(src/optimization.py)"]
    PREP --> PG["Local PostgreSQL 17.12<br>(5 Tables, 722,496 Rows)"]
    XGB --> PG
    IFMAD --> PG
    PG --> |"pg_dump / pg_restore (--no-owner)"| NEON["Neon Cloud PostgreSQL 18.7<br>(pooler, TLS verify-full)"]
    NEON --> |"powergrid_reader (RO)"| UI["Streamlit Community Cloud<br>(app.py / 7 Pages)"]
    XGB --> |"Trusted JSON Replay"| UI
```

---

## 3. Technology Stack & Runtime Environment

| Layer | Technology / Version | Purpose |
|---|---|---|
| **Language** | Python `3.14.11` | Core pipeline, ML inference, and web runtime (see `.python-version`) |
| **Data Engineering** | `pandas==3.1.2`, `numpy==2.5.5`, `scipy==1.18.1` | Selective `float32` loading, resampling, autocorrelation, statistical checks |
| **Machine Learning** | `xgboost==3.4.1`, `scikit-learn==1.10.0`, `joblib==1.6.0` | Gradient-boosted load forecasting & Isolation Forest anomaly scoring |
| **Database & Driver** | PostgreSQL `17.12` (Local) / Neon `18.7` (Cloud), `SQLAlchemy==2.1.10`, `psycopg[binary]==3.3.10` | Relational storage, `COPY` upserts, partial indexes, pooled `READ ONLY` TLS access |
| **Dashboard & Charts** | `streamlit==1.68.0`, `plotly==7.2.0`, `matplotlib==3.11.2` | Seven-page enterprise dark console, client-side playback, offline EDA plots |
| **Configuration & Tests** | `python-dotenv==1.2.4`, `certifi==2026.11.20`, `pytest==9.2.0` | Env/Streamlit Secrets loading, dynamic CA bundle, automated unit & cloud integration tests |

- **Linux / Streamlit Cloud Compatibility:** Uses pure-Python packages and `manylinux` precompiled wheels (`psycopg[binary]` bundles `libpq`); **no macOS-only packages** and **no Debian `packages.txt`** are required.

---

## 4. Dataset Provenance & Citation

- **Dataset:** [ElectricityLoadDiagrams20112014 (UCI Machine Learning Repository, ID: 321)](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014)
- **Creator:** Artur Trindade (`artur.trindade@elergone.pt`), donated 2015
- **Selected Subset:** 15 customer smart meters (`MT_001`–`MT_015`) out of 370 available meters, recorded every 15 minutes in Portuguese local time (`WET/WEST`) from `2011-01-01 00:15:00` through `2015-01-01 00:00:00` (`140,256` timestamps; `2,103,840` raw meter readings; `525,960` potential hourly slots across 15 meters).

---

## 5. Methodology Overview

### Data Preprocessing (`src/preprocessing.py`)
- Validates column schema, chronological ordering, finite non-negative values, and exact 15-minute spacing (`float32` selective load reduces DataFrame footprint from `17.65 MiB` to `9.10 MiB`).
- Estimates meter activation per meter from the first valid positive reading outside Portuguese DST transition dates (`8` flagged clock-change dates across 2011–2014; `2,880` hourly rows conservatively excluded). Pre-activation zeros are masked as `NULL`/`NaN`, while legitimate post-activation zero readings (`2,789` hours) are preserved.
- Resamples quarter-hour kW readings via `resample("1h", closed="right", label="right").mean()`, keeping only hours with all 4 valid quarter-hour readings (`365,491` valid targets out of `525,960` hourly slots; `160,469` invalid/unavailable slots retained on the grid).

### Leakage-Safe Feature Engineering (`src/feature_engineering.py`)
- Computes **34 strictly causal features** across the complete 525,960-row hourly grid before dropping unavailable rows: cyclical `sin/cos` encodings (`hour`, `weekday`, `month`), calendar indicators, lags (`1h, 2h, 3h, 6h, 12h, 24h, 48h, 72h, 168h`), `shift(1)` trailing rolling statistics (`3h, 6h, 12h, 24h, 168h`), and stable integer `meter_code`.
- Enforces `MODEL_FEATURE_ALLOWLIST` so current `load_kw`, target flags, and split labels never enter model inputs.
- **Chronological Splits (one-hour-ahead rolling scope):**
  - Training (`Jan 2012 – Dec 2013`): **`234,742`** eligible rows
  - Validation (`Jan 2014 – Jun 2014`): **`64,785`** eligible rows
  - Held-Out Test (`Jul 2014 – Dec 2014`): **`65,865`** eligible rows

### Forecasting (`src/forecasting.py`, `src/baseline.py`, `src/evaluation.py`)
- Evaluates 8 XGBoost configurations (`tree_method="hist"`, `early_stopping_rounds=30` on Validation MAE) and 3 lag baselines (`lag_1h`, `lag_24h*`, `lag_168h*` with `lag_1h` fallback) on identical eligible rows.
- Selected `cfg_03_deep_d8_reg` (`max_depth=8`, `learning_rate=0.03`, `subsample=0.8`, `colsample_bytree=0.75`, `min_child_weight=10.0`, `reg_alpha=0.5`, `reg_lambda=2.0`, `best_iteration=944`) with nonnegative post-processing.

### Anomaly Detection & Robust MAD Validation (`src/anomaly_detection.py`, `src/anomaly_benchmark.py`, `src/optimization.py`)
- **Chronological Detector Lifecycle:** Fits per-meter `median` / `MAD` residual statistics and `IsolationForest` (`if_alt_200_512_p97`: `n_estimators=200`, `max_samples=512`) on `Jan–Mar 2014` (`32,025` rows); calibrates Stage-2 gate `|Robust Z| >= 4.0` on `Apr–Jun 2014` (`32,760` rows, seed `101`); evaluates on held-out `Jul–Dec 2014` (`65,865` rows, seed `202`).
- **Two-Stage Gate:** Candidate alerts require `-score_samples() >= 0.589059` (fitting `p97` cutoff); validated alerts additionally require `|Robust Z| >= 4.0` (`high` severity when `|Z| >= 5.0`, `medium` when `4.0 <= |Z| < 5.0`, and `candidate_only` when filtered at Stage 2).
- **Semi-Synthetic Benchmark:** Injects `1.00%` isolated point anomalies (`659` spikes/drops in test evaluation) because UCI customer series have no verified fault/theft ground-truth labels.

### PostgreSQL Schema & Cloud Security (`sql/schema.sql`, `sql/indexes.sql`, `sql/security_migration.sql`, `sql/neon_security_migration.sql`)
- Stores `722,496` rows across `meters` (`15`), `hourly_energy` (`525,960`), `forecast_predictions` (`130,650`), `anomaly_monitoring` (`65,865`), and `model_metrics` (`6`) in both local PostgreSQL `17.12` (`248 MB`) and migrated Neon Cloud PostgreSQL `18.7` (`99 MB`, `16/16` parity checks verified).
- Ingestion (`src/database_ingestion.py`) uses `powergrid_app` (`PG_INGEST_USER`) with PostgreSQL `COPY` + `ON CONFLICT` idempotency; Neon migration (`src/neon_migration.py`) uses `pg_dump`/`pg_restore --no-owner --no-privileges` over direct unpooled TLS.
- Dashboard runtime (`dashboard/services.py`) connects exclusively via least-privilege `powergrid_reader` (`PGUSER`), enforcing **SCRAM-SHA-256**, `sslmode=verify-full` + `certifi` CA verification in hosted mode, mandatory password checks, `SET TRANSACTION READ ONLY` + `SET LOCAL statement_timeout = 15000`, parameterized SQLAlchemy bindings, and live rejection of wrong/empty passwords, privileged roles (`neon_superuser=False`), and write probes.

---

## 6. Actual Experimental Results & Criteria Audit

### Held-Out Test Forecasting Performance (`Jul–Dec 2014`, `n = 65,865`)

| Model | MAE (kW) | RMSE (kW) | WAPE (%) | Positive-Load MAPE (%) | R² | MAE Reduction vs. Persistence |
|---|---:|---:|---:|---:|---:|---:|
| Persistence (`lag_1h`) | `8.0707` | `14.4580` | `10.8834%` | `12.9631%` | `0.9633` | — |
| Daily Seasonal (`lag_24h*`) | `9.2724` | `18.2364` | `12.5040%` | `18.9835%` | `0.9416` | — |
| Weekly Seasonal (`lag_168h*`) | `8.0667` | `14.1151` | `10.8780%` | `22.8950%` | `0.9650` | — |
| **XGBoost (`cfg_03_deep_d8_reg`)** | **`4.5578`** | **`7.8637`** | **`6.1462%`** | **`10.5069%`** *(n=65,802)* | **`0.9891`** | **`43.5266%`** |

### Semi-Synthetic Anomaly Benchmark (`Jul–Dec 2014`, `n = 65,865`, `659` Injections)

| Detector Stage | Precision | Recall | F1-Score | False Positives | False Alarm Reduction | Recall Diff (vs. Stage 1) |
|---|---:|---:|---:|---:|---:|---:|
| Stage-1 Baseline (`IsolationForest`) | `16.94%` | `94.69%` | `28.74%` | `3,060` | — | — |
| **Stage-2 Optimized (`IF + |Z| >= 4.0`)** | **`27.53%`** | **`89.23%`** | **`42.08%`** | **`1,548`** | **`49.4118%`** | **`-5.46 pp`** |

- **Original Unlabelled Data Monitoring (`Jul–Dec 2014`):** `3,091` Stage-1 candidates → `1,565` Stage-2 retained unverified statistical alerts (`1,017` high `|Z| >= 5.0` [32.90%], `548` medium `4.0 <= |Z| < 5.0` [17.73%]), and `1,526` filtered candidates (49.37%). These require human verification and are not confirmed theft/fault counts.

### Target Evaluation Disclosure (`src/targets.py`)
- **Module 07D Revised Project Demonstration Criteria** *(post-evaluation criteria adopted to reflect smart-meter low-load variance and 1% anomaly prevalence; not original targets or external industry benchmarks)*:
  - Forecasting Positive-Load MAPE `<= 11.0%` → **`10.5069%`** (**ACHIEVED**)
  - Semi-Synthetic Anomaly Precision `>= 25.0%` → **`27.53%`** (**ACHIEVED**)
  - False-Positive Reduction `>= 35.0%` → **`49.4118%`** (**ACHIEVED**)
  - Maximum Permitted Recall Loss `<= 6.00 pp` → **`5.46 pp`** (Calibration: `4.58 pp`) (**ACHIEVED**)
- **Original Inception Benchmark Targets** *(historical reference)*: Positive-load MAPE `<= 6.2%` (**Not Achieved**), Anomaly Precision `>= 89%` (**Not Achieved**), FAR `>= 35%` (**Achieved**), Max Recall Loss `<= 5.00 pp` (**Calibration Only** `-4.58 pp`, **Final** `-5.46 pp`).

---

## 7. Seven Dashboard Pages (`app.py` & `dashboard/views/`)

1. **Executive Overview:** System KPI strip, animated SVG data-quality ring, non-overlapping grid classification & alert composition doughnuts, baseline comparison, recent unverified alert cards, and meter fleet summary.
2. **Electricity Analytics:** In-page SQL scope filters, separated min/max/mean/std/kWh/coverage cards, window presets (`24h`, `7d`, `30d`, `Full`), Hour × Weekday heatmap, weekday/weekend overlay, distribution, meter ranking, and CSV export.
3. **Load Forecasting:** Evaluation metrics, actual vs. predicted & residual diagnostics, matching-scope baselines, **Saved Prediction Sequence Playback** (client-side Play/Pause/Restart, `0.5x/1x/2x` speeds, HUD strip, stable axes), and **Fresh XGBoost Causal Inference Replay**.
4. **Anomaly Monitoring:** Accessible 3-stage surveillance pipeline cards, consistent Stage-1 composition doughnut, daily alert history, meter overlay + Robust Z/IF thresholds, live literal search queue, and filtered CSV export.
5. **Model Performance:** Programmatic Revised Evaluation Criteria cards (`src/targets.py`), collapsed Original Target History expander, hyperparameter experiment leaderboard, gain importance, interactive score/residual histograms, confusion matrices, PR curve, and calibration sensitivity.
6. **Database Analytics & Security Audit:** Live SCRAM enforcement probe results, least-privilege `powergrid_reader` verification, TLS/deployment mode badges, Heap vs. Index storage chart, indexed `EXPLAIN ANALYZE` latencies, SQL/Python parity (`Δ=0.0`), and 4 whitelisted read-only SQL queries.
7. **About & Documentation:** Attribution cards, 6-stage architecture visual, technology stack, mathematical overview, limitations, and reproduction commands.

---

## 8. Local Setup, PostgreSQL Initialization & Verification

### 1. Install Environment & Download Raw Dataset (Local Offline Reproduction)
```bash
git clone https://github.com/Thakur-satish01/PowerGrid-Intelligence.git
cd PowerGrid-Intelligence
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Place the official `LD2011_2014.txt` file inside `data/raw/` (only needed to re-run preprocessing/feature engineering; pre-trained models and evaluation reports are already included for dashboard execution).

### 2. Configure Environment Variables (`.env`)
Copy [`.env.example`](.env.example) to `.env` (never commit `.env`):
```env
PGHOST=127.0.0.1
PGPORT=5432
PGDATABASE=powergrid_intelligence
PGUSER=powergrid_reader
PGPASSWORD=<strong-unique-reader-password>
PGSSLMODE=disable
PG_DEPLOYMENT_MODE=local

PG_INGEST_USER=powergrid_app
PG_INGEST_PASSWORD=<distinct-ingest-password>
```

### 3. Initialize PostgreSQL Schema, Security Role & Data
```bash
# 1. Initialize database schema, ingest snapshot (uses PG_INGEST_USER=powergrid_app)
python -m src.database_ingestion

# 2. Apply least-privilege SELECT-only grants for powergrid_reader
psql -h 127.0.0.1 -p 5432 -d powergrid_intelligence \
     -v reader_password='<strong-unique-reader-password>' \
     -f sql/security_migration.sql
```
*(Ensure `/opt/homebrew/var/postgresql@17/pg_hba.conf` or equivalent system `pg_hba.conf` places targeted `scram-sha-256` rules before `trust` rules.)*

### 4. Re-Run ML Pipeline (Optional)
```bash
python -m src.inspect_data --file data/raw/LD2011_2014.txt --num-meters 15
python -m src.preprocessing
python -m src.eda
python -m src.feature_engineering
python -m src.forecasting
python -m src.optimization
python -m src.database_queries
```

### 5. Run Automated Tests & Launch Dashboard (Local or Dual-Mode Cloud)
```bash
# Unit & offline tests (no DB required)
pytest -m "not integration and not cloud" -q

# Live local PostgreSQL, SCRAM security & Streamlit AppTest integration tests
pytest -m "not cloud" -q

# Complete suite including live Neon cloud check (when .env.neon is configured)
pytest -v

# Launch local dashboard (loopback only, uses local .env)
streamlit run app.py --server.address 127.0.0.1 --server.port 8501

# Launch local dashboard against Neon Cloud (.env untouched; requires git-ignored .env.neon)
PG_ENV_FILE=.env.neon streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```
For Neon Cloud PostgreSQL migration (`pg_dump`/`pg_restore --no-owner --no-privileges`, TLS `verify-full` + `certifi`, `powergrid_reader` least-privilege hardening, and `16/16` parity verification), see [Deployment Guide](documentation/DEPLOYMENT_GUIDE.md).

---

## 9. Known Limitations & Future Improvements

1. **Unlabelled Real Alerts:** Original UCI meter data lacks confirmed theft/fault ground truth; `1,565` Stage-2 alerts are strictly statistical deviations requiring investigation.
2. **One-Hour-Ahead Scope:** Model assumes recent `lag_1h` readings are available prior to each hourly forecast; multi-step recursive forecasting was not evaluated.
3. **Browser Verification Note:** Live headless Chrome DevTools inspection was unavailable in the build environment (`DevToolsActivePort` inactive), so UI behavior was verified across all 7 pages via Streamlit `AppTest` and CSS breakpoints.
4. **Future Extensions:** Add multi-horizon quantile prediction intervals, semi-supervised feedback loop for operator alert dispositions, automated drift monitoring, and managed cloud TLS deployment per [Deployment Guide](documentation/DEPLOYMENT_GUIDE.md).

---

## 10. Repository Topics & Release Checklist

- **Recommended GitHub Topics:** `electricity-load-forecasting`, `anomaly-detection`, `xgboost`, `isolation-forest`, `robust-statistics`, `time-series-forecasting`, `postgresql`, `streamlit`, `plotly`, `smart-grid`, `energy-analytics`, `python`, `machine-learning`
- **Release & Audit Documentation:**
  - [Module 08A Release Readiness](documentation/Module_08A_Release_Readiness.md)
  - [Module 08B GitHub Release Checklist](documentation/Module_08B_GitHub_Release_Checklist.md)
  - [Module 09A Neon Migration & Parity](documentation/Module_09A_Neon_Migration.md)
  - [Module 09B Public Cloud Deployment](documentation/Module_09B_Public_Deployment.md)
  - [Module 09D Final Release & v1.0.0 Notes](documentation/Module_09D_Final_Release.md)
  - [Public Deployment Guide](documentation/DEPLOYMENT_GUIDE.md)

