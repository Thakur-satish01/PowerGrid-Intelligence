# PowerGrid Intelligence — 5-Minute Live Demonstration Script

**Target Duration:** 5:00 minutes  
**Audience:** Academic Viva Panel / Technical Interviewers

---

## [0:00 – 0:45] Problem, Objective & Honest Dataset Scope
- **Opening:** "Good morning. I am presenting **PowerGrid Intelligence**, an end-to-end electricity load forecasting and residual-based anomaly detection system built across seven modular engineering stages."
- **Problem:** "Raw smart-meter loads swing wildly across hours, seasons, and customer scales—from `1.7 kW` to `501 kW`—so static load thresholds create constant false alarms. By forecasting expected demand first and scoring *forecast residuals* with Isolation Forest plus per-meter statistical validation, we separate real deviations from normal diurnal cycles."
- **Dataset Honesty:** "For transparency, this independent academic prototype uses 15 customer meters (`MT_001`–`MT_015`) from the public **UCI ElectricityLoadDiagrams20112014** dataset (`525,960` hourly records in Portuguese local time), not Delhi Transco operational substation data."

---

## [0:45 – 1:45] Data Engineering, Leakage Prevention & Architecture
- *(Show Architecture diagram / Module 2–3 summary or Executive Overview in Streamlit)*
- **Key Points:**
  1. "Raw 15-minute data (`140,256 × 16`) is selectively loaded in `float32` (`9.10 MiB`), pre-activation zeros are masked to `NaN` rather than imputed, legitimate post-activation zeros (`2,789` hourly) are preserved, and Portuguese DST transition dates (`2,880` rows) are conservatively flagged while retaining the complete `35,064`-hour-per-meter grid."
  2. "Using right-endpoint interval attribution (`timestamp - 1h`), we engineered `34` strictly causal features (`calendar`, `sin/cos` cyclical, `1–168h` lags, and `shift(1)` rolling stats) across strict chronological splits: Train (`2012–2013`), Validation (`Jan–Jun 2014`), and Held-Out Test (`Jul–Dec 2014`)."

---

## [1:45 – 2:45] XGBoost Forecasting & Historical Replay Demo
- *(Navigate to **Load Forecasting** & **Model Performance** pages in Streamlit)*
- **Key Points:**
  1. "We benchmarked Persistence (`lag_1h`), Daily (`lag_24h`), and Weekly (`lag_168h`) baselines on identical eligible rows, then tuned 8 controlled XGBoost configs on Validation MAE—selecting `cfg_03_deep_d8_reg` (`best_iteration = 944`)."
  2. "On `65,865` held-out Test observations, XGBoost achieved **MAE `4.5578 kW`** (`43.53%` lower than Persistence and `50.85%` lower than Daily Seasonal), **RMSE `7.8637 kW`**, **WAPE `6.1462%`**, and **$R^2 = 0.9891$**."
  3. "I want to highlight an honest metric finding: unweighted **MAPE is `10.5069%`** (above the `6.2%` target), because tiny meters like `MT_001` have `0.95 kW` MAE yet `50.82%` MAPE near standby loads, whereas volume-weighted WAPE (`6.15%`) and 7 of 15 meters are below `6.2%`."
- *(Click **Run Historical Forecast Replay** on `MT_004`)*: "Here we compute the 34 features live from PostgreSQL using strictly prior hours (`< target_ts`), reproducing the saved prediction (`95.3496 kW`) within `2e-06 kW`."

---

## [2:45 – 3:45] Two-Stage Anomaly Detection & Benchmark Honesty
- *(Navigate to **Model Performance -> Semi-Synthetic Anomaly Benchmark** & **Anomaly Monitoring**)*
- **Key Points:**
  1. "Because UCI has no theft ground truth, we fit per-meter **Median / MAD** and **Isolation Forest** on `Jan–Mar 2014`, calibrated Stage-2 `|robust_z| >= 4.0` on a `1%` semi-synthetic `Apr–Jun 2014` benchmark (`seed=101`), and froze evaluation on `Jul–Dec 2014` (`seed=202`)."
  2. "Stage-2 validation cut false positives nearly in half—from `3,060` to `1,548` (**`49.41%` false alarm reduction**, exceeding the `35%` goal), raising F1 from `28.74%` to `42.08%` at `89.23%` recall. Pooled precision reached `27.53%` (below the `89%` target) due to the `1%` base rate and unlabelled tail anomalies in UCI data."
  3. "On unmodified Jul–Dec 2014 data (`Anomaly Monitoring` page), the detector flags `3,091` candidates and `1,565` validated statistical alerts (`1,017` high, `548` medium)—clearly labeled as **unverified statistical alerts** requiring human review, not confirmed theft."

---

## [3:45 – 4:35] PostgreSQL 17 Integration & Optimization
- *(Navigate to **Database Analytics** page)*
- **Key Points:**
  1. "All `722,496` snapshot rows live in 5 normalized PostgreSQL 17 tables (`meters`, `hourly_energy`, `forecast_predictions`, `anomaly_monitoring`, `model_metrics`) loaded idempotently via Psycopg 3 `COPY` + `ON CONFLICT`."
  2. "SQL-computed Test MAE (`4.5578 kW`) and RMSE (`7.8637 kW`) match Python (`diff = 0.0`)."
  3. "Partial B-tree indexes cut high-severity alert retrieval from `2.804 ms` to `0.283 ms` (`9.91×` faster) and cross-meter aggregation from `26.733 ms` to `11.791 ms`, while PostgreSQL rightly kept `Seq Scan` on `50.4%`-selectivity test split scans."
  4. *(Click **Execute Read-Only SQL Query**)*: "Every dashboard query runs inside `SET TRANSACTION READ ONLY` with bound parameters."

---

## [4:35 – 5:00] Testing, Reproducibility & Closing
- **Closing:** "The repository includes `56` automated `pytest` tests (`50` unit tests + `6` isolated-schema PostgreSQL and Streamlit `AppTest` integration tests), reproducible `.env.example` / `requirements.txt` (`Python 3.14.11`), and clean modular separation ready for production hardening (TLS, read-only DB role, and real utility ground-truth feedback). Thank you—I am ready for your questions."
