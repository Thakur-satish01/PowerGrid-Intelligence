# PowerGrid Intelligence — System Architecture

---

## 1. High-Level Pipeline Architecture

```mermaid
flowchart TB
    subgraph Offline_ML_Pipeline["Offline Batch Data & ML Pipeline (Modules 1–5)"]
        RAW["data/raw/LD2011_2014.txt\n370 meters, 15-min, European CSV"]
        M1["src/inspect_data.py\nSelective 15-meter float32 load"]
        M2["src/preprocessing.py\nActivation detection + DST flagging + 1h mean"]
        HE["data/processed/hourly_energy.csv\n525,960 rows x 7 cols"]
        M3A["src/eda.py\nTrain-only EDA (234,811 valid rows)"]
        M3B["src/feature_engineering.py\n34 causal features + chronological splits"]
        FE["data/processed/features.csv\n525,960 rows x 43 cols"]
        M4["src/forecasting.py\n3 baselines + 8 XGBoost configs"]
        XGB["models/xgboost_forecast.json\n+ forecast_metadata.json"]
        M5["src/optimization.py\nIF + MAD calibration + monitoring"]
        IF["models/isolation_forest.joblib\n+ anomaly_metadata.json"]

        RAW --> M1 --> M2 --> HE
        HE --> M3A
        HE --> M3B --> FE
        FE --> M4 --> XGB
        M4 --> M5 --> IF
    end

    subgraph Storage_Layer["PostgreSQL 17 Relational Layer (Module 6)"]
        ING["src/database_ingestion.py\nTEMP staging + Psycopg 3 COPY + ON CONFLICT"]
        DB[("powergrid_intelligence\n722,496 total rows")]
        DAL["src/database_queries.py\nParameterized SQL DAL"]
        HE --> ING
        M4 --> ING
        M5 --> ING
        ING --> DB --> DAL
    end

    subgraph Presentation_Layer["Interactive Dashboard (Module 7)"]
        SVC["dashboard/services.py\n@st.cache_resource + @st.cache_data\nSET TRANSACTION READ ONLY"]
        UI["app.py + dashboard/views/*\n7 Streamlit + Plotly Pages"]
        DAL --> SVC --> UI
        XGB -.->|"Historical Forecast Replay\n(< target_ts features only)"| SVC
    end
```

---

## 2. Relational Database Schema (`sql/schema.sql`)

```mermaid
erDiagram
    METERS ||--o{ HOURLY_ENERGY : "meter_id (FK, RESTRICT)"
    HOURLY_ENERGY ||--o| FORECAST_PREDICTIONS : "(meter_id, timestamp) (FK, RESTRICT)"
    FORECAST_PREDICTIONS ||--o| ANOMALY_MONITORING : "(meter_id, timestamp) (FK, RESTRICT)"

    METERS {
        text meter_id PK
        timestamp estimated_activation_ts
        text dataset_source
        text unit
        smallint sampling_interval_minutes
    }
    HOURLY_ENERGY {
        text meter_id PK, FK
        timestamp timestamp PK
        double_precision load_kw
        smallint valid_readings
        boolean is_active
        boolean is_dst_affected
        boolean is_valid_target
    }
    FORECAST_PREDICTIONS {
        text meter_id PK, FK
        timestamp timestamp PK, FK
        text split
        double_precision actual_load_kw
        double_precision predicted_load_kw
        double_precision residual_kw
        double_precision absolute_error_kw
        text model_version
    }
    ANOMALY_MONITORING {
        text meter_id PK, FK
        timestamp timestamp PK, FK
        double_precision observed_load_kw
        double_precision predicted_load_kw
        double_precision residual_kw
        double_precision robust_z_score
        double_precision isolation_forest_score
        boolean candidate_alert
        boolean validated_alert
        text severity
        text suggested_review_reason
        text detector_version
    }
    MODEL_METRICS {
        text metric_id PK
        text model_name
        text evaluation_scope
        jsonb metrics
        jsonb provenance
    }
```

---

## 3. Temporal & Security Boundaries

1. **Chronological Split Partitioning (Consumption Time = `timestamp - 1h`):**
   - `2011`: `pre_train` (`131,400` rows, `0` eligible)
   - `2012–2013`: `train` (`263,160` total, `234,742` eligible) — XGBoost fitting & EDA
   - `Jan–Mar 2014`: `validation` / `detector_fit` (`32,025` eligible) — XGBoost early stopping + Isolation Forest & MAD fitting
   - `Apr–Jun 2014`: `validation` / `calibration` (`32,760` eligible) — XGBoost early stopping + Stage-2 `|robust_z|` calibration
   - `Jul–Dec 2014`: `test` / `final_evaluation` (`65,865` eligible) — Held-out evaluation & unlabelled monitoring
2. **Security Controls:**
   - Credentials loaded strictly from `.env` via `python-dotenv`; secrets excluded via `.gitignore` and masked in `DatabaseConfig.__repr__` and `sanitize_error_message`.
   - Streamlit bound to `127.0.0.1`, CORS & XSRF enabled, no free-form SQL input, and every dashboard query wrapped in `SET TRANSACTION READ ONLY`.
   - Model deserialization restricted strictly to trusted local `models/xgboost_forecast.json` and `models/isolation_forest.joblib`.
