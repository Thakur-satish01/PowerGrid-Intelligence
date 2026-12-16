# Module 09B — Streamlit Community Cloud Deployment & Public Release Readiness

**Project:** PowerGrid Intelligence — AI-Based Electricity Load Forecasting and Intelligent Anomaly Detection System  
**Entrypoint:** `app.py` | **Python Version:** `3.14` (`.python-version`: `3.14.11`) | **Managed Database:** Neon PostgreSQL `18.7`

---

## 1. Streamlit Community Cloud Readiness Audit

- **Linux & Python `3.14` Dependencies ([requirements.txt](../requirements.txt)):** Uses pure-Python and manylinux binary wheels (`psycopg[binary]==3.3.10`, `SQLAlchemy==2.1.10`, `certifi==2026.11.20`, `xgboost==3.4.1`, `scikit-learn==1.10.0`, `streamlit==1.68.0`, `plotly==7.2.0`). Zero macOS-only packages; `packages.txt` is unnecessary.
- **Model & Report Artifacts Preserved in Git:** `models/xgboost_forecast.json` (`15M`), `models/forecast_metadata.json` (`3.2K`), `models/isolation_forest.joblib` (`800K`), `models/anomaly_metadata.json` (`5.6K`), plus dashboard JSON/CSV reports under `results/` are tracked and well below GitHub limits. Raw data (`data/raw/`), intermediate `features.csv`, `.env`, `.env.neon`, `.streamlit/secrets.toml`, and `*.dump` backups remain excluded.
- **Container Bind & Security Defaults ([.streamlit/config.toml](../.streamlit/config.toml)):** Removed hardcoded `address = "127.0.0.1"` so cloud container ingress works cleanly while keeping `headless = true`, `enableCORS = true`, `enableXsrfProtection = true`, and `gatherUsageStats = false` (local launches pass `--server.address 127.0.0.1`).
- **Dynamic TLS & Zero Env Dependency:** `load_dashboard_database_config()` resolves `[postgres]` from `st.secrets` even when `.env` / `.env.neon` do not exist on disk, enforcing `sslmode = "verify-full"`, `deployment_mode = "hosted"`, and dynamic `certifi.where()` CA verification without any macOS path.

---

## 2. Public Deployment Hardening Summary

- **Read-Only Access:** `powergrid_reader` (`SELECT`-only, zero `PUBLIC` grants, `member_of_privileged_role = False`), `SET TRANSACTION READ ONLY`, SQLAlchemy bound parameters, and static 4-query allowlist on Page 6.
- **Resource & Stability Bounds:** Hosted pool bounded at `pool_size=3, max_overflow=2` (`pool_pre_ping=True`, `pool_recycle=300`), `connect_timeout = 10 s`, `SET LOCAL statement_timeout = 15000 ms`, `@st.cache_data` TTL/entry caps, `50,000`-row public CSV export cap (`MAX_PUBLIC_CSV_EXPORT_ROWS`), bounded 168-hour lookback for live XGBoost replay, and Neon cold-start retry (`retries=2` in hosted mode) with masked user-facing error messages.
- **Zero Admin Surface:** Verified via unit tests that `app.py` and `dashboard/` never import `src.database_ingestion` or `src.neon_migration`.

---

## 3. Exact Streamlit Community Cloud Configuration

- **Main file path:** `app.py`
- **Python version:** `3.14` (auto-detected from `.python-version`)
- **Streamlit Secrets (`App Settings → Secrets` — Placeholders Only):**

```toml
[postgres]
host = "<your-neon-pooler-hostname>.neon.tech"
port = 5432
database = "powergrid_intelligence"
user = "powergrid_reader"
password = "<your-strong-unique-powergrid-reader-password>"
sslmode = "verify-full"
deployment_mode = "hosted"
connect_timeout = 10
statement_timeout_ms = 15000
```

> Never put `NEON_DIRECT_HOST` or `NEON_OWNER_PASSWORD` into Streamlit Cloud Secrets.
