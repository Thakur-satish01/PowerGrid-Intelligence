# Public Deployment Preparation Guide — Managed PostgreSQL & Streamlit Community Cloud

> **Important Security Notice:** Never expose a local `127.0.0.1` PostgreSQL cluster or trust-authentication `.env` file to the public internet. For hosted deployment, always provision a separate managed PostgreSQL instance with verified TLS (`verify-full` with trusted `certifi` CA bundle) and dedicated least-privilege `powergrid_reader` credentials.

---

## 1. Provision Managed Neon PostgreSQL 17 & Migrate Safely

1. Create a Neon PostgreSQL 17 project and an empty `powergrid_intelligence` database. Copy your **Direct (Unpooled)** host for `pg_restore`/DDL and your **Pooled (`-pooler`)** host for runtime Streamlit queries.
2. **Preserve Local `.env` & Create Private `.env.neon`:** Copy [../.env.neon.example](../.env.neon.example) to `.env.neon`, restrict permissions (`chmod 0600 .env.neon`), and fill in your private owner + distinct `powergrid_reader` credentials locally (never commit `.env.neon`):
   ```bash
   cp .env.neon.example .env.neon
   chmod 0600 .env.neon
   ```
3. **Verify Custom Archive & Run Safe `pg_restore` (No Owner / No ACLs):**
   ```bash
   # 1. Verify local private backup integrity outside Git
   python -m src.neon_migration inspect-backup

   # 2. Verify empty target DB identity and TLS verify-full session
   python -m src.neon_migration preflight --env-file .env.neon

   # 3. Restore schema and 722,496 records without local role ownership or privileges
   python -m src.neon_migration restore --env-file .env.neon
   ```
4. **Create & Verify Least-Privilege Dashboard Role (`powergrid_reader`):** Execute hardening via `src.neon_migration` (uses `sql/neon_security_migration.sql` logic over `psycopg` without leaking secrets):
   ```bash
   python -m src.neon_migration harden --env-file .env.neon
   ```
   Confirm `powergrid_reader` has `SELECT`-only table access, `member_of_privileged_role = False` (no `neon_superuser`), and zero `INSERT`, `UPDATE`, `DELETE`, `TRUNCATE`, or `public`-schema `CREATE` privileges.
5. **Verify Exact Local-to-Cloud Parity & Dual-Mode Dashboard:**
   ```bash
   python -m src.neon_migration verify-parity --env-file .env.neon
   PG_ENV_FILE=.env.neon streamlit run app.py --server.address 127.0.0.1 --server.port 8501
   ```

---

## 2. Configure Streamlit Community Cloud

1. Push the cleaned `PowerGrid-Intelligence` repository (`~32 MiB`, with `.env` and `.streamlit/secrets.toml` excluded by `.gitignore`) to GitHub.
2. Select main entrypoint **`app.py`** and select **Python `3.14`** (matching `.python-version`) in Streamlit Cloud Advanced Settings. No `packages.txt` is required because `psycopg[binary]==3.3.10` bundles `libpq`.
3. Add the `[postgres]` block in Streamlit Community Cloud **App Settings → Secrets**:
   ```toml
   [postgres]
   host = "<neon-pooler-hostname>"
   port = 5432
   database = "powergrid_intelligence"
   user = "powergrid_reader"
   password = "<strong-unique-reader-password>"
   sslmode = "verify-full"
   deployment_mode = "hosted"
   connect_timeout = 10
   statement_timeout_ms = 15000
   ```
4. Open Page 6 (**Database Analytics & Security Audit**) after launch and verify all live security checks report verified status (`Password Supplied`, `Password Auth Enforced`, `Read-Only Role Verified`, `TLS Active`, `Hosted Cloud PostgreSQL`).

---

## 3. Application Security, Bounds & Cold-Start Resilience

- **Read-Only & Parameterized Execution:** Every dashboard query opens a `SET TRANSACTION READ ONLY` transaction with `SET LOCAL statement_timeout = 15000` (PgBouncer/Neon-pooler compatible) using SQLAlchemy `text()` bound parameters.
- **Public Resource Caps:**
  - Hosted connection pool is bounded (`pool_size=3, max_overflow=2`, `pool_pre_ping=True`, `pool_recycle=300`).
  - Cached queries use `@st.cache_data(ttl=300..600, max_entries=4..64)`.
  - CSV downloads via `render_dataframe_download()` are bounded at `50,000` rows (`MAX_PUBLIC_CSV_EXPORT_ROWS`) to protect Streamlit Cloud worker memory.
  - Only four static whitelisted SQL demonstrations execute on Page 6; unrestricted SQL execution, database ingestion (`src.database_ingestion`), and schema/role migration (`src.neon_migration`) are completely absent from `app.py` and `dashboard/`.
- **Verified Cloud TLS:** When `sslmode=verify-full` is set without `PGSSLROOTCERT`, `src/database.py::resolve_default_sslrootcert()` resolves `certifi.where()` dynamically on Linux/macOS without any hardcoded local path.
- **Cold-Start Recovery & Masked Errors:** `check_database_connectivity()` performs bounded retry recovery for Neon serverless compute wake-ups (`retries=2` in hosted mode, stopping immediately on authentication errors), while `sanitize_error_message()` masks `.neon.tech` hosts, IPs, DSNs, and passwords.
- **XSRF & Bindings:** `.streamlit/config.toml` keeps `headless = true` and `enableXsrfProtection = true` with no hardcoded `127.0.0.1` server binding (pass `--server.address 127.0.0.1` explicitly when running locally).

---

## 4. Local vs. Cloud Architecture Comparison

| Aspect | Local Development (`.env`) | Public Streamlit Cloud (`st.secrets["postgres"]`) |
|---|---|---|
| **Server Bind** | `streamlit run app.py --server.address 127.0.0.1 --server.port 8501` | Streamlit Community Cloud Linux container ingress |
| **PostgreSQL Host** | Local Homebrew PostgreSQL `17.12` (`127.0.0.1:5432`) | Managed Neon PostgreSQL `18.7` (`...-pooler....neon.tech:5432`) |
| **Credential Source** | Git-ignored `.env` (`PG_ENV_FILE=.env.neon` optional for local cloud test) | Streamlit Cloud App Settings → Secrets (`[postgres]`) |
| **TLS Enforcement** | `scram-sha-256` on loopback (`PGSSLMODE=disable` local dev) | Mandatory `sslmode=verify-full` + dynamic `certifi` CA (`PG_DEPLOYMENT_MODE=hosted`) |
| **Runtime Role** | `powergrid_reader` (`SELECT`-only, non-owner, separate from `powergrid_app`) | `powergrid_reader` (`SELECT`-only, `neon_superuser=False`, separate from `neondb_owner`) |
| **Pool Sizing** | `pool_size=5, max_overflow=5` | `pool_size=3, max_overflow=2`, `pool_pre_ping=True`, `pool_recycle=300` |

---

## 5. Backup & Recovery Procedure

- A custom-format local pre-migration backup (`pg_dump --format=custom --compress=6 --no-owner --no-privileges`) is stored outside the repository under `~/.powergrid_backups/powergrid_intelligence_pre_neon.dump` with `chmod 0600`.
- Never commit `.dump`, `.env`, `.env.neon`, or `.streamlit/secrets.toml` to Git. To recreate or restore a clean target database, use `python -m src.neon_migration inspect-backup`, `preflight`, and `restore`.

---

## 6. Verified Local-to-Neon Parity & Cloud Latency Benchmarks (Module 09A)

- **Target Engine:** Neon Cloud PostgreSQL `18.7` (`powergrid_intelligence`, migrated cleanly from Local PostgreSQL `17.12` via `--no-owner --no-privileges` in `26.9436 s`).
- **Parity Result (`results/neon_parity_report.json`):** **`16 / 16` checks passed** (`722,496` total rows: `meters=15`, `hourly_energy=525,960`, `forecast_predictions=130,650`, `anomaly_monitoring=65,865`, `model_metrics=6`; `20` constraints; `10` indexes; `test_mae=4.5578 kW`, `test_rmse=7.8637 kW`, `test_wape=6.1462%`, `test_mape=10.5069%`, `test_r2=0.9891`; alerts `3,091` candidate / `1,565` validated / `1,017` high / `548` medium).
- **Security Verification (`verify_database_security`):** `password_auth_enforced=True`, `readonly_role_verified=True`, `member_of_privileged_role=False`, `tls_active=True` (`libpq ssl_in_use`, `sslmode=verify-full`), `public_deployment_ready=True`, zero `PUBLIC` privileges.
- **Measured Query Latencies (`EXPLAIN ANALYZE` median, server-side SQL execution):**
  - `q1_meter_date_range_pk_lookup`: Local `0.062 ms` → Neon Cloud `0.275 ms` (`Index Scan`, `743` rows)
  - `q2_cross_meter_timestamp_aggregation`: Local `12.628 ms` → Neon Cloud `28.818 ms` (`Bitmap Heap/Index Scan`, `181` rows)
  - `q3_test_split_forecast_metrics`: Local `5.939 ms` → Neon Cloud `24.264 ms` (`Seq Scan`, `15` rows)
  - `q4_validated_high_severity_alerts`: Local `0.420 ms` → Neon Cloud `1.004 ms` (`Bitmap Heap/Index Scan`, `100` rows)

---

## 7. Cloud Troubleshooting Guide

| Symptom | Root Cause | Resolution |
|---|---|---|
| First request fails transiently after ~5 min idle | Neon serverless compute suspended (`cold start`) | Retry once or click **Refresh Cached Data**; `check_database_connectivity()` retries hosted wake-ups cleanly. |
| `pg_restore` hangs or fails on DDL | Used `-pooler` hostname for migration | Set `NEON_DIRECT_HOST` to the **unpooled** Neon host (`pg_restore` and DDL require unpooled connections). |
| `startup options unsupported` on pooled host | Passing `-c statement_timeout` as startup param | Already solved: `dashboard/services.py` runs `SET LOCAL statement_timeout` inside `read_only_connection()`. |
| `PGPASSWORD is empty or missing` on Cloud | `[postgres]` Secrets not pasted in Streamlit Cloud | Paste the `[postgres]` TOML block in Streamlit Cloud **App Settings → Secrets** and reboot the app. |
| `Hosted PostgreSQL requires verified TLS` | Weak `sslmode` or loopback `host` in `[postgres]` | Set `sslmode = "verify-full"`, `deployment_mode = "hosted"`, and a non-loopback Neon hostname. |

---

## 8. Module 09B Public Handover Checklist

- Neon Cloud DB populated, Parity `16/16` passed, and runtime `powergrid_reader` verified (`public_deployment_ready=True`).
- Local and cloud compatibility tests passed across all 7 pages via Streamlit `AppTest` + `PG_ENV_FILE=.env.neon`.
- Next user action: review staged files, confirm Git commit & push to GitHub, paste `[postgres]` Secrets in Streamlit Community Cloud (`app.py`, Python `3.14`), deploy, and update the Public Dashboard URL placeholder in `README.md`.
