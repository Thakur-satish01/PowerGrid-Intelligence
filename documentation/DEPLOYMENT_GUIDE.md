# Public Deployment Preparation Guide — Managed PostgreSQL & Streamlit Community Cloud

> **Important Security Notice:** Never expose a local `127.0.0.1` PostgreSQL cluster or trust-authentication `.env` file to the public internet. For hosted deployment, always provision a separate managed PostgreSQL instance with verified TLS (`verify-full` / `require`) and dedicated least-privilege `powergrid_reader` credentials.

---

## 1. Provision Managed PostgreSQL (Neon, Supabase, AWS RDS, or Railway)

1. Provision a PostgreSQL 16/17 database (`powergrid_intelligence`) with TLS enabled.
2. **Keep Administrative/Ingestion Credentials Separate:** From your local workstation or CI pipeline (never from the public Streamlit UI), set admin credentials and run ingestion:
   ```bash
   export PGHOST=<managed-host>
   export PGPORT=5432
   export PGDATABASE=powergrid_intelligence
   export PGUSER=<admin_ingestion_user>
   export PGPASSWORD='<strong-admin-password>'
   export PGSSLMODE=require
   export PG_DEPLOYMENT_MODE=hosted

   python -m src.database_ingestion
   ```
3. **Create Least-Privilege Dashboard Role (`powergrid_reader`):** Execute [../sql/security_migration.sql](../sql/security_migration.sql) as the database administrator:
   ```bash
   psql "host=<managed-host> port=5432 dbname=powergrid_intelligence user=<admin_user> sslmode=verify-full" \
        -v reader_password='<strong-unique-reader-password>' \
        -f sql/security_migration.sql
   ```
4. Confirm `powergrid_reader` has `SELECT`-only table access and zero `INSERT`, `UPDATE`, `DELETE`, `TRUNCATE`, or `public`-schema `CREATE` privileges.

---

## 2. Configure Streamlit Community Cloud

1. Push the cleaned `PowerGrid-Intelligence` repository (`~32 MiB`, with `.env` and `.streamlit/secrets.toml` excluded by `.gitignore`) to GitHub.
2. Select main entrypoint **`app.py`** and select **Python `3.14`** (matching `.python-version`) in Streamlit Cloud Advanced Settings. No `packages.txt` is required because `psycopg[binary]==3.3.10` bundles `libpq`.
3. Add the `[postgres]` block in Streamlit Community Cloud **App Settings → Secrets**:
   ```toml
   [postgres]
   host = "<managed-postgres-hostname>"
   port = 5432
   database = "powergrid_intelligence"
   user = "powergrid_reader"
   password = "<strong-unique-reader-password>"
   sslmode = "verify-full"
   deployment_mode = "hosted"
   ```
4. Open Page 6 (**Database Analytics & Security Audit**) after launch and verify all live security checks report verified status (`Password Supplied`, `Password Auth Enforced`, `Read-Only Role Verified`, `TLS Active`, `Hosted Remote PostgreSQL`).

---

## 3. Application Security Boundaries

- All dashboard queries run inside `SET TRANSACTION READ ONLY` using parameterized SQLAlchemy `text()` bindings.
- Only four static whitelisted SQL demonstrations can execute on Page 6; unrestricted free-form SQL is disabled.
- Runtime errors pass through `sanitize_error_message()` so credentials and host strings are never exposed to users.
