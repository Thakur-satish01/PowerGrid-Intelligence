-- PowerGrid Intelligence — Module 09A Neon Cloud Least-Privilege Role Migration
-- Execute via `src/neon_migration.py harden` OR as the Neon database owner using psql:
--   psql "postgresql://<NEON_OWNER_USER>@<NEON_DIRECT_HOST>:5432/powergrid_intelligence?sslmode=verify-full" \
--        -v reader_password='<STRONG_UNIQUE_PASSWORD>' -f sql/neon_security_migration.sql
--
-- Notes for Neon PostgreSQL 17:
--   1. Neon database owners (e.g. `neondb_owner`) are not OS-level superusers; this script avoids
--      superuser-only commands while enforcing SCRAM-SHA-256 and least-privilege SELECT access.
--   2. Never commit passwords into SQL files or grant `neon_superuser` to `powergrid_reader`.

\set ON_ERROR_STOP on

SET password_encryption = 'scram-sha-256';

-- 1. Create or harden dedicated runtime role `powergrid_reader`
SELECT format(
    'CREATE ROLE powergrid_reader WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L',
    :'reader_password'
)
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'powergrid_reader')
\gexec

SELECT format(
    'ALTER ROLE powergrid_reader WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD %L',
    :'reader_password'
)
\gexec

-- 2. Revoke implicit PUBLIC privileges on database, schema, and tables
SELECT format('REVOKE ALL ON DATABASE %I FROM PUBLIC', current_database())
\gexec

REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM PUBLIC;

-- 3. Grant minimal CONNECT + USAGE + SELECT privileges on the five PowerGrid tables
SELECT format('GRANT CONNECT ON DATABASE %I TO %I', current_database(), current_user)
\gexec

SELECT format('GRANT CONNECT ON DATABASE %I TO powergrid_reader', current_database())
\gexec

GRANT USAGE ON SCHEMA public TO powergrid_reader;

REVOKE ALL ON ALL TABLES IN SCHEMA public FROM powergrid_reader;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM powergrid_reader;

GRANT SELECT ON TABLE
    meters,
    hourly_energy,
    forecast_predictions,
    anomaly_monitoring,
    model_metrics
TO powergrid_reader;

-- 4. Lock down default privileges for any future objects created by the current owner role
SELECT format(
    'ALTER DEFAULT PRIVILEGES FOR ROLE %I IN SCHEMA public REVOKE ALL ON TABLES FROM PUBLIC',
    current_user
)
\gexec

SELECT format(
    'ALTER DEFAULT PRIVILEGES FOR ROLE %I IN SCHEMA public GRANT SELECT ON TABLES TO powergrid_reader',
    current_user
)
\gexec
