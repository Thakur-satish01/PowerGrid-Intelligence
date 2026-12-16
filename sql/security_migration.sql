-- PowerGrid Intelligence — Module 07D Least-Privilege Read-Only Role Migration
-- Execute as a PostgreSQL superuser (e.g. `postgres`) or database owner (`powergrid_app` for table grants).
-- Usage with psql variable (never hardcode passwords in SQL files):
--   psql -h 127.0.0.1 -p 5432 -d powergrid_intelligence -v reader_password='...' -f sql/security_migration.sql

\set ON_ERROR_STOP on

-- 1. Create dedicated least-privilege dashboard login role (without superuser, createdb, createrole, bypassrls)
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

-- 2. Restrict PUBLIC privileges and grant minimal read-only access
REVOKE ALL ON DATABASE powergrid_intelligence FROM PUBLIC;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;

GRANT CONNECT ON DATABASE powergrid_intelligence TO powergrid_app;
GRANT CONNECT ON DATABASE powergrid_intelligence TO powergrid_reader;

GRANT USAGE ON SCHEMA public TO powergrid_reader;

REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM powergrid_reader;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM powergrid_reader;

GRANT SELECT ON TABLE
    meters,
    hourly_energy,
    forecast_predictions,
    anomaly_monitoring,
    model_metrics
TO powergrid_reader;

-- 3. Ensure any future tables created by ingestion role `powergrid_app` in `public` grant SELECT only
ALTER DEFAULT PRIVILEGES FOR ROLE powergrid_app IN SCHEMA public
    REVOKE ALL ON TABLES FROM PUBLIC;
ALTER DEFAULT PRIVILEGES FOR ROLE powergrid_app IN SCHEMA public
    GRANT SELECT ON TABLES TO powergrid_reader;
