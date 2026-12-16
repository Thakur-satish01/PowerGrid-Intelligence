"""Module 09A: Secure Neon Cloud PostgreSQL Migration, Hardening & Parity Verification.

Provides non-interactive utilities to:
1. Validate a custom-format local PostgreSQL backup (`pg_restore --list`).
2. Run preflight checks against the unpooled Neon PostgreSQL 17 target database.
3. Restore the local schema and 722,496 records into Neon without copying local
   role ownership or ACLs (`--no-owner --no-privileges`).
4. Create and verify the least-privilege `powergrid_reader` runtime login role
   with `sslmode=verify-full` and `certifi` CA verification.
5. Verify exact local-to-cloud row, timestamp, constraint, index, and SQL/Python
   metric parity without ever logging or storing database passwords.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import stat
import subprocess
import time
from typing import Any, Mapping, Sequence

from dotenv import dotenv_values
import numpy as np
import pandas as pd
import psycopg
from psycopg import sql
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.database import (
    DatabaseConfig,
    check_database_connectivity,
    create_db_engine,
    load_database_config,
    resolve_default_sslrootcert,
    verify_database_security,
)
from src.database_queries import (
    get_anomaly_alert_summary,
    get_database_summary,
    get_sql_forecast_metrics,
    run_representative_query_benchmarks,
)


EXPECTED_TABLES = (
    "meters",
    "hourly_energy",
    "forecast_predictions",
    "anomaly_monitoring",
    "model_metrics",
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NEON_ENV_PATH = PROJECT_ROOT / ".env.neon"
DEFAULT_LOCAL_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_BACKUP_PATH = Path.home() / ".powergrid_backups" / "powergrid_intelligence_pre_neon.dump"
DEFAULT_PARITY_REPORT_PATH = PROJECT_ROOT / "results" / "neon_parity_report.json"
DEFAULT_CLOUD_BENCHMARKS_PATH = PROJECT_ROOT / "results" / "neon_query_benchmarks.csv"
FORECAST_METRICS_PATH = PROJECT_ROOT / "results" / "forecast_metrics.json"
ANOMALY_METRICS_PATH = PROJECT_ROOT / "results" / "anomaly_metrics.json"

REQUIRED_NEON_OWNER_KEYS = (
    "NEON_DIRECT_HOST",
    "NEON_OWNER_USER",
    "NEON_OWNER_PASSWORD",
)
REQUIRED_RUNTIME_KEYS = (
    "PGHOST",
    "PGPORT",
    "PGDATABASE",
    "PGUSER",
    "PGPASSWORD",
)
PLACEHOLDER_SUBSTRINGS = (
    "<",
    ">",
    "replace-with",
    "your-neon",
    "ep-xxx",
    "change-me",
)


@dataclass(frozen=True)
class NeonMigrationConfig:
    """Validated non-secret/runtime settings loaded from a git-ignored `.env.neon` file."""

    direct_host: str
    port: int
    database: str
    owner_user: str
    owner_password: str
    runtime_host: str
    runtime_user: str
    runtime_password: str
    sslmode: str
    sslrootcert: str | None
    connect_timeout: int
    statement_timeout_ms: int


def _is_placeholder(value: str | None) -> bool:
    """Return True if a config value is empty or still contains a template placeholder."""
    if not value or not value.strip():
        return True
    lowered = value.strip().lower()
    return any(token in lowered for token in PLACEHOLDER_SUBSTRINGS)


def load_neon_env_mapping(env_path: str | Path = DEFAULT_NEON_ENV_PATH) -> dict[str, str]:
    """Load key=value pairs from an isolated `.env.neon` file without mutating os.environ."""
    path = Path(env_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Neon environment file not found at {path}. "
            "Copy `.env.neon.example` to `.env.neon`, set `chmod 0600 .env.neon`, "
            "and populate your private Neon credentials locally."
        )
    raw = dotenv_values(path)
    return {str(k): str(v) for k, v in raw.items() if k is not None and v is not None}


def parse_neon_migration_config(env_map: Mapping[str, str]) -> NeonMigrationConfig:
    """Validate Neon direct-owner and pooled/runtime settings for migration tasks."""
    missing = [k for k in (*REQUIRED_NEON_OWNER_KEYS, *REQUIRED_RUNTIME_KEYS) if _is_placeholder(env_map.get(k))]
    if missing:
        raise ValueError(
            "Neon configuration is incomplete or contains template placeholders for keys: "
            + ", ".join(missing)
        )

    direct_host = env_map["NEON_DIRECT_HOST"].strip()
    if "-pooler" in direct_host.lower():
        raise ValueError(
            "NEON_DIRECT_HOST must be Neon's direct unpooled endpoint (no '-pooler' suffix) "
            "for pg_restore and role administration."
        )

    runtime_host = env_map["PGHOST"].strip()
    sslmode = env_map.get("PGSSLMODE", "verify-full").strip()
    if sslmode != "verify-full":
        raise ValueError(f"Neon cloud migration requires PGSSLMODE='verify-full' (got {sslmode!r}).")

    database = env_map["PGDATABASE"].strip()
    if database != "powergrid_intelligence":
        raise ValueError(
            f"Expected PGDATABASE='powergrid_intelligence' for parity verification, got {database!r}."
        )

    runtime_user = env_map["PGUSER"].strip()
    if runtime_user != "powergrid_reader":
        raise ValueError(
            f"Dashboard runtime PGUSER must be least-privilege 'powergrid_reader' (got {runtime_user!r})."
        )

    owner_user = env_map["NEON_OWNER_USER"].strip()
    if owner_user == runtime_user:
        raise ValueError("NEON_OWNER_USER and runtime PGUSER ('powergrid_reader') must be separate roles.")

    port = int(env_map.get("PGPORT", "5432"))
    connect_timeout = max(3, int(env_map.get("PGCONNECT_TIMEOUT", "10")))
    statement_timeout_ms = max(1000, int(env_map.get("PGSTATEMENT_TIMEOUT_MS", "15000")))
    sslrootcert = env_map.get("PGSSLROOTCERT") or resolve_default_sslrootcert()

    return NeonMigrationConfig(
        direct_host=direct_host,
        port=port,
        database=database,
        owner_user=owner_user,
        owner_password=env_map["NEON_OWNER_PASSWORD"],
        runtime_host=runtime_host,
        runtime_user=runtime_user,
        runtime_password=env_map["PGPASSWORD"],
        sslmode=sslmode,
        sslrootcert=sslrootcert,
        connect_timeout=connect_timeout,
        statement_timeout_ms=statement_timeout_ms,
    )


def inspect_backup_archive(backup_path: str | Path = DEFAULT_BACKUP_PATH) -> dict[str, Any]:
    """Verify backup file existence, restrictive permissions, and custom TOC table entries."""
    path = Path(backup_path)
    if not path.exists():
        raise FileNotFoundError(f"Custom backup archive not found: {path}")

    mode_octal = oct(stat.S_IMODE(path.stat().st_mode))
    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        raise ValueError(f"Backup archive {path} is empty.")

    proc = subprocess.run(
        ["pg_restore", "--list", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pg_restore --list failed ({proc.returncode}): {proc.stderr.strip()}")

    toc_lines = [line for line in proc.stdout.splitlines() if line.strip() and not line.lstrip().startswith(";")]
    table_data_lines = [line for line in toc_lines if " TABLE DATA " in line]
    found_tables = sorted(
        tbl for tbl in EXPECTED_TABLES if any(f" {tbl} " in line for line in table_data_lines)
    )
    if set(found_tables) != set(EXPECTED_TABLES):
        raise ValueError(
            f"Backup archive is missing expected TABLE DATA entries. Found={found_tables}, expected={list(EXPECTED_TABLES)}"
        )

    return {
        "backup_path": str(path),
        "size_bytes": int(size_bytes),
        "size_mib": round(size_bytes / (1024 * 1024), 2),
        "file_mode": mode_octal,
        "group_world_readable": bool(stat.S_IMODE(path.stat().st_mode) & 0o077),
        "toc_item_count": len(toc_lines),
        "table_data_entries": found_tables,
    }


def _open_owner_psycopg_conn(cfg: NeonMigrationConfig) -> psycopg.Connection[Any]:
    """Open a verified-TLS direct unpooled connection as the Neon database owner."""
    kwargs: dict[str, Any] = {
        "host": cfg.direct_host,
        "port": cfg.port,
        "dbname": cfg.database,
        "user": cfg.owner_user,
        "password": cfg.owner_password,
        "sslmode": cfg.sslmode,
        "connect_timeout": cfg.connect_timeout,
    }
    if cfg.sslrootcert:
        kwargs["sslrootcert"] = cfg.sslrootcert
    return psycopg.connect(**kwargs)


def run_neon_preflight(
    cfg: NeonMigrationConfig,
    backup_path: str | Path = DEFAULT_BACKUP_PATH,
) -> dict[str, Any]:
    """Verify backup integrity, direct TLS destination identity, and empty target state."""
    backup_info = inspect_backup_archive(backup_path)
    with _open_owner_psycopg_conn(cfg) as conn:
        client_ssl_in_use = getattr(conn.pgconn, "ssl_in_use", None) is True
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    current_database(),
                    current_user,
                    version(),
                    s.ssl,
                    s.version AS tls_version,
                    s.cipher
                FROM pg_stat_ssl s
                WHERE s.pid = pg_backend_pid()
                """
            )
            db_name, current_user, pg_version, ssl_active, tls_version, tls_cipher = cur.fetchone()
            cur.execute(
                """
                SELECT tablename
                FROM pg_tables
                WHERE schemaname = 'public'
                ORDER BY tablename
                """
            )
            existing_tables = [str(row[0]) for row in cur.fetchall()]

    if db_name != "powergrid_intelligence":
        raise RuntimeError(f"Refusing migration: destination database is {db_name!r}, expected 'powergrid_intelligence'.")
    backend_ssl = bool(ssl_active)
    effective_ssl_active = bool(client_ssl_in_use or backend_ssl)
    if not effective_ssl_active:
        raise RuntimeError("Refusing migration: TLS session is inactive on destination Neon connection.")

    existing_app_tables = [t for t in existing_tables if t in EXPECTED_TABLES]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "backup": backup_info,
        "destination": {
            "database": db_name,
            "owner_user": current_user,
            "postgres_version": str(pg_version).split(",")[0],
            "ssl_active": effective_ssl_active,
            "client_libpq_ssl_in_use": client_ssl_in_use,
            "backend_pg_stat_ssl": backend_ssl,
            "tls_termination": "neon_edge_proxy" if (client_ssl_in_use and not backend_ssl) else "direct_postgres",
            "tls_version": str(tls_version or f"Verified Edge TLS ({cfg.sslmode})"),
            "tls_cipher": str(tls_cipher or "libpq ssl_in_use"),
            "existing_public_tables": existing_tables,
            "existing_app_tables": existing_app_tables,
            "is_empty_for_restore": len(existing_app_tables) == 0,
        },
    }


def restore_backup_to_neon(
    cfg: NeonMigrationConfig,
    backup_path: str | Path = DEFAULT_BACKUP_PATH,
) -> dict[str, Any]:
    """Restore local custom backup into an empty Neon DB without copying local ownership/ACLs."""
    preflight = run_neon_preflight(cfg, backup_path=backup_path)
    if not preflight["destination"]["is_empty_for_restore"]:
        raise RuntimeError(
            "Destination database already contains application tables: "
            + ", ".join(preflight["destination"]["existing_app_tables"])
            + ". Refusing to drop or overwrite an existing destination without explicit approval."
        )

    sub_env = os.environ.copy()
    sub_env["PGPASSWORD"] = cfg.owner_password
    sub_env["PGSSLMODE"] = cfg.sslmode
    if cfg.sslrootcert:
        sub_env["PGSSLROOTCERT"] = cfg.sslrootcert

    cmd = [
        "pg_restore",
        "--format=custom",
        "--no-owner",
        "--no-privileges",
        "--exit-on-error",
        "--host",
        cfg.direct_host,
        "--port",
        str(cfg.port),
        "--username",
        cfg.owner_user,
        "--dbname",
        cfg.database,
        str(Path(backup_path)),
    ]

    started = time.perf_counter()
    proc = subprocess.run(cmd, env=sub_env, capture_output=True, text=True, check=False)
    elapsed_sec = round(time.perf_counter() - started, 4)

    if proc.returncode != 0:
        raise RuntimeError(
            f"pg_restore failed with exit code {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}"
        )

    return {
        "status": "restored",
        "elapsed_seconds": elapsed_sec,
        "backup_path": str(Path(backup_path)),
        "stderr_warnings": proc.stderr.strip(),
    }


def harden_neon_runtime_role(cfg: NeonMigrationConfig) -> dict[str, Any]:
    """Create/harden least-privilege `powergrid_reader` on Neon and verify security checks."""
    with _open_owner_psycopg_conn(cfg) as conn:
        with conn.cursor() as cur:
            cur.execute("SET password_encryption = 'scram-sha-256'")
            cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (cfg.runtime_user,))
            role_exists = cur.fetchone() is not None

            verb = "ALTER ROLE" if role_exists else "CREATE ROLE"
            role_stmt = sql.SQL(
                "{verb} {role} WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS PASSWORD {pwd}"
            ).format(
                verb=sql.SQL(verb),
                role=sql.Identifier(cfg.runtime_user),
                pwd=sql.Literal(cfg.runtime_password),
            )
            cur.execute(role_stmt)

            cur.execute(
                sql.SQL("REVOKE ALL ON DATABASE {db} FROM PUBLIC").format(db=sql.Identifier(cfg.database))
            )
            cur.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
            cur.execute("REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC")
            cur.execute("REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM PUBLIC")

            cur.execute(
                sql.SQL("GRANT CONNECT ON DATABASE {db} TO {owner}").format(
                    db=sql.Identifier(cfg.database),
                    owner=sql.Identifier(cfg.owner_user),
                )
            )
            cur.execute(
                sql.SQL("GRANT CONNECT ON DATABASE {db} TO {reader}").format(
                    db=sql.Identifier(cfg.database),
                    reader=sql.Identifier(cfg.runtime_user),
                )
            )
            cur.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {reader}").format(reader=sql.Identifier(cfg.runtime_user)))
            cur.execute(
                sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {reader}").format(
                    reader=sql.Identifier(cfg.runtime_user)
                )
            )
            cur.execute(
                sql.SQL("REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM {reader}").format(
                    reader=sql.Identifier(cfg.runtime_user)
                )
            )
            cur.execute(
                sql.SQL(
                    "GRANT SELECT ON TABLE meters, hourly_energy, forecast_predictions, anomaly_monitoring, model_metrics TO {reader}"
                ).format(reader=sql.Identifier(cfg.runtime_user))
            )
            cur.execute(
                sql.SQL("ALTER DEFAULT PRIVILEGES FOR ROLE {owner} IN SCHEMA public REVOKE ALL ON TABLES FROM PUBLIC").format(
                    owner=sql.Identifier(cfg.owner_user)
                )
            )
            cur.execute(
                sql.SQL(
                    "ALTER DEFAULT PRIVILEGES FOR ROLE {owner} IN SCHEMA public GRANT SELECT ON TABLES TO {reader}"
                ).format(
                    owner=sql.Identifier(cfg.owner_user),
                    reader=sql.Identifier(cfg.runtime_user),
                )
            )
        conn.commit()

    runtime_cfg = build_runtime_database_config(cfg)
    engine = create_db_engine(runtime_cfg)
    try:
        security_report = verify_database_security(runtime_cfg, engine)
    finally:
        engine.dispose()

    return {
        "role_existed_before": role_exists,
        "security_verification": security_report,
    }


def build_runtime_database_config(cfg: NeonMigrationConfig) -> DatabaseConfig:
    """Construct a hosted-mode runtime DatabaseConfig from NeonMigrationConfig."""
    return DatabaseConfig(
        host=cfg.runtime_host,
        port=cfg.port,
        database=cfg.database,
        user=cfg.runtime_user,
        password=cfg.runtime_password,
        sslmode=cfg.sslmode,
        sslrootcert=cfg.sslrootcert,
        deployment_mode="hosted",
        credential_source="neon_env_file",
        connect_timeout=cfg.connect_timeout,
        statement_timeout_ms=cfg.statement_timeout_ms,
    )


def collect_database_snapshot_metrics(engine: Engine) -> dict[str, Any]:
    """Collect counts, grid bounds, constraints, indexes, and SQL metrics from a DB engine."""
    summary = get_database_summary(engine)
    anomaly = get_anomaly_alert_summary(engine)
    forecast_df = get_sql_forecast_metrics(engine)
    forecast_by_split = {
        str(row["split"]): {
            "total_observations": int(row["total_observations"]),
            "mae_kw": float(row["mae_kw"]),
            "rmse_kw": float(row["rmse_kw"]),
            "wape_pct": float(row["wape_pct"]),
            "mean_signed_error_kw": float(row["mean_signed_error_kw"]),
        }
        for _, row in forecast_df.iterrows()
    }

    with engine.connect() as conn:
        grid_row = conn.execute(
            text(
                """
                SELECT
                    COUNT(DISTINCT meter_id) AS unique_meters,
                    MIN(timestamp) AS min_hourly_ts,
                    MAX(timestamp) AS max_hourly_ts,
                    COUNT(*) FILTER (WHERE NOT is_valid_target) AS invalid_hourly_observations
                FROM hourly_energy
                """
            )
        ).mappings().one()

        test_extra = conn.execute(
            text(
                """
                SELECT
                    ROUND((AVG(absolute_error_kw / actual_load_kw) FILTER (WHERE actual_load_kw > 0) * 100.0)::numeric, 4) AS mape_pct,
                    COUNT(*) FILTER (WHERE actual_load_kw > 0) AS mape_evaluated_count,
                    ROUND(
                        (1.0 - (SUM(POWER(residual_kw, 2)) / NULLIF(SUM(POWER(actual_load_kw - sub.mean_y, 2)), 0)))::numeric,
                        4
                    ) AS r2
                FROM forecast_predictions
                CROSS JOIN (
                    SELECT AVG(actual_load_kw) AS mean_y
                    FROM forecast_predictions
                    WHERE split = 'test'
                ) sub
                WHERE split = 'test'
                """
            )
        ).mappings().one()

        constraint_rows = conn.execute(
            text(
                """
                SELECT
                    rel.relname AS table_name,
                    con.conname AS constraint_name,
                    CASE con.contype
                        WHEN 'p' THEN 'PRIMARY KEY'
                        WHEN 'f' THEN 'FOREIGN KEY'
                        WHEN 'c' THEN 'CHECK'
                        WHEN 'u' THEN 'UNIQUE'
                        ELSE con.contype::text
                    END AS constraint_type
                FROM pg_constraint con
                JOIN pg_class rel ON rel.oid = con.conrelid
                JOIN pg_namespace nsp ON nsp.oid = con.connamespace
                WHERE nsp.nspname = 'public'
                  AND con.contype IN ('p', 'f', 'c', 'u')
                ORDER BY rel.relname, constraint_type, con.conname
                """
            )
        ).mappings().all()

        index_rows = conn.execute(
            text(
                """
                SELECT tablename, indexname
                FROM pg_indexes
                WHERE schemaname = 'public'
                ORDER BY tablename, indexname
                """
            )
        ).mappings().all()

        per_meter_counts = {
            str(r["meter_id"]): int(r["cnt"])
            for r in conn.execute(
                text("SELECT meter_id, COUNT(*) AS cnt FROM hourly_energy GROUP BY meter_id ORDER BY meter_id")
            ).mappings().all()
        }

    table_counts = {
        "meters": int(summary["total_meters"]),
        "hourly_energy": int(summary["hourly_energy_rows"]),
        "forecast_predictions": int(summary["forecast_prediction_rows"]),
        "anomaly_monitoring": int(summary["anomaly_monitoring_rows"]),
        "model_metrics": len(
            pd.read_sql_query(text("SELECT metric_id FROM model_metrics"), engine)
        ),
    }

    return {
        "table_counts": table_counts,
        "total_stored_rows": int(sum(table_counts.values())),
        "database_size_pretty": str(summary["database_size_pretty"]),
        "database_size_bytes": int(summary["database_size_bytes"]),
        "grid": {
            "unique_meters": int(grid_row["unique_meters"]),
            "min_hourly_ts": str(grid_row["min_hourly_ts"]),
            "max_hourly_ts": str(grid_row["max_hourly_ts"]),
            "valid_hourly_observations": int(summary["valid_hourly_observations"]),
            "invalid_hourly_observations": int(grid_row["invalid_hourly_observations"]),
            "min_hours_per_meter": min(per_meter_counts.values()) if per_meter_counts else 0,
            "max_hours_per_meter": max(per_meter_counts.values()) if per_meter_counts else 0,
        },
        "forecast_by_split": forecast_by_split,
        "test_extended_metrics": {
            "mape_pct": float(test_extra["mape_pct"]),
            "mape_evaluated_count": int(test_extra["mape_evaluated_count"]),
            "r2": float(test_extra["r2"]),
        },
        "anomaly_summary": anomaly,
        "constraints": [
            f"{r['table_name']}:{r['constraint_type']}:{r['constraint_name']}"
            for r in constraint_rows
        ],
        "indexes": [f"{r['tablename']}:{r['indexname']}" for r in index_rows],
    }


def compare_local_cloud_parity(
    local_snapshot: dict[str, Any],
    cloud_snapshot: dict[str, Any],
    saved_forecast_metrics: dict[str, Any],
    saved_anomaly_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Compare local DB, Neon cloud DB, and frozen Module 4/5 metrics for exact parity."""
    checks: list[dict[str, Any]] = []

    def _add_check(name: str, expected: Any, actual: Any, tol: float | None = None) -> None:
        if tol is not None:
            passed = abs(float(expected) - float(actual)) <= tol
        else:
            passed = expected == actual
        checks.append({"check": name, "passed": bool(passed), "expected": expected, "actual": actual})

    _add_check("table_counts_match_local", local_snapshot["table_counts"], cloud_snapshot["table_counts"])
    _add_check("total_stored_rows_match_local", local_snapshot["total_stored_rows"], cloud_snapshot["total_stored_rows"])
    _add_check("grid_summary_match_local", local_snapshot["grid"], cloud_snapshot["grid"])
    _add_check("forecast_splits_match_local", local_snapshot["forecast_by_split"], cloud_snapshot["forecast_by_split"])
    _add_check("anomaly_summary_match_local", local_snapshot["anomaly_summary"], cloud_snapshot["anomaly_summary"])
    _add_check("constraints_match_local", local_snapshot["constraints"], cloud_snapshot["constraints"])
    _add_check("indexes_match_local", local_snapshot["indexes"], cloud_snapshot["indexes"])

    saved_test = saved_forecast_metrics["test_metrics"]
    cloud_test = cloud_snapshot["forecast_by_split"]["test"]
    cloud_test_ext = cloud_snapshot["test_extended_metrics"]
    _add_check("test_mae_vs_frozen_json", round(float(saved_test["mae_kw"]), 4), cloud_test["mae_kw"], tol=1e-4)
    _add_check("test_rmse_vs_frozen_json", round(float(saved_test["rmse_kw"]), 4), cloud_test["rmse_kw"], tol=1e-4)
    _add_check("test_wape_vs_frozen_json", round(float(saved_test["wape_pct"]), 4), cloud_test["wape_pct"], tol=1e-4)
    _add_check("test_mape_vs_frozen_json", round(float(saved_test["mape_pct"]), 4), cloud_test_ext["mape_pct"], tol=1e-4)
    _add_check("test_r2_vs_frozen_json", round(float(saved_test["r2"]), 4), cloud_test_ext["r2"], tol=1e-4)

    orig_alerts = saved_anomaly_metrics["original_unlabelled_monitoring_jul_dec_2014"]
    orig_sev = orig_alerts["severity_breakdown"]
    _add_check("candidate_alerts_vs_frozen_json", int(orig_alerts["candidate_alert_count"]), cloud_snapshot["anomaly_summary"]["candidate_alerts"])
    _add_check("validated_alerts_vs_frozen_json", int(orig_alerts["validated_alert_count"]), cloud_snapshot["anomaly_summary"]["validated_alerts"])
    _add_check("high_severity_vs_frozen_json", int(orig_sev["high"]), cloud_snapshot["anomaly_summary"]["high_severity"])
    _add_check("medium_severity_vs_frozen_json", int(orig_sev["medium"]), cloud_snapshot["anomaly_summary"]["medium_severity"])

    failed = [c["check"] for c in checks if not c["passed"]]
    return {
        "all_passed": len(failed) == 0,
        "passed_count": sum(1 for c in checks if c["passed"]),
        "total_checks": len(checks),
        "failed_checks": failed,
        "checks": checks,
    }


def run_parity_and_cloud_benchmarks(
    neon_env_path: str | Path = DEFAULT_NEON_ENV_PATH,
    local_env_path: str | Path = DEFAULT_LOCAL_ENV_PATH,
    report_path: str | Path = DEFAULT_PARITY_REPORT_PATH,
    benchmarks_path: str | Path = DEFAULT_CLOUD_BENCHMARKS_PATH,
) -> dict[str, Any]:
    """Execute full local-to-cloud parity checks, security verification, and Neon latency benchmarks."""
    env_map = load_neon_env_mapping(neon_env_path)
    neon_cfg = parse_neon_migration_config(env_map)
    runtime_cloud_cfg = build_runtime_database_config(neon_cfg)
    local_cfg = load_database_config(env_path=local_env_path, override_env=True, require_password=True, role="runtime")

    local_engine = create_db_engine(local_cfg)
    cloud_engine = create_db_engine(runtime_cloud_cfg)
    try:
        local_conn = check_database_connectivity(local_engine)
        cloud_conn = check_database_connectivity(cloud_engine)
        security = verify_database_security(runtime_cloud_cfg, cloud_engine)

        local_snapshot = collect_database_snapshot_metrics(local_engine)
        cloud_snapshot = collect_database_snapshot_metrics(cloud_engine)

        saved_forecast = json.loads(FORECAST_METRICS_PATH.read_text(encoding="utf-8"))
        saved_anomaly = json.loads(ANOMALY_METRICS_PATH.read_text(encoding="utf-8"))
        parity = compare_local_cloud_parity(local_snapshot, cloud_snapshot, saved_forecast, saved_anomaly)

        bench_df = run_representative_query_benchmarks(
            cloud_engine,
            output_csv_path=benchmarks_path,
            repeats=3,
            phase="neon_cloud_indexed",
            append_to_csv=False,
        )
    finally:
        local_engine.dispose()
        cloud_engine.dispose()

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "local_connectivity": local_conn,
        "cloud_connectivity": cloud_conn,
        "cloud_security": security,
        "local_snapshot": local_snapshot,
        "cloud_snapshot": cloud_snapshot,
        "parity": parity,
        "cloud_query_benchmarks": bench_df.to_dict(orient="records"),
    }

    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Module 09A Neon Cloud PostgreSQL Migration & Parity CLI (non-interactive, zero secret logging)."
    )
    parser.add_argument(
        "command",
        choices=["inspect-backup", "preflight", "restore", "harden", "verify-parity"],
        help="Migration or verification stage to run.",
    )
    parser.add_argument("--env-file", default=str(DEFAULT_NEON_ENV_PATH), help="Path to git-ignored Neon env file.")
    parser.add_argument("--local-env-file", default=str(DEFAULT_LOCAL_ENV_PATH), help="Path to local env file.")
    parser.add_argument("--backup-path", default=str(DEFAULT_BACKUP_PATH), help="Path to custom-format pg_dump file.")
    args = parser.parse_args(argv)

    if args.command == "inspect-backup":
        print(json.dumps(inspect_backup_archive(args.backup_path), indent=2))
        return 0

    neon_cfg = parse_neon_migration_config(load_neon_env_mapping(args.env_file))

    if args.command == "preflight":
        print(json.dumps(run_neon_preflight(neon_cfg, backup_path=args.backup_path), indent=2))
        return 0
    if args.command == "restore":
        print(json.dumps(restore_backup_to_neon(neon_cfg, backup_path=args.backup_path), indent=2))
        return 0
    if args.command == "harden":
        print(json.dumps(harden_neon_runtime_role(neon_cfg), indent=2))
        return 0
    if args.command == "verify-parity":
        result = run_parity_and_cloud_benchmarks(
            neon_env_path=args.env_file,
            local_env_path=args.local_env_file,
        )
        print(json.dumps({"parity_passed": result["parity"]["all_passed"], "failed_checks": result["parity"]["failed_checks"]}, indent=2))
        return 0 if result["parity"]["all_passed"] and result["cloud_security"]["security_verified"] else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
