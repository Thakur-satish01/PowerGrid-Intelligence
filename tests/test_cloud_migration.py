"""Module 09A: Cloud Configuration, TLS, Privilege Hardening & Parity Tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from sqlalchemy.exc import SQLAlchemyError

from dashboard.services import load_dashboard_database_config
from dashboard.utils import sanitize_error_message
from src.database import (
    DEFAULT_CONNECT_TIMEOUT,
    DEFAULT_STATEMENT_TIMEOUT_MS,
    DatabaseConfig,
    load_database_config,
    resolve_default_sslrootcert,
    verify_database_security,
)
from src.neon_migration import (
    DEFAULT_BACKUP_PATH,
    DEFAULT_NEON_ENV_PATH,
    compare_local_cloud_parity,
    inspect_backup_archive,
    load_neon_env_mapping,
    parse_neon_migration_config,
)


def _valid_neon_env_map() -> dict[str, str]:
    return {
        "NEON_DIRECT_HOST": "ep-quiet-hall-123456.us-east-2.aws.neon.tech",
        "NEON_OWNER_USER": "neondb_owner",
        "NEON_OWNER_PASSWORD": "OwnerSecretValue_987!",
        "PGHOST": "ep-quiet-hall-123456-pooler.us-east-2.aws.neon.tech",
        "PGPORT": "5432",
        "PGDATABASE": "powergrid_intelligence",
        "PGUSER": "powergrid_reader",
        "PGPASSWORD": "ReaderSecretValue_123!",
        "PGSSLMODE": "verify-full",
        "PG_DEPLOYMENT_MODE": "hosted",
        "PGCONNECT_TIMEOUT": "10",
        "PGSTATEMENT_TIMEOUT_MS": "15000",
    }


def test_hosted_database_config_enforces_verify_full_and_certifi(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hosted mode defaults to sslmode='verify-full' and certifi root CA when omitted."""
    for key in ("PGHOST", "PGPORT", "PGDATABASE", "PGUSER", "PGPASSWORD", "PGSSLMODE", "PGSSLROOTCERT", "PG_DEPLOYMENT_MODE"):
        monkeypatch.delenv(key, raising=False)

    secrets = {
        "PGHOST": "ep-sample-pooler.us-east-2.aws.neon.tech",
        "PGPORT": "5432",
        "PGDATABASE": "powergrid_intelligence",
        "PGUSER": "powergrid_reader",
        "PGPASSWORD": "StrongSamplePassword!1",
        "PG_DEPLOYMENT_MODE": "hosted",
    }
    cfg = load_database_config(env_path=Path("/nonexistent/.env"), secrets=secrets, require_password=True)
    assert cfg.deployment_mode == "hosted"
    assert cfg.sslmode == "verify-full"
    assert cfg.sslrootcert == resolve_default_sslrootcert()
    assert cfg.connect_timeout == DEFAULT_CONNECT_TIMEOUT
    assert cfg.statement_timeout_ms == DEFAULT_STATEMENT_TIMEOUT_MS


def test_hosted_mode_rejects_loopback_and_weak_tls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hosted deployments must reject loopback hosts and weak TLS modes."""
    for key in ("PGHOST", "PGPORT", "PGDATABASE", "PGUSER", "PGPASSWORD", "PGSSLMODE", "PG_DEPLOYMENT_MODE"):
        monkeypatch.delenv(key, raising=False)

    with pytest.raises(ValueError, match="loopback"):
        load_database_config(
            env_path=Path("/nonexistent/.env"),
            secrets={
                "PGHOST": "127.0.0.1",
                "PGDATABASE": "powergrid_intelligence",
                "PGUSER": "powergrid_reader",
                "PGPASSWORD": "StrongSamplePassword!1",
                "PG_DEPLOYMENT_MODE": "hosted",
                "PGSSLMODE": "verify-full",
            },
        )

    with pytest.raises(ValueError, match="verify-ca|verify-full|Insecure"):
        load_database_config(
            env_path=Path("/nonexistent/.env"),
            secrets={
                "PGHOST": "ep-sample.us-east-2.aws.neon.tech",
                "PGDATABASE": "powergrid_intelligence",
                "PGUSER": "powergrid_reader",
                "PGPASSWORD": "StrongSamplePassword!1",
                "PG_DEPLOYMENT_MODE": "hosted",
                "PGSSLMODE": "require",
            },
        )


def test_dashboard_config_honors_pg_env_file_without_touching_local_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Setting PG_ENV_FILE loads an alternate env file while leaving .env unmodified."""
    alt_env = tmp_path / ".env.neon"
    alt_env.write_text(
        "\n".join(
            [
                "PGHOST=ep-sample-pooler.us-east-2.aws.neon.tech",
                "PGPORT=5432",
                "PGDATABASE=powergrid_intelligence",
                "PGUSER=powergrid_reader",
                "PGPASSWORD=TempCloudPassword_99!",
                "PGSSLMODE=verify-full",
                "PG_DEPLOYMENT_MODE=hosted",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("PG_ENV_FILE", str(alt_env))

    cfg = load_dashboard_database_config()
    assert cfg.host == "ep-sample-pooler.us-east-2.aws.neon.tech"
    assert cfg.user == "powergrid_reader"
    assert cfg.sslmode == "verify-full"
    assert cfg.deployment_mode == "hosted"


def test_sanitize_error_message_masks_neon_hosts_and_secrets() -> None:
    """User-facing errors must mask Neon hostnames, DSNs, and password parameters."""
    raw = (
        'connection to server at "ep-silent-river-123456-pooler.us-east-2.aws.neon.tech" '
        "(3.12.45.67), port 5432 failed: postgresql://powergrid_reader:TopSecret99@ep-silent.neon.tech/powergrid_intelligence "
        "host=ep-silent.neon.tech password=TopSecret99"
    )
    masked = sanitize_error_message(RuntimeError(raw))
    assert "TopSecret99" not in masked
    assert "neon.tech" not in masked
    assert "ep-silent" not in masked
    assert "3.12.45.67" not in masked
    assert "Database connection or query failed" in masked


def test_verify_database_security_rejects_neon_superuser_membership() -> None:
    """A runtime role inheriting neon_superuser or pg_write_all_data must fail security_verified."""
    cfg = DatabaseConfig(
        host="ep-sample.us-east-2.aws.neon.tech",
        port=5432,
        database="powergrid_intelligence",
        user="powergrid_reader",
        password="StrongPassword!1",
        sslmode="verify-full",
        sslrootcert=resolve_default_sslrootcert(),
        deployment_mode="hosted",
        credential_source="streamlit_secrets",
    )

    mock_conn = MagicMock()
    role_row = {
        "rolname": "powergrid_reader",
        "rolsuper": False,
        "rolcreatedb": False,
        "rolcreaterole": False,
        "rolbypassrls": False,
        "is_db_owner": False,
        "owns_public_tables": False,
        "member_of_privileged_role": True,
    }
    priv_row = {
        "can_insert": False,
        "can_update": False,
        "can_delete": False,
        "can_truncate": False,
        "can_create_public": False,
    }
    ssl_row = {"ssl": True, "version": "TLSv1.3", "cipher": "TLS_AES_256_GCM_SHA384"}

    probe_conn = MagicMock()
    probe_conn.execute.side_effect = SQLAlchemyError("permission denied for table meters")

    mock_conn.execute.side_effect = [
        MagicMock(mappings=lambda: MagicMock(one=lambda: role_row)),
        MagicMock(mappings=lambda: MagicMock(one=lambda: priv_row)),
        MagicMock(mappings=lambda: MagicMock(first=lambda: ssl_row)),
    ]

    mock_engine = MagicMock()
    mock_engine.connect.return_value.__enter__.side_effect = [MagicMock(), mock_conn, probe_conn]
    mock_engine.connect.return_value.__exit__.return_value = False

    with patch("src.database._probe_single_connection_fails", return_value=True):
        report = verify_database_security(cfg, mock_engine)

    assert report["member_of_privileged_role"] is True
    assert report["non_privileged_role"] is False
    assert report["readonly_role_verified"] is False
    assert report["security_verified"] is False
    assert report["public_deployment_ready"] is False


def test_parse_neon_migration_config_validation() -> None:
    """Reject pooler direct hosts, placeholder credentials, and shared owner/runtime roles."""
    valid = parse_neon_migration_config(_valid_neon_env_map())
    assert valid.direct_host == "ep-quiet-hall-123456.us-east-2.aws.neon.tech"
    assert valid.runtime_user == "powergrid_reader"

    bad_pooler = _valid_neon_env_map()
    bad_pooler["NEON_DIRECT_HOST"] = "ep-quiet-hall-123456-pooler.us-east-2.aws.neon.tech"
    with pytest.raises(ValueError, match="-pooler"):
        parse_neon_migration_config(bad_pooler)

    bad_placeholder = _valid_neon_env_map()
    bad_placeholder["PGPASSWORD"] = "<REPLACE_ME>"
    with pytest.raises(ValueError, match="incomplete or contains template placeholders"):
        parse_neon_migration_config(bad_placeholder)

    bad_owner_match = _valid_neon_env_map()
    bad_owner_match["NEON_OWNER_USER"] = "powergrid_reader"
    with pytest.raises(ValueError, match="separate roles"):
        parse_neon_migration_config(bad_owner_match)


def test_compare_local_cloud_parity_detects_exact_match_and_drift() -> None:
    """Parity helper compares DB snapshots cleanly against saved JSON artifacts."""
    forecast_metrics = json.loads(Path("results/forecast_metrics.json").read_text(encoding="utf-8"))
    anomaly_metrics = json.loads(Path("results/anomaly_metrics.json").read_text(encoding="utf-8"))

    snapshot: dict[str, Any] = {
        "table_counts": {
            "meters": 15,
            "hourly_energy": 525960,
            "forecast_predictions": 130650,
            "anomaly_monitoring": 65865,
            "model_metrics": 6,
        },
        "total_stored_rows": 722496,
        "grid": {
            "unique_meters": 15,
            "min_hourly_ts": "2012-01-01 01:00:00",
            "max_hourly_ts": "2014-12-31 23:00:00",
            "valid_hourly_observations": 365491,
            "invalid_hourly_observations": 160469,
            "min_hours_per_meter": 35064,
            "max_hours_per_meter": 35064,
        },
        "forecast_by_split": {
            "validation": {"total_observations": 64785, "mae_kw": 4.6422, "rmse_kw": 8.0529, "wape_pct": 6.209, "mean_signed_error_kw": -0.0654},
            "test": {"total_observations": 65865, "mae_kw": 4.5578, "rmse_kw": 7.8637, "wape_pct": 6.1462, "mean_signed_error_kw": -0.1131},
        },
        "test_extended_metrics": {"mape_pct": 10.5069, "mape_evaluated_count": 65802, "r2": 0.9891},
        "anomaly_summary": {
            "total_monitored": 65865,
            "candidate_alerts": 3091,
            "validated_alerts": 1565,
            "high_severity": 1017,
            "medium_severity": 548,
            "low_severity": 0,
            "candidate_only": 1526,
        },
        "constraints": ["meters:PRIMARY KEY:meters_pkey"],
        "indexes": ["meters:meters_pkey"],
    }

    ok = compare_local_cloud_parity(snapshot, copy.deepcopy(snapshot), forecast_metrics, anomaly_metrics)
    assert ok["all_passed"] is True
    assert ok["failed_checks"] == []

    drifted = copy.deepcopy(snapshot)
    drifted["table_counts"]["hourly_energy"] = 525959
    bad = compare_local_cloud_parity(snapshot, drifted, forecast_metrics, anomaly_metrics)
    assert bad["all_passed"] is False
    assert "table_counts_match_local" in bad["failed_checks"]


def test_local_backup_archive_integrity_if_present() -> None:
    """When the private local pg_dump backup exists, verify permissions and 5-table TOC."""
    if not DEFAULT_BACKUP_PATH.exists():
        pytest.skip("Private pre-Neon backup archive not present in this environment.")
    info = inspect_backup_archive(DEFAULT_BACKUP_PATH)
    assert info["group_world_readable"] is False
    assert sorted(info["table_data_entries"]) == sorted(
        ["meters", "hourly_energy", "forecast_predictions", "anomaly_monitoring", "model_metrics"]
    )


@pytest.mark.cloud
def test_live_neon_cloud_connectivity_and_security() -> None:
    """Verify live Neon connectivity and read-only least-privilege role when `.env.neon` is configured."""
    if not DEFAULT_NEON_ENV_PATH.exists():
        pytest.skip(".env.neon not present locally.")
    try:
        neon_cfg = parse_neon_migration_config(load_neon_env_mapping(DEFAULT_NEON_ENV_PATH))
    except ValueError:
        pytest.skip(".env.neon exists but still contains template placeholders.")

    from src.database import check_database_connectivity, create_db_engine
    from src.neon_migration import build_runtime_database_config

    runtime_cfg = build_runtime_database_config(neon_cfg)
    engine = create_db_engine(runtime_cfg)
    try:
        conn_info = check_database_connectivity(engine)
        sec_info = verify_database_security(runtime_cfg, engine)
        assert conn_info["connected"] is True
        assert conn_info["current_database"] == "powergrid_intelligence"
        assert conn_info["current_user"] == "powergrid_reader"
        assert sec_info["tls_active"] is True
        assert sec_info["configured_sslmode"] == "verify-full"
        assert sec_info["password_auth_enforced"] is True
        assert sec_info["readonly_role_verified"] is True
        assert sec_info["member_of_privileged_role"] is False
        assert sec_info["security_verified"] is True
        assert sec_info["public_deployment_ready"] is True

        # Verify PUBLIC has zero write/read privileges across the five application tables
        from sqlalchemy import text

        with engine.connect() as conn:
            public_privs = conn.execute(
                text(
                    """
                    SELECT COUNT(*) FROM pg_class c
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    WHERE n.nspname = 'public'
                      AND c.relkind = 'r'
                      AND (
                        has_table_privilege('public', c.oid, 'SELECT')
                        OR has_table_privilege('public', c.oid, 'INSERT')
                        OR has_table_privilege('public', c.oid, 'UPDATE')
                        OR has_table_privilege('public', c.oid, 'DELETE')
                        OR has_table_privilege('public', c.oid, 'TRUNCATE')
                      )
                    """
                )
            ).scalar_one()
        assert int(public_privs) == 0
    finally:
        engine.dispose()


def test_streamlit_cloud_nested_secrets_without_env_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nested st.secrets['postgres'] resolves dynamically without .env or .env.neon files."""
    for key in ("PG_ENV_FILE", "PGHOST", "PGPORT", "PGDATABASE", "PGUSER", "PGPASSWORD", "PGSSLMODE", "PGSSLROOTCERT", "PG_DEPLOYMENT_MODE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PG_ENV_FILE", str(tmp_path / "missing.env"))

    fake_secrets = {
        "postgres": {
            "host": "ep-cloud-pooler.us-east-2.aws.neon.tech",
            "port": 5432,
            "database": "powergrid_intelligence",
            "user": "powergrid_reader",
            "password": "CloudSecretsPassword_99!",
            "sslmode": "verify-full",
            "deployment_mode": "hosted",
        }
    }
    import streamlit as st

    monkeypatch.setattr(st, "secrets", fake_secrets, raising=False)
    cfg = load_dashboard_database_config()
    assert cfg.host == "ep-cloud-pooler.us-east-2.aws.neon.tech"
    assert cfg.user == "powergrid_reader"
    assert cfg.sslmode == "verify-full"
    assert cfg.deployment_mode == "hosted"
    assert cfg.credential_source == "streamlit_secrets"
    assert cfg.sslrootcert == resolve_default_sslrootcert()
    assert cfg.connect_timeout == DEFAULT_CONNECT_TIMEOUT
    assert cfg.statement_timeout_ms == DEFAULT_STATEMENT_TIMEOUT_MS


def test_cold_start_retry_recovers_transient_error_and_stops_on_auth_error() -> None:
    """Transient Neon cold-start OperationalError retries once; auth failures abort immediately."""
    from sqlalchemy.exc import OperationalError
    from src.database import check_database_connectivity

    ok_row = {
        "server_version": "PostgreSQL 18.7",
        "current_database": "powergrid_intelligence",
        "current_user": "powergrid_reader",
        "current_schema": "public",
    }
    transient_conn = MagicMock()
    transient_conn.execute.side_effect = OperationalError("SELECT 1", {}, Exception("cold start wake"))
    ok_conn = MagicMock()
    ok_conn.execute.return_value.mappings.return_value.one.return_value = ok_row

    engine_ok = MagicMock()
    engine_ok.connect.return_value.__enter__.side_effect = [transient_conn, ok_conn]
    engine_ok.connect.return_value.__exit__.return_value = False

    res = check_database_connectivity(engine_ok, retries=1, retry_delay_s=0.0)
    assert res["connected"] is True
    assert engine_ok.connect.return_value.__enter__.call_count == 2

    auth_conn = MagicMock()
    auth_conn.execute.side_effect = OperationalError(
        "SELECT 1", {}, Exception("password authentication failed for user powergrid_reader")
    )
    engine_auth = MagicMock()
    engine_auth.connect.return_value.__enter__.return_value = auth_conn
    engine_auth.connect.return_value.__exit__.return_value = False

    with pytest.raises(ConnectionError, match="Unable to connect"):
        check_database_connectivity(engine_auth, retries=2, retry_delay_s=0.0)
    assert auth_conn.execute.call_count == 1


def test_public_cloud_hardening_csv_cap_config_and_zero_admin_imports() -> None:
    """Verify bounded CSV export, XSRF/non-loopback Streamlit config, and zero admin imports."""
    import tomllib
    import pandas as pd
    from dashboard.utils import MAX_PUBLIC_CSV_EXPORT_ROWS, dataframe_to_csv_bytes

    oversized = pd.DataFrame({"x": range(MAX_PUBLIC_CSV_EXPORT_ROWS + 50)})
    csv_text = dataframe_to_csv_bytes(oversized).decode("utf-8").splitlines()
    assert len(csv_text) == MAX_PUBLIC_CSV_EXPORT_ROWS + 1

    cfg_toml = tomllib.loads(Path(".streamlit/config.toml").read_text(encoding="utf-8"))
    assert cfg_toml["server"]["headless"] is True
    assert cfg_toml["server"]["enableXsrfProtection"] is True
    assert "address" not in cfg_toml["server"]

    runtime_py_files = [Path("app.py"), *Path("dashboard").rglob("*.py")]
    for py_path in runtime_py_files:
        text_src = py_path.read_text(encoding="utf-8")
        assert "import src.database_ingestion" not in text_src
        assert "from src.database_ingestion" not in text_src
        assert "import src.neon_migration" not in text_src
        assert "from src.neon_migration" not in text_src


def test_dynamic_postgres_version_formatting_supports_pg17_and_pg18() -> None:
    """Verify UI engine labels format PostgreSQL 17.12 (local) and 18.7 (Neon) cleanly."""
    from dashboard.utils import format_postgres_version_short

    assert format_postgres_version_short("PostgreSQL 18.7 (fc890652) on aarch64-unknown-linux-gnu") == "PostgreSQL 18.7"
    assert format_postgres_version_short("PostgreSQL 17.12 (Homebrew) on aarch64-apple-darwin27.2.0") == "PostgreSQL 17.12"
    assert format_postgres_version_short(None) == "PostgreSQL"
