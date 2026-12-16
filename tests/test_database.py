"""Unit and isolated-schema integration tests for Module 6 (`src/database.py`)."""

from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from src.database import (
    DEFAULT_INDEXES_SQL_PATH,
    DEFAULT_SCHEMA_SQL_PATH,
    DatabaseConfig,
    build_sqlalchemy_url,
    check_database_connectivity,
    create_db_engine,
    get_safe_connection_info,
    initialize_schema_and_indexes,
    load_database_config,
    validate_sql_identifier,
    verify_database_security,
)


TEST_SCHEMA = "test_powergrid_mod6"


def test_env_config_validation_and_password_masking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate env parsing, port bounds, and ensure secrets never appear in repr/logs."""
    for var in ("PGHOST", "PGPORT", "PGDATABASE", "PGUSER", "PGPASSWORD"):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "PGHOST=localhost\nPGPORT=5432\nPGDATABASE=powergrid_intelligence\n"
        "PGUSER=powergrid_app\nPGPASSWORD=super_secret_pw\n",
        encoding="utf-8",
    )

    cfg = load_database_config(env_path=env_file, override_env=True)
    assert cfg.host == "localhost"
    assert cfg.port == 5432
    assert "super_secret_pw" not in repr(cfg)

    safe_info = get_safe_connection_info(cfg)
    assert safe_info["password_configured"] is True
    assert "super_secret_pw" not in str(safe_info)

    url = build_sqlalchemy_url(cfg)
    assert url.drivername == "postgresql+psycopg"
    assert url.render_as_string(hide_password=True).find("super_secret_pw") == -1

    monkeypatch.setenv("PGPORT", "99999")
    with pytest.raises(ValueError, match="between 1 and 65535"):
        load_database_config(env_path=None)

    with pytest.raises(ValueError, match="Unsafe SQL identifier"):
        validate_sql_identifier("public; DROP TABLE meters;")


def test_require_password_secrets_and_hosted_tls_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dashboard mode blocks passwordless fallback and hosted mode mandates TLS."""
    monkeypatch.setenv("PGHOST", "127.0.0.1")
    monkeypatch.setenv("PGPORT", "5432")
    monkeypatch.setenv("PGDATABASE", "powergrid_intelligence")
    monkeypatch.setenv("PGUSER", "powergrid_reader")
    monkeypatch.setenv("PGPASSWORD", "")
    monkeypatch.delenv("PG_DEPLOYMENT_MODE", raising=False)
    monkeypatch.delenv("PGSSLMODE", raising=False)

    with pytest.raises(ValueError, match="passwordless PostgreSQL authentication is disabled"):
        load_database_config(env_path=None, require_password=True)

    # Secrets fallback works securely when env password is empty
    secrets_cfg = load_database_config(
        env_path=None,
        require_password=True,
        secrets={
            "postgres": {
                "host": "db.managed.example.com",
                "port": 5432,
                "database": "powergrid_intelligence",
                "user": "powergrid_reader",
                "password": "secret_hosted_pw",
                "sslmode": "verify-full",
                "deployment_mode": "hosted",
            }
        },
    )
    assert secrets_cfg.deployment_mode == "hosted"
    assert secrets_cfg.sslmode == "verify-full"
    assert secrets_cfg.credential_source == "streamlit_secrets"
    assert "secret_hosted_pw" not in repr(secrets_cfg)

    # Hosted deployment rejects insecure sslmode=disable
    with pytest.raises(ValueError, match="requires verified TLS"):
        load_database_config(
            env_path=None,
            require_password=True,
            secrets={
                "postgres": {
                    "host": "db.managed.example.com",
                    "user": "powergrid_reader",
                    "password": "secret_hosted_pw",
                    "sslmode": "disable",
                    "deployment_mode": "hosted",
                }
            },
        )


def test_connection_failure_raises_informative_error() -> None:
    """Connecting to an unreachable port raises ConnectionError without leaking secrets."""
    bad_cfg = DatabaseConfig(
        host="127.0.0.1",
        port=59999,
        database="nonexistent_db",
        user="nobody",
        password="secret",
    )
    engine = create_db_engine(bad_cfg)
    try:
        with pytest.raises(ConnectionError, match="Unable to connect to PostgreSQL"):
            check_database_connectivity(engine)
    finally:
        engine.dispose()


@pytest.fixture()
def isolated_pg_engine():
    """Provide an engine scoped strictly to an isolated test schema, never `public`."""
    try:
        cfg = load_database_config(role="ingest")
        admin_engine = create_db_engine(cfg)
        check_database_connectivity(admin_engine)
    except Exception as exc:
        pytest.skip(f"PostgreSQL unavailable for integration tests: {exc}")

    with admin_engine.begin() as conn:
        conn.execute(text(f'DROP SCHEMA IF EXISTS "{TEST_SCHEMA}" CASCADE'))
        conn.execute(text(f'CREATE SCHEMA "{TEST_SCHEMA}"'))

    scoped_engine = create_db_engine(cfg, schema=TEST_SCHEMA)
    try:
        initialize_schema_and_indexes(
            scoped_engine,
            schema_sql_path=DEFAULT_SCHEMA_SQL_PATH,
            indexes_sql_path=DEFAULT_INDEXES_SQL_PATH,
        )
        yield scoped_engine
    finally:
        scoped_engine.dispose()
        with admin_engine.begin() as conn:
            conn.execute(text(f'DROP SCHEMA IF EXISTS "{TEST_SCHEMA}" CASCADE'))
        admin_engine.dispose()


@pytest.mark.integration
def test_schema_constraints_pk_fk_and_null_handling(isolated_pg_engine) -> None:
    """Verify PK, FK, CHECK constraints, and SQL NULL preservation in live PostgreSQL."""
    with isolated_pg_engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO meters (meter_id, estimated_activation_ts) "
                "VALUES ('MT_001', NULL)"
            )
        )
        # Valid inactive row with SQL NULL load_kw
        conn.execute(
            text(
                "INSERT INTO hourly_energy "
                "(meter_id, timestamp, load_kw, valid_readings, is_active, is_dst_affected, is_valid_target) "
                "VALUES ('MT_001', '2011-01-01 01:00:00', NULL, 0, FALSE, FALSE, FALSE)"
            )
        )
        stored_load = conn.execute(
            text("SELECT load_kw FROM hourly_energy WHERE meter_id = 'MT_001'")
        ).scalar_one()
        assert stored_load is None

    # FK violation on missing meter_id
    with pytest.raises(IntegrityError):
        with isolated_pg_engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO hourly_energy "
                    "(meter_id, timestamp, load_kw, valid_readings, is_active, is_dst_affected, is_valid_target) "
                    "VALUES ('MT_UNKNOWN', '2012-01-01 01:00:00', 10.0, 4, TRUE, FALSE, TRUE)"
                )
            )

    # CHECK violation: negative load_kw rejected
    with pytest.raises(IntegrityError):
        with isolated_pg_engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO hourly_energy "
                    "(meter_id, timestamp, load_kw, valid_readings, is_active, is_dst_affected, is_valid_target) "
                    "VALUES ('MT_001', '2012-01-01 02:00:00', -5.0, 4, TRUE, FALSE, FALSE)"
                )
            )


@pytest.mark.integration
def test_live_scram_auth_and_readonly_reader_role() -> None:
    """Verify genuine SCRAM-SHA-256 enforcement and least-privilege powergrid_reader role."""
    cfg = load_database_config(override_env=True, role="runtime", require_password=True)
    engine = create_db_engine(cfg)
    try:
        sec = verify_database_security(cfg, engine)
        assert sec["active_role"] == "powergrid_reader"
        assert sec["password_supplied_in_config"] is True
        assert sec["password_auth_enforced"] is True
        assert sec["wrong_password_rejected"] is True
        assert sec["empty_password_rejected"] is True
        assert sec["readonly_role_verified"] is True
        assert sec["write_privileges_absent"] is True
        assert sec["schema_create_revoked"] is True
        assert sec["write_probe_rejected"] is True
        assert sec["public_deployment_ready"] is False
    finally:
        engine.dispose()
