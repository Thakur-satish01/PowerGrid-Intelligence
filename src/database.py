"""Module 6 & 07D: Secure PostgreSQL Configuration, TLS, Engine & Security Verification.

Supports:
- Environment variables / `.env` via `python-dotenv`
- Optional Streamlit Secrets (`[postgres]` or top-level `PG*` keys)
- Mandatory non-empty passwords (`require_password=True`) preventing silent passwordless fallback
- TLS `sslmode` & `sslrootcert` enforcement for hosted deployments
- Genuine live authentication, wrong/empty-password rejection, and least-privilege role verification
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping

import certifi
from dotenv import dotenv_values
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine, URL
from sqlalchemy.exc import OperationalError, ProgrammingError, SQLAlchemyError


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_SCHEMA_SQL_PATH = PROJECT_ROOT / "sql/schema.sql"
DEFAULT_INDEXES_SQL_PATH = PROJECT_ROOT / "sql/indexes.sql"

_VALID_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
_STRICT_TLS_MODES = {"verify-ca", "verify-full"}
DEFAULT_CONNECT_TIMEOUT = 10
DEFAULT_STATEMENT_TIMEOUT_MS = 15000


def resolve_default_sslrootcert() -> str | None:
    """Return trusted Mozilla CA bundle from `certifi` when available."""
    try:
        ca_path = certifi.where()
        if ca_path and Path(ca_path).exists():
            return str(ca_path)
    except Exception:
        pass
    return None


@dataclass(frozen=True)
class DatabaseConfig:
    """Validated PostgreSQL connection configuration (secrets never logged)."""

    host: str
    port: int
    database: str
    user: str
    password: str | None = None
    sslmode: str = "prefer"
    sslrootcert: str | None = None
    deployment_mode: str = "local"
    credential_source: str = "environment"
    connect_timeout: int = DEFAULT_CONNECT_TIMEOUT
    statement_timeout_ms: int = DEFAULT_STATEMENT_TIMEOUT_MS

    def __repr__(self) -> str:
        return (
            f"DatabaseConfig(host={self.host!r}, port={self.port}, "
            f"database={self.database!r}, user={self.user!r}, "
            f"sslmode={self.sslmode!r}, deployment_mode={self.deployment_mode!r}, password='***')"
        )


def validate_sql_identifier(identifier: str) -> str:
    """Ensure a schema or table name is a safe SQL identifier."""
    if not _VALID_IDENT_RE.match(identifier):
        raise ValueError(f"Unsafe SQL identifier: {identifier!r}")
    return identifier


def is_loopback_host(host: str) -> bool:
    """Return True only for local loopback hostnames/IPs."""
    return host.strip().lower() in _LOOPBACK_HOSTS


def _extract_secrets_mapping(secrets: Mapping[str, Any] | None) -> dict[str, str]:
    """Safely extract `postgres` or top-level `PG*` string entries from Streamlit secrets."""
    if secrets is None:
        return {}
    try:
        if not secrets:
            return {}
        out: dict[str, str] = {}
        pg_block = secrets.get("postgres") if isinstance(secrets, Mapping) else None
        if isinstance(pg_block, Mapping):
            mapping = {
                "PGHOST": pg_block.get("host") or pg_block.get("PGHOST"),
                "PGPORT": pg_block.get("port") or pg_block.get("PGPORT"),
                "PGDATABASE": pg_block.get("database") or pg_block.get("PGDATABASE"),
                "PGUSER": pg_block.get("user") or pg_block.get("PGUSER"),
                "PGPASSWORD": pg_block.get("password") or pg_block.get("PGPASSWORD"),
                "PGSSLMODE": pg_block.get("sslmode") or pg_block.get("PGSSLMODE"),
                "PGSSLROOTCERT": pg_block.get("sslrootcert") or pg_block.get("PGSSLROOTCERT"),
                "PG_DEPLOYMENT_MODE": pg_block.get("deployment_mode") or pg_block.get("PG_DEPLOYMENT_MODE"),
                "PGCONNECT_TIMEOUT": pg_block.get("connect_timeout") or pg_block.get("PGCONNECT_TIMEOUT"),
                "PGSTATEMENT_TIMEOUT_MS": pg_block.get("statement_timeout_ms") or pg_block.get("PGSTATEMENT_TIMEOUT_MS"),
            }
            for k, v in mapping.items():
                if v is not None and str(v).strip() != "":
                    out[k] = str(v).strip()
        for k in (
            "PGHOST",
            "PGPORT",
            "PGDATABASE",
            "PGUSER",
            "PGPASSWORD",
            "PGSSLMODE",
            "PGSSLROOTCERT",
            "PG_DEPLOYMENT_MODE",
            "PGCONNECT_TIMEOUT",
            "PGSTATEMENT_TIMEOUT_MS",
        ):
            if k not in out and k in secrets and secrets[k] is not None and str(secrets[k]).strip() != "":
                out[k] = str(secrets[k]).strip()
        return out
    except Exception:
        # Streamlit raises StreamlitSecretNotFoundError lazily when secrets.toml is absent.
        return {}


def load_database_config(
    env_path: str | Path | None = DEFAULT_ENV_PATH,
    override_env: bool = False,
    require_password: bool = False,
    secrets: Mapping[str, Any] | None = None,
    role: str = "runtime",
) -> DatabaseConfig:
    """Load and validate PostgreSQL credentials from `.env`, environment vars, or secrets.

    When `role='ingest'`, prefers `PG_INGEST_USER` / `PG_INGEST_PASSWORD` if defined, keeping
    ingestion/owner credentials separate from the least-privilege dashboard runtime role.
    """
    file_vals: dict[str, str] = {}
    if env_path is not None and Path(env_path).exists():
        file_vals = {
            str(k): str(v).strip()
            for k, v in dotenv_values(dotenv_path=Path(env_path)).items()
            if k is not None and v is not None
        }

    sec_vals = _extract_secrets_mapping(secrets)
    env_pw = (os.getenv("PGPASSWORD") or "").strip()
    file_pw = file_vals.get("PGPASSWORD", "").strip()
    using_secrets_source = bool(
        sec_vals
        and sec_vals.get("PGPASSWORD", "").strip()
        and (not env_pw and (not file_pw or not override_env))
    )

    def _get_val(key: str, default: str = "") -> str:
        env_v = os.getenv(key)
        env_clean = env_v.strip() if env_v is not None else ""
        file_clean = file_vals.get(key, "")

        if using_secrets_source and key in sec_vals and sec_vals[key] != "":
            return sec_vals[key]
        if override_env and file_clean != "":
            return file_clean
        if env_clean != "":
            return env_clean
        if file_clean != "":
            return file_clean
        if key in sec_vals and sec_vals[key] != "":
            return sec_vals[key]
        return default

    source = "streamlit_secrets" if using_secrets_source else "environment"

    host = _get_val("PGHOST", "127.0.0.1")
    port_raw = _get_val("PGPORT", "5432")
    database = _get_val("PGDATABASE", "powergrid_intelligence")

    if role == "ingest":
        user = _get_val("PG_INGEST_USER") or _get_val("PGUSER", "powergrid_app")
        password = _get_val("PG_INGEST_PASSWORD") or _get_val("PGPASSWORD", "")
    else:
        user = _get_val("PGUSER", "powergrid_app")
        password = _get_val("PGPASSWORD", "")

    mode_raw = _get_val("PG_DEPLOYMENT_MODE", "")
    if mode_raw:
        deployment_mode = mode_raw.lower()
    else:
        deployment_mode = "local" if is_loopback_host(host) else "hosted"

    if deployment_mode not in ("local", "hosted"):
        raise ValueError(f"PG_DEPLOYMENT_MODE must be 'local' or 'hosted', got {deployment_mode!r}.")

    default_ssl = "verify-full" if deployment_mode == "hosted" else "prefer"
    sslmode = _get_val("PGSSLMODE", default_ssl).lower()
    sslrootcert_raw = _get_val("PGSSLROOTCERT", "")
    sslrootcert = sslrootcert_raw or (
        resolve_default_sslrootcert() if sslmode in ("verify-ca", "verify-full") else None
    )

    connect_timeout_raw = _get_val("PGCONNECT_TIMEOUT", str(DEFAULT_CONNECT_TIMEOUT))
    statement_timeout_raw = _get_val("PGSTATEMENT_TIMEOUT_MS", str(DEFAULT_STATEMENT_TIMEOUT_MS))
    try:
        connect_timeout = int(connect_timeout_raw)
        statement_timeout_ms = int(statement_timeout_raw)
    except ValueError as exc:
        raise ValueError("PGCONNECT_TIMEOUT and PGSTATEMENT_TIMEOUT_MS must be integers.") from exc
    if connect_timeout < 1 or statement_timeout_ms < 100:
        raise ValueError("Database timeouts must satisfy connect_timeout >= 1s and statement_timeout_ms >= 100ms.")

    if not host:
        raise ValueError("Database configuration error: PGHOST cannot be empty.")
    if not database:
        raise ValueError("Database configuration error: PGDATABASE cannot be empty.")
    if not user:
        raise ValueError("Database configuration error: PGUSER cannot be empty.")

    try:
        port = int(port_raw)
    except ValueError as exc:
        raise ValueError(f"Invalid PGPORT value: {port_raw!r}") from exc
    if not (1 <= port <= 65535):
        raise ValueError(f"PGPORT must be between 1 and 65535, got {port}.")

    if (require_password or deployment_mode == "hosted") and password == "":
        raise ValueError(
            "Database security error: PGPASSWORD is empty or missing. "
            "Silent fallback to passwordless PostgreSQL authentication is disabled."
        )

    if deployment_mode == "hosted" and sslmode not in _STRICT_TLS_MODES:
        raise ValueError(
            f"Hosted PostgreSQL requires verified TLS (`sslmode` in {sorted(_STRICT_TLS_MODES)}), "
            f"got {sslmode!r}."
        )

    if deployment_mode == "hosted" and is_loopback_host(host):
        raise ValueError(
            "Hosted deployment mode cannot target a loopback address (127.0.0.1/localhost)."
        )

    return DatabaseConfig(
        host=host,
        port=port,
        database=database,
        user=user,
        password=password if password != "" else None,
        sslmode=sslmode,
        sslrootcert=sslrootcert,
        deployment_mode=deployment_mode,
        credential_source=source,
        connect_timeout=connect_timeout,
        statement_timeout_ms=statement_timeout_ms,
    )


def build_sqlalchemy_url(config: DatabaseConfig) -> URL:
    """Construct a safe SQLAlchemy Psycopg 3 URL without string interpolation."""
    return URL.create(
        drivername="postgresql+psycopg",
        username=config.user,
        password=config.password,
        host=config.host,
        port=config.port,
        database=config.database,
    )


def get_safe_connection_info(config: DatabaseConfig) -> dict[str, Any]:
    """Return non-sensitive connection metadata (password strictly omitted)."""
    return {
        "driver": "postgresql+psycopg",
        "host": config.host,
        "port": config.port,
        "database": config.database,
        "user": config.user,
        "password_configured": config.password is not None,
        "sslmode": config.sslmode,
        "sslrootcert_configured": config.sslrootcert is not None,
        "deployment_mode": config.deployment_mode,
        "is_loopback_host": is_loopback_host(config.host),
        "credential_source": config.credential_source,
        "connect_timeout": config.connect_timeout,
        "statement_timeout_ms": config.statement_timeout_ms,
    }


def create_db_engine(
    config: DatabaseConfig | None = None,
    schema: str | None = None,
    pool_size: int = 5,
    max_overflow: int = 5,
) -> Engine:
    """Create a SQLAlchemy Engine backed by Psycopg 3 and TLS/pool configuration."""
    cfg = config if config is not None else load_database_config()
    url = build_sqlalchemy_url(cfg)

    connect_args: dict[str, Any] = {"connect_timeout": int(cfg.connect_timeout)}
    if cfg.password is None:
        connect_args["password"] = ""
    if cfg.sslmode:
        connect_args["sslmode"] = cfg.sslmode
    if cfg.sslrootcert:
        connect_args["sslrootcert"] = cfg.sslrootcert

    engine = create_engine(
        url,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_pre_ping=True,
        pool_recycle=300,
        connect_args=connect_args,
        future=True,
    )

    if schema is not None:
        safe_schema = validate_sql_identifier(schema)

        @event.listens_for(engine, "connect")
        def _set_search_path(dbapi_connection: Any, _connection_record: Any) -> None:
            with dbapi_connection.cursor() as cur:
                cur.execute(f'SET search_path TO "{safe_schema}"')
            dbapi_connection.commit()

    return engine


def _probe_single_connection_fails(config: DatabaseConfig, override_password: str | None) -> bool:
    """Test using a fresh non-pooled connection whether bad/empty credentials are rejected."""
    probe_cfg = DatabaseConfig(
        host=config.host,
        port=config.port,
        database=config.database,
        user=config.user,
        password=override_password,
        sslmode=config.sslmode,
        sslrootcert=config.sslrootcert,
        deployment_mode=config.deployment_mode,
    )
    probe_url = build_sqlalchemy_url(probe_cfg)
    probe_args: dict[str, Any] = {"connect_timeout": 3}
    # Explicitly pass empty password to prevent libpq falling back to ambient PGPASSWORD env var
    if override_password is None or override_password == "":
        probe_args["password"] = ""
    if probe_cfg.sslmode:
        probe_args["sslmode"] = probe_cfg.sslmode
    if probe_cfg.sslrootcert:
        probe_args["sslrootcert"] = probe_cfg.sslrootcert

    temp_eng = create_engine(probe_url, poolclass=None, connect_args=probe_args, future=True)
    try:
        with temp_eng.connect() as conn:
            conn.execute(text("SELECT 1"))
        return False
    except (OperationalError, SQLAlchemyError):
        return True
    finally:
        temp_eng.dispose()


def verify_database_security(config: DatabaseConfig, engine: Engine) -> dict[str, Any]:
    """Independently probe PostgreSQL password enforcement, read-only role, and TLS state."""
    password_supplied = bool(config.password and config.password.strip())

    # 1. Fresh connection probes (never assume password enforcement just from env config!)
    correct_auth_ok = False
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        correct_auth_ok = True
    except Exception:
        correct_auth_ok = False

    wrong_pw = f"{config.password}_invalid_probe_check" if config.password else "invalid_probe_check"
    wrong_password_rejected = _probe_single_connection_fails(config, wrong_pw)
    empty_password_rejected = _probe_single_connection_fails(config, "")
    password_auth_enforced = bool(
        password_supplied and correct_auth_ok and wrong_password_rejected and empty_password_rejected
    )

    # 2. Least-privilege & read-only role audit via PostgreSQL catalogs + live write probe
    role_meta: dict[str, Any] = {}
    write_privileges_absent = False
    write_probe_rejected = False
    schema_create_revoked = False
    tls_active = False
    tls_version: str | None = None
    tls_cipher: str | None = None

    with engine.connect() as conn:
        role_row = conn.execute(
            text(
                """
                SELECT
                    r.rolname,
                    r.rolsuper,
                    r.rolcreatedb,
                    r.rolcreaterole,
                    r.rolbypassrls,
                    (pg_get_userbyid(d.datdba) = r.rolname) AS is_db_owner,
                    EXISTS (
                        SELECT 1 FROM pg_tables t
                        WHERE t.schemaname = 'public' AND t.tableowner = r.rolname
                    ) AS owns_public_tables,
                    EXISTS (
                        SELECT 1 FROM pg_auth_members am
                        JOIN pg_roles pr ON pr.oid = am.roleid
                        WHERE am.member = r.oid
                          AND pr.rolname IN ('neon_superuser', 'pg_write_all_data', 'rds_superuser')
                    ) AS member_of_privileged_role
                FROM pg_roles r
                JOIN pg_database d ON d.datname = current_database()
                WHERE r.rolname = current_user
                """
            )
        ).mappings().one()
        role_meta = {k: bool(v) if k != "rolname" else str(v) for k, v in role_row.items()}

        priv_row = conn.execute(
            text(
                """
                SELECT
                    bool_or(has_table_privilege(current_user, t.tablename, 'INSERT')) AS can_insert,
                    bool_or(has_table_privilege(current_user, t.tablename, 'UPDATE')) AS can_update,
                    bool_or(has_table_privilege(current_user, t.tablename, 'DELETE')) AS can_delete,
                    bool_or(has_table_privilege(current_user, t.tablename, 'TRUNCATE')) AS can_truncate,
                    has_schema_privilege(current_user, 'public', 'CREATE') AS can_create_public
                FROM pg_tables t
                WHERE t.schemaname = 'public'
                """
            )
        ).mappings().one()
        write_privileges_absent = not any(
            bool(priv_row[k]) for k in ("can_insert", "can_update", "can_delete", "can_truncate")
        )
        schema_create_revoked = not bool(priv_row["can_create_public"])

        client_ssl_in_use = False
        try:
            driver_conn = getattr(getattr(conn, "connection", None), "driver_connection", None)
            pgconn = getattr(driver_conn, "pgconn", None)
            client_ssl_in_use = getattr(pgconn, "ssl_in_use", None) is True
        except Exception:
            client_ssl_in_use = False

        try:
            ssl_row = conn.execute(
                text(
                    "SELECT ssl, version, cipher FROM pg_stat_ssl WHERE pid = pg_backend_pid()"
                )
            ).mappings().first()
            backend_ssl = bool(ssl_row["ssl"]) if ssl_row else False
            tls_active = bool(backend_ssl or client_ssl_in_use)
            if ssl_row and ssl_row["version"]:
                tls_version = str(ssl_row["version"])
            elif client_ssl_in_use:
                tls_version = f"Verified Edge TLS ({config.sslmode})"
            if ssl_row and ssl_row["cipher"]:
                tls_cipher = str(ssl_row["cipher"])
            elif client_ssl_in_use:
                tls_cipher = "libpq ssl_in_use"
        except Exception:
            tls_active = bool(client_ssl_in_use)
            if tls_active:
                tls_version = f"Verified Edge TLS ({config.sslmode})"
                tls_cipher = "libpq ssl_in_use"

        conn.rollback()

    # Live rolled-back write probe outside SET TRANSACTION READ ONLY to verify true catalog enforcement
    with engine.connect() as probe_conn:
        try:
            probe_conn.execute(
                text("INSERT INTO meters (meter_id) VALUES ('__sec_probe_invalid__')")
            )
            write_probe_rejected = False
        except (ProgrammingError, OperationalError, SQLAlchemyError):
            write_probe_rejected = True
        finally:
            probe_conn.rollback()

    non_privileged = not any(
        bool(role_meta.get(k, True))
        for k in (
            "rolsuper",
            "rolcreatedb",
            "rolcreaterole",
            "rolbypassrls",
            "is_db_owner",
            "owns_public_tables",
            "member_of_privileged_role",
        )
    )
    readonly_role_verified = bool(
        non_privileged and write_privileges_absent and schema_create_revoked and write_probe_rejected
    )

    loopback = is_loopback_host(config.host)
    if config.deployment_mode == "hosted":
        deployment_label = "Hosted Cloud PostgreSQL (TLS verify-full Required)"
        public_ready = bool(
            password_auth_enforced
            and readonly_role_verified
            and tls_active
            and config.sslmode in ("verify-ca", "verify-full")
        )
    else:
        deployment_label = "Local Loopback Development (127.0.0.1)"
        public_ready = False

    return {
        "active_role": role_meta.get("rolname", config.user),
        "password_supplied_in_config": password_supplied,
        "correct_password_auth_ok": correct_auth_ok,
        "wrong_password_rejected": wrong_password_rejected,
        "empty_password_rejected": empty_password_rejected,
        "password_auth_enforced": password_auth_enforced,
        "non_privileged_role": non_privileged,
        "write_privileges_absent": write_privileges_absent,
        "schema_create_revoked": schema_create_revoked,
        "write_probe_rejected": write_probe_rejected,
        "readonly_role_verified": readonly_role_verified,
        "member_of_privileged_role": bool(role_meta.get("member_of_privileged_role", False)),
        "security_verified": bool(password_auth_enforced and readonly_role_verified),
        "tls_active": tls_active,
        "tls_version": tls_version,
        "tls_cipher": tls_cipher,
        "configured_sslmode": config.sslmode,
        "sslrootcert_configured": config.sslrootcert is not None,
        "connect_timeout": config.connect_timeout,
        "statement_timeout_ms": config.statement_timeout_ms,
        "deployment_mode": config.deployment_mode,
        "deployment_label": deployment_label,
        "is_loopback_host": loopback,
        "credential_source": config.credential_source,
        "public_deployment_ready": public_ready,
    }


def check_database_connectivity(
    engine: Engine,
    retries: int = 1,
    retry_delay_s: float = 0.5,
) -> dict[str, Any]:
    """Verify PostgreSQL connectivity with bounded retry for Neon serverless cold starts."""
    attempts = max(1, int(retries) + 1)
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            with engine.connect() as conn:
                row = conn.execute(
                    text(
                        "SELECT version() AS server_version, "
                        "current_database() AS current_database, "
                        "current_user AS current_user, "
                        "current_schema() AS current_schema"
                    )
                ).mappings().one()
            return {
                "connected": True,
                "server_version": str(row["server_version"]),
                "current_database": str(row["current_database"]),
                "current_user": str(row["current_user"]),
                "current_schema": str(row["current_schema"]),
            }
        except SQLAlchemyError as exc:
            last_exc = exc
            err_lower = str(exc).lower()
            is_auth_failure = "password authentication failed" in err_lower or "no password supplied" in err_lower
            if is_auth_failure or attempt >= attempts - 1:
                break
            time.sleep(max(0.0, float(retry_delay_s)))

    raise ConnectionError(
        "Unable to connect to PostgreSQL. Verify PostgreSQL is running, "
        "database `powergrid_intelligence` exists, and runtime credentials are valid."
    ) from last_exc


def _split_sql_statements(sql_text: str) -> list[str]:
    """Split a `.sql` script into individual executable SQL statements."""
    lines = [
        line for line in sql_text.splitlines() if not line.lstrip().startswith("--")
    ]
    cleaned = "\n".join(lines)
    return [stmt.strip() for stmt in cleaned.split(";") if stmt.strip()]


def execute_sql_file(engine: Engine, sql_path: str | Path) -> int:
    """Execute all statements in a SQL script inside an atomic transaction."""
    path = Path(sql_path)
    if not path.exists():
        raise FileNotFoundError(f"SQL file not found: '{path}'")

    statements = _split_sql_statements(path.read_text(encoding="utf-8"))
    with engine.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))
    return len(statements)


def initialize_schema_and_indexes(
    engine: Engine,
    schema_sql_path: str | Path = DEFAULT_SCHEMA_SQL_PATH,
    indexes_sql_path: str | Path | None = DEFAULT_INDEXES_SQL_PATH,
) -> dict[str, int]:
    """Create tables (and optionally indexes) idempotently inside transactions."""
    schema_stmts = execute_sql_file(engine, schema_sql_path)
    index_stmts = (
        execute_sql_file(engine, indexes_sql_path)
        if indexes_sql_path is not None
        else 0
    )
    return {
        "schema_statements_executed": schema_stmts,
        "index_statements_executed": index_stmts,
    }
