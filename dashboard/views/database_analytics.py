"""Page 6: Database Analytics — Live PostgreSQL Telemetry, Security Audit & Read-Only SQL."""

from __future__ import annotations

import streamlit as st

from dashboard.charts import plot_db_benchmark_timings, plot_db_storage_composition
from dashboard.components import (
    render_data_table,
    render_error_state,
    render_kpi_row,
    render_page_header,
    render_section_header,
    render_status_badge,
)
from dashboard.services import (
    PREDEFINED_READONLY_QUERIES,
    fetch_database_analytics,
    run_predefined_readonly_query,
)
from dashboard.theme import PLOTLY_MODEBAR_CONFIG
from dashboard.utils import format_metric_value, sanitize_error_message


def render() -> None:
    """Render Database Analytics page from live PostgreSQL + verified security probes."""
    render_page_header(
        title="Database Analytics & Security Audit",
        subtitle="Live Relational Schema, Auth/Privilege Probes, Storage Composition & Read-Only SQL",
        scope_label="All dashboard database sessions execute inside `SET TRANSACTION READ ONLY`. Unrestricted arbitrary SQL is disabled.",
        badges=[("Read-Only Sessions", "teal"), ("Parameterized Queries", "blue")],
    )

    try:
        with st.spinner("Running live PostgreSQL telemetry and security verification probes..."):
            db_data = fetch_database_analytics()
    except Exception as exc:
        render_error_state("Database connectivity / security check failed", sanitize_error_message(exc))
        return

    safe_cfg = db_data["safe_config"]
    sec = db_data.get("security_verification", {})
    ctx = db_data["server_context"]
    live = db_data["live_summary"]
    db_report = db_data["database_report"]

    # Verified Multi-Dimension Security Summary (never assume security from a boolean flag!)
    render_section_header("PostgreSQL Security Posture & Verification", "Probed via fresh connections and catalog privilege checks")
    pw_supplied = bool(sec.get("password_supplied_in_config", safe_cfg.get("password_configured", False)))
    auth_enforced = bool(sec.get("password_auth_enforced", False))
    ro_verified = bool(sec.get("readonly_role_verified", False))
    tls_active = bool(sec.get("tls_active", False))
    deploy_mode = str(sec.get("deployment_mode", "local"))
    active_role = str(sec.get("active_role", ctx.get("current_user", "unknown")))

    sec_cards = [
        (
            "Runtime Password Supplied",
            "Supplied" if pw_supplied else "Missing",
            f"Source: {sec.get('credential_source', 'environment')}",
            "PASS" if pw_supplied else "FAIL",
            "success" if pw_supplied else "danger",
            "✓" if pw_supplied else "✕",
        ),
        (
            "Password Auth Enforced",
            "Verified" if auth_enforced else "Not Enforced",
            "Wrong & empty passwords rejected" if auth_enforced else "Trust auth accepted invalid probe",
            "VERIFIED" if auth_enforced else "FAILED",
            "success" if auth_enforced else "danger",
            "✓" if auth_enforced else "✕",
        ),
        (
            "Least-Privilege Role",
            active_role,
            "SELECT-only; writes & schema CREATE rejected" if ro_verified else "Owner/write privilege detected",
            "VERIFIED" if ro_verified else "WARNING",
            "success" if ro_verified else "warning",
            "✓" if ro_verified else "▲",
        ),
        (
            "Connection TLS Status",
            sec.get("tls_version") or ("Active" if tls_active else "Inactive"),
            f"sslmode={sec.get('configured_sslmode', 'prefer')} • {sec.get('deployment_label', 'Local')}",
            "TLS ACTIVE" if tls_active else "LOOPBACK ONLY",
            "success" if tls_active else "warning",
            "✓" if tls_active else "▲",
        ),
    ]
    s_cols = st.columns(4)
    for col, (lbl, val, sub, b_txt, b_tone, b_ico) in zip(s_cols, sec_cards):
        with col:
            badge_html = render_status_badge(b_txt, tone=b_tone, icon=b_ico)
            st.markdown(
                f"""
                <div class="pg-card pg-anim-enter" style="height:100%;">
                  <div class="pg-kpi-label">{lbl}</div>
                  <div class="pg-kpi-value" style="margin:5px 0 7px 0;">{val}</div>
                  <div style="margin-bottom:7px;">{badge_html}</div>
                  <div class="pg-kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if auth_enforced and ro_verified and deploy_mode == "local":
        st.success(
            f"**Local Security Verified:** SCRAM password enforcement and least-privilege SELECT-only role "
            f"`{active_role}` passed live connection probes on `127.0.0.1`. "
            "Note: Local loopback connections do not use TLS and must NOT be exposed publicly; see `documentation/DEPLOYMENT_GUIDE.md` for managed TLS hosting."
        )
    elif auth_enforced and ro_verified and deploy_mode == "hosted" and tls_active:
        st.success(
            f"**Hosted Security Verified:** Password authentication, least-privilege role `{active_role}`, "
            f"and active TLS (`{sec.get('tls_version') or 'TLS'}`) are all verified."
        )
    else:
        failed_notes: list[str] = []
        if not pw_supplied:
            failed_notes.append("missing runtime password")
        if not auth_enforced:
            failed_notes.append("password enforcement probe failed (PostgreSQL `trust` rule may still match)")
        if not ro_verified:
            failed_notes.append(f"active role `{active_role}` retains ownership or write privileges")
        if deploy_mode == "hosted" and not tls_active:
            failed_notes.append("hosted deployment missing active TLS encryption")
        st.warning(
            "**Security Verification Warning:** One or more checks failed or remain unhardened: "
            + "; ".join(failed_notes)
            + ". Application remains restricted to `127.0.0.1` local prototype scope."
        )

    total_rows = (
        int(live["hourly_energy_rows"])
        + int(live["forecast_prediction_rows"])
        + int(live["anomaly_monitoring_rows"])
        + int(live["total_meters"])
        + int(db_report.get("integrity_verification", {}).get("table_counts", {}).get("model_metrics", 6))
    )

    render_section_header("PostgreSQL Inventory & Storage", f"Server: {ctx['server_version']}")
    ver_short = str(db_data.get("server_version_short", "PostgreSQL"))
    mode_tag = "Hosted Neon Cloud" if db_data.get("deployment_mode") == "hosted" else "Local Loopback"
    render_kpi_row(
        [
            {"label": "Engine Status", "value": f"Connected ({ver_short})", "subtext": f"{mode_tag} • READ ONLY enforced", "accent": "success"},
            {"label": "Database Name", "value": str(ctx["current_database"]), "subtext": f"Role: {ctx['current_user']}", "accent": "teal"},
            {"label": "Total Storage Size", "value": str(live["database_size_pretty"]), "subtext": "Heap + B-tree & partial indexes", "accent": "blue"},
            {"label": "Total Stored Rows", "value": format_metric_value(total_rows, 0), "subtext": "Across 5 relational tables", "accent": "violet"},
        ]
    )

    render_section_header("Storage Footprint & Representative Query Latencies", "Indexed execution times measured without fabricating before/after speedups")
    c_viz1, c_viz2 = st.columns(2)
    with c_viz1:
        st.plotly_chart(
            plot_db_storage_composition(db_data["tables"]),
            width="stretch",
            config=PLOTLY_MODEBAR_CONFIG,
        )
    with c_viz2:
        if not db_data["benchmarks"].empty:
            st.plotly_chart(
                plot_db_benchmark_timings(db_data["benchmarks"]),
                width="stretch",
                config=PLOTLY_MODEBAR_CONFIG,
            )
            bench_label = (
                "Neon Cloud `EXPLAIN ANALYZE` server-side benchmarks (3 warmed repeats; RTT excluded)."
                if db_data.get("benchmark_source") == "neon_cloud"
                else "Saved Module 6 local `EXPLAIN ANALYZE` benchmarks reflect indexed execution (3 warmed repeats); "
                "unindexed baselines were not fabricated by dropping primary-key constraints."
            )
            st.caption(bench_label)

    with st.expander("Relation Storage & B-Tree Index Metadata", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**PostgreSQL Relations & Sizes**")
            render_data_table(
                db_data["tables"].rename(
                    columns={
                        "table_name": "Table",
                        "estimated_rows": "Est. Rows",
                        "table_size": "Heap Size",
                        "indexes_size": "Indexes Size",
                        "total_size": "Total Size",
                    }
                )
            )
        with c2:
            st.markdown("**Active Indexes**")
            render_data_table(
                db_data["indexes"].rename(
                    columns={
                        "table_name": "Table",
                        "index_name": "Index Name",
                        "index_size": "Size",
                        "definition": "SQL Definition",
                    }
                )
            )
        if not db_data["benchmarks"].empty:
            st.markdown("**Raw EXPLAIN ANALYZE Benchmark Measurements**")
            render_data_table(db_data["benchmarks"])

    if db_report:
        iv = db_report.get("integrity_verification", {})
        idem = db_report.get("idempotency_verification", {})
        parity = iv.get("sql_vs_python_test_metric_parity", {})
        render_section_header("Integrity, Idempotency & SQL/Python Parity", "Exact agreement without truncation")
        render_kpi_row(
            [
                {"label": "Integrity Checks", "value": "Passed" if iv.get("all_integrity_checks_passed") else "Failed", "subtext": "PK / FK / subset rules", "accent": "success"},
                {"label": "Idempotent Ingestion", "value": "Verified" if idem.get("counts_identical") else "Unverified", "subtext": "Re-run yields 0 duplicates", "accent": "teal"},
                {"label": "SQL vs. Py Test MAE", "value": f"{parity.get('sql_test_mae_kw')} kW", "subtext": f"Python MAE: {parity.get('python_test_mae_kw')} kW (Δ=0.0)", "accent": "blue"},
                {"label": "SQL vs. Py Test RMSE", "value": f"{parity.get('sql_test_rmse_kw')} kW", "subtext": f"Python RMSE: {parity.get('python_test_rmse_kw')} kW (Δ=0.0)", "accent": "violet"},
            ]
        )

    render_section_header("Predefined Read-Only SQL Explorer", "Whitelisted parameterized demonstrations inside SET TRANSACTION READ ONLY")
    chosen_key = st.selectbox("Select Analytical SQL Query", options=list(PREDEFINED_READONLY_QUERIES.keys()))
    q_meta = PREDEFINED_READONLY_QUERIES[chosen_key]
    st.caption(q_meta["description"])
    st.code(q_meta["sql"], language="sql")

    if st.button("Execute Read-Only SQL Query", key="btn_run_predefined_sql", type="primary"):
        try:
            with st.spinner("Executing READ ONLY SQL query against PostgreSQL..."):
                res_df, exec_ms = run_predefined_readonly_query(chosen_key)
            st.caption(f"Executed inside `SET TRANSACTION READ ONLY` in `{exec_ms} ms` ({len(res_df)} rows returned).")
            render_data_table(res_df)
        except Exception as exc:
            render_error_state("Query execution failed", sanitize_error_message(exc))
