"""PowerGrid Intelligence — Enterprise Streamlit Application Shell (Module 07C)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import streamlit as st
import streamlit.components.v1 as components

from dashboard.components import inject_enterprise_styles, render_status_badge
from dashboard.services import clear_dashboard_caches, get_cached_db_engine
from dashboard.theme import load_brand_mark_svg
from dashboard.utils import sanitize_error_message
from dashboard.views import (
    about,
    anomalies,
    database_analytics,
    electricity_analytics,
    forecasting,
    model_performance,
    overview,
)


@dataclass(frozen=True)
class NavPage:
    """Typed navigation definition for a PowerGrid Intelligence view."""

    name: str
    slug: str
    group: str
    icon: str
    render: Callable[[], None]


NAV_PAGES: tuple[NavPage, ...] = (
    NavPage("Executive Overview", "overview", "Operations", ":material/space_dashboard:", overview.render),
    NavPage("Electricity Analytics", "electricity", "Operations", ":material/bolt:", electricity_analytics.render),
    NavPage("Load Forecasting", "forecasting", "Operations", ":material/show_chart:", forecasting.render),
    NavPage("Anomaly Monitoring", "anomalies", "Operations", ":material/warning:", anomalies.render),
    NavPage("Model Performance", "performance", "Evaluation & Infra", ":material/analytics:", model_performance.render),
    NavPage("Database Analytics", "database", "Evaluation & Infra", ":material/database:", database_analytics.render),
    NavPage("About & Documentation", "about", "System", ":material/menu_book:", about.render),
)

PAGE_BY_NAME: dict[str, NavPage] = {p.name: p for p in NAV_PAGES}


def _render_sidebar_shell() -> NavPage:
    """Render enterprise brand lockup, grouped icon navigation, preferences, and status."""
    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in PAGE_BY_NAME:
        st.session_state["nav_page"] = NAV_PAGES[0].name

    current_target = st.session_state["nav_page"]
    prev_rendered = st.session_state.get("pg_last_rendered_page")
    page_switched = prev_rendered != current_target
    st.session_state["pg_animate_this_pass"] = page_switched
    st.session_state["pg_last_rendered_page"] = current_target

    if page_switched:
        # Reset main scroll container strictly upon navigating to a new page,
        # preserving scroll offset during ordinary in-page filter changes.
        components.html(
            """
            <script>
              try {
                const parentDoc = window.parent.document;
                const scrollers = parentDoc.querySelectorAll(
                  '[data-testid="stMain"], section.main, [data-testid="stAppViewContainer"]'
                );
                scrollers.forEach((el) => el.scrollTo({ top: 0, behavior: 'auto' }));
                window.parent.scrollTo(0, 0);
              } catch (e) {}
            </script>
            """,
            height=0,
        )

    brand_svg = load_brand_mark_svg()

    with st.sidebar:
        st.markdown(
            f"""
            <div class="pg-brand-lockup">
              <div class="pg-brand-logo">{brand_svg}</div>
              <div>
                <div class="pg-brand-title">PowerGrid Intelligence</div>
                <div class="pg-brand-subtitle">Load Forecasting &amp; Anomaly Ops</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        active_name = st.session_state["nav_page"]
        last_group: str | None = None
        for page in NAV_PAGES:
            if page.group != last_group:
                st.markdown(
                    f'<div class="pg-nav-group-label">{page.group}</div>',
                    unsafe_allow_html=True,
                )
                last_group = page.group

            is_active = page.name == active_name
            if st.button(
                page.name,
                key=f"nav_btn_{page.slug}",
                icon=page.icon,
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                if page.name != active_name:
                    st.session_state["nav_page"] = page.name
                    st.rerun()

        db_ok = True
        db_error_msg = ""
        try:
            get_cached_db_engine()
        except Exception as exc:
            db_ok = False
            db_error_msg = sanitize_error_message(exc)

        pg_badge = (
            render_status_badge("Connected (RO)", tone="success", icon="✓")
            if db_ok
            else render_status_badge("Disconnected", tone="danger", icon="✕")
        )
        ds_badge = render_status_badge("2011–2014 UCI", tone="blue", icon="◷")

        st.markdown(
            f"""
            <div class="pg-shell-status" aria-label="System telemetry and dataset scope">
              <div class="pg-shell-status-row">
                <span>PostgreSQL Engine</span>
                {pg_badge}
              </div>
              <div class="pg-shell-status-row">
                <span>Dataset Archive</span>
                {ds_badge}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if not db_ok:
            st.error(f"PostgreSQL Unavailable: {db_error_msg}")

        st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
        st.toggle(
            "Enable Entrance Animations",
            value=True,
            key="ui_animations_enabled",
            help="Respects OS prefers-reduced-motion; triggers subtle reveals on page switches only.",
        )

        if st.button(
            "Refresh Cached Data",
            key="btn_refresh_caches",
            icon=":material/refresh:",
            width="stretch",
        ):
            clear_dashboard_caches()
            st.toast("Dashboard query caches cleared.", icon="✅")

    return PAGE_BY_NAME[st.session_state["nav_page"]]


def main() -> None:
    """Configure Streamlit page, inject enterprise theme, and route active view."""
    st.set_page_config(
        page_title="PowerGrid Intelligence | Enterprise Energy Analytics",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_enterprise_styles()
    active_page = _render_sidebar_shell()
    active_page.render()


if __name__ == "__main__":
    main()
