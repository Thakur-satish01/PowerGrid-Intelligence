"""Reusable enterprise UI components for PowerGrid Intelligence (Module 07C)."""

from __future__ import annotations

import html
from typing import Any, Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import COLORS, STATIC_DISPLAY_CONFIG, load_stylesheet
from dashboard.utils import (
    MAX_PUBLIC_CSV_EXPORT_ROWS,
    build_composition_breakdown,
    dataframe_to_csv_bytes,
)


BADGE_STYLES: dict[str, tuple[str, str]] = {
    "teal": ("pg-badge-teal", "◆"),
    "blue": ("pg-badge-blue", "◈"),
    "violet": ("pg-badge-violet", "◇"),
    "success": ("pg-badge-success", "✓"),
    "warning": ("pg-badge-warning", "▲"),
    "danger": ("pg-badge-danger", "●"),
    "neutral": ("pg-badge-neutral", "•"),
}


def animations_active() -> bool:
    """Return True only when user toggle enables subtle motion AND page just entered."""
    user_pref = bool(st.session_state.get("ui_animations_enabled", True))
    just_entered = bool(st.session_state.get("pg_animate_this_pass", True))
    return user_pref and just_entered


def _anim_wrapper_cls() -> str:
    """Return conditional container class gating CSS entrance animations cleanly."""
    return "pg-anim-on" if animations_active() else "pg-anim-static"


def inject_enterprise_styles() -> None:
    """Inject scoped enterprise CSS rules once per render pass."""
    css = load_stylesheet()
    if css:
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_status_badge(
    label: str,
    tone: str = "neutral",
    icon: str | None = None,
) -> str:
    """Build accessible HTML badge combining text, icon glyph, and semantic color."""
    css_cls, default_icon = BADGE_STYLES.get(tone, BADGE_STYLES["neutral"])
    glyph = html.escape(icon if icon is not None else default_icon)
    safe_label = html.escape(str(label))
    return (
        f'<span class="pg-badge {css_cls}">'
        f'<span aria-hidden="true">{glyph}</span>'
        f"<span>{safe_label}</span>"
        f"</span>"
    )


def render_dataset_disclaimer_banner() -> None:
    """Compatibility helper retained cleanly; concise scope attribution sits inside page headers."""
    return None


def render_page_header(
    title: str,
    subtitle: str,
    scope_label: str | None = None,
    eyebrow: str | None = "PowerGrid Intelligence • Operations & ML Console",
    badges: Sequence[tuple[str, str]] | None = None,
) -> None:
    """Render compact enterprise page header incorporating historical UCI disclosure cleanly."""
    badge_html = ""
    if badges:
        badge_html = "".join(render_status_badge(lbl, tone=tone) for lbl, tone in badges)

    eyebrow_html = (
        f'<div class="pg-page-eyebrow">{html.escape(eyebrow)}</div>'
        if eyebrow
        else ""
    )
    scope_parts: list[str] = []
    if scope_label:
        scope_parts.append(html.escape(scope_label))
    scope_parts.append(
        "Independent historical academic prototype on 15 public UCI smart meters (2011–2014 WET/WEST right-endpoint hours; not live DTL telemetry)."
    )
    meta_html = f'<div class="pg-page-meta-line">{" • ".join(scope_parts)}</div>'
    enter_cls = "pg-anim-enter" if animations_active() else ""

    st.markdown(
        f"""
        <header class="pg-page-header {enter_cls}">
          <div>
            {eyebrow_html}
            <h1 class="pg-page-title">{html.escape(title)}</h1>
            <p class="pg-page-subtitle">{html.escape(subtitle)}</p>
            {meta_html}
          </div>
          <div class="pg-page-badges">{badge_html}</div>
        </header>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, caption: str | None = None) -> None:
    """Render concise structured section divider."""
    cap_html = (
        f'<span class="pg-section-caption">{html.escape(caption)}</span>'
        if caption
        else ""
    )
    st.markdown(
        f'<div class="pg-section-header">'
        f'<h2 class="pg-section-title">{html.escape(title)}</h2>'
        f"{cap_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_kpi_row(cards: Sequence[dict[str, Any]]) -> None:
    """Render responsive grid of non-truncating enterprise KPI cards."""
    if not cards:
        return

    accent_map = {
        "teal": COLORS["teal"],
        "blue": COLORS["blue"],
        "violet": COLORS["violet"],
        "success": COLORS["success"],
        "warning": COLORS["warning"],
        "danger": COLORS["danger"],
    }

    card_blocks: list[str] = []
    animate = animations_active()
    for idx, card in enumerate(cards):
        accent_key = str(card.get("accent", "teal"))
        accent_hex = accent_map.get(accent_key, COLORS["teal"])
        label = html.escape(str(card["label"]))
        value = html.escape(str(card["value"]))

        subtext = card.get("subtext") or card.get("help")
        sub_html = (
            f'<div class="pg-kpi-sub">{html.escape(str(subtext))}</div>'
            if subtext
            else ""
        )

        delta = card.get("delta")
        delta_html = ""
        if delta is not None:
            tone = str(card.get("delta_tone", "teal"))
            delta_color = accent_map.get(tone, COLORS["teal"])
            delta_html = (
                f'<div class="pg-kpi-delta" style="color:{delta_color};">'
                f"{html.escape(str(delta))}</div>"
            )

        delay_style = f"animation-delay:{min(idx * 35, 210)}ms;" if animate else ""
        card_blocks.append(
            f'<div class="pg-kpi-card" style="--pg-accent:{accent_hex};{delay_style}">'
            f'<div class="pg-kpi-label">{label}</div>'
            f'<div class="pg-kpi-value">{value}</div>'
            f"{delta_html}"
            f"{sub_html}"
            f"</div>"
        )

    st.markdown(
        f'<section class="pg-kpi-grid {_anim_wrapper_cls()}">{"".join(card_blocks)}</section>',
        unsafe_allow_html=True,
    )


def render_composition_doughnut(
    title: str,
    subtitle: str,
    items: Sequence[tuple[str, int, str]],
    center_label: str,
    chart_key: str,
    center_value: str | None = None,
    badge_text: str | None = None,
    badge_tone: str = "blue",
    height: int = 240,
) -> dict[str, Any]:
    """Render a reusable non-overlapping doughnut chart with external legend.

    Fixes circular overlap and interactive-toggle inconsistencies permanently:
    - Chart title and legend live cleanly outside the Plotly canvas.
    - Internal slice visibility toggling (`showlegend=False`, `textinfo="none"`,
      `sort=False`) is disabled so percentages cannot desync from center totals.
    - Inner hole ratio is `0.72` (70-74% spec) with crisp centered metric annotation.
    """
    comp = build_composition_breakdown(items)
    total = int(comp["total"])
    center_num = center_value if center_value is not None else f"{total:,}"

    badge_html = render_status_badge(badge_text, tone=badge_tone) if badge_text else ""
    st.markdown(
        f"""
        <div class="pg-doughnut-wrap">
          <div class="pg-doughnut-head">
            <div>
              <div class="pg-doughnut-title">{html.escape(title)}</div>
              <div class="pg-doughnut-sub">{html.escape(subtitle)}</div>
            </div>
            <div>{badge_html}</div>
          </div>
        """,
        unsafe_allow_html=True,
    )

    if total <= 0:
        st.markdown("</div>", unsafe_allow_html=True)
        render_empty_state(
            f"No Data for {title}",
            "Zero observations exist for the selected scope.",
        )
        return comp

    labels = [r["label"] for r in comp["items"]]
    counts = [r["count"] for r in comp["items"]]
    colors = [r["color"] for r in comp["items"]]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=counts,
                hole=0.72,
                sort=False,
                direction="clockwise",
                rotation=90,
                textinfo="none",
                marker=dict(
                    colors=colors,
                    line=dict(color=COLORS["bg_card"], width=2),
                ),
                hovertemplate="<b>%{label}</b><br>Count: <b>%{value:,}</b><br>Share: <b>%{percent:.2%}</b><extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{html.escape(center_num)}</b><br><span style='font-size:11px;color:#94A3B8'>{html.escape(center_label)}</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        align="center",
        font=dict(size=16, color=COLORS["text_primary"], family="Inter, sans-serif"),
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        height=height,
        margin=dict(l=12, r=12, t=8, b=8),
        hoverlabel=dict(
            bgcolor=COLORS["bg_elevated"],
            bordercolor=COLORS["border_strong"],
            font=dict(color=COLORS["text_primary"], size=12),
        ),
        uirevision=f"fixed-{chart_key}-{total}",
    )
    st.plotly_chart(fig, width="stretch", config=STATIC_DISPLAY_CONFIG, key=f"chart_{chart_key}")

    legend_rows: list[str] = []
    for row in comp["items"]:
        legend_rows.append(
            f'<div class="pg-legend-row">'
            f'<span class="pg-legend-dot" style="background:{html.escape(row["color"])};"></span>'
            f'<span class="pg-legend-label">{html.escape(row["label"])}</span>'
            f'<span class="pg-legend-count">{row["count"]:,}</span>'
            f'<span class="pg-legend-pct">{row["pct_display"]:.2f}%</span>'
            f"</div>"
        )
    st.markdown(
        f'<div class="pg-doughnut-legend">{"".join(legend_rows)}</div></div>',
        unsafe_allow_html=True,
    )
    return comp


def render_anomaly_stage_pipeline(
    monitored: int,
    candidate: int,
    validated: int,
    filtered_out: int,
) -> None:
    """Render accessible 3-stage statistical filtering cards replacing squashed funnels."""
    cand_pct_mon = (candidate / monitored * 100.0) if monitored > 0 else 0.0
    val_pct_mon = (validated / monitored * 100.0) if monitored > 0 else 0.0
    retained_pct_s1 = (validated / candidate * 100.0) if candidate > 0 else 0.0
    filtered_pct_s1 = (filtered_out / candidate * 100.0) if candidate > 0 else 0.0

    stages = [
        (
            "Stage 0 • Monitored Scope",
            f"{monitored:,}",
            COLORS["blue"],
            [("100.00% of scope", "blue")],
            "All held-out forecast-vs-actual observations scored by the frozen pipeline.",
            f"Monitored pool: {monitored:,} hourly meter observations.",
            100.0,
        ),
        (
            "Stage 1 • Isolation Forest Candidates",
            f"{candidate:,}",
            COLORS["warning"],
            [(f"{cand_pct_mon:.2f}% of monitored", "warning")],
            "Flagged by Isolation Forest when -score_samples() meets p97 cutoff (>= 0.5891).",
            f"Candidate pool: {candidate:,} ({cand_pct_mon:.2f}% of {monitored:,} monitored rows).",
            cand_pct_mon,
        ),
        (
            "Stage 2 • Retained Unverified Alerts",
            f"{validated:,}",
            COLORS["danger"],
            [
                (f"{val_pct_mon:.2f}% of monitored", "danger"),
                (f"{retained_pct_s1:.2f}% of Stage 1", "teal"),
            ],
            f"Confirmed by per-meter MAD gate (|Robust Z| >= 4.0); {filtered_out:,} candidates ({filtered_pct_s1:.2f}% of Stage 1) suppressed.",
            f"Validated statistical alerts requiring human review: {validated:,}.",
            retained_pct_s1,
        ),
    ]

    cards_html: list[str] = []
    for label, count_str, bar_color, badges, desc, hover_title, bar_pct in stages:
        badges_html = "".join(render_status_badge(b_lbl, tone=b_tone) for b_lbl, b_tone in badges)
        clamped = max(2.0 if bar_pct > 0 else 0.0, min(100.0, bar_pct))
        cards_html.append(
            f'<div class="pg-stage-card" title="{html.escape(hover_title)}">'
            f'<div class="pg-stage-num" style="color:{bar_color};">{html.escape(label)}</div>'
            f'<div class="pg-stage-count">{html.escape(count_str)}</div>'
            f'<div class="pg-stage-metrics">{badges_html}</div>'
            f'<div class="pg-progress-track" style="height:6px;margin:8px 0;">'
            f'<div class="pg-progress-fill" style="width:{clamped:.2f}%;background:{bar_color};"></div>'
            f"</div>"
            f'<div class="pg-stage-desc">{html.escape(desc)}</div>'
            f"</div>"
        )

    st.markdown(
        f'<div class="pg-stage-flow {_anim_wrapper_cls()}">{"".join(cards_html)}</div>',
        unsafe_allow_html=True,
    )


def render_chart_card_header(
    title: str,
    subtitle: str | None = None,
    badge_text: str | None = None,
    badge_tone: str = "teal",
) -> None:
    """Render an aligned chart title bar outside the Plotly frame."""
    sub_html = (
        f'<div class="pg-section-caption" style="margin-top:2px;">{html.escape(subtitle)}</div>'
        if subtitle
        else ""
    )
    badge_html = render_status_badge(badge_text, tone=badge_tone) if badge_text else ""
    st.markdown(
        f'<div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-start;gap:8px;margin:6px 0 4px 0;">'
        f'<div><div style="font-size:0.93rem;font-weight:600;color:#F1F5F9;">{html.escape(title)}</div>{sub_html}</div>'
        f"<div>{badge_html}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def render_chart_toolbar(
    resolution_note: str,
    point_count: int | None = None,
    scope_note: str | None = None,
) -> None:
    """Render compact chart metadata strip."""
    parts = [f"Resolution: {resolution_note}"]
    if point_count is not None:
        parts.append(f"Displayed points: {point_count:,}")
    if scope_note:
        parts.append(scope_note)
    st.caption(" • ".join(parts))


def render_progress_indicator(
    label: str,
    pct: float,
    display_value: str,
    tone: str = "teal",
    target_note: str | None = None,
) -> None:
    """Render animated progress bar cleanly transitioning from 0 to actual %."""
    clamped = max(0.0, min(100.0, float(pct)))
    fill_color = {
        "teal": COLORS["teal"],
        "blue": COLORS["blue"],
        "success": COLORS["success"],
        "warning": COLORS["warning"],
        "danger": COLORS["danger"],
        "violet": COLORS["violet"],
    }.get(tone, COLORS["teal"])
    note_html = (
        f'<div class="pg-kpi-sub" style="margin-top:6px;">{html.escape(target_note)}</div>'
        if target_note
        else ""
    )
    st.markdown(
        f"""
        <div class="pg-progress-wrap {_anim_wrapper_cls()}">
          <div class="pg-progress-head">
            <span style="font-weight:600;color:#F1F5F9;">{html.escape(label)}</span>
            <span style="font-family:var(--pg-font-mono);color:{fill_color};font-weight:600;">{html.escape(display_value)}</span>
          </div>
          <div class="pg-progress-track" role="progressbar" aria-valuenow="{clamped:.1f}" aria-valuemin="0" aria-valuemax="100">
            <div class="pg-progress-fill" style="width:{clamped:.2f}%;background:{fill_color};"></div>
          </div>
          {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_data_quality_ring(
    valid_count: int,
    total_count: int,
    label: str = "Valid Target Coverage",
    subtitle: str | None = None,
) -> None:
    """Render SVG circular gauge with smooth 0->target stroke reveal on page entry."""
    pct = (valid_count / total_count * 100.0) if total_count > 0 else 0.0
    radius = 32
    circumference = 2.0 * 3.1415926535 * radius
    dash_offset = circumference * (1.0 - max(0.0, min(1.0, pct / 100.0)))
    sub_text = subtitle or f"{valid_count:,} of {total_count:,} hourly slots valid"

    st.markdown(
        f"""
        <div class="pg-ring-card {_anim_wrapper_cls()}">
          <svg width="82" height="82" viewBox="0 0 82 82" aria-label="{html.escape(label)}: {pct:.1f}%">
            <circle cx="41" cy="41" r="{radius}" fill="none" stroke="#27384D" stroke-width="8" />
            <circle cx="41" cy="41" r="{radius}" fill="none" stroke="#2DD4BF" stroke-width="8"
              class="pg-ring-fill"
              stroke-linecap="round"
              stroke-dasharray="{circumference:.2f}"
              stroke-dashoffset="{dash_offset:.2f}"
              style="--pg-ring-circ:{circumference:.2f};--pg-ring-offset:{dash_offset:.2f};"
              transform="rotate(-90 41 41)" />
            <text x="41" y="45" text-anchor="middle" fill="#F1F5F9" font-size="14" font-weight="700"
              font-family="Inter, sans-serif">{pct:.1f}%</text>
          </svg>
          <div>
            <div class="pg-kpi-label" style="margin-bottom:4px;">{html.escape(label)}</div>
            <div style="font-size:0.93rem;font-weight:600;color:#F1F5F9;">{html.escape(sub_text)}</div>
            <div class="pg-kpi-sub">Pre-activation &amp; DST slots explicitly preserved as SQL NULL</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_compact_alert_card(
    meter_id: str,
    timestamp: str,
    severity: str,
    z_score: float,
    if_score: float,
    observed_kw: float,
    predicted_kw: float,
    reason: str,
) -> None:
    """Render compact alert card clearly denoting unverified statistical flag."""
    sev_lower = str(severity).lower()
    tone = "danger" if sev_lower == "high" else ("warning" if sev_lower == "medium" else "neutral")
    icon = "●" if sev_lower == "high" else ("▲" if sev_lower == "medium" else "◦")
    cls_mod = "pg-alert-item--medium" if sev_lower == "medium" else ""

    badge = render_status_badge(f"{sev_lower.upper()} • Unverified", tone=tone, icon=icon)
    st.markdown(
        f"""
        <article class="pg-alert-item {cls_mod}">
          <div class="pg-alert-top">
            <div>
              <strong style="color:#F1F5F9;font-size:0.9rem;">{html.escape(str(meter_id))}</strong>
              <span class="pg-alert-meta" style="margin-left:8px;">{html.escape(str(timestamp))}</span>
            </div>
            <div>{badge}</div>
          </div>
          <div class="pg-alert-meta">
            Obs: {observed_kw:,.2f} kW &nbsp;|&nbsp; Forecast: {predicted_kw:,.2f} kW
            &nbsp;|&nbsp; |Z|: {abs(z_score):.2f} &nbsp;|&nbsp; IF: {if_score:.4f}
          </div>
          <div class="pg-alert-reason">{html.escape(str(reason))}</div>
        </article>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str, hint: str | None = None) -> None:
    """Render informative empty-state panel."""
    hint_html = (
        f'<div class="pg-kpi-sub" style="margin-top:8px;">Tip: {html.escape(hint)}</div>'
        if hint
        else ""
    )
    st.markdown(
        f"""
        <div class="pg-state-box">
          <div style="font-weight:600;color:#F1F5F9;font-size:0.95rem;">◷ {html.escape(title)}</div>
          <div style="color:#94A3B8;font-size:0.86rem;margin-top:6px;">{html.escape(message)}</div>
          {hint_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_error_state(title: str, message: str) -> None:
    """Render graceful non-crashing error state box."""
    st.error(f"{title}: {message}")


def render_loading_state(message: str = "Querying PostgreSQL...") -> None:
    """Render lightweight inline status notice."""
    st.info(message)


def render_filter_panel_header(title: str, caption: str | None = None) -> None:
    """Render clean filter panel header inside page workspaces."""
    cap = (
        f' <span style="font-weight:400;text-transform:none;letter-spacing:0;color:#94A3B8;">— {html.escape(caption)}</span>'
        if caption
        else ""
    )
    st.markdown(
        f'<div class="pg-filter-title">{html.escape(title)}{cap}</div>',
        unsafe_allow_html=True,
    )


def render_data_table(
    df: pd.DataFrame,
    column_config: dict[str, Any] | None = None,
    height: int | None = None,
) -> None:
    """Render styled responsive dataframe."""
    kwargs: dict[str, Any] = {"width": "stretch", "hide_index": True}
    if column_config:
        kwargs["column_config"] = column_config
    if height is not None:
        kwargs["height"] = height
    st.dataframe(df, **kwargs)


def render_dataframe_download(
    df: pd.DataFrame,
    filename: str,
    label: str = "Download Filtered CSV",
    key: str | None = None,
    max_rows: int = MAX_PUBLIC_CSV_EXPORT_ROWS,
) -> None:
    """Render a bounded CSV download button when data is non-empty."""
    if df.empty:
        st.caption("No records available to export for the current filter selection.")
        return
    if len(df) > max_rows:
        st.caption(
            f"Public CSV export is bounded to {max_rows:,} rows (showing {len(df):,} in scope). "
            "Narrow filters for smaller extracts."
        )
    st.download_button(
        label=label,
        data=dataframe_to_csv_bytes(df, max_rows=max_rows),
        file_name=filename,
        mime="text/csv",
        key=key,
    )
