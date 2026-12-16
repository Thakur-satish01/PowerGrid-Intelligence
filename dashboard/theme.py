"""Centralized Enterprise Design System Tokens & Plotly Theme (Module 07C)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import plotly.graph_objects as go


ASSETS_DIR = Path(__file__).resolve().parent / "assets"
STYLESHEET_PATH = ASSETS_DIR / "styles.css"
BRAND_MARK_PATH = ASSETS_DIR / "brand_mark.svg"

# Refined Module 07C Enterprise Operations Command Center Palette
COLORS: dict[str, str] = {
    "bg_app": "#0B111D",
    "bg_sidebar": "#0F1725",
    "bg_card": "#121F30",
    "bg_elevated": "#17273D",
    "border": "#27384D",
    "border_strong": "#3B526E",
    "teal": "#2DD4BF",
    "blue": "#60A5FA",
    "violet": "#A78BFA",
    "success": "#34D399",
    "warning": "#FBBF24",
    "danger": "#FB7185",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
}

TYPOGRAPHY: dict[str, str] = {
    "font_sans": "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif",
    "font_mono": "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
}

SPACING: dict[str, str] = {
    "card_pad_sm": "12px",
    "card_pad_md": "16px",
    "card_pad_lg": "20px",
    "gap_sm": "12px",
    "gap_md": "16px",
    "gap_lg": "22px",
}

RADII: dict[str, str] = {
    "sm": "6px",
    "md": "10px",
    "lg": "12px",
    "pill": "9999px",
}

SHADOWS: dict[str, str] = {
    "card": "0 4px 16px rgba(2, 6, 23, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.03)",
    "elevated": "0 10px 26px rgba(2, 6, 23, 0.48), inset 0 1px 0 rgba(255, 255, 255, 0.05)",
}

CHART_SERIES_PALETTE: list[str] = [
    COLORS["teal"],
    COLORS["blue"],
    COLORS["violet"],
    COLORS["warning"],
    COLORS["success"],
    COLORS["danger"],
    "#38BDF8",
]

PLOTLY_MODEBAR_CONFIG: dict[str, Any] = {
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": [
        "select2d",
        "lasso2d",
        "autoScale2d",
        "hoverClosestCartesian",
        "hoverCompareCartesian",
        "toggleSpikelines",
    ],
}

STATIC_DISPLAY_CONFIG: dict[str, Any] = {
    "displaylogo": False,
    "displayModeBar": False,
    "responsive": True,
}


def load_stylesheet() -> str:
    """Load the scoped enterprise CSS stylesheet."""
    if STYLESHEET_PATH.exists():
        return STYLESHEET_PATH.read_text(encoding="utf-8")
    return ""


def load_brand_mark_svg() -> str:
    """Return inline geometric brand SVG mark (trusted local static asset)."""
    if BRAND_MARK_PATH.exists():
        return BRAND_MARK_PATH.read_text(encoding="utf-8")
    return ""


def apply_enterprise_chart_theme(
    fig: go.Figure,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 360,
    hovermode: str = "x unified",
    show_legend: bool = True,
    legend_position: str = "bottom",
) -> go.Figure:
    """Apply collision-free Module 07C enterprise styling to any Plotly figure."""
    top_margin = 52 if title else 22
    if show_legend and legend_position == "top":
        top_margin = 76 if title else 50
        bottom_margin = 48
        legend_cfg = dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(15, 23, 37, 0.72)",
            bordercolor="rgba(39, 56, 77, 0.65)",
            borderwidth=1,
            font=dict(size=11, color=COLORS["text_secondary"]),
        )
    elif show_legend:
        bottom_margin = 74 if xaxis_title else 58
        legend_cfg = dict(
            orientation="h",
            yanchor="top",
            y=-0.22 if xaxis_title else -0.14,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(15, 23, 37, 0.72)",
            bordercolor="rgba(39, 56, 77, 0.65)",
            borderwidth=1,
            font=dict(size=11, color=COLORS["text_secondary"]),
        )
    else:
        bottom_margin = 48 if xaxis_title else 24
        legend_cfg = None

    layout_kwargs: dict[str, Any] = dict(
        template="plotly_dark",
        title=dict(
            text=title,
            font=dict(
                family=TYPOGRAPHY["font_sans"],
                size=14,
                color=COLORS["text_primary"],
            ),
            x=0.0,
            y=0.96,
            xanchor="left",
            yanchor="top",
            pad=dict(l=2, b=6),
        )
        if title
        else None,
        xaxis_title=dict(
            text=xaxis_title,
            font=dict(family=TYPOGRAPHY["font_sans"], size=11, color=COLORS["text_secondary"]),
            standoff=10,
        )
        if xaxis_title
        else None,
        yaxis_title=dict(
            text=yaxis_title,
            font=dict(family=TYPOGRAPHY["font_sans"], size=11, color=COLORS["text_secondary"]),
            standoff=8,
        )
        if yaxis_title
        else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(18, 31, 48, 0.78)",
        font=dict(
            family=TYPOGRAPHY["font_sans"],
            color=COLORS["text_primary"],
            size=12,
        ),
        height=height,
        margin=dict(l=54, r=20, t=top_margin, b=bottom_margin),
        showlegend=show_legend,
        hovermode=hovermode,
        hoverlabel=dict(
            bgcolor=COLORS["bg_elevated"],
            bordercolor=COLORS["border_strong"],
            font=dict(family=TYPOGRAPHY["font_sans"], size=12, color=COLORS["text_primary"]),
        ),
        transition=dict(duration=220, easing="cubic-in-out"),
    )
    if legend_cfg is not None:
        layout_kwargs["legend"] = legend_cfg

    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        showgrid=False,
        linecolor=COLORS["border"],
        tickfont=dict(color=COLORS["text_secondary"], size=11),
        zeroline=False,
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.12)",
        gridwidth=1,
        linecolor=COLORS["border"],
        tickfont=dict(color=COLORS["text_secondary"], size=11),
        zeroline=False,
        automargin=True,
    )
    return fig
