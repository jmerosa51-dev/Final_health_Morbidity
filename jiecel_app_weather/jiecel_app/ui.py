"""Small display helpers shared by every view (charts, tables, cards, CSS).
Edit here to change how all charts and tables look."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config as C

ASSETS = Path(__file__).parent / "assets"


def load_css(name: str = "style.css") -> None:
    css = (ASSETS / name).read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------- charts and tables
def style_fig(fig: go.Figure, title: Optional[str] = None, height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.0, font=dict(size=15, color=C.PALETTE["text"])) if title else None,
        height=height, margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12),
        legend=dict(orientation="h", y=-0.2) if legend else None, showlegend=legend,
        hoverlabel=dict(bgcolor="white"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#CFC3DA")
    fig.update_yaxes(gridcolor="#ECE4F2", zeroline=False)
    return fig


def show_fig(fig: go.Figure, key: Optional[str] = None) -> None:
    """Works on old and new Streamlit versions."""
    try:
        st.plotly_chart(fig, use_container_width=True, key=key)
    except Exception:
        st.plotly_chart(fig, width="stretch", key=key)


def show_table(df: pd.DataFrame, height: Optional[int] = None, key: Optional[str] = None, hide_index: bool = True) -> None:
    kw = dict(hide_index=hide_index)
    if height: kw["height"] = height
    try:
        st.dataframe(df, use_container_width=True, **kw)
    except Exception:
        st.dataframe(df, width="stretch", **kw)


def show_styled(styler, key: Optional[str] = None) -> None:
    try:
        st.dataframe(styler, hide_index=True, use_container_width=True)
    except Exception:
        st.dataframe(styler, hide_index=True, width="stretch")


def pattern_style(df: pd.DataFrame, col: str = "Pattern"):
    """Colour the Increasing / Declining / Plateau cells of a table."""
    def f(v):
        c = C.TREND_COLORS.get(v)
        return f"background-color:{c}22;color:{c};font-weight:600" if c else ""
    try:
        return df.style.map(f, subset=[col])
    except AttributeError:
        return df.style.applymap(f, subset=[col])


def download_csv(df: pd.DataFrame, label: str, filename: str, key: Optional[str] = None) -> None:
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=filename, mime="text/csv", key=key)


# ---------------------------------------------------------------- cards
def kpi(label: str, value: str, sub: str = "") -> str:
    return (f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
            f'<div class="kpi-sub">{sub}</div></div>')


def kpi_row(items: Iterable[tuple]) -> None:
    items = list(items)
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        c.markdown(kpi(*it), unsafe_allow_html=True)


def callout(text: str, kind: str = "info") -> None:
    """kind: info | good | warn | bad"""
    st.markdown(f'<div class="callout {kind}">{text}</div>', unsafe_allow_html=True)


def section(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="section-title">{title}</div>' + (f'<div class="section-sub">{subtitle}</div>' if subtitle else ""),
                unsafe_allow_html=True)


def badge(text: str) -> str:
    c = C.TREND_COLORS.get(text, C.PALETTE["grey"])
    return f'<span class="badge" style="background:{c}22;color:{c};border:1px solid {c}55">{text}</span>'


def need_data(ctx) -> bool:
    if ctx.df.empty:
        callout("No data matches the current filters. Widen the filters in the sidebar.", "warn"); return True
    return False


def needs_months(ctx, what: str) -> bool:
    """Shown instead of a menu that can only work with month-by-month data."""
    if not ctx.period_mode: return False
    periods = "; ".join(ctx.df.sort_values("Period Order")["Period"].unique())
    callout(f"<b>{what} needs month-by-month data.</b> The loaded file has one total per reporting period ({periods}) and no month for each case, "
            "so a trend, forecast or monthly comparison cannot be calculated without inventing months. "
            "Upload the monthly workbooks (or a table with a Month column) to use this menu.", "warn")
    return True
