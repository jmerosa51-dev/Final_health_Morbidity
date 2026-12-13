"""Weather compared BY PERIOD (not a menu: shown inside the Dashboard when the file has weather columns).

Rules kept on purpose:
  * bars side by side, one chart per variable; no line joins the periods (no trend)
  * no correlation or regression with cases (2-3 periods of unequal length cannot support it)
  * a missing value is shown as 'not available', never as zero
  * a period whose weather comes from a different source is marked and not compared with the others
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config as C
from ui import callout, section, show_fig, show_table, style_fig

SRC = C.PERIOD_WEATHER_SOURCE


def _fmt(v, nd=1):
    return "not available" if pd.isna(v) else f"{v:,.{nd}f}"


def _table(w: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame({"Period": w["Period"], "Cases": w["Cases"].astype(int)})
    for c in C.PERIOD_WEATHER_NUMERIC:
        if c in w: t[c] = [_fmt(v, 1) for v in w[c]]
    t["Weather source"] = w[SRC].fillna("not given") if SRC in w else "not given"
    return t


def _reference(w: pd.DataFrame):
    """The source that most periods use; periods from another source are 'different'."""
    if SRC not in w or w[SRC].dropna().empty: return None
    return w[SRC].value_counts().index[0]


def _bar(w: pd.DataFrame, col: str, ref, key: str):
    colors, text = [], []
    for _, r in w.iterrows():
        diff = ref is not None and r[SRC] != ref
        colors.append("#B8A9C9" if diff else C.PALETTE["purple"])
        text.append("not available" if pd.isna(r[col]) else f"{r[col]:,.1f}" + (" *" if diff else ""))
    y = [0 if pd.isna(v) else v for v in w[col]]
    fig = go.Figure(go.Bar(x=w["Period"], y=y, marker_color=colors, text=text, textposition="outside",
                           hovertemplate="%{x}<br>" + col + ": %{text}<extra></extra>"))
    fig.update_xaxes(tickangle=0)
    fig.update_yaxes(title=col, rangemode="tozero")
    show_fig(style_fig(fig, col, height=300, legend=False), key=key)


def _sentences(w: pd.DataFrame, ref):
    """Plain descriptions of what can and cannot be compared."""
    out = []
    ok = w[w[SRC] == ref] if ref is not None else w
    same_len = ok.groupby("Reporting Period")
    for rp, g in same_len:
        if len(g) < 2: continue
        a, b = g.iloc[0], g.iloc[-1]
        parts = []
        for c in C.PERIOD_WEATHER_NUMERIC:
            if c not in g or pd.isna(a[c]) or pd.isna(b[c]): continue
            if "Rainfall" in c:
                pct = (b[c] - a[c]) / a[c] * 100 if a[c] else np.nan
                parts.append(f"total rainfall {a[c]:,.1f} mm in {a['Year']} and {b[c]:,.1f} mm in {b['Year']}" + ("" if np.isnan(pct) else f" ({pct:+.1f}%)"))
            else:
                parts.append(f"{c.split(' (')[0].lower()} {a[c]:.1f} and {b[c]:.1f} °C")
        if parts:
            out.append(f"<b>{a['Year']} and {b['Year']}</b> ({rp}, same source: {ref}): " + "; ".join(parts) + f". Cases: {int(a['Cases']):,} and {int(b['Cases']):,}.")
    for _, r in w.iterrows():
        if ref is not None and r[SRC] != ref:
            miss = [c.split(" (")[0] for c in C.PERIOD_WEATHER_NUMERIC if c in w and pd.isna(r[c])]
            out.append(f"<b>{r['Period']}</b>: the weather comes from a different source than the other periods ({r[SRC]})"
                       + (f"; {', '.join(miss).lower()} not available" if miss else "")
                       + ". It is not compared with the other periods.")
    return out


def render(ctx):
    w = ctx.bundle.period_weather
    if w is None or w.empty: return
    w = w[w["Period"].isin(ctx.df["Period"].unique())].sort_values("Period Order").reset_index(drop=True)
    if w.empty: return
    has_weather = any(c in w and w[c].notna().any() for c in C.PERIOD_WEATHER_NUMERIC)
    if not has_weather: return

    section("Weather by reporting period (comparison only)",
            "Total rainfall, mean daily high, mean daily low, mean temperature and the weather source for each reporting period.")
    callout("Weather is compared <b>period by period</b>. It is not drawn as a trend and not correlated with cases: the weather has one value per period, "
            "2024 and 2025 are whole-year values, and 2026 is a single month from a different source, so a trend or correlation cannot be estimated honestly. "
            "Blank means not available (it is not zero).", "info")
    show_table(_table(w), key="wx_table")
    ref = _reference(w)
    c1, c2 = st.columns(2)
    cols = [c for c in C.PERIOD_WEATHER_NUMERIC if c in w]
    for i, c in enumerate(cols):
        with (c1 if i % 2 == 0 else c2):
            if w[c].notna().any(): _bar(w, c, ref, f"wx_{i}")
            else: st.info(f"{c}: not available for any period.")
    if ref is not None and (w[SRC] != ref).any():
        st.caption("* Lighter bar = a different weather source or a shorter period. Do not read its difference from the other bars as a real change.")
    st.markdown("**What can be compared**")
    st.markdown('<div class="interp">' + "".join(f"<p>• {t}</p>" for t in _sentences(w, ref)) + "</div>", unsafe_allow_html=True)
    st.caption("This comparison does not show that weather caused any change in cases.")
    for n in ctx.bundle.weather_notes: st.caption(n)
