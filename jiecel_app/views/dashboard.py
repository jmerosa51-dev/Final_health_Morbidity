"""Menu 1 - Dashboard (Objective 5): key determinants, morbidity trend, month explorer, prediction snapshot."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config as C
import services as S
import trends as T
from data_loader import MONTH_NAMES
from ui import callout, kpi_row, need_data, section, show_fig, show_table, style_fig


def _key_determinants(ctx, df):
    # ---- key determinants (computed, never hand-picked) -------------------------------
    section("Key determinants", "Found by the scoring formula in the Determinant Identification menu (not chosen by hand).")
    det = S.determinant_scores(df, tuple(ctx.ext_cols))
    sc = det["scores"]
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = go.Figure(go.Bar(x=sc["Composite"][::-1], y=[a for a in sc.index][::-1], orientation="h",
                               marker_color=[C.PALETTE["purple"] if s else "#CFC3DA" for s in sc["Selected"][::-1]],
                               text=[f"{v:.2f}" for v in sc["Composite"][::-1]], textposition="outside"))
        fig.add_vline(x=C.SELECT_CUTOFF, line_dash="dash", line_color=C.PALETTE["yellow_dark"], annotation_text="cut-off 0.50")
        fig.update_xaxes(range=[0, 1.15], title="Composite score (0-1)")
        show_fig(style_fig(fig, height=250, legend=False), key="dash_det")
    with c2:
        sel = det["selected"]
        callout("<b>Selected determinants:</b> " + ", ".join(sel) + f".<br>Composite score = 0.30 A + 0.30 B + 0.40 C; selected when it is at least {C.SELECT_CUTOFF:.2f}.", "info")
        st.caption("Disease is the control variable and is always included. Grey bars scored below the cut-off.")



def _period_dashboard(ctx):
    """Record-level file (no months): everything is shown by reporting period."""
    df = ctx.df
    per = df.groupby(["Period Order", "Period"], as_index=False)["Cases"].sum().sort_values("Period Order")
    kpi_row([
        ("Total cases", f"{int(df['Cases'].sum()):,}", "all periods loaded"),
        ("Reporting periods", f"{len(per)}", "; ".join(per["Period"])),
        ("Diseases recorded", f"{df['Disease'].nunique()}", f"{len(ctx.major)} major (formula)"),
        ("Largest period", f"{int(per['Cases'].max()):,}", per.loc[per['Cases'].idxmax(), 'Period']),
    ])
    callout("This file has one total per reporting period and no month for each case, so the month-by-month trend, Month Explorer and forecasts are not available. "
            "Periods have different lengths (2026 is a single month), so cases are compared only within a period or between full-year periods.", "warn")

    _key_determinants(ctx, df)

    section("Cases by reporting period")
    fig = go.Figure(go.Bar(x=per["Period"], y=per["Cases"], marker_color=C.PALETTE["purple"],
                           text=[f"{int(c):,}" for c in per["Cases"]], textposition="outside"))
    fig.update_yaxes(title="Cases", rangemode="tozero")
    show_fig(style_fig(fig, "Total cases in each reporting period (periods differ in length)", height=320, legend=False), key="dash_per")

    section("One period at a time", "Pick a reporting period to see its own diseases, age groups and sex.")
    pick = st.selectbox("Reporting period", per["Period"].tolist(), index=len(per) - 1, key="dash_period")
    dm = df[df["Period"] == pick]
    top_n = st.slider("Diseases to show", 5, 25, 10, key="dash_topn_p")
    c1, c2 = st.columns([3, 2])
    with c1:
        g = dm.groupby("Disease")["Cases"].sum().sort_values(ascending=False).head(top_n)[::-1]
        fig = go.Figure(go.Bar(x=g.values, y=g.index, orientation="h", marker_color=C.PALETTE["purple"], text=g.values, textposition="outside"))
        fig.update_xaxes(title="Cases")
        show_fig(style_fig(fig, f"Leading diseases, {pick}", height=max(300, 28 * len(g) + 80), legend=False), key="dash_p_bar")
    with c2:
        sx = dm.groupby("Sex")["Cases"].sum()
        fig = go.Figure(go.Pie(labels=sx.index, values=sx.values, hole=0.55, marker_colors=[C.PALETTE["purple"], C.PALETTE["yellow"]]))
        show_fig(style_fig(fig, f"Cases by sex, {pick}", height=240), key="dash_p_sex")
        ag = dm.groupby("Age Group", observed=True)["Cases"].sum()
        pct = ag / ag.sum() * 100 if ag.sum() else ag
        fig = go.Figure(go.Bar(x=[str(a) for a in ag.index], y=pct.values, marker_color=C.PALETTE["yellow_dark"]))
        fig.update_xaxes(tickangle=-60); fig.update_yaxes(title="% of cases")
        show_fig(style_fig(fig, f"Share of cases by age group, {pick}", height=260, legend=False), key="dash_p_age")

    from . import weather_period
    weather_period.render(ctx)


def render(ctx):
    if need_data(ctx): return
    if ctx.period_mode:
        _period_dashboard(ctx); return
    df = ctx.df
    series = T.monthly_series(df)
    n_months = len(series)

    latest = series.index[-1]
    prev_same = series.get(latest - pd.DateOffset(years=1))
    sub = ""
    if prev_same is not None and prev_same > 0:
        sub = f"{(series.iloc[-1] - prev_same) / prev_same * 100:+.1f}% vs {MONTH_NAMES[latest.month - 1][:3]} {latest.year - 1}"
    kpi_row([
        ("Total cases", f"{int(df['Cases'].sum()):,}", ctx.months_label),
        ("Reported months", f"{n_months}", f"{len(ctx.years)} year(s)"),
        ("Diseases recorded", f"{df['Disease'].nunique()}", f"{len(ctx.major)} major (formula)"),
        ("Average per month", f"{series.mean():,.0f}", "all diseases"),
        (f"Latest: {MONTH_NAMES[latest.month - 1][:3]} {latest.year}", f"{int(series.iloc[-1]):,}", sub or "cases"),
    ])

    _key_determinants(ctx, df)

    # ---- chronological trend ----------------------------------------------------------
    section("Morbidity trend (all diseases, month by month)", "Every reported month in order, so a rise or fall is not hidden by pooling the same calendar month across years.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index, y=series.values, mode="lines+markers", name="Cases",
                             line=dict(color=C.PALETTE["purple"], width=2.5)))
    tl = T.trend_line(series)
    if tl is not None:
        fig.add_trace(go.Scatter(x=series.index, y=tl, mode="lines", name="Trend (Theil-Sen)", line=dict(color=C.PALETTE["yellow_dark"], dash="dash")))
    fig.update_yaxes(title="Cases per month", rangemode="tozero")
    show_fig(style_fig(fig, height=340), key="dash_trend")
    r = T.classify_trend(series.values)
    if r["label"] not in ("Insufficient data", "No cases"):
        callout(f"Overall pattern: <b>{r['label']}</b> (slope {r['slope']:+.1f} cases/month = {r['rel_slope']:+.1f}% of the monthly mean; Mann-Kendall p = {r['p']:.3f}).",
                {"Increasing": "bad", "Declining": "good", "Plateau": "warn"}[r["label"]])

    c1, c2 = st.columns(2)
    ys = T.yearly_summary(df)
    with c1:
        fig = go.Figure(go.Bar(x=ys["Year"].astype(str), y=ys["Cases"], marker_color=C.PALETTE["purple"],
                               text=[f"{int(c):,}<br>({int(m)} mo.)" for c, m in zip(ys["Cases"], ys["Months reported"])], textposition="outside"))
        fig.update_yaxes(title="Total cases", rangemode="tozero")
        show_fig(style_fig(fig, "Cases per year (months reported in brackets)", height=320, legend=False), key="dash_year")
    with c2:
        fig = go.Figure(go.Bar(x=ys["Year"].astype(str), y=ys["Average per month"], marker_color=C.PALETTE["yellow_dark"],
                               text=ys["Average per month"], textposition="outside"))
        fig.update_yaxes(title="Cases per reported month", rangemode="tozero")
        show_fig(style_fig(fig, "Average per month (fair when a year is incomplete)", height=320, legend=False), key="dash_avg")

    # ---- month explorer ------------------------------------------------------------------
    section("Month explorer", "Pick any reported month (for example January 2026) to see its morbidity graph.")
    avail = df[["Year", "Month"]].drop_duplicates().sort_values(["Year", "Month"])
    labels = [f"{MONTH_NAMES[m - 1]} {y}" for y, m in zip(avail["Year"], avail["Month"])]
    pick = st.selectbox("Month", labels[::-1], key="dash_month")
    y, m = [(yy, mm) for yy, mm, lb in zip(avail["Year"], avail["Month"], labels) if lb == pick][0]
    dm = df[(df["Year"] == y) & (df["Month"] == m)]
    top_n = st.slider("Diseases to show", 5, 25, 10, key="dash_topn")
    c1, c2 = st.columns([3, 2])
    with c1:
        g = dm.groupby("Disease")["Cases"].sum().sort_values(ascending=False).head(top_n)[::-1]
        fig = go.Figure(go.Bar(x=g.values, y=g.index, orientation="h", marker_color=C.PALETTE["purple"], text=g.values, textposition="outside"))
        fig.update_xaxes(title="Cases")
        show_fig(style_fig(fig, f"Leading diseases, {pick}", height=max(300, 28 * len(g) + 80), legend=False), key="dash_mon_bar")
    with c2:
        sx = dm.groupby("Sex")["Cases"].sum()
        fig = go.Figure(go.Pie(labels=sx.index, values=sx.values, hole=0.55, marker_colors=[C.PALETTE["purple"], C.PALETTE["yellow"]]))
        show_fig(style_fig(fig, f"Cases by sex, {pick}", height=240), key="dash_mon_sex")
        ag = dm.groupby("Age Group", observed=True)["Cases"].sum()
        fig = go.Figure(go.Bar(x=[str(a) for a in ag.index], y=ag.values, marker_color=C.PALETTE["yellow_dark"]))
        fig.update_xaxes(tickangle=-60)
        show_fig(style_fig(fig, f"Cases by age group, {pick}", height=260, legend=False), key="dash_mon_age")
    same = T.month_comparison(df, m, ctx.major or None)
    if same.shape[1] > 1:
        st.markdown(f"**{MONTH_NAMES[m - 1]} in each year** (major diseases, so the month can be compared like with like)")
        show_table(same.reset_index(), key="dash_samemonth")

    # ---- prediction snapshot --------------------------------------------------------------
    section("Prediction snapshot", "Next months for all diseases combined (details in the Forecasting menu).")
    fc = S.forecast(series, 3)
    if fc.get("ok") and fc.get("futures"):
        best = fc["best"]; f = fc["futures"].get(best)
        if f is not None:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=series.index, y=series.values, name="Reported", mode="lines+markers", line=dict(color=C.PALETTE["purple"])))
            fig.add_trace(go.Scatter(x=f["Month"], y=f["Upper (80%)"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=f["Month"], y=f["Lower (80%)"], mode="lines", line=dict(width=0), fill="tonexty",
                                     fillcolor="rgba(245,197,24,0.30)", name="80% range"))
            fig.add_trace(go.Scatter(x=f["Month"], y=f["Forecast"], mode="lines+markers", name=f"Forecast ({best})", line=dict(color=C.PALETTE["yellow_dark"], dash="dash")))
            show_fig(style_fig(fig, height=320), key="dash_fc")
            for w in fc["warnings"]: st.caption("Note: " + w)
    else:
        callout("; ".join(fc.get("warnings", ["Not enough months to forecast."])), "warn")
