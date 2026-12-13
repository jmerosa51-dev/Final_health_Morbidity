"""Menu 3 - Disease Trends (Objective 2): is each disease Increasing, Declining or at a Plateau?
Each disease is drawn separately, by year, with a plain-language interpretation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config as C
import trends as T
from data_loader import MONTH_NAMES
from ui import badge, callout, download_csv, need_data, pattern_style, section, show_fig, show_styled, show_table, style_fig

ABBR = [m[:3] for m in MONTH_NAMES]


def disease_figure(df, disease, year=None, height=300, title=None):
    """One disease, one chart. year=None shows every reported month in order."""
    s = T.monthly_series(df, disease, year)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines+markers", name="Cases", line=dict(color=C.PALETTE["purple"], width=2.5)))
    tl = T.trend_line(s)
    r = T.classify_trend(s.values)
    if tl is not None:
        fig.add_trace(go.Scatter(x=s.index, y=tl, mode="lines", name="Trend", line=dict(color=C.TREND_COLORS.get(r["label"], "#999"), dash="dash", width=2)))
    fig.update_xaxes(tickformat="%b" if year else "%b %Y", dtick="M1" if year else None)
    fig.update_yaxes(rangemode="tozero", title="Cases")
    sub = f" - {r['label']}" if r["label"] not in ("Insufficient data", "No cases") else (f" - {r['label'].lower()}" if year else "")
    return style_fig(fig, (title or disease.title()) + (f" ({year})" if year else "") + sub, height=height, legend=False), r


def _period_diseases(ctx):
    """Record-level file: cases of each major disease in each reporting period (no month, so no pattern can be classified)."""
    df = ctx.df
    section("2. Cases of each major disease by reporting period")
    callout("<b>Increasing / declining / plateau cannot be decided</b> from this file: there is one total per reporting period and no month, "
            "so there is no series to test. Periods also differ in length (2026 is a single month). The counts below are shown for each period separately.", "warn")
    pv = (df[df["Disease"].isin(ctx.major)].pivot_table(index="Disease", columns="Period", values="Cases", aggfunc="sum", fill_value=0)
          .reindex(ctx.major))
    order = df.drop_duplicates("Period").sort_values("Period Order")["Period"].tolist()
    pv = pv[[p for p in order if p in pv.columns]]
    show_table(pv.reset_index(), key="tr_period_pv")
    download_csv(pv.reset_index(), "Download table (CSV)", "major_diseases_by_period.csv", key="dl_period_pv")
    cols = st.columns(2)
    for i, d in enumerate(ctx.major):
        fig = go.Figure(go.Bar(x=list(pv.columns), y=pv.loc[d].values, marker_color=C.PALETTE["purple"], text=[int(v) for v in pv.loc[d].values], textposition="outside"))
        fig.update_yaxes(title="Cases", rangemode="tozero")
        with cols[i % 2]:
            show_fig(style_fig(fig, d.title(), height=260, legend=False), key=f"tr_period_{d}")


def render(ctx):
    if need_data(ctx): return
    df = ctx.df

    # ---- 1 Pareto -----------------------------------------------------------------------
    section("1. Which diseases are 'major'? (Pareto rule, decided by formula)",
            f"Diseases are ranked by total cases and kept until they make up {ctx.params['pareto']:.0%} of all cases; "
            + ("Adjust the share in the sidebar. The minimum-months rule is not used because this file has no months." if ctx.period_mode else
               f"each must also be reported in at least {ctx.params['min_months']} months so a trend can be estimated. Adjust both in the sidebar."))
    p = ctx.pareto.head(30)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=p["Disease"], y=p["Cases"], name="Cases", marker_color=[C.PALETTE["purple"] if m else "#CFC3DA" for m in p["Major disease"]]))
    fig.add_trace(go.Scatter(x=p["Disease"], y=p["Cumulative (%)"], name="Cumulative %", yaxis="y2", mode="lines+markers", line=dict(color=C.PALETTE["yellow_dark"])))
    fig.add_shape(type="line", xref="paper", x0=0, x1=1, yref="y2", y0=ctx.params["pareto"] * 100, y1=ctx.params["pareto"] * 100,
                  line=dict(dash="dot", color="#999"))
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", range=[0, 105], title="Cumulative %", showgrid=False))
    fig.update_xaxes(tickangle=-50)
    show_fig(style_fig(fig, "Pareto chart of diseases (purple = major)", height=420), key="tr_pareto")
    show_table(ctx.pareto.round(1), height=260, key="tr_pareto_tbl")
    callout(f"<b>{len(ctx.major)} major diseases</b> were selected by the rule: " + ", ".join(d.title() for d in ctx.major) + ".", "info")
    if not ctx.major: return
    if ctx.period_mode:
        _period_diseases(ctx); return

    # ---- 2 classification ---------------------------------------------------------------------
    section("2. Pattern of each major disease: increasing, declining or plateau",
            "Mann-Kendall test on the month-by-month series plus the Theil-Sen slope. "
            f"Increasing/Declining needs p < {C.ALPHA} AND a slope of at least {C.PLATEAU_BAND:.0f}% of the monthly mean per month; otherwise Plateau.")
    scope = st.selectbox("Period", ["All reported months"] + [str(y) for y in ctx.years], key="tr_scope")
    yr = None if scope.startswith("All") else int(scope)
    tt = T.trend_table(df, ctx.major, yr)
    cnt = tt["Pattern"].value_counts()
    c = st.columns(4)
    for col, lab in zip(c, ["Increasing", "Declining", "Plateau", "Insufficient data"]):
        col.metric(lab, int(cnt.get(lab, 0)))
    try:
        show_styled(pattern_style(tt))
    except Exception:
        show_table(tt, key="tr_tt_plain")
    download_csv(tt, "Download trend table (CSV)", "disease_trends.csv", key="dl_trend")
    if yr and df[df["Year"] == yr]["Month"].nunique() < C.MIN_POINTS_TREND:
        callout(f"{yr} has only {df[df['Year'] == yr]['Month'].nunique()} reported month(s); at least {C.MIN_POINTS_TREND} are needed to judge a pattern within one year. Choose 'All reported months'.", "warn")

    # ---- 3 single disease -----------------------------------------------------------------------
    section("3. One disease at a time", "Month-by-month trend of a single disease, for one year or for all years, with its interpretation by year.")
    c1, c2 = st.columns([3, 1])
    others = [d for d in ctx.diseases_all if d not in ctx.major]
    disease = c1.selectbox("Disease", ctx.major + others, format_func=lambda d: d.title() + ("" if d in ctx.major else "  (not major)"), key="tr_disease")
    yopt = ["All years (chronological)"] + [str(y) for y in ctx.years]
    ysel = c2.selectbox("Year", yopt, key="tr_year")
    y1 = None if ysel.startswith("All") else int(ysel)
    fig, r = disease_figure(df, disease, y1, height=380)
    show_fig(fig, key=f"tr_one_{disease}_{y1}")
    st.markdown(f"Pattern: {badge(r['label'])}", unsafe_allow_html=True)

    st.markdown("**Interpretation by year**")
    st.markdown('<div class="interp">' + "".join(f"<p>• {t}</p>" for t in T.interpret_disease(df, disease)) + "</div>", unsafe_allow_html=True)
    st.caption("Years are compared on the same months only, so an incomplete year is not mistaken for a decline.")

    if len(ctx.years) > 1:
        fig = go.Figure()
        for i, y in enumerate(ctx.years):
            s = T.monthly_series(df, disease, y)
            fig.add_trace(go.Scatter(x=[ABBR[d.month - 1] for d in s.index], y=s.values, mode="lines+markers", name=str(y), line=dict(color=C.COLORS[i % len(C.COLORS)])))
        fig.update_xaxes(categoryorder="array", categoryarray=ABBR); fig.update_yaxes(rangemode="tozero", title="Cases")
        show_fig(style_fig(fig, f"{disease.title()}: each year over the calendar months", height=340), key=f"tr_cal_{disease}")
    st.markdown("**Yearly summary**")
    show_table(T.yearly_summary(df, disease), key=f"tr_ys_{disease}")

    # ---- 4 small multiples ---------------------------------------------------------------------------
    section("4. Every major disease on its own chart", "Separate graphs, not one combined chart, so each disease's own flow can be seen.")
    sm = st.selectbox("Show", ["All years (chronological)"] + [f"Year {y}" for y in ctx.years], key="tr_sm_year")
    ysm = None if sm.startswith("All") else int(sm.split()[1])
    cols = st.columns(2)
    for i, d in enumerate(ctx.major):
        fig, _ = disease_figure(df, d, ysm, height=270)
        with cols[i % 2]:
            show_fig(fig, key=f"tr_sm_{d}_{ysm}")

    # ---- 5 like-for-like -------------------------------------------------------------------------------
    if len(ctx.years) > 1:
        section("5. Year-to-year change, same months only")
        a, b = st.columns(2)
        y0 = a.selectbox("From year", ctx.years[:-1], key="tr_y0")
        y1b = b.selectbox("To year", [y for y in ctx.years if y > y0], key="tr_y1")
        rows = []
        for d in ctx.major:
            l = T.like_for_like(df, d, y0, y1b)
            rows.append({"Disease": d, f"Cases {y0}": l["cases0"], f"Cases {y1b}": l["cases1"], "Change (%)": None if np.isnan(l["change_pct"]) else round(l["change_pct"], 1)})
        t = pd.DataFrame(rows).sort_values("Change (%)", ascending=False)
        l = T.like_for_like(df, None, y0, y1b)
        st.caption("Months compared: " + ", ".join(ABBR[m - 1] for m in l["months"]))
        show_table(t, key="tr_lfl")
