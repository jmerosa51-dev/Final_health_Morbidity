"""Menu 7 - Decision Support: turns the analysis into planning cues. Advisory only; the health officer decides."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config as C
import decision_support as D
import predictive_model as PM
import relationships as R
import services as S
import trends as T
from ui import callout, needs_months, download_csv, need_data, pattern_style, section, show_fig, show_table, style_fig


def render(ctx):
    section("Decision support", "Where should attention go first? Rules below are fixed formulas, listed so they can be checked.")
    if need_data(ctx): return
    if needs_months(ctx, "Decision support (monitoring, high months and reliability checks)"): return
    df = ctx.df
    if not ctx.major:
        callout("No major disease was found with the current Pareto settings.", "warn"); return
    pct = ctx.params["alert_pct"]

    # ---- 1 monitoring -------------------------------------------------------------------
    section("1. Monitoring: is the latest month unusually high?",
            f"The latest reported month of each major disease is compared with that disease's OWN average over the earlier months. A flag means 'check the records and the situation', not 'outbreak' (limit set in the sidebar: {pct}%).")
    mon = D.monitoring_table(df, ctx.major, pct)
    if mon.empty: st.info("Not enough months for monitoring (at least 4).")
    else:
        flagged = mon[mon["Status"].str.startswith("Verify")]
        if len(flagged):
            items = [f"{r['Disease'].title()} ({r['Difference (%)']:+.0f}%)" for _, r in flagged.iterrows()]
            callout("<b>Above the limit:</b> " + ", ".join(items) + ".", "bad")
        else:
            callout("No major disease is above the limit in the latest month.", "good")
        show_table(mon, key="ds_mon")

    # ---- 2 priority -------------------------------------------------------------------------
    section("2. Priority table", "Combines how big the disease is, whether it is rising, who is mostly affected and whether the latest month is high.")
    tt = T.trend_table(df, ctx.major)[["Disease", "Total cases", "Pattern"]]
    ap = R.age_profile(df, ctx.major)[["Disease", "Peak age group", "Main age band"]]
    sp = R.sex_profile(df, ctx.major)[["Disease", "Female share (%)", "Pattern"]].rename(columns={"Pattern": "Sex pattern"})
    pr = tt.merge(ap, on="Disease", how="left").merge(sp, on="Disease", how="left")
    if not mon.empty: pr = pr.merge(mon[["Disease", "Difference (%)"]].rename(columns={"Difference (%)": "Latest vs average (%)"}), on="Disease", how="left")
    else: pr["Latest vs average (%)"] = np.nan
    share = pr["Total cases"] / pr["Total cases"].sum()
    pr["Priority score"] = (share.rank(pct=True) * 40 + (pr["Pattern"] == "Increasing") * 35
                            + (pr["Latest vs average (%)"].fillna(0) > pct) * 25).round(0).astype(int)
    pr["Priority"] = pd.cut(pr["Priority score"], [-1, 39, 64, 101], labels=["Routine", "Watch", "High"])
    pr = pr.sort_values("Priority score", ascending=False).reset_index(drop=True)
    st.caption("Priority score = 40 x size rank (0-1) + 35 if Increasing + 25 if the latest month is above the limit. High >= 65, Watch 40-64, Routine < 40. Weights are a simple screening rule, not a validated risk score.")
    show_table(pr, key="ds_prio")
    download_csv(pr, "Download priority table (CSV)", "priority_table.csv", key="dl_prio")

    # ---- 3 calendar ---------------------------------------------------------------------------------
    section("3. High months", "Average cases per year for each calendar month (corrected for how many years were reported for that month).")
    mp = T.month_profile(df)
    fig = go.Figure(go.Bar(x=[m[:3] for m in mp["Month Name"]], y=mp["Average per year"], marker_color=[C.PALETTE["purple"] if v >= mp["Average per year"].quantile(0.75) else "#CFC3DA" for v in mp["Average per year"]],
                           text=[f"{y}y" for y in mp["Years"]], textposition="outside"))
    fig.update_yaxes(title="Average cases", rangemode="tozero")
    show_fig(style_fig(fig, "Calendar-month profile (labels = years observed)", height=320, legend=False), key="ds_cal")
    if df["Year"].nunique() < 3:
        callout("Fewer than 3 years of data: seasonal highs are tentative.", "warn")

    # ---- 4 reliability ---------------------------------------------------------------------------------
    section("4. Can the results be relied on?", "The acceptance checks of Chapter 3 (Table 11).")
    mv = None
    if st.session_state.get("pm_ready"):
        try:
            feats = st.session_state["pm_ready"]
            res = S.trained_model(df, tuple(feats), tuple(c for c in feats if c in ctx.ext_cols))
            mv = PM.verdict(res)
        except Exception:
            mv = None
    s = T.monthly_series(df)
    fc = S.forecast(s, 3)
    ok = bool((ctx.bundle.recon["Monthly = Annual?"].isin(["Match", "No annual sheet"])).all()) if not ctx.bundle.recon.empty else True
    chk = pd.DataFrame(D.reliability_checks(mv, fc, len(s), ok))
    show_table(chk, key="ds_chk")

    section("5. Suggested use")
    st.markdown(
        "- **Rising and high-volume diseases** (Priority = High): review stock, staffing and health-education plans for the age band shown.\n"
        "- **Flagged latest month**: verify the encoding first (duplicates, a missing sheet), then check for a local cause.\n"
        "- **High months**: schedule campaigns and supplies ahead of them, using at least 2-3 years of data before relying on seasonality.\n"
        "- These are aids to judgement. They do not replace clinical or epidemiological assessment.")
