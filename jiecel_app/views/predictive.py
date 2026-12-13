"""Menu 5 - Predictive Model (Objective 3): predicts how many cases to expect for given determinants.
This is NOT forecasting (see the Forecasting menu), which extends the monthly time series."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config as C
import predictive_model as PM
import services as S
from data_loader import MONTH_NAMES
from fhisis_cleaning import AGE_ORDER
from ui import callout, needs_months, need_data, section, show_fig, show_table, style_fig


def render(ctx):
    section("Predictive model", "Given the determinants (disease, age group, sex, month ...), how many cases are expected?")
    callout("<b>Prediction is not forecasting.</b> A <i>predictive model</i> learns the relationship between the determinants and the number of cases, "
            "and answers 'how many cases for THIS disease, age group, sex and month?'. <i>Forecasting</i> (next menu) extends the monthly series in time and answers 'how many cases next month?'.", "info")
    if need_data(ctx): return
    if needs_months(ctx, "The predictive model"): return
    df = ctx.df
    if df["Year"].nunique() < 2 and df["Month"].nunique() < 8:
        callout("At least 8 reported months are needed to train and test a model.", "warn"); return

    det = S.determinant_scores(df, tuple(ctx.ext_cols))
    sel = det["selected"]
    st.markdown("**Inputs used by the model:** Disease (control) + the determinants selected by the formula: **" + ", ".join(sel) + "**")
    extra = st.multiselect("Optionally add other determinants (not selected by the formula)", [c for c in det["scores"].index if c not in sel], key="pm_extra")
    feats = ["Disease"] + sel + extra

    if st.button("Train and test the model", type="primary", key="pm_run") or st.session_state.get("pm_ready") == tuple(feats):
        st.session_state["pm_ready"] = tuple(feats)
        ext = tuple(c for c in feats if c in ctx.ext_cols)
        res = S.trained_model(df, tuple(feats), ext)
        v = PM.verdict(res)
        section("How well does it predict?", res["split_rule"] + " The model never sees the test months while learning.")
        c = st.columns(4)
        c[0].metric("Best model", v["best"])
        c[1].metric("Disease-month WAPE", f"{v['best_wape']:.1f}%", help="Weighted absolute percentage error; 20% or below is 'good' (Lewis, 1982).")
        c[2].metric("Monthly-total WAPE", f"{v['total_wape']:.1f}%")
        c[3].metric("Baseline MAE / model MAE", f"{v['base_mae']:.2f} / {v['best_mae']:.2f}")
        callout(("The model beats the simple baseline (" + v["base"] + ")." if v["beats_baseline"] else
                 f"The model does NOT beat the simple baseline ({v['base']}) on these test months, so it adds no proven value over just using past averages. Report this honestly.") +
                (" Error is within the 20% guide." if v["wape_ok"] else " Error is above the 20% guide."), "good" if v["beats_baseline"] and v["wape_ok"] else "warn")
        mt = res["metrics"].copy()
        st.markdown("**Accuracy at three levels** (lower is better)")
        show_table(mt.round(2), key="pm_metrics")

        c1, c2 = st.columns(2)
        with c1:
            imp = res["importance"][::-1]
            fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=C.PALETTE["purple"]))
            show_fig(style_fig(fig, "What the model relies on (Random Forest importance)", height=300, legend=False), key="pm_imp")
        with c2:
            t = res["test"]; best = res["best"]
            g = t.groupby(["Disease"], as_index=False)[["Cases", best]].sum()
            mx = max(g["Cases"].max(), g[best].max()) * 1.05
            fig = go.Figure(go.Scatter(x=g["Cases"], y=g[best], mode="markers", text=g["Disease"].str.title(), marker=dict(color=C.PALETTE["purple"], size=9)))
            fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(dash="dash", color="#999"), name="perfect"))
            fig.update_xaxes(title="Actual cases (test months)"); fig.update_yaxes(title="Predicted")
            show_fig(style_fig(fig, "Actual vs predicted by disease", height=300, legend=False), key="pm_avp")
        tm = t.groupby(["Year", "Month"], as_index=False)[["Cases", best, "Seasonal naive (baseline)", "Historical mean (baseline)"]].sum()
        tm["Label"] = [f"{MONTH_NAMES[m - 1][:3]} {y}" for y, m in zip(tm["Year"], tm["Month"])]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=tm["Label"], y=tm["Cases"], name="Actual", mode="lines+markers", line=dict(color=C.PALETTE["purple"])))
        fig.add_trace(go.Scatter(x=tm["Label"], y=tm[best], name=best, mode="lines+markers", line=dict(color=C.PALETTE["yellow_dark"], dash="dash")))
        fig.add_trace(go.Scatter(x=tm["Label"], y=tm["Seasonal naive (baseline)"], name="Seasonal naive", mode="lines", line=dict(color="#999", dash="dot")))
        show_fig(style_fig(fig, "Monthly total in the test months", height=300), key="pm_tot")

        section("What-if: predict a situation", "Choose determinant values. The range is the 10th-90th percentile across the trees of the forest, a spread of the model, not a statistical confidence interval.")
        c = st.columns(5)
        dis = c[0].selectbox("Disease", ctx.major or ctx.diseases_all, format_func=str.title, key="wi_dis")
        age = c[1].selectbox("Age group", AGE_ORDER, index=3, key="wi_age")
        sex = c[2].selectbox("Sex", ["Female", "Male"], key="wi_sex")
        mon = c[3].selectbox("Month", list(range(1, 13)), format_func=lambda m: MONTH_NAMES[m - 1], key="wi_mon")
        yr = c[4].number_input("Year", min_value=int(df["Year"].min()), max_value=int(df["Year"].max()) + 2, value=int(df["Year"].max()), key="wi_year")
        w = PM.what_if(res, dis, age, sex, int(mon), int(yr))
        st.metric(f"Expected cases: {dis.title()}, {age}, {sex}, {MONTH_NAMES[mon - 1]} {yr}", f"{w['Random Forest']:.1f}", help=f"Range {w['p10']:.1f} to {w['p90']:.1f}; gradient boosting says {w['Gradient Boosting']:.1f}")
        st.caption(f"Range {w['p10']:.1f} - {w['p90']:.1f} cases (tree spread). Gradient boosting: {w['Gradient Boosting']:.1f}.")
    else:
        st.info("Press **Train and test the model** to run it. It uses a time-based split: the latest months are held out for testing.")
