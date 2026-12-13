"""Menu 6 - Forecasting: extends the monthly time series into the coming months, with a range."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import config as C
import services as S
import trends as T
from ui import callout, needs_months, need_data, section, show_fig, show_table, style_fig


def render(ctx):
    section("Forecasting", "How many cases are expected in the coming months, based on the time series itself?")
    callout("Forecasting extends the month-by-month series. It is different from the Predictive Model, which relates cases to determinants. "
            "Each model is first tested on the most recent reported months it has not seen, then used to look ahead.", "info")
    if need_data(ctx): return
    if needs_months(ctx, "Forecasting"): return
    df = ctx.df
    c1, c2, c3 = st.columns([3, 1, 1])
    scope = c1.selectbox("Forecast for", ["All diseases"] + ctx.major + [d for d in ctx.diseases_all if d not in ctx.major],
                         format_func=lambda d: d if d == "All diseases" else d.title(), key="fc_scope")
    horizon = c2.slider("Months ahead", 1, 6, 3, key="fc_h")
    show_all = c3.checkbox("Show every model", value=False, key="fc_all")
    s = T.monthly_series(df, None if scope == "All diseases" else scope)
    fc = S.forecast(s, horizon)
    for w in fc.get("warnings", []): st.warning(w)
    if not fc.get("ok") or "metrics" not in fc or fc["metrics"].empty:
        return
    best = fc["best"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s.index, y=s.values, name="Reported", mode="lines+markers", line=dict(color=C.PALETTE["purple"], width=2.5)))
    names = list(fc["futures"].keys()) if show_all else [best]
    for i, n in enumerate(names):
        f = fc["futures"].get(n)
        if f is None: continue
        col = C.PALETTE["yellow_dark"] if n == best else C.COLORS[(i + 3) % len(C.COLORS)]
        if n == best:
            fig.add_trace(go.Scatter(x=f["Month"], y=f["Upper (80%)"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=f["Month"], y=f["Lower (80%)"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(245,197,24,0.30)", name="80% range"))
        fig.add_trace(go.Scatter(x=f["Month"], y=f["Forecast"], name=n + (" (best)" if n == best else ""), mode="lines+markers", line=dict(color=col, dash="dash")))
    hp = fc.get("holdout_pred", {}).get(best)
    if hp is not None:
        fig.add_trace(go.Scatter(x=hp.index, y=hp.values, name=f"{best} on test months", mode="markers", marker=dict(symbol="x", size=10, color="#2A7F8E")))
    fig.update_yaxes(title="Cases per month", rangemode="tozero")
    show_fig(style_fig(fig, f"Forecast: {scope.title() if scope != 'All diseases' else scope}", height=430), key="fc_main")

    section("Forecast values")
    f = fc["futures"][best].copy(); f["Month"] = f["Month"].dt.strftime("%B %Y")
    show_table(f.round(1), key="fc_vals")
    section(f"How accurate were the models? (tested on the last {fc['holdout']} reported month(s))")
    mt = fc["metrics"].round(2)
    show_table(mt, key="fc_metrics")
    if fc.get("beats_baseline") is True:
        callout(f"<b>{best}</b> has the lowest error and beats the seasonal-naive baseline.", "good")
    elif fc.get("beats_baseline") is False:
        callout("No model beats the seasonal-naive baseline on the test months. Treat this forecast as a rough guide only.", "warn")
    st.caption("The range is an 80% interval. With few months of history it is wide and uncertain; use forecasts to prepare, not to decide alone.")
