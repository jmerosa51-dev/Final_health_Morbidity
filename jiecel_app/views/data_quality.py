"""Menu 8 - Data Quality: what was cleaned, whether the monthly totals match the quarterly/annual sheets."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config as C
from ui import callout, download_csv, section, show_fig, show_table, style_fig


def _period_quality(ctx):
    """Record-level file: control totals, weather availability and the cleaning log."""
    b = ctx.bundle
    section("1. Do the records match the control totals?", "Records in the file compared with the totals written in the workbook's Year Summary sheet.")
    if b.period_check is not None and not b.period_check.empty:
        show_table(b.period_check, key="dq_pcheck")
        if "Matches control total?" in b.period_check:
            bad = b.period_check[b.period_check["Matches control total?"] == "Mismatch"]
            if len(bad): callout("Records differ from the control total in: " + ", ".join(bad["Period"]) + ".", "bad")
            elif (b.period_check["Matches control total?"] == "Match").any(): callout("The number of records equals the control total for every period that has one.", "good")
    section("2. Which weather values are available?", "A blank value is not available; it is not zero.")
    w = b.period_weather
    if w is not None and not w.empty:
        cols = [c for c in C.PERIOD_WEATHER_NUMERIC if c in w]
        avail = pd.DataFrame({"Period": w["Period"], **{c: ["available" if pd.notna(v) else "not available" for v in w[c]] for c in cols},
                              "Weather source": w.get(C.PERIOD_WEATHER_SOURCE)})
        show_table(avail, key="dq_wavail")
        for n in b.weather_notes: st.caption(n)
    section("3. Cleaning log")
    q = b.quality_log
    if q is None or q.empty: st.success("No cleaning issues were found.")
    else: show_table(q, height=300, key="dq_plog")


def render(ctx):
    b = ctx.bundle
    section("Data quality", "Checks that the numbers behind every other menu are trustworthy.")
    for n in b.notes: st.caption(n)
    if ctx.period_mode:
        _period_quality(ctx); return

    section("1. Files and years read")
    if not b.sheet_summary.empty:
        s = b.sheet_summary
        g = s[s["Period Type"] == "Monthly"].groupby(["Source File", "Year"]).agg(Months=("Sheet", "nunique"), Cases=("Cases", "sum")).reset_index()
        show_table(g, key="dq_files")
        with st.expander("Every sheet that was read"):
            show_table(s, key="dq_sheets")

    section("2. Do the monthly totals match the quarterly and annual sheets?",
            "Only monthly sheets are analysed. Quarterly and annual sheets contain the same cases again, so they are used only to cross-check.")
    if not b.recon.empty:
        show_table(b.recon.rename(columns={"Dashboard would show if all period types were mixed": "Would be shown if all sheet types were added together"}), key="dq_recon")
        bad = b.recon[(b.recon["Monthly = Annual?"] == "Mismatch") | (b.recon["Monthly = Quarterly?"] == "Mismatch")]
        if len(bad): callout("Monthly totals differ from the quarterly or annual sheets in: " + ", ".join(map(str, bad["Year"])) + ". Open the cleaning log below and check those workbooks.", "bad")
        else: callout("All monthly totals agree with the quarterly and annual sheets that were provided.", "good")
        st.caption("Adding Monthly + Quarterly + Annual would count every case three times; this dashboard does not do that.")

    section("3. Which months were reported?", "Blank cells are months with no data (for example months not yet reported); they are not treated as zero cases.")
    cov = b.coverage
    if not cov.empty:
        fig = go.Figure(go.Heatmap(z=cov.values, x=list(cov.columns), y=[str(i) for i in cov.index], colorscale=C.SEQ_SCALE, colorbar=dict(title="Cases"),
                                   hovertemplate="%{y} %{x}: %{z:,.0f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        show_fig(style_fig(fig, "Cases reported per month", height=120 + 60 * len(cov), legend=False), key="dq_cov")

    section("4. Cleaning log")
    q = b.quality_log
    if q is None or q.empty:
        st.success("No cleaning issues were found.")
    else:
        sev = q["Severity"].value_counts()
        c = st.columns(3)
        for col, k in zip(c, ["High", "Medium", "Low"]): col.metric(k + " severity", int(sev.get(k, 0)))
        pick = st.multiselect("Show severity", ["High", "Medium", "Low"], default=["High", "Medium"], key="dq_sev")
        show_table(q[q["Severity"].isin(pick)], height=360, key="dq_log")
        download_csv(q, "Download full cleaning log (CSV)", "cleaning_log.csv", key="dl_log")
