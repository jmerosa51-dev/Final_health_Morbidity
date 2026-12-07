"""Menu 4 - Demographic Relationships (Objective 2): disease vs sex, disease vs age, age x sex."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import clustering as CL
import config as C
import relationships as R
from fhisis_cleaning import AGE_ORDER
from ui import callout, need_data, section, show_fig, show_table, style_fig


def _heat(z, x, y, title, scale, zmid=None, height=420, fmt=".1f", ztitle=""):
    fig = go.Figure(go.Heatmap(z=z, x=x, y=y, colorscale=scale, zmid=zmid, colorbar=dict(title=ztitle),
                               text=np.round(z, 1) if fmt else None, texttemplate="%{text}" if fmt else None, hovertemplate="%{y}<br>%{x}: %{z:.1f}<extra></extra>"))
    fig.update_xaxes(tickangle=-50); fig.update_yaxes(autorange="reversed")
    return style_fig(fig, title, height=height, legend=False)


def render(ctx):
    if need_data(ctx): return
    df = ctx.df
    section("Demographic relationships", "How do sex and age relate to each disease? Each tab shows a graph, a statistical test and a plain reading.")
    pool = ctx.major or ctx.diseases_all[:10]
    chosen = st.multiselect("Diseases to include (default = major diseases found by the Pareto rule)", ctx.diseases_all, default=pool, key="rel_dis")
    if not chosen:
        callout("Choose at least one disease.", "warn"); return

    t_sex, t_age, t_pyr, t_clu = st.tabs(["Sex and disease", "Age and disease", "Age x sex", "Age-profile clusters"])

    # ---------------------------------------------------------------- sex
    with t_sex:
        sp = R.sex_profile(df, chosen)
        if sp.empty: st.info("No cases for the chosen diseases."); 
        else:
            ov = sp["Overall female share (%)"].iloc[0]
            order = sp.sort_values("Female share (%)")
            fig = go.Figure()
            fig.add_trace(go.Bar(y=order["Disease"].str.title(), x=100 - order["Female share (%)"], name="Male", orientation="h", marker_color=C.PALETTE["yellow_dark"]))
            fig.add_trace(go.Bar(y=order["Disease"].str.title(), x=order["Female share (%)"], name="Female", orientation="h", marker_color=C.PALETTE["purple"]))
            fig.add_vline(x=100 - ov, line_dash="dash", line_color="#333", annotation_text=f"overall female share {ov:.0f}%")
            fig.update_layout(barmode="stack"); fig.update_xaxes(title="% of the disease's cases", range=[0, 100])
            show_fig(style_fig(fig, "Share of cases by sex for each disease", height=max(320, 32 * len(order) + 100)), key="rel_sex")
            show_table(sp.drop(columns=["Overall female share (%)"]), key="rel_sex_tbl")
            st.caption(f"Each disease's female share is tested against the overall female share ({ov:.1f}%) with a z-test (Bonferroni-adjusted). "
                       f"A difference is called a pattern only if it is significant AND at least {C.SEX_GAP_PP:.0f} percentage points.")
            tab = R.crosstab(df, "Disease", "Sex", chosen)
            res = R.chi_square(tab)
            callout(R.describe_test("Disease x Sex", res), "info")
            if res["resid"] is not None:
                st.markdown("**Where is the difference?** Adjusted standardized residuals (|value| > 2 = clearly more or fewer cases than expected if sex did not matter)")
                rr = res["resid"]
                show_fig(_heat(rr.values, list(rr.columns), [i.title() for i in rr.index], "Residuals: disease x sex", C.DIVERGING, 0, height=max(300, 30 * len(rr) + 100), ztitle="residual"), key="rel_sex_res")

    # ---------------------------------------------------------------- age
    with t_age:
        ap = R.age_profile(df, chosen)
        tab = R.crosstab(df, "Disease", "Age Group", chosen)
        if tab.empty: st.info("No cases for the chosen diseases.")
        else:
            share = tab.div(tab.sum(axis=1), axis=0) * 100
            show_fig(_heat(share.values, list(share.columns), [i.title() for i in share.index], "Age distribution of each disease (% of its cases)", C.SEQ_SCALE, height=max(340, 32 * len(share) + 120), ztitle="%"), key="rel_age_heat")
            one = st.selectbox("Look at one disease", chosen, format_func=str.title, key="rel_age_one")
            a = df[df["Disease"] == one].groupby("Age Group", observed=True)["Cases"].sum().reindex(AGE_ORDER, fill_value=0)
            fig = go.Figure(go.Bar(x=AGE_ORDER, y=a.values, marker_color=C.PALETTE["purple"]))
            fig.update_xaxes(tickangle=-50); fig.update_yaxes(title="Cases")
            show_fig(style_fig(fig, f"{one.title()}: cases by age group", height=330, legend=False), key="rel_age_one_fig")
            show_table(ap, key="rel_age_tbl")
            res = R.chi_square(tab)
            callout(R.describe_test("Disease x Age group", res), "info")
            if res["resid"] is not None:
                st.markdown("**Where is the difference?** Residuals above +2 (red) = more cases than expected at that age")
                rr = res["resid"]
                show_fig(_heat(rr.values, list(rr.columns), [i.title() for i in rr.index], "Residuals: disease x age group", C.DIVERGING, 0, height=max(340, 32 * len(rr) + 120), ztitle="residual"), key="rel_age_res")

    # ---------------------------------------------------------------- age x sex
    with t_pyr:
        scope = st.selectbox("Disease", ["All chosen diseases together"] + chosen, format_func=lambda x: x if x.startswith("All") else x.title(), key="rel_pyr_dis")
        d2 = df[df["Disease"].isin(chosen)] if scope.startswith("All") else df[df["Disease"] == scope]
        t = R.age_sex_table(d2)
        fig = go.Figure()
        fig.add_trace(go.Bar(y=AGE_ORDER, x=-t["Male"], name="Male", orientation="h", marker_color=C.PALETTE["yellow_dark"], customdata=t["Male"], hovertemplate="%{y}: %{customdata} male<extra></extra>"))
        fig.add_trace(go.Bar(y=AGE_ORDER, x=t["Female"], name="Female", orientation="h", marker_color=C.PALETTE["purple"], hovertemplate="%{y}: %{x} female<extra></extra>"))
        mx = max(t.max().max(), 1)
        fig.update_layout(barmode="relative"); fig.update_xaxes(range=[-mx * 1.1, mx * 1.1], title="Cases (male left, female right)")
        show_fig(style_fig(fig, "Age-sex pyramid", height=560), key="rel_pyr")
        tab = d2.groupby(["Age Group", "Sex"], observed=True)["Cases"].sum().unstack(fill_value=0)
        res = R.chi_square(tab)
        callout(R.describe_test("Age group x Sex", res), "info")

    # ---------------------------------------------------------------- clusters
    with t_clu:
        st.markdown("Diseases with similar age profiles are grouped by k-means on the share of cases in each age group. The number of groups is chosen by the silhouette score (higher = clearer separation).")
        cl = CL.cluster_age_profiles(df, chosen)
        if not cl["ok"]: st.info(cl["reason"])
        else:
            st.markdown(f"**{cl['k']} groups** found (silhouette = {cl['silhouette']:.2f}).")
            fig = go.Figure()
            for c, row in cl["centers"].iterrows():
                fig.add_trace(go.Scatter(x=AGE_ORDER, y=row.values, mode="lines+markers", name=cl["names"][c], line=dict(color=C.COLORS[(c - 1) % len(C.COLORS)])))
            fig.update_xaxes(tickangle=-50); fig.update_yaxes(title="% of cases")
            show_fig(style_fig(fig, "Typical age profile of each group", height=380), key="rel_clu")
            lab = cl["labels"].rename("Group").reset_index()
            lab["Group name"] = lab["Group"].map(cl["names"])
            show_table(lab.sort_values("Group"), key="rel_clu_tbl")
