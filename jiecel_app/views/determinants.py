"""Menu 2 - Determinant Identification (Objective 1).
The determinants are IDENTIFIED BY FORMULA: three measures are scored for each candidate attribute,
combined into a composite, and a fixed cut-off decides which attributes are selected."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config as C
import external_data as X
import services as S
from ui import callout, download_csv, need_data, section, show_fig, show_table, style_fig

EXPLAIN = """
**How the determinants are identified (no hand-picking)**

Candidate attributes: age group, sex, month (season), year, plus weather and population if you add them below.
Each is scored against the number of cases with three measures:

| Measure | Formula | What it tells |
|---|---|---|
| **A. Eta-squared** | η² = SS_between / SS_total | share of the variation in cases explained by the attribute (r² for weather) |
| **B. Mutual information** | I(X;Y) = Σ p(x,y) · log[ p(x,y) / (p(x)·p(y)) ] | any kind of dependence between the attribute and binned case counts |
| **C. Permutation importance** | drop in Random-Forest accuracy when the attribute is shuffled | how much a predictive model needs the attribute |

Each measure is rescaled to 0-1 across the candidates, then

**Composite = 0.30 × A + 0.30 × B + 0.40 × C**

An attribute is **selected when Composite ≥ 0.50** (the two best are always kept, so the model is never empty).
*Disease* is the control variable: it is always in the model and is not ranked.
"""


def _external_inputs(ctx):
    with st.expander("Add outside determinants (weather and population)", expanded=False):
        yrs = sorted(ctx.df_all["Year"].unique())
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Weather**")
            if st.button(f"Fetch from NASA POWER for {yrs[0]}-{yrs[-1]}", key="fetch_weather"):
                w, msg = X.fetch_nasa_power(int(yrs[0]), int(yrs[-1]))
                if w is not None: st.session_state["weather"] = w; st.success(msg); st.rerun()
                else: st.warning(msg)
            up = st.file_uploader("...or upload a weather CSV (Year, Month, Rainfall, Temperature, Humidity)", type=["csv"], key="weather_csv")
            if up is not None:
                w, msg = X.parse_weather_csv(up.getvalue())
                if w is not None: st.session_state["weather"] = w; st.success(msg)
                else: st.warning(msg)
            if st.session_state.get("weather") is not None:
                st.caption(f"Weather loaded for {len(st.session_state['weather'])} months.")
                if st.button("Remove weather", key="rm_weather"):
                    st.session_state["weather"] = None; st.rerun()
        with c2:
            st.markdown("**Population**")
            base = {y: float(st.session_state.get("population", {}).get(y, C.CENSUS_2020_POPULATION)) for y in yrs}
            ed = st.data_editor(pd.DataFrame({"Year": yrs, "Population": list(base.values())}), hide_index=True, key="pop_editor", disabled=["Year"])
            st.session_state["population"] = {int(r.Year): float(r.Population) for r in ed.itertuples()}
            if len(set(st.session_state["population"].values())) <= 1:
                st.caption("Population is the same for every year (2020 census, 54,492), so it cannot explain differences between months and is not scored. Enter yearly estimates to include it.")
    st.caption("Weather and population are associations in monthly aggregates. They do not prove cause.")


def render(ctx):
    section("Determinant identification", "Which factors are most related to the number of morbidity cases? Decided by formula, not by hand.")
    st.markdown(EXPLAIN)
    if ctx.period_mode:
        callout("This file has one total per reporting period and no month. <b>Age group and sex</b> are scored; <b>month and year are not</b> (no months, and periods differ in length). "
                "<b>Weather</b> has one value per period, so it is compared by period on the Dashboard and is not scored or correlated. "
                "With only two attributes, the rule that keeps the best two always keeps both: read the composite scores to see which one matters.", "info")
    else:
        _external_inputs(ctx)
    if need_data(ctx): return

    det = S.determinant_scores(ctx.df, tuple(ctx.ext_cols))
    sc, raw = det["scores"], det["raw"]
    if ctx.ext_cols: st.info("Outside variables included in the scoring: " + ", ".join(ctx.ext_cols))
    if det["dropped_no_variation"]:
        callout("Not scored because they have only one value in the filtered data: " + ", ".join(det["dropped_no_variation"]) + ".", "warn")

    section("1. Scores and selection")
    show = sc.copy()
    show.insert(0, "Attribute", show.index)
    show = show.rename(columns={"A_eta2": "A: eta-squared (scaled)", "B_mutual_info": "B: mutual information (scaled)", "C_perm_importance": "C: permutation importance (scaled)"})
    show["Selected"] = show["Selected"].map({True: "Selected", False: "Not selected"})
    cols = ["Rank", "Attribute", "A: eta-squared (scaled)", "B: mutual information (scaled)", "C: permutation importance (scaled)", "Composite", "Selected"]
    show_table(show[cols].round(3), key="det_scores")
    download_csv(show[cols].round(4), "Download scores (CSV)", "determinant_scores.csv", key="dl_det")
    callout(f"<b>Result:</b> {', '.join(det['selected'])} met the rule (composite ≥ {C.SELECT_CUTOFF:.2f}). "
            f"The forest used for measure C explains {det['rf_r2_test'] * 100:.0f}% of the variation in held-out records (R² on a random 25% test split).", "good")

    c1, c2 = st.columns(2)
    with c1:
        d = sc[::-1]
        fig = go.Figure(go.Bar(x=d["Composite"], y=d.index, orientation="h", text=[f"{v:.2f}" for v in d["Composite"]], textposition="outside",
                               marker_color=[C.PALETTE["purple"] if s else "#CFC3DA" for s in d["Selected"]]))
        fig.add_vline(x=C.SELECT_CUTOFF, line_dash="dash", line_color=C.PALETTE["yellow_dark"], annotation_text="cut-off")
        fig.update_xaxes(range=[0, 1.15], title="Composite score")
        show_fig(style_fig(fig, "Composite score by attribute", height=320, legend=False), key="det_comp")
    with c2:
        fig = go.Figure()
        for col, name, color in (("A_eta2", "A eta-squared", C.PALETTE["purple"]), ("B_mutual_info", "B mutual information", C.PALETTE["yellow"]),
                                 ("C_perm_importance", "C permutation importance", C.PALETTE["purple_light"])):
            fig.add_trace(go.Bar(x=sc.index, y=sc[col], name=name, marker_color=color))
        fig.update_layout(barmode="group"); fig.update_yaxes(title="Scaled score (0-1)")
        show_fig(style_fig(fig, "The three measures side by side", height=320), key="det_three")

    section("2. Is the answer sensitive to the weights?", "If equal weights give the same order, the result does not depend on the chosen 0.30/0.30/0.40.")
    sens = sc[["Composite", "Rank", "Composite (equal weights)", "Rank (equal weights)"]].round(3).reset_index().rename(columns={"index": "Attribute"})
    show_table(sens, key="det_sens")
    same = (sc["Rank"] == sc["Rank (equal weights)"]).all()
    callout("The ranking is identical under equal weights." if same else "The ranking changes under equal weights; treat the close attributes as similar in importance.", "good" if same else "warn")

    section("3. Does the disease mix change with each attribute?", "Chi-square test of independence and Cramer's V between DISEASE and each attribute.")
    assoc = S.association(ctx.df)
    show_table(assoc, key="det_assoc")
    top = assoc.iloc[0] if len(assoc) else None
    if top is not None:
        v = top["Cramer's V"]
        st.markdown(f"The disease mix differs most by **{top['Attribute']}** (Cramer's V = {v}, {top['Strength']}). "
                    "V is between 0 (no association) and 1 (perfect). Large samples make tiny differences significant, so read V (size) as well as p.")

    if ctx.weather is not None and not ctx.weather.empty:
        section("4. Weather and morbidity", "Spearman correlation between monthly cases and weather (association only).")
        wa = X.weather_association(ctx.df, ctx.weather, ctx.major[:5])
        if wa.empty: st.info("Not enough overlapping months with weather data.")
        else: show_table(wa, key="det_weather")
