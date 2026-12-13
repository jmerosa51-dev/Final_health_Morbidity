"""FHSIS Morbidity Dashboard - entry point.
Run:  streamlit run app.py
This file only wires things together. Edit the analysis in the modules, the look in assets/style.css,
and the menu list in views/__init__.py."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import config as C
import services as S
from context import AppContext
from data_loader import apply_filters
from disease_selection import major_diseases, pareto_table
from external_data import join_external
from fhisis_cleaning import AGE_ORDER
from ui import load_css
from views import MENUS

st.set_page_config(page_title=C.APP_TITLE, page_icon=":bar_chart:", layout="wide")
load_css()
st.markdown(f'<div class="hero"><h1>{C.APP_TITLE}</h1><p>{C.APP_SUBTITLE}</p></div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ sidebar: data
with st.sidebar:
    st.header("1. Data")
    files = st.file_uploader("FHSIS morbidity workbooks", type=["xlsx", "xlsm", "xls", "csv"], accept_multiple_files=True,
                             help="Upload one file per year (for example 2024, 2025, 2026) OR one file that contains all the years. Both work.")
    st.caption("One file per year, one combined file, or a record-level file with weather columns (analysed by reporting period).")

if not files:
    st.info("Upload your FHSIS morbidity workbook(s) in the sidebar to begin. You can upload separate yearly files or a single combined file.")
    st.markdown("**Menus:** " + " | ".join(n for n, _ in MENUS))
    st.stop()

bundle = S.load_data(tuple(f.getvalue() for f in files), tuple(f.name for f in files))
if bundle.monthly.empty:
    st.error("No usable monthly data was found.")
    for n in bundle.notes: st.write("- " + n)
    st.stop()

# ------------------------------------------------------------------ external determinants
period_mode = bundle.granularity == "period"       # one total per reporting period, no months
if period_mode:
    # weather in this file is one value per period: it is compared by period (Dashboard), never joined month by month
    weather, population, df_all, ext_cols = None, None, bundle.monthly, []
else:
    weather = st.session_state.get("weather")
    population = st.session_state.get("population")
    df_all, ext_cols = join_external(bundle.monthly, weather, population)

# ------------------------------------------------------------------ sidebar: filters and formula settings
with st.sidebar:
    st.header("2. Filters")
    years = sorted(df_all["Year"].unique().tolist())
    sel_years = st.multiselect("Years", years, default=years)
    sel_ages = st.multiselect("Age groups", AGE_ORDER, default=[])
    sel_sex = st.multiselect("Sex", ["Male", "Female"], default=[])
    st.caption("Empty age/sex selection = all.")
    st.header("3. Formula settings")
    pareto = st.slider("Major diseases: cumulative share (Pareto)", 50, 95, int(C.PARETO_DEFAULT * 100), 5, format="%d%%") / 100
    if period_mode:
        min_months = 0
        st.caption("Minimum months: not used (this file has no months).")
    else:
        min_months = st.slider("Minimum months with cases", 3, 24, C.MIN_MONTHS_DEFAULT)
    alert_pct = st.slider("Monitoring limit (% above own average)", 5, 100, C.ALERT_PCT_DEFAULT, 5)

df = apply_filters(df_all, sel_years, sel_ages, sel_sex)
ctx_pareto = pareto_table(df, pareto, min_months)
ctx = AppContext(bundle=bundle, df_all=df_all, df=df, pareto=ctx_pareto, major=major_diseases(ctx_pareto),
                 params={"pareto": pareto, "min_months": min_months, "alert_pct": alert_pct},
                 weather=weather, population=population, ext_cols=ext_cols)

# ------------------------------------------------------------------ router
with st.sidebar:
    st.header("Menu")
    names = [n for n, _ in MENUS]
    page = st.radio("Go to", names, label_visibility="collapsed")
dict(MENUS)[page].render(ctx)
