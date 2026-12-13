"""FHSIS Morbidity Dashboard - entry point.
Run:  streamlit run app.py
This file only wires things together. Edit the analysis in the modules, the look in assets/style.css,
and the menu list in views/__init__.py."""
from __future__ import annotations

from pathlib import Path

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
from views import MENU_INFO, MENUS, NEEDS_MONTHS

st.set_page_config(page_title=C.APP_TITLE, page_icon=":bar_chart:", layout="wide")
load_css()
st.markdown(f'<div class="hero"><h1>{C.APP_TITLE}</h1><p>{C.APP_SUBTITLE}</p></div>', unsafe_allow_html=True)

NAMES = [n for n, _ in MENUS]
if st.session_state.get("nav") not in NAMES:
    st.session_state["nav"] = NAMES[0]


def go_to(name: str) -> None:
    """Button callback: runs before the page is redrawn, so the menu bar and the page change together."""
    st.session_state["nav"] = name


# ------------------------------------------------------------------ sidebar: the menu bar always comes first
with st.sidebar:
    nav_box = st.container()          # filled further down (it needs to know the data type), but drawn at the top

# ------------------------------------------------------------------ sidebar: data
def bundled_files():
    folder = Path(__file__).parent / C.DEFAULT_DATA_DIR
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in (".xlsx", ".xlsm", ".xls", ".csv") and not p.name.startswith("~$")) if folder.exists() else []


with st.sidebar:
    st.header("Data")
    uploads = st.file_uploader("FHSIS morbidity workbooks", type=["xlsx", "xlsm", "xls", "csv"], accept_multiple_files=True,
                               help="Upload one file per year OR one file with all the years OR a record-level file with weather columns. "
                                    "Leave empty to use the file bundled in the data folder.")

if uploads:
    payload = [(f.getvalue(), f.name) for f in uploads]
    source_note = f"Using {len(uploads)} uploaded file(s)."
else:
    payload = [(p.read_bytes(), p.name) for p in bundled_files()]
    source_note = ("Using the bundled file: " + ", ".join(n for _, n in payload) + ". Upload a file above to replace it.") if payload else ""

with nav_box:
    st.markdown('<div class="nav-title">MENU</div>', unsafe_allow_html=True)

if not payload:
    with nav_box:
        st.caption("The menu appears after data is loaded.")
    st.info("Upload your FHSIS morbidity workbook(s) in the sidebar to begin. You can upload separate yearly files, a single combined file, "
            "or a record-level file with weather columns.")
    st.markdown("**Menus:** " + " | ".join(NAMES))
    st.stop()

with st.sidebar:
    st.caption(source_note)

bundle = S.load_data(tuple(b for b, _ in payload), tuple(n for _, n in payload))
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

# ------------------------------------------------------------------ menu bar (top of the sidebar)
def nav_label(name: str) -> str:
    text = f"{NAMES.index(name) + 1}.  {name}"
    return text + "  (needs monthly data)" if period_mode and name in NEEDS_MONTHS else text


with nav_box:
    page = st.radio("Go to menu", NAMES, key="nav", format_func=nav_label, label_visibility="collapsed")
    if period_mode:
        st.caption("Menus marked 'needs monthly data' open with an explanation: this file has no month for each case.")

# ------------------------------------------------------------------ sidebar: filters and formula settings
with st.sidebar:
    st.header("Filters")
    years = sorted(df_all["Year"].unique().tolist())
    sel_years = st.multiselect("Years", years, default=years)
    sel_ages = st.multiselect("Age groups", AGE_ORDER, default=[])
    sel_sex = st.multiselect("Sex", ["Male", "Female"], default=[])
    st.caption("Empty age/sex selection = all.")
    with st.expander("Formula settings", expanded=False):
        pareto = st.slider("Major diseases: cumulative share (Pareto)", 50, 95, int(C.PARETO_DEFAULT * 100), 5, format="%d%%") / 100
        if period_mode:
            min_months, alert_pct = 0, C.ALERT_PCT_DEFAULT
            st.caption("Minimum months and the monitoring limit are not used: this file has no months.")
        else:
            min_months = st.slider("Minimum months with cases", 3, 24, C.MIN_MONTHS_DEFAULT)
            alert_pct = st.slider("Monitoring limit (% above own average)", 5, 100, C.ALERT_PCT_DEFAULT, 5)

df = apply_filters(df_all, sel_years, sel_ages, sel_sex)
ctx_pareto = pareto_table(df, pareto, min_months)
ctx = AppContext(bundle=bundle, df_all=df_all, df=df, pareto=ctx_pareto, major=major_diseases(ctx_pareto),
                 params={"pareto": pareto, "min_months": min_months, "alert_pct": alert_pct},
                 weather=weather, population=population, ext_cols=ext_cols)

# ------------------------------------------------------------------ page header: where am I
idx = NAMES.index(page)
st.markdown(f'<div class="crumb"><span class="crumb-step">Menu {idx + 1} of {len(NAMES)}</span>'
            f'<span class="crumb-name">{page}</span><span class="crumb-info">{MENU_INFO.get(page, "")}</span></div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ router
dict(MENUS)[page].render(ctx)

# ------------------------------------------------------------------ previous / next
st.markdown('<div class="nav-foot-line"></div>', unsafe_allow_html=True)
left, right = st.columns(2)
if idx > 0:
    left.button(f"\u2190  Previous: {NAMES[idx - 1]}", key="nav_prev", on_click=go_to, args=(NAMES[idx - 1],))
if idx < len(NAMES) - 1:
    right.button(f"Next: {NAMES[idx + 1]}  \u2192", key="nav_next", on_click=go_to, args=(NAMES[idx + 1],))
