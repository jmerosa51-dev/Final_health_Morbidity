"""Cached wrappers. The heavy computations run once per dataset and are reused by every menu."""
from __future__ import annotations

from typing import List, Optional

import pandas as pd
import streamlit as st

import determinants as DET
import forecasting as FC
import predictive_model as PM
from data_loader import load_workbooks


@st.cache_data(show_spinner="Reading and cleaning the workbooks...")
def load_data(file_bytes: tuple, names: tuple):
    return load_workbooks(file_bytes, names)


@st.cache_data(show_spinner="Scoring determinants (formula)...")
def determinant_scores(df: pd.DataFrame, external: tuple = ()):
    rec = DET.build_record_table(df, list(external))
    return DET.score_determinants(rec, list(external))


@st.cache_data(show_spinner=False)
def association(df: pd.DataFrame):
    return DET.association_with_disease(df)


@st.cache_resource(show_spinner="Training the predictive model...")
def trained_model(df: pd.DataFrame, features: tuple, extra: tuple = ()):
    return PM.train_and_evaluate(df, list(features), list(extra))


@st.cache_data(show_spinner="Fitting forecasting models...")
def forecast(series: pd.Series, horizon: int):
    return FC.compare_models(series, horizon)
