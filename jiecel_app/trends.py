"""Disease-by-disease trend analysis: Increasing / Declining / Plateau, year interpretation,
like-for-like comparison of the same month across years."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

import config as C
from data_loader import MONTH_NAMES


# ------------------------------------------------------------------ series helpers
def monthly_series(df: pd.DataFrame, disease: Optional[str] = None, year: Optional[int] = None) -> pd.Series:
    """Monthly cases indexed by month start; every reported month is present (0 if no case)."""
    all_dates = pd.DatetimeIndex(sorted(df["Date"].unique()))
    d = df if disease is None else df[df["Disease"] == disease]
    s = d.groupby("Date")["Cases"].sum().reindex(all_dates, fill_value=0).astype(float)
    if year is not None:
        s = s[s.index.year == year]
    return s


# ------------------------------------------------------------------ trend formula
def classify_trend(y, alpha: float = C.ALPHA, band: float = C.PLATEAU_BAND) -> Dict:
    """Mann-Kendall test (Kendall's tau of cases against time) + Theil-Sen slope.

    Increasing : p < alpha and slope > 0 and |slope| >= band % of the mean per month
    Declining  : p < alpha and slope < 0 and |slope| >= band % of the mean per month
    Plateau    : otherwise (no statistically clear or practically meaningful change)
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    out = {"n": n, "slope": np.nan, "rel_slope": np.nan, "tau": np.nan, "p": np.nan, "label": "Insufficient data"}
    if n < C.MIN_POINTS_TREND:
        return out
    if y.sum() == 0:
        out["label"] = "No cases"; return out
    t = np.arange(n)
    slope = float(stats.theilslopes(y, t)[0])
    mean = float(y.mean())
    rel = slope / mean * 100 if mean else 0.0
    if np.ptp(y) == 0:
        tau, p = 0.0, 1.0
    else:
        tau, p = stats.kendalltau(t, y)
        tau, p = float(tau), float(p)
    if p < alpha and abs(rel) >= band:
        label = "Increasing" if slope > 0 else "Declining"
    else:
        label = "Plateau"
    out.update(slope=slope, rel_slope=rel, tau=tau, p=p, label=label)
    return out


def trend_table(df: pd.DataFrame, diseases: List[str], year: Optional[int] = None) -> pd.DataFrame:
    rows = []
    for d in diseases:
        s = monthly_series(df, d, year)
        r = classify_trend(s.values)
        rows.append({"Disease": d, "Months": r["n"], "Total cases": int(s.sum()),
                     "Average per month": round(float(s.mean()), 1) if len(s) else 0.0,
                     "Slope (cases/month)": None if np.isnan(r["slope"]) else round(r["slope"], 2),
                     "Slope (% of mean/month)": None if np.isnan(r["rel_slope"]) else round(r["rel_slope"], 1),
                     "Kendall tau": None if np.isnan(r["tau"]) else round(r["tau"], 2),
                     "p-value": None if np.isnan(r["p"]) else round(r["p"], 4),
                     "Pattern": r["label"]})
    return pd.DataFrame(rows)


def trend_line(s: pd.Series) -> Optional[np.ndarray]:
    """Theil-Sen fitted line for plotting."""
    if len(s) < C.MIN_POINTS_TREND or s.sum() == 0:
        return None
    t = np.arange(len(s))
    slope, intercept, *_ = stats.theilslopes(s.values, t)
    return intercept + slope * t


# ------------------------------------------------------------------ yearly interpretation
def yearly_summary(df: pd.DataFrame, disease: Optional[str] = None) -> pd.DataFrame:
    d = df if disease is None else df[df["Disease"] == disease]
    months = df.groupby("Year")["Month"].nunique().rename("Months reported")
    g = d.groupby("Year")["Cases"].sum().rename("Cases").to_frame().join(months, how="right").fillna(0)
    g["Average per month"] = (g["Cases"] / g["Months reported"]).round(1)
    g["Change in monthly average (%)"] = (g["Average per month"].pct_change() * 100).replace([np.inf, -np.inf], np.nan).round(1)
    return g.reset_index()


def like_for_like(df: pd.DataFrame, disease: Optional[str], y0: int, y1: int) -> Dict:
    """Compare two years using only the months reported in BOTH (fair when a year is incomplete)."""
    m0 = set(df.loc[df["Year"] == y0, "Month"]); m1 = set(df.loc[df["Year"] == y1, "Month"])
    common = sorted(m0 & m1)
    d = df if disease is None else df[df["Disease"] == disease]
    a = d[(d["Year"] == y0) & d["Month"].isin(common)]["Cases"].sum()
    b = d[(d["Year"] == y1) & d["Month"].isin(common)]["Cases"].sum()
    chg = (b - a) / a * 100 if a else np.nan
    return {"months": common, "y0": y0, "y1": y1, "cases0": int(a), "cases1": int(b), "change_pct": chg}


def interpret_disease(df: pd.DataFrame, disease: str) -> List[str]:
    """Plain-language interpretation of one disease, year by year."""
    out = []
    ys = yearly_summary(df, disease)
    years = ys["Year"].tolist()
    for i, r in ys.iterrows():
        y = int(r["Year"])
        sy = monthly_series(df, disease, y)
        txt = (f"{y}: {int(r['Cases']):,} cases over {int(r['Months reported'])} reported month(s) "
               f"({r['Average per month']:.1f} per month).")
        if i > 0:
            prev = int(ys.loc[i - 1, "Year"])
            lfl = like_for_like(df, disease, prev, y)
            if not np.isnan(lfl["change_pct"]):
                ms = "the full year" if len(lfl["months"]) == 12 else "the same months (" + ", ".join(MONTH_NAMES[m - 1][:3] for m in lfl["months"]) + ")"
                txt += f" Compared with {prev} for {ms}: {lfl['change_pct']:+.1f}%."
        if len(sy) and sy.sum() > 0:
            pk = sy.idxmax()
            txt += f" Highest month: {MONTH_NAMES[pk.month - 1]} ({int(sy.max()):,})."
            r2 = classify_trend(sy.values)
            if r2["label"] not in ("Insufficient data",):
                txt += f" Pattern within {y}: {r2['label'].lower()}."
            else:
                txt += f" Pattern within {y}: too few months to judge."
        out.append(txt)
    full = classify_trend(monthly_series(df, disease).values)
    if full["label"] not in ("Insufficient data", "No cases"):
        extra = f"Overall ({years[0]}-{years[-1]}): {full['label'].lower()}"
        if not np.isnan(full["rel_slope"]):
            extra += f" (slope {full['slope']:+.2f} cases per month, {full['rel_slope']:+.1f}% of the monthly mean, p = {full['p']:.3f})."
        out.append(extra)
    return out


# ------------------------------------------------------------------ same month across years
def month_comparison(df: pd.DataFrame, month: int, diseases: Optional[List[str]] = None) -> pd.DataFrame:
    d = df[df["Month"] == month]
    if diseases is not None:
        d = d[d["Disease"].isin(diseases)]
    p = d.pivot_table(index="Disease", columns="Year", values="Cases", aggfunc="sum", fill_value=0)
    p.columns = [str(c) for c in p.columns]
    return p.sort_values(p.columns[-1], ascending=False) if len(p.columns) else p


def month_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar-month profile, corrected for the number of years observed in each month."""
    tot = df.groupby(["Year", "Month"])["Cases"].sum().reset_index()
    g = tot.groupby("Month").agg(Total=("Cases", "sum"), Years=("Year", "nunique")).reset_index()
    g["Average per year"] = (g["Total"] / g["Years"]).round(1)
    g["Month Name"] = g["Month"].map(lambda i: MONTH_NAMES[i - 1])
    return g
