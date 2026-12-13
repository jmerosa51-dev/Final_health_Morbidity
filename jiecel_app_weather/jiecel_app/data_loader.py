"""Loads the FHSIS workbooks and returns ONE analysis-ready table.

Key rule (fixes the 3x counting error): only MONTHLY sheets are analysed.
Quarterly and Annual sheets are kept only to cross-check (validate) the monthly totals.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from io import BytesIO
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from fhisis_cleaning import AGE_ORDER, build_dataset
from period_loader import load_period_records

MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]

PLACEHOLDER_DISEASES = {
    "", "TOTAL", "TOTAL MORBIDITY CASES", "PREPARED BY:", "APPROVED BY:",
    "SECTION A.1 MORBIDITY", "OTHER DISEASES", "PHN", "MHO",
}


@dataclass
class DataBundle:
    monthly: pd.DataFrame                      # analysis table (monthly rows only, reported months only)
    recon: pd.DataFrame                        # monthly vs quarterly vs annual check per year
    quality_log: pd.DataFrame                  # every cleaning issue found
    sheet_summary: pd.DataFrame
    coverage: pd.DataFrame                     # Year x Month -> cases (NaN = not reported)
    notes: List[str] = field(default_factory=list)
    # ---- only used when the file has one total per reporting period and no months ----------------
    granularity: str = "monthly"               # "monthly" or "period"
    period_weather: Optional[pd.DataFrame] = None   # one row per period: cases + weather (compare only)
    period_check: Optional[pd.DataFrame] = None     # records in file vs the workbook's control totals
    weather_notes: List[str] = field(default_factory=list)


def _drop_placeholders(df: pd.DataFrame) -> pd.DataFrame:
    d = df["Disease"].astype(str).str.strip().str.upper()
    keep = ~d.isin(PLACEHOLDER_DISEASES) & (d.str.len() > 1)
    keep &= ~d.str.match(r"^[A-Z]$")
    keep &= ~d.str.contains(r"\bBUNGCAD\b|\bMACALAGAY\b", regex=True)
    return df[keep].copy()


def _year_from_name(name: str) -> Optional[int]:
    """Year in the file name, only if there is exactly one (a name like 'Morbidity 2024-2026' is multi-year)."""
    yrs = set(re.findall(r"(?<!\d)(20\d{2})(?!\d)", name))
    return int(next(iter(yrs))) if len(yrs) == 1 else None


def _read_flat_table(fb: bytes, name: str):
    """Fallback for a plain table (one row per record) with columns like Year, Month, Disease, Age, Sex, Cases."""
    try:
        sheets = pd.read_excel(BytesIO(fb), sheet_name=None) if not name.lower().endswith(".csv") else {"csv": pd.read_csv(BytesIO(fb))}
    except Exception:
        return None
    for sh, t in sheets.items():
        low = {c: str(c).strip().lower() for c in t.columns}
        pick = lambda *keys: next((c for c, l in low.items() if any(k in l for k in keys)), None)
        c_dis, c_age, c_sex, c_cas = pick("disease", "diagnosis"), pick("age"), pick("sex", "gender"), pick("cases", "count", "total")
        c_yr, c_mo = pick("year"), pick("month")
        if c_dis and c_age and c_sex and c_cas and c_yr and c_mo:
            f = pd.DataFrame({"Disease": t[c_dis].astype(str).str.strip().str.upper(), "Age Group": t[c_age].astype(str).str.strip(),
                              "Sex": t[c_sex].astype(str).str.strip().str.title().replace({"M": "Male", "F": "Female"}),
                              "Cases": pd.to_numeric(t[c_cas], errors="coerce").fillna(0).astype(int),
                              "Year": pd.to_numeric(t[c_yr], errors="coerce")})
            mo = t[c_mo]
            f["Period Order"] = mo.map(lambda v: int(v) if str(v).strip().isdigit() else
                                       next((i + 1 for i, m in enumerate(MONTH_NAMES) if m.lower().startswith(str(v).strip().lower()[:3])), 0))
            f = f.dropna(subset=["Year"]); f["Year"] = f["Year"].astype(int)
            f = f[f["Period Order"].between(1, 12)]
            f["Period Type"] = "Monthly"; f["Sheet Year"] = f["Year"]; f["Reported Year"] = f["Year"]
            f["Period"] = f["Period Order"].map(lambda i: MONTH_NAMES[i - 1])
            return f
    return None


def load_workbooks(file_bytes: tuple, names: tuple) -> DataBundle:
    """Accepts any mix of: one workbook per year, one workbook holding several years, or a flat table."""
    frames, logs, sheets, notes = [], [], [], []
    period_hits = []
    for fb, name in zip(file_bytes, names):
        ph = load_period_records(fb, name)          # record-level file without months (e.g. with weather columns)
        if ph is not None:
            period_hits.append((name, ph)); continue
        yr = _year_from_name(name)
        res = build_dataset(BytesIO(fb), expected_year=yr)
        df = _drop_placeholders(res.long_df) if not res.long_df.empty else res.long_df
        if df is None or df.empty:
            flat = _read_flat_table(fb, name)
            if flat is not None and not flat.empty:
                df = _drop_placeholders(flat); notes.append(f"{name}: read as a flat table (one row per record).")
            else:
                notes.append(f"{name}: no morbidity records detected. Expected FHSIS sheets (JANUARY ... DECEMBER, quarters, ANNUAL TOTAL) "
                             "or a table with Year, Month, Disease, Age, Sex and Cases columns.")
                if not res.sheet_summary.empty or not res.quality_log.empty:
                    if not res.quality_log.empty:
                        q = res.quality_log.copy(); q.insert(0, "Source File", name); logs.append(q)
                continue
        df = df.copy()
        df = df[df["Sheet Year"].notna()]
        df["Year"] = df["Sheet Year"].astype(int)
        df["Source File"] = name
        frames.append(df)
        yrs = sorted(df["Year"].unique())
        notes.append(f"{name}: years found {', '.join(map(str, yrs))}.")
        if not res.quality_log.empty:
            q = res.quality_log.copy(); q.insert(0, "Source File", name); logs.append(q)
        if not res.sheet_summary.empty:
            s_ = res.sheet_summary.copy(); s_.insert(0, "Source File", name); sheets.append(s_)

    if period_hits and not frames:
        return _period_bundle(period_hits, notes)
    for name, _ in period_hits:
        notes.append(f"{name}: record-level file without months was NOT used, because monthly workbooks were uploaded too. "
                     "Upload it alone to analyse it by reporting period.")
    if not frames:
        empty = pd.DataFrame()
        return DataBundle(empty, empty, empty, empty, empty, notes or ["No usable data."])

    allr = pd.concat(frames, ignore_index=True)
    allr["Age Group"] = allr["Age Group"].astype(str)
    allr["Period Type"] = allr["Period Type"].astype(str)

    # ---- validation: monthly vs quarterly vs annual -------------------------------------
    piv = (allr.groupby(["Year", "Period Type"])["Cases"].sum().unstack(fill_value=0)
           .reindex(columns=["Monthly", "Quarterly", "Annual"], fill_value=0))
    recon = piv.reset_index()
    recon["Monthly = Annual?"] = np.where(recon["Annual"] == 0, "No annual sheet",
                                          np.where(recon["Monthly"] == recon["Annual"], "Match", "Mismatch"))
    recon["Monthly = Quarterly?"] = np.where(recon["Quarterly"] == 0, "No quarterly sheets",
                                             np.where(recon["Monthly"] == recon["Quarterly"], "Match", "Mismatch"))
    recon["Dashboard would show if all period types were mixed"] = recon["Monthly"] + recon["Quarterly"] + recon["Annual"]

    # ---- analysis table: monthly only ----------------------------------------------------
    m = allr[allr["Period Type"] == "Monthly"].copy()
    before = len(m)
    m = m.drop_duplicates(subset=["Year", "Period Order", "Disease", "Age Group", "Sex"], keep="last")
    if len(m) < before:
        notes.append(f"{before - len(m):,} duplicate monthly rows (same year, month, disease, age, sex) were removed. "
                     "Check that the same year was not uploaded twice.")
    m = m.rename(columns={"Period Order": "Month"})
    m["Month"] = m["Month"].astype(int)

    # months not yet reported (blank future sheets) are dropped so they are not read as 'zero cases'
    tot = m.groupby(["Year", "Month"])["Cases"].sum().reset_index()
    rep = tot[tot["Cases"] > 0]
    if rep.empty:
        return DataBundle(pd.DataFrame(), recon, pd.concat(logs) if logs else pd.DataFrame(),
                          pd.concat(sheets) if sheets else pd.DataFrame(), pd.DataFrame(), notes + ["All monthly sheets are empty."])
    last = (rep["Year"] * 100 + rep["Month"]).max()
    first = (rep["Year"] * 100 + rep["Month"]).min()
    key = m["Year"] * 100 + m["Month"]
    dropped = m[(key > last) | (key < first)]
    if len(dropped):
        notes.append(f"Months after the last reported month (and before the first) were excluded: "
                     f"{dropped.groupby(['Year', 'Month']).ngroups} blank month sheet(s).")
    m = m[(key <= last) & (key >= first)].copy()
    m["Date"] = pd.to_datetime(dict(year=m["Year"], month=m["Month"], day=1))
    m["Month Name"] = m["Month"].map(lambda i: MONTH_NAMES[i - 1])
    m["Age Group"] = pd.Categorical(m["Age Group"], categories=AGE_ORDER, ordered=True)
    m = m.sort_values(["Date", "Disease"]).reset_index(drop=True)

    cov = (m.groupby(["Year", "Month"])["Cases"].sum().unstack())
    cov = cov.reindex(columns=range(1, 13))
    cov.columns = [MONTH_NAMES[i - 1][:3] for i in cov.columns]

    return DataBundle(
        monthly=m, recon=recon,
        quality_log=pd.concat(logs, ignore_index=True) if logs else pd.DataFrame(),
        sheet_summary=pd.concat(sheets, ignore_index=True) if sheets else pd.DataFrame(),
        coverage=cov, notes=notes)


def _period_bundle(hits, notes) -> DataBundle:
    """Combine one or more record-level files (analysed by reporting period)."""
    tab = pd.concat([h["table"] for _, h in hits], ignore_index=True)
    key = ["Year", "Reporting Period", "Period", "Period Order", "Disease", "Age Group", "Sex"]
    tab["Age Group"] = tab["Age Group"].astype(str)
    tab = tab.groupby(key, as_index=False)["Cases"].sum()
    tab["Age Group"] = pd.Categorical(tab["Age Group"], categories=AGE_ORDER, ordered=True)
    tab = tab.sort_values(["Period Order", "Disease"]).reset_index(drop=True)
    wx = pd.concat([h["weather"] for _, h in hits], ignore_index=True).drop_duplicates("Period", keep="last").sort_values("Period Order")
    wx["Cases"] = wx["Period"].map(tab.groupby("Period")["Cases"].sum())
    chk = pd.concat([h["check"] for _, h in hits], ignore_index=True).drop_duplicates("Period", keep="last")
    logs = [h["log"].assign(**{"Source File": n}) for n, h in hits if not h["log"].empty]
    notes = notes + [x for _, h in hits for x in h["notes"]]
    return DataBundle(monthly=tab, recon=pd.DataFrame(),
                      quality_log=pd.concat(logs, ignore_index=True) if logs else pd.DataFrame(),
                      sheet_summary=pd.DataFrame([h["sheet_row"] for _, h in hits]), coverage=pd.DataFrame(), notes=notes,
                      granularity="period", period_weather=wx.reset_index(drop=True), period_check=chk.reset_index(drop=True),
                      weather_notes=[x for _, h in hits for x in h["weather_notes"]])


def months_reported(df: pd.DataFrame) -> pd.DataFrame:
    """Number of reported months per year (used to compare years fairly)."""
    g = df.groupby("Year")["Month"].nunique().rename("Months reported").reset_index()
    return g


def apply_filters(df: pd.DataFrame, years=None, ages=None, sexes=None) -> pd.DataFrame:
    out = df
    if years: out = out[out["Year"].isin(years)]
    if ages: out = out[out["Age Group"].astype(str).isin(ages)]
    if sexes: out = out[out["Sex"].isin(sexes)]
    return out
