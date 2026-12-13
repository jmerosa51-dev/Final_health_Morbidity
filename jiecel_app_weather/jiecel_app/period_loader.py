"""Reads a RECORD-LEVEL workbook: one row per case, with Year and Reporting Period but NO month.
Optional weather columns (one value per reporting period) are kept in a separate small table.

Example layout (header row is found automatically):
  Record ID | Year | Reporting Period | Municipality | Disease | Age Group | Sex | ... | Total Rainfall (mm) | ... | Weather Source
Optional sheets: 'Year Summary' (control totals) and 'Weather' (notes about the weather sources).
"""
from __future__ import annotations

import re
from io import BytesIO
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config as C
from fhisis_cleaning import AGE_ORDER, resolve_sheet

REQUIRED = ("disease", "age group", "sex", "year")


def normalise_age(label) -> str:
    """'29 days- 11 mos' -> '29 days-11 mos' ;  '≥ 70 y/o' -> '70 y/o and above'."""
    s = re.sub(r"\s+", " ", str(label).strip())
    if s.startswith("≥") or s.lower().startswith(">=") or "and above" in s.lower() or "and over" in s.lower():
        n = re.search(r"\d+", s)
        if n and int(n.group()) == 70: return "70 y/o and above"
    s = re.sub(r"\s*-\s*", "-", s)
    s = re.sub(r"(\d)\s*y/o", r"\1 y/o", s)
    s = re.sub(r"(days)\s*-", r"\1-", s)
    low = {a.lower().replace(" ", ""): a for a in AGE_ORDER}
    return low.get(s.lower().replace(" ", ""), s)


def _find_header(raw: pd.DataFrame, max_scan: int = 40) -> Optional[int]:
    for i in range(min(max_scan, len(raw))):
        cells = [str(c).strip().lower() for c in raw.iloc[i].tolist() if pd.notna(c)]
        if all(any(c == k for c in cells) for k in REQUIRED) and not any(c in ("month", "period order") for c in cells):
            return i
    return None


def _read_sheets(fb: bytes, name: str) -> Dict[str, pd.DataFrame]:
    if name.lower().endswith(".csv"):
        return {"csv": pd.read_csv(BytesIO(fb), header=None)}
    return pd.read_excel(BytesIO(fb), sheet_name=None, header=None)


def load_period_records(fb: bytes, name: str):
    """Returns None if the file is not a record-level period file, otherwise a dict with:
    table, weather, check, notes, log, sheets, weather_notes."""
    try:
        sheets = _read_sheets(fb, name)
    except Exception:
        return None
    found = None
    for sh, raw in sheets.items():
        if resolve_sheet(sh)[0] is not None: continue            # a normal FHSIS month/quarter/annual sheet
        h = _find_header(raw)
        if h is not None: found = (sh, raw, h); break
    if found is None: return None
    sh, raw, h = found
    t = raw.iloc[h + 1:].copy(); t.columns = [str(c).strip() if pd.notna(c) else f"_c{j}" for j, c in enumerate(raw.iloc[h])]
    t = t.loc[:, ~t.columns.str.startswith("_c")].dropna(how="all")
    col = {c.lower(): c for c in t.columns}
    notes, log = [], []

    d = pd.DataFrame({"Year": pd.to_numeric(t[col["year"]], errors="coerce"),
                      "Disease": t[col["disease"]].astype(str).str.strip().str.upper(),
                      "Age Group": t[col["age group"]].map(normalise_age),
                      "Sex": t[col["sex"]].astype(str).str.strip().str.title().replace({"M": "Male", "F": "Female"})})
    rp = col.get("reporting period")
    d["Reporting Period"] = t[rp].astype(str).str.strip().values if rp else "Full year"
    cases = next((col[k] for k in ("cases", "case count", "count") if k in col), None)
    d["Cases"] = pd.to_numeric(t[cases], errors="coerce").fillna(0).astype(int).values if cases else 1
    for w in C.PERIOD_WEATHER_NUMERIC:
        if w in t.columns: d[w] = pd.to_numeric(t[w], errors="coerce").values
    if C.PERIOD_WEATHER_SOURCE in t.columns: d[C.PERIOD_WEATHER_SOURCE] = t[C.PERIOD_WEATHER_SOURCE].astype(str).str.strip().replace({"nan": np.nan}).values
    rid = col.get("record id")
    if rid: d["Record ID"] = t[rid].astype(str).values

    n0 = len(d)
    bad = d["Year"].isna() | d["Disease"].isin(["", "NAN", "TOTAL"]) | ~d["Sex"].isin(["Male", "Female"])
    if bad.sum():
        log.append({"Sheet": sh, "Row": "", "Issue Type": "ROWS DROPPED", "Detail": f"{int(bad.sum())} row(s) without a valid year, disease or sex were removed.", "Severity": "Medium"})
        d = d[~bad]
    d["Year"] = d["Year"].astype(int)
    if rid:
        dup = d.duplicated("Record ID", keep="first")
        if dup.sum():
            log.append({"Sheet": sh, "Row": "", "Issue Type": "DUPLICATE RECORD ID", "Detail": f"{int(dup.sum())} duplicate record(s) removed.", "Severity": "Medium"}); d = d[~dup]
    unknown = sorted(set(d["Age Group"]) - set(AGE_ORDER))
    if unknown:
        log.append({"Sheet": sh, "Row": "", "Issue Type": "UNKNOWN AGE GROUP", "Detail": "Not recognised: " + ", ".join(unknown), "Severity": "High"})
    d["Period"] = d["Year"].astype(str) + " (" + d["Reporting Period"] + ")"
    d["Period Order"] = d["Year"] * 100 + d.groupby("Year")["Reporting Period"].transform(lambda s: pd.factorize(s)[0])

    # ---- weather table: one row per period -------------------------------------------------------------
    wcols = [c for c in C.PERIOD_WEATHER_NUMERIC + [C.PERIOD_WEATHER_SOURCE] if c in d.columns]
    per = d.groupby(["Period Order", "Period", "Year", "Reporting Period"], sort=True)
    weather = per.size().rename("Cases").reset_index()
    weather["Cases"] = per["Cases"].sum().values
    for c in wcols:
        first = per[c].agg(lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan).values
        weather[c] = first
        nun = per[c].agg(lambda s: s.dropna().nunique()).values
        if (nun > 1).any():
            notes.append(f"{c} has more than one value inside a period; the first value was used.")
    if C.PERIOD_WEATHER_SOURCE not in weather.columns: weather[C.PERIOD_WEATHER_SOURCE] = np.nan

    # ---- control totals (Year Summary) -------------------------------------------------------------------
    check = weather[["Period", "Year", "Reporting Period"]].copy()
    check["Records in file"] = per["Cases"].sum().values
    check["Diseases"] = per["Disease"].nunique().values
    ys = next((raw_ for n_, raw_ in sheets.items() if n_.strip().lower() == "year summary"), None)
    if ys is not None:
        hh = next((i for i in range(min(10, len(ys))) if "year" in [str(c).strip().lower() for c in ys.iloc[i]]), None)
        if hh is not None:
            s = ys.iloc[hh + 1:].copy(); s.columns = [str(c).strip() for c in ys.iloc[hh]]
            s = s[pd.to_numeric(s["Year"], errors="coerce").notna()]
            s["Year"] = s["Year"].astype(int)
            ctl = next((c for c in s.columns if "original" in c.lower()), None)
            if ctl:
                check = check.merge(s[["Year", ctl]].rename(columns={ctl: "Control total (Year Summary)"}), on="Year", how="left")
                check["Control total (Year Summary)"] = pd.to_numeric(check["Control total (Year Summary)"], errors="coerce")
                check["Matches control total?"] = np.where(check["Control total (Year Summary)"].isna(), "No control total",
                                                          np.where(check["Records in file"] == check["Control total (Year Summary)"], "Match", "Mismatch"))
    # ---- weather notes written in the workbook -------------------------------------------------------------
    wnotes: List[str] = []
    ws = next((raw_ for n_, raw_ in sheets.items() if n_.strip().lower() == "weather"), None)
    if ws is not None:
        for v in ws.iloc[:, 0].tolist():
            if isinstance(v, str) and (v.lower().startswith(("blank", "sources", "note")) or "different" in v.lower() or "modelled" in v.lower()):
                wnotes.append(v.strip())

    table = (d.groupby(["Year", "Reporting Period", "Period", "Period Order", "Disease", "Age Group", "Sex"], as_index=False, observed=True)["Cases"].sum())
    table["Age Group"] = pd.Categorical(table["Age Group"], categories=AGE_ORDER, ordered=True)
    table = table.sort_values(["Period Order", "Disease"]).reset_index(drop=True)
    notes.append(f"{name}: record-level file with no month column. Analysed by reporting period: "
                 + "; ".join(f"{p} = {int(c):,} cases" for p, c in zip(weather["Period"], weather["Cases"])) + ".")
    return {"table": table, "weather": weather, "check": check, "notes": notes, "log": pd.DataFrame(log),
            "weather_notes": wnotes, "sheet_row": {"Source File": name, "Sheet": sh, "Rows read": n0, "Rows used": int(len(d))}}
