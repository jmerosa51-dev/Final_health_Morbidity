"""Builds SYNTHETIC FHSIS-style workbooks for testing only. The numbers are random and do NOT describe RHU Trento.

Layouts produced
  separate : one workbook per year (2024, 2025, 2026 with blank future month sheets)
  combined : one workbook holding all years, sheets named like 'JANUARY 2024'
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fhisis_cleaning import AGE_GROUPS  # noqa: E402

MONTHS = ["JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER"]
# name: (base, monthly growth %, rainy-season boost, age peak index, female share)
DISEASES = {
    "ACUTE RESPIRATORY INFECTION": (60, 0.0, 0.5, 3, 0.50),
    "HYPERTENSION": (45, 1.5, 0.0, 14, 0.62),
    "DIARRHEA": (30, 0.0, 0.8, 1, 0.48),
    "DENGUE FEVER": (6, 0.0, 2.0, 5, 0.50),
    "SKIN DISEASE": (28, -1.2, 0.0, 4, 0.47),
    "URINARY TRACT INFECTION": (22, 0.3, 0.0, 9, 0.80),
    "INJURIES": (18, 0.0, 0.0, 7, 0.25),
    "PNEUMONIA": (14, 0.0, 0.6, 2, 0.50),
    "DIABETES MELLITUS": (12, 1.0, 0.0, 15, 0.55),
    "ANEMIA": (9, 0.0, 0.0, 8, 0.70),
    "FEVER": (8, 0.0, 0.2, 3, 0.5),
    "TUBERCULOSIS": (4, 0.0, 0.0, 12, 0.35),
}


def _row(rng, base, growth, rain, peak, fshare, t, month):
    season = 1 + rain * (1 if month in (11, 12, 1, 2, 3) else 0) * 0.5
    lam = max(base * (1 + growth / 100 * t) * season, 0.3)
    vals = []
    tm = tf = 0
    for i in range(len(AGE_GROUPS)):
        w = np.exp(-0.5 * ((i - peak) / 2.2) ** 2) + 0.02
        n = rng.poisson(lam * w / 4)
        f = rng.binomial(n, fshare); m = n - f
        vals += [m, f]; tm += m; tf += f
    return vals + [tm, tf, tm + tf], tm + tf


def _sheet(wb, title, year, data):
    ws = wb.create_sheet(title)
    ws["A2"] = "FHSIS Morbidity Report"; ws["A3"] = f"CY {year}"
    hdr = ["DISEASE", "ICD-10"] + [x for g in AGE_GROUPS for x in (f"{g[0]} M", f"{g[0]} F")] + ["TOTAL M", "TOTAL F", "TOTAL"]
    ws.append([]) ; ws.append(hdr)
    start = ws.max_row
    for name, vals in data.items():
        ws.append([name, ""] + vals)
    ws.append(["TOTAL", ""] + list(np.sum([v for v in data.values()], axis=0)) if data else ["TOTAL"])
    ws.append(["PREPARED BY:"])
    return ws


def make_year(year: int, last_month: int = 12, seed: int = 0):
    rng = np.random.default_rng(seed + year)
    wb = Workbook(); wb.remove(wb.active)
    per_month = {}
    for m in range(1, 13):
        t = (year - 2024) * 12 + m
        data = {}
        if m <= last_month:
            for d, (b, g, r, pk, fs) in DISEASES.items():
                data[d], _ = _row(rng, b, g, r, pk, fs, t, m)
        per_month[m] = data
    return wb, per_month


def write_separate(outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for year, last in ((2024, 12), (2025, 12), (2026, 3)):
        wb, pm = make_year(year, last)
        for m in range(1, 13):
            _sheet(wb, MONTHS[m - 1], year, pm[m])
        for q in range(4):
            names = ["1ST QUARTER", "2ND QUARTER", "3RD QUARTER", "4TH QUARTER"]
            agg = {}
            for m in range(3 * q + 1, 3 * q + 4):
                for d, v in pm[m].items(): agg[d] = list(np.array(agg.get(d, 0)) + np.array(v))
            _sheet(wb, names[q], year, agg)
        agg = {}
        for m in range(1, 13):
            for d, v in pm[m].items(): agg[d] = list(np.array(agg.get(d, 0)) + np.array(v))
        _sheet(wb, "ANNUAL TOTAL", year, agg)
        p = outdir / f"Morbidity {year}.xlsx"; wb.save(p); paths.append(p)
    return paths


def write_combined(outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    wb = Workbook(); wb.remove(wb.active)
    for year, last in ((2024, 12), (2025, 12), (2026, 3)):
        _, pm = make_year(year, last)
        for m in range(1, 13):
            _sheet(wb, f"{MONTHS[m - 1]} {year}", year, pm[m])
    p = outdir / "Morbidity combined 2024-2026.xlsx"; wb.save(p)
    return [p]


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic")
    print(write_separate(out / "separate")); print(write_combined(out / "combined"))
