"""Statistical relationships between disease and the demographic variables (age group, sex)."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import config as C
import pandas as pd
from scipy import stats

from fhisis_cleaning import AGE_ORDER

BAND_OF_AGE = {a: ("Children (0-14)" if i <= 5 else "Adults (15-59)" if i <= 14 else "Older adults (60+)")
               for i, a in enumerate(AGE_ORDER)}


def strength_label(v: float) -> str:
    if v is None or np.isnan(v): return "n/a"
    return ("negligible" if v < 0.10 else "weak" if v < 0.20 else "moderate" if v < 0.40
            else "relatively strong" if v < 0.60 else "strong")


def crosstab(df: pd.DataFrame, rows: str, cols: str, row_values: Optional[List[str]] = None) -> pd.DataFrame:
    d = df if row_values is None else df[df[rows].isin(row_values)]
    t = d.groupby([rows, cols], observed=True)["Cases"].sum().unstack(fill_value=0)
    if cols == "Age Group":
        t = t.reindex(columns=[a for a in AGE_ORDER if a in t.columns], fill_value=0)
    return t.loc[t.sum(axis=1) > 0, t.sum(axis=0) > 0]


def chi_square(table: pd.DataFrame) -> Dict:
    """Chi-square test of independence, Cramer's V, adjusted standardized residuals."""
    table = table.fillna(0)
    table = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]      # all-zero rows/columns give zero expected counts
    t = table.values.astype(float)
    if t.shape[0] < 2 or t.shape[1] < 2 or t.sum() == 0:
        return {"chi2": np.nan, "p": np.nan, "dof": 0, "v": np.nan, "resid": None, "low_expected_pct": np.nan, "n": float(t.sum())}
    try:
        chi2, p, dof, exp = stats.chi2_contingency(t, correction=False)
    except ValueError:                       # still a zero expected count: report 'not testable' instead of crashing
        return {"chi2": np.nan, "p": np.nan, "dof": 0, "v": np.nan, "resid": None, "low_expected_pct": np.nan, "n": float(t.sum())}
    n = t.sum()
    v = float(np.sqrt(chi2 / (n * (min(t.shape) - 1))))
    rs, cs = t.sum(axis=1, keepdims=True), t.sum(axis=0, keepdims=True)
    adj = (t - exp) / np.sqrt(exp * (1 - rs / n) * (1 - cs / n))
    return {"chi2": float(chi2), "p": float(p), "dof": int(dof), "v": v, "n": float(n),
            "resid": pd.DataFrame(adj, index=table.index, columns=table.columns),
            "low_expected_pct": float((exp < 5).mean() * 100)}


# ------------------------------------------------------------------ disease x sex
def sex_profile(df: pd.DataFrame, diseases: List[str], alpha: float = 0.05) -> pd.DataFrame:
    """Female share of each disease, tested against the overall female share (z-test, Bonferroni)."""
    tot = df.groupby("Sex")["Cases"].sum()
    overall_f = tot.get("Female", 0) / max(tot.sum(), 1)
    rows = []
    for d in diseases:
        s = df[df["Disease"] == d].groupby("Sex")["Cases"].sum()
        m, f = int(s.get("Male", 0)), int(s.get("Female", 0)); n = m + f
        if n == 0: continue
        share = f / n
        se = np.sqrt(overall_f * (1 - overall_f) / n)
        z = (share - overall_f) / se if se > 0 else 0.0
        p = float(2 * (1 - stats.norm.cdf(abs(z))))
        rows.append({"Disease": d, "Male": m, "Female": f, "Total": n, "Female share (%)": round(share * 100, 1),
                     "z": round(float(z), 2), "p-value": p})
    out = pd.DataFrame(rows)
    if out.empty: return out
    adj_alpha = alpha / len(out)
    gap = (out["Female share (%)"] - overall_f * 100).abs()
    sig = out["p-value"] < adj_alpha
    out["Pattern"] = np.where(~sig, "No clear sex difference",
                     np.where(gap < C.SEX_GAP_PP, "Significant but small difference",
                     np.where(out["z"] > 0, "Female-predominant", "Male-predominant")))
    out["p-value"] = out["p-value"].round(4)
    out["Overall female share (%)"] = round(overall_f * 100, 1)
    return out.sort_values("Total", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ disease x age
def age_profile(df: pd.DataFrame, diseases: List[str]) -> pd.DataFrame:
    rows = []
    for d in diseases:
        a = df[df["Disease"] == d].groupby("Age Group", observed=True)["Cases"].sum().reindex(AGE_ORDER, fill_value=0)
        n = a.sum()
        if n == 0: continue
        bands = a.groupby(a.index.map(BAND_OF_AGE)).sum() / n * 100
        peak = a.idxmax()
        cum = a.cumsum() / n
        median_band = cum[cum >= 0.5].index[0]
        rows.append({"Disease": d, "Total": int(n), "Peak age group": peak,
                     "Share in peak group (%)": round(a.max() / n * 100, 1),
                     "Median age group": median_band,
                     "Children 0-14 (%)": round(bands.get("Children (0-14)", 0), 1),
                     "Adults 15-59 (%)": round(bands.get("Adults (15-59)", 0), 1),
                     "Older 60+ (%)": round(bands.get("Older adults (60+)", 0), 1),
                     "Main age band": bands.idxmax()})
    return pd.DataFrame(rows).sort_values("Total", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


def age_sex_table(df: pd.DataFrame) -> pd.DataFrame:
    t = df.groupby(["Age Group", "Sex"], observed=True)["Cases"].sum().unstack(fill_value=0).reindex(AGE_ORDER, fill_value=0)
    for c in ("Male", "Female"):
        if c not in t: t[c] = 0
    return t[["Male", "Female"]]


def describe_test(name: str, res: Dict) -> str:
    if res.get("dof", 0) == 0 or np.isnan(res.get("v", np.nan)):
        return f"{name}: not enough data to test."
    sig = "statistically significant" if res["p"] < 0.05 else "not statistically significant"
    low = res.get("low_expected_pct", 0)
    note = f" ({low:.0f}% of cells have expected counts below 5; read with caution)" if low > 20 else ""
    return (f"{name}: chi-square = {res['chi2']:,.1f}, df = {res['dof']}, p = {res['p']:.4g}; Cramer's V = {res['v']:.3f} "
            f"({strength_label(res['v'])} association). The relationship is {sig}{note}.")


# ------------------------------------------------------------------ proportional morbidity
def age_share(df: pd.DataFrame) -> pd.DataFrame:
    """Share of ALL cases that falls in each age group (age group cases / all cases x 100)."""
    a = df.groupby("Age Group", observed=True)["Cases"].sum().reindex(AGE_ORDER, fill_value=0)
    out = pd.DataFrame({"Age Group": a.index, "Cases": a.values})
    out["Share of all cases (%)"] = (out["Cases"] / max(out["Cases"].sum(), 1) * 100).round(2)
    return out


def proportional_morbidity(df: pd.DataFrame, diseases: List[str]) -> pd.DataFrame:
    """Proportional morbidity by age group: for each age group, cases of a disease / ALL cases of that age group x 100.
    Rows = diseases, columns = age groups.  The denominator uses every disease, not only the chosen ones."""
    tot = df.groupby("Age Group", observed=True)["Cases"].sum().reindex(AGE_ORDER, fill_value=0)
    d = df[df["Disease"].isin(diseases)].groupby(["Disease", "Age Group"], observed=True)["Cases"].sum().unstack(fill_value=0)
    d = d.reindex(columns=AGE_ORDER, fill_value=0)
    return d.div(tot.replace(0, np.nan), axis=1).mul(100).round(2)
