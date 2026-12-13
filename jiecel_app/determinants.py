"""Determinant identification by scoring (Chapter 3, Table 7).

Three measures are computed for each candidate attribute against the number of cases:
  A  eta-squared (correlation ratio; r-squared for numeric weather variables)
  B  mutual information with the binned case count
  C  permutation importance in a Random Forest (drop in accuracy when the attribute is shuffled)
Each is rescaled to 0-1 across the candidates, then
  Composite = 0.30 A + 0.30 B + 0.40 C
An attribute is selected if Composite >= 0.50 (the best two are always kept).
Disease is a control variable that is always in the model, so it is shown but not ranked.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mutual_info_score
from sklearn.model_selection import train_test_split

import config as C
from fhisis_cleaning import AGE_ORDER

BASE_CANDIDATES = ["Age Group", "Sex", "Month", "Year"]
LABELS = {"Month": "Month (season)", "Year": "Year", "Age Group": "Age group", "Sex": "Sex"}


def build_record_table(df: pd.DataFrame, extra_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """Record level table with explicit zeros: every observed disease x age x sex combination in every reported month."""
    tcols = ["Year", "Month"] if "Month" in df.columns else ["Period"]      # record-level file: one period instead of months
    months = df[tcols].drop_duplicates()
    combos = df[["Disease", "Age Group", "Sex"]].drop_duplicates()
    combos["Age Group"] = combos["Age Group"].astype(str)
    grid = combos.merge(months, how="cross")
    d = df[["Disease", "Age Group", "Sex"] + tcols + ["Cases"]].copy()
    d["Age Group"] = d["Age Group"].astype(str)
    d = d.groupby(["Disease", "Age Group", "Sex"] + tcols, as_index=False)["Cases"].sum()
    out = grid.merge(d, on=["Disease", "Age Group", "Sex"] + tcols, how="left")
    out["Cases"] = out["Cases"].fillna(0)
    if extra_cols:
        ext = df[tcols + extra_cols].drop_duplicates(tcols)
        out = out.merge(ext, on=tcols, how="left")
    return out


def _eta2(x: pd.Series, y: np.ndarray) -> float:
    if x.dtype.kind in "fi" and x.nunique() > 12:                       # numeric (weather): r-squared
        xv = x.fillna(x.median()).values.astype(float)
        if np.std(xv) == 0 or np.std(y) == 0: return 0.0
        return float(np.corrcoef(xv, y)[0, 1] ** 2)
    g = pd.Series(y).groupby(x.astype(str).values)
    ssb = float(sum(len(v) * (v.mean() - y.mean()) ** 2 for _, v in g))
    sst = float(((y - y.mean()) ** 2).sum())
    return ssb / sst if sst > 0 else 0.0


def _mi(x: pd.Series, ybin: np.ndarray) -> float:
    if x.dtype.kind in "fi" and x.nunique() > 12:
        xv = pd.qcut(x.fillna(x.median()), 5, duplicates="drop").astype(str)
    else:
        xv = x.astype(str)
    return float(mutual_info_score(xv, ybin))


def _encode(frame: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    X = pd.DataFrame(index=frame.index)
    for c in cols:
        s = frame[c]
        if c == "Age Group":
            X[c] = s.astype(str).map({a: i for i, a in enumerate(AGE_ORDER)}).fillna(-1)
        elif s.dtype.kind in "fi":
            X[c] = s.fillna(s.median())
        else:
            X[c] = s.astype("category").cat.codes
    return X


def score_determinants(rec: pd.DataFrame, external: Optional[List[str]] = None,
                       sample_n: int = 40000, seed: int = 0) -> Dict:
    """rec = build_record_table output (with external columns joined)."""
    external = external or []
    base = [c for c in BASE_CANDIDATES if c in rec.columns and (c != "Year" or "Month" in rec.columns)]   # no months: Year is the period itself, not scored
    cands = [c for c in base if rec[c].nunique() > 1] + [c for c in external if c in rec and rec[c].nunique() > 1]
    dropped = [c for c in base if c not in cands]
    if len(rec) > sample_n:
        rec = rec.sample(sample_n, random_state=seed)
    rec = rec.reset_index(drop=True)
    y = rec["Cases"].values.astype(float)
    ybin = pd.cut(y, [-1, 0, 1, 3, 10, np.inf], labels=False)

    feats = ["Disease"] + cands
    X = _encode(rec, feats)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)
    rf = RandomForestRegressor(n_estimators=60, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=seed).fit(Xtr, ytr)
    pi = permutation_importance(rf, Xte, yte, n_repeats=3, random_state=seed, scoring="neg_mean_squared_error", n_jobs=-1)
    perm = pd.Series(pi.importances_mean, index=feats).clip(lower=0)

    rows = []
    for c in feats:
        rows.append({"Attribute": c, "A_eta2": _eta2(rec[c], y), "B_mutual_info": _mi(rec[c], ybin), "C_perm_importance": float(perm[c])})
    raw = pd.DataFrame(rows).set_index("Attribute")

    det = raw.drop(index="Disease")
    sc = (det - det.min()) / (det.max() - det.min()).replace(0, np.nan)
    sc = sc.fillna(0.0)
    w = C.WEIGHTS
    sc["Composite"] = w["A_eta2"] * sc["A_eta2"] + w["B_mutual_info"] * sc["B_mutual_info"] + w["C_perm_importance"] * sc["C_perm_importance"]
    sc["Composite (equal weights)"] = sc[["A_eta2", "B_mutual_info", "C_perm_importance"]].mean(axis=1)
    sc = sc.sort_values("Composite", ascending=False)
    sel = sc["Composite"] >= C.SELECT_CUTOFF
    if sel.sum() < C.MIN_SELECTED:
        sel.iloc[:C.MIN_SELECTED] = True
    sc["Selected"] = sel
    sc["Rank"] = range(1, len(sc) + 1)
    sc["Rank (equal weights)"] = sc["Composite (equal weights)"].rank(ascending=False, method="min").astype(int)
    return {"scores": sc, "raw": raw, "selected": sc.index[sc["Selected"]].tolist(), "dropped_no_variation": dropped,
            "n_rows": len(rec), "rf_r2_test": float(rf.score(Xte, yte))}


def association_with_disease(df: pd.DataFrame) -> pd.DataFrame:
    """Extra evidence: does the DISEASE MIX change with each attribute? (chi-square + Cramer's V)."""
    from relationships import chi_square, strength_label
    rows = []
    for col in ["Age Group", "Sex", "Month", "Year"]:
        if col not in df.columns or df[col].nunique() < 2: continue
        if col == "Year" and "Month" not in df.columns: continue          # record-level file: periods differ in length
        t = df.groupby(["Disease", col], observed=True)["Cases"].sum().unstack(fill_value=0)
        r = chi_square(t)
        rows.append({"Attribute": col, "Cramer's V": round(r["v"], 3), "Strength": strength_label(r["v"]),
                     "chi-square": round(r["chi2"], 1), "df": r["dof"], "p-value": r["p"]})
    return pd.DataFrame(rows).sort_values("Cramer's V", ascending=False).reset_index(drop=True)
