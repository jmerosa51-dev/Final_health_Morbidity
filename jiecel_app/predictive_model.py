"""PREDICTIVE model: predicts the number of cases for given determinant values
(disease, age group, sex, month, ...). This is different from forecasting, which extends a time series.

Models: Random Forest (primary) and Histogram Gradient Boosting, compared with two baselines
(seasonal naive and historical mean). The test set is the latest year (time-based split, no leakage)."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

import config as C
from determinants import build_record_table
from fhisis_cleaning import AGE_ORDER

KEYS = ["Disease", "Age Group", "Sex"]


def metrics(actual, pred) -> Dict[str, float]:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    if len(a) == 0: return {"MAE": np.nan, "RMSE": np.nan, "WAPE (%)": np.nan, "Bias": np.nan}
    err = p - a
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "WAPE (%)": float(np.abs(err).sum() / max(a.sum(), 1e-9) * 100), "Bias": float(err.mean())}


class Encoder:
    """Turns the determinant columns into numbers (fixed categories so new rows encode identically)."""
    def __init__(self, diseases: List[str]):
        self.dis = {d: i for i, d in enumerate(sorted(diseases))}
        self.age = {a: i for i, a in enumerate(AGE_ORDER)}
        self.sex = {"Male": 0, "Female": 1}

    def transform(self, frame: pd.DataFrame, features: List[str]) -> pd.DataFrame:
        X = pd.DataFrame(index=frame.index)
        for f in features:
            if f == "Disease": X[f] = frame[f].map(self.dis).fillna(-1)
            elif f == "Age Group": X[f] = frame[f].astype(str).map(self.age).fillna(-1)
            elif f == "Sex": X[f] = frame[f].map(self.sex).fillna(-1)
            else: X[f] = pd.to_numeric(frame[f], errors="coerce")
        return X


def _split(rec: pd.DataFrame):
    months = rec[["Year", "Month"]].drop_duplicates().sort_values(["Year", "Month"]).reset_index(drop=True)
    last_year = int(months["Year"].max())
    test_m = months[months["Year"] == last_year]
    train_m = months[months["Year"] < last_year]
    rule = f"Train: all months before {last_year}. Test: {len(test_m)} reported month(s) of {last_year}."
    if len(train_m) < 12 or len(test_m) < 1:
        k = max(1, int(round(len(months) * 0.25)))
        train_m, test_m = months.iloc[:-k], months.iloc[-k:]
        rule = f"Too few years for a yearly split; the last {k} month(s) are used as the test set."
    return train_m, test_m, rule


def train_and_evaluate(df: pd.DataFrame, features: List[str], extra_cols: Optional[List[str]] = None, seed: int = 0) -> Dict:
    """df: monthly table (optionally with weather/population columns listed in extra_cols)."""
    extra_cols = [c for c in (extra_cols or []) if c in df.columns]
    rec = build_record_table(df, extra_cols)
    train_m, test_m, rule = _split(rec)
    key = lambda m: set(zip(m["Year"], m["Month"]))
    tr_keys, te_keys = key(train_m), key(test_m)
    ym = list(zip(rec["Year"], rec["Month"]))
    is_tr = np.array([k in tr_keys for k in ym]); is_te = np.array([k in te_keys for k in ym])
    train, test = rec[is_tr].copy(), rec[is_te].copy()

    # only combinations that ever had a case in training can have cases in the test months
    active = train.groupby(KEYS)["Cases"].sum()
    active = active[active > 0].index
    train = train.set_index(KEYS).loc[active].reset_index() if len(active) else train
    test_act = test.set_index(KEYS)
    in_active = test_act.index.isin(active)
    test_pred_rows = test_act[in_active].reset_index()

    feats = [f for f in features if f in rec.columns]
    for need in ("Disease",):
        if need not in feats: feats = [need] + feats
    enc = Encoder(rec["Disease"].unique().tolist())
    Xtr, Xte = enc.transform(train, feats), enc.transform(test_pred_rows, feats)
    ytr = train["Cases"].values

    models = {
        "Random Forest": RandomForestRegressor(n_estimators=150, max_depth=14, min_samples_leaf=3, n_jobs=-1, random_state=seed),
        "Gradient Boosting": HistGradientBoostingRegressor(loss="poisson", max_iter=200, learning_rate=0.08, max_depth=8, random_state=seed),
    }
    preds = {}
    for name, m in models.items():
        m.fit(Xtr.fillna(-1), ytr)
        p = np.zeros(len(test))
        p[in_active] = np.maximum(m.predict(Xte.fillna(-1)), 0)
        preds[name] = p

    # baselines
    combo_mean = train.groupby(KEYS)["Cases"].mean()
    tkeys = pd.MultiIndex.from_frame(test[KEYS])
    preds["Historical mean (baseline)"] = combo_mean.reindex(tkeys).fillna(0).values
    lag = rec.set_index(KEYS + ["Year", "Month"])["Cases"]
    lag_idx = pd.MultiIndex.from_arrays([test["Disease"], test["Age Group"], test["Sex"], test["Year"] - 1, test["Month"]])
    sn = lag.reindex(lag_idx).values
    sn = np.where(np.isnan(sn), preds["Historical mean (baseline)"], sn)
    preds["Seasonal naive (baseline)"] = sn

    test = test.reset_index(drop=True)
    rows = []
    for name, p in preds.items():
        t = test.assign(Pred=p)
        lv = {"Record level (disease x age x sex x month)": t,
              "Disease-month (summed over age and sex)": t.groupby(["Disease", "Year", "Month"], as_index=False)[["Cases", "Pred"]].sum(),
              "Monthly total (all diseases)": t.groupby(["Year", "Month"], as_index=False)[["Cases", "Pred"]].sum()}
        for lvl, d in lv.items():
            rows.append({"Model": name, "Level": lvl, **metrics(d["Cases"], d["Pred"])})
    mt = pd.DataFrame(rows)

    best_name = (mt[mt["Level"].str.startswith("Disease-month") & mt["Model"].isin(["Random Forest", "Gradient Boosting"])]
                 .sort_values("WAPE (%)").iloc[0]["Model"])
    importances = pd.Series(models["Random Forest"].feature_importances_, index=feats).sort_values(ascending=False)
    test_out = test.copy()
    for n, p in preds.items(): test_out[n] = p
    return {"metrics": mt, "best": best_name, "models": models, "encoder": enc, "features": feats, "test": test_out,
            "importance": importances, "split_rule": rule, "train_months": len(train_m), "test_months": len(test_m),
            "train_rows": len(train), "rec_cols": list(rec.columns), "ext_defaults": {c: float(rec[c].median()) for c in extra_cols}}


def verdict(res: Dict) -> Dict:
    """Checks the acceptance criteria of Chapter 3, Table 11 on the test months."""
    mt = res["metrics"]
    lvl = "Disease-month (summed over age and sex)"
    sub = mt[mt["Level"] == lvl].set_index("Model")
    best = res["best"]
    base_name = sub.loc[["Seasonal naive (baseline)", "Historical mean (baseline)"], "MAE"].idxmin()
    tot = mt[(mt["Level"] == "Monthly total (all diseases)")].set_index("Model")
    return {"best": best, "best_mae": float(sub.loc[best, "MAE"]), "best_wape": float(sub.loc[best, "WAPE (%)"]),
            "base": base_name, "base_mae": float(sub.loc[base_name, "MAE"]),
            "beats_baseline": bool(sub.loc[best, "MAE"] < sub.loc[base_name, "MAE"] and sub.loc[best, "RMSE"] < sub.loc[base_name, "RMSE"]),
            "wape_ok": bool(sub.loc[best, "WAPE (%)"] <= C.WAPE_ACCEPT),
            "total_wape": float(tot.loc[best, "WAPE (%)"]), "total_bias": float(tot.loc[best, "Bias"]),
            "test_months": res["test_months"]}


def what_if(res: Dict, disease: str, age: str, sex: str, month: int, year: int, ext: Optional[Dict] = None) -> Dict:
    """Prediction for ONE chosen situation, with a spread across the trees of the forest (10th-90th percentile)."""
    row = {"Disease": disease, "Age Group": age, "Sex": sex, "Month": month, "Year": year}
    row.update(res.get("ext_defaults", {})); row.update(ext or {})
    X = res["encoder"].transform(pd.DataFrame([row]), res["features"]).fillna(-1)
    rf = res["models"]["Random Forest"]
    per_tree = np.array([t.predict(X.values)[0] for t in rf.estimators_])
    gb = float(max(res["models"]["Gradient Boosting"].predict(X)[0], 0))
    return {"Random Forest": float(per_tree.mean()), "p10": float(np.percentile(per_tree, 10)),
            "p90": float(np.percentile(per_tree, 90)), "Gradient Boosting": gb}
