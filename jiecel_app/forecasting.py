"""FORECASTING: extends the chronological monthly series into future months.
(The Predictive Model menu is different: it predicts cases from determinants.)

Models: seasonal naive, linear trend, ARIMA (order chosen by AIC), Prophet (if installed).
All are checked on the last k reported months (hold-out) before forecasting ahead."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config as C

try:
    from statsmodels.tsa.arima.model import ARIMA
    HAS_ARIMA = True
except Exception:
    HAS_ARIMA = False
try:
    from prophet import Prophet
    HAS_PROPHET = True
except Exception:
    HAS_PROPHET = False

Z80 = 1.2816     # 80 % interval


def metrics(actual, pred) -> Dict[str, float]:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    err = p - a
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "WAPE (%)": float(np.abs(err).sum() / max(a.sum(), 1e-9) * 100), "Bias": float(err.mean())}


def _future_index(last: pd.Timestamp, h: int) -> pd.DatetimeIndex:
    return pd.date_range(last + pd.offsets.MonthBegin(1), periods=h, freq="MS")


# ------------------------------------------------------------------ individual models
# each returns (mean, lower, upper) arrays of length h, or None if it cannot run
def fc_seasonal_naive(train: pd.Series, h: int):
    idx = _future_index(train.index[-1], h)
    if len(train) < 12:
        m = np.full(h, train.mean()); sd = train.std(ddof=0) if len(train) > 1 else 0.0
    else:
        m = np.array([train.get(d - pd.DateOffset(years=1), np.nan) for d in idx], float)
        m = np.where(np.isnan(m), train.tail(12).mean(), m)
        diff = (train - train.shift(12)).dropna()
        sd = float(diff.std(ddof=0)) if len(diff) > 1 else float(train.std(ddof=0))
    return m, np.maximum(m - Z80 * sd, 0), m + Z80 * sd


def fc_trend(train: pd.Series, h: int):
    n = len(train)
    if n < 3: return None
    t = np.arange(n); b, a = np.polyfit(t, train.values, 1)
    fit = a + b * t; sd = float(np.std(train.values - fit, ddof=2)) if n > 2 else 0.0
    m = np.maximum(a + b * np.arange(n, n + h), 0)
    return m, np.maximum(m - Z80 * sd, 0), m + Z80 * sd


def fc_arima(train: pd.Series, h: int):
    if not HAS_ARIMA or len(train) < 8: return None
    best = None
    for p in range(3):
        for d in range(2):
            for q in range(3):
                try:
                    fit = ARIMA(train.values.astype(float), order=(p, d, q)).fit()
                    if best is None or fit.aic < best[0]: best = (fit.aic, (p, d, q), fit)
                except Exception:
                    continue
    if best is None: return None
    _, order, fit = best
    f = fit.get_forecast(h)
    ci = np.asarray(f.conf_int(alpha=0.2))
    m = np.maximum(np.asarray(f.predicted_mean), 0)
    return m, np.maximum(ci[:, 0], 0), np.maximum(ci[:, 1], 0), f"ARIMA{order}"


def fc_prophet(train: pd.Series, h: int):
    if not HAS_PROPHET or len(train) < 8: return None
    try:
        df = pd.DataFrame({"ds": train.index, "y": train.values})
        m = Prophet(yearly_seasonality=len(train) >= C.MIN_MONTHS_SEASONAL, weekly_seasonality=False,
                    daily_seasonality=False, interval_width=0.8)
        m.fit(df)
        fut = pd.DataFrame({"ds": _future_index(train.index[-1], h)})
        fc = m.predict(fut)
        return (np.maximum(fc["yhat"].values, 0), np.maximum(fc["yhat_lower"].values, 0), np.maximum(fc["yhat_upper"].values, 0))
    except Exception:
        return None


def _run(name: str, train: pd.Series, h: int):
    if name == "Seasonal naive (baseline)": r = fc_seasonal_naive(train, h)
    elif name == "Linear trend": r = fc_trend(train, h)
    elif name == "ARIMA": r = fc_arima(train, h)
    elif name == "Prophet": r = fc_prophet(train, h)
    else: r = None
    if r is None: return None
    if len(r) == 4: return r[:3], r[3]
    return r, name


MODEL_NAMES = ["Seasonal naive (baseline)", "Linear trend", "ARIMA", "Prophet"]


def compare_models(series: pd.Series, horizon: int = 3, holdout: Optional[int] = None) -> Dict:
    n = len(series)
    k = holdout if holdout else max(1, min(3, n // 5))
    out = {"n_months": n, "holdout": k, "ok": n >= 8, "warnings": []}
    if n < 8:
        out["warnings"].append("Fewer than 8 reported months: a forecast would not be meaningful."); return out
    if n < C.MIN_MONTHS_SEASONAL:
        out["warnings"].append(f"Only {n} reported months. Seasonal patterns are not yet reliable (at least {C.MIN_MONTHS_SEASONAL} months, two full cycles, are preferred).")
    if not HAS_ARIMA: out["warnings"].append("statsmodels is not installed, so ARIMA was skipped.")
    if not HAS_PROPHET: out["warnings"].append("prophet is not installed, so Prophet was skipped.")
    train, test = series.iloc[:-k], series.iloc[-k:]
    rows, futures = [], {}
    for name in MODEL_NAMES:
        r = _run(name, train, k)
        if r is None: continue
        (m, _, _), label = r
        rows.append({"Model": label, **metrics(test.values, m)})
        f = _run(name, series, horizon)
        if f is not None:
            (fm, fl, fu), flabel = f
            futures[label] = pd.DataFrame({"Month": _future_index(series.index[-1], horizon), "Forecast": fm, "Lower (80%)": fl, "Upper (80%)": fu})
        out.setdefault("holdout_pred", {})[label] = pd.Series(m, index=test.index)
    mt = pd.DataFrame(rows)
    out.update(metrics=mt, futures=futures, train_end=train.index[-1], test=test)
    if not mt.empty:
        base = mt[mt["Model"].str.startswith("Seasonal")]
        cand = mt[~mt["Model"].str.startswith("Seasonal")]
        pool = cand if not cand.empty else mt
        out["best"] = pool.sort_values("MAE").iloc[0]["Model"]
        if not base.empty and not cand.empty:
            out["beats_baseline"] = bool(pool.sort_values("MAE").iloc[0]["MAE"] < base.iloc[0]["MAE"])
        else:
            out["beats_baseline"] = None
    return out
