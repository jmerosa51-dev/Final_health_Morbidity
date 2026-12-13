"""Rules that turn the analysis into planning cues (advisory only)."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

import config as C
from data_loader import MONTH_NAMES
from relationships import age_profile
from trends import monthly_series


def monitoring_table(df: pd.DataFrame, diseases: List[str], pct: float = C.ALERT_PCT_DEFAULT) -> pd.DataFrame:
    """Latest reported month vs the disease's own average over the earlier months."""
    rows = []
    for d in diseases:
        s = monthly_series(df, d)
        if len(s) < 4: continue
        latest, base = s.iloc[-1], s.iloc[:-1]
        avg = float(base.mean()); sd = float(base.std(ddof=0))
        diff = (latest - avg) / avg * 100 if avg > 0 else np.nan
        flag = "Verify records (above the limit)" if (not np.isnan(diff) and diff > pct) else "Within the usual range"
        rows.append({"Disease": d, "Latest month": f"{MONTH_NAMES[s.index[-1].month - 1]} {s.index[-1].year}",
                     "Cases (latest)": int(latest), "Average of earlier months": round(avg, 1),
                     "Difference (%)": None if np.isnan(diff) else round(diff, 1),
                     "Upper reference (mean + 2 SD)": round(avg + 2 * sd, 1), "Status": flag})
    return pd.DataFrame(rows).sort_values("Difference (%)", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()


def reliability_checks(model_verdict: Dict, fc: Dict, n_months: int, data_matches: bool) -> List[Dict]:
    """Checklist of Chapter 3, Table 11. Each item: criterion, status (Met / Not met / Pending), detail."""
    out = []
    out.append({"Criterion": "Data are verified", "Status": "Met" if data_matches else "Check needed",
                "Detail": "Monthly totals equal the quarterly/annual sheets." if data_matches else "Monthly totals differ from quarterly/annual sheets: see Data Quality."})
    if model_verdict:
        out.append({"Criterion": "Beats the baseline (predictive model)", "Status": "Met" if model_verdict["beats_baseline"] else "Not met",
                    "Detail": f"{model_verdict['best']} MAE {model_verdict['best_mae']:.2f} vs {model_verdict['base']} MAE {model_verdict['base_mae']:.2f} (disease-month level)."})
        out.append({"Criterion": f"Acceptable error (WAPE <= {C.WAPE_ACCEPT:.0f}%)", "Status": "Met" if model_verdict["wape_ok"] else "Not met",
                    "Detail": f"Disease-month WAPE {model_verdict['best_wape']:.1f}%; monthly-total WAPE {model_verdict['total_wape']:.1f}%."})
        out.append({"Criterion": "No systematic bias (monthly total)", "Status": "Review",
                    "Detail": f"Average bias {model_verdict['total_bias']:+.1f} cases per month (positive = over-prediction)."})
    else:
        out.append({"Criterion": "Predictive model tested", "Status": "Pending", "Detail": "Open the Predictive Model menu and run the model."})
    if fc and fc.get("ok") and "metrics" in fc and not fc["metrics"].empty:
        best = fc["metrics"].set_index("Model").loc[fc["best"]]
        out.append({"Criterion": "Forecast beats seasonal naive", "Status": "Met" if fc.get("beats_baseline") else "Not met",
                    "Detail": f"{fc['best']}: MAE {best['MAE']:.1f}, WAPE {best['WAPE (%)']:.1f}% on {fc['holdout']} hold-out month(s)."})
    out.append({"Criterion": "Enough history for seasonality", "Status": "Met" if n_months >= C.MIN_MONTHS_SEASONAL else "Not met",
                "Detail": f"{n_months} reported months; {C.MIN_MONTHS_SEASONAL}+ preferred."})
    return out
