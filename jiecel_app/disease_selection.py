"""Formula-based selection of the 'major' diseases (replaces the hand-picked Top 10).

Pareto rule: sort diseases by total cases and keep them until their cumulative share reaches
`threshold` (default 80 %). A disease must also be reported in at least `min_months` months,
otherwise a trend cannot be estimated.
"""
from __future__ import annotations

import pandas as pd


def pareto_table(df: pd.DataFrame, threshold: float = 0.80, min_months: int = 6) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["Rank", "Disease", "Cases", "Share (%)", "Cumulative (%)",
                                     "Months with cases", "In Pareto set", "Major disease"])
    g = df.groupby("Disease").agg(Cases=("Cases", "sum")).reset_index()
    keys = ["Year", "Month"] if "Month" in df.columns else ["Period"]       # no months in a record-level file: count periods
    nz = (df[df["Cases"] > 0].groupby("Disease")[keys].apply(lambda x: x.drop_duplicates().shape[0])
          .rename("Months with cases"))
    g = g.merge(nz, on="Disease", how="left").fillna({"Months with cases": 0})
    g = g[g["Cases"] > 0].sort_values("Cases", ascending=False).reset_index(drop=True)
    total = g["Cases"].sum()
    g["Rank"] = g.index + 1
    g["Share (%)"] = g["Cases"] / total * 100
    g["Cumulative (%)"] = g["Share (%)"].cumsum()
    before = g["Cumulative (%)"] - g["Share (%)"]
    g["In Pareto set"] = before < threshold * 100          # includes the disease that crosses the line
    g["Months with cases"] = g["Months with cases"].astype(int)
    g["Major disease"] = g["In Pareto set"] & (g["Months with cases"] >= min_months)
    return g[["Rank", "Disease", "Cases", "Share (%)", "Cumulative (%)", "Months with cases",
              "In Pareto set", "Major disease"]]


def major_diseases(pareto: pd.DataFrame) -> list:
    return pareto.loc[pareto["Major disease"], "Disease"].tolist()
