"""One object passed to every view, so a view never has to read the sidebar itself."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from data_loader import DataBundle


@dataclass
class AppContext:
    bundle: DataBundle
    df_all: pd.DataFrame                 # every reported month (before sidebar filters), with external columns if loaded
    df: pd.DataFrame                     # after the sidebar filters
    pareto: pd.DataFrame                 # Pareto table of the filtered data
    major: List[str]                     # formula-selected major diseases
    params: Dict = field(default_factory=dict)       # pareto_threshold, min_months, alert_pct, ...
    weather: Optional[pd.DataFrame] = None
    population: Optional[Dict[int, float]] = None
    ext_cols: List[str] = field(default_factory=list)   # external columns present in df

    @property
    def years(self) -> List[int]:
        return sorted(self.df["Year"].unique().tolist())

    @property
    def diseases_all(self) -> List[str]:
        return self.pareto["Disease"].tolist()

    @property
    def period_mode(self) -> bool:
        """True when the file has one total per reporting period and no months."""
        return getattr(self.bundle, "granularity", "monthly") == "period"

    @property
    def months_label(self) -> str:
        if self.period_mode:
            return ", ".join(self.df.sort_values("Period Order")["Period"].unique())
        d = self.df["Date"]
        return f"{d.min():%b %Y} to {d.max():%b %Y}"
