"""Groups diseases whose age profiles look alike (k-means on the share of cases in each age group)."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from fhisis_cleaning import AGE_ORDER


def cluster_age_profiles(df: pd.DataFrame, diseases: List[str], k_max: int = 5, seed: int = 0) -> Dict:
    prof = (df[df["Disease"].isin(diseases)].groupby(["Disease", "Age Group"], observed=True)["Cases"].sum()
            .unstack(fill_value=0).reindex(columns=AGE_ORDER, fill_value=0))
    prof = prof[prof.sum(axis=1) > 0]
    if len(prof) < 4:
        return {"ok": False, "reason": "At least 4 diseases are needed for clustering."}
    share = prof.div(prof.sum(axis=1), axis=0) * 100
    best = None
    for k in range(2, min(k_max, len(share) - 1) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(share.values)
        sil = silhouette_score(share.values, km.labels_)
        if best is None or sil > best[0]:
            best = (sil, k, km)
    sil, k, km = best
    labels = pd.Series(km.labels_, index=share.index, name="Cluster") + 1
    centers = pd.DataFrame(km.cluster_centers_, columns=AGE_ORDER, index=range(1, k + 1))
    names = {}
    for c, row in centers.iterrows():
        peak = row.idxmax()
        names[c] = f"Group {c}: peaks at {peak}"
    return {"ok": True, "k": k, "silhouette": float(sil), "labels": labels, "centers": centers, "names": names, "share": share}
