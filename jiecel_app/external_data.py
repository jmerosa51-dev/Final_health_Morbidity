"""Online / external determinants: monthly weather (NASA POWER) and population (PSA)."""
from __future__ import annotations

import calendar
from io import BytesIO
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

import config as C

WEATHER_COLS = ["Rainfall (mm)", "Temperature (C)", "Humidity (%)"]


def fetch_nasa_power(start_year: int, end_year: int, lat: float = C.TRENTO["lat"], lon: float = C.TRENTO["lon"]) -> Tuple[Optional[pd.DataFrame], str]:
    """Monthly rainfall, temperature and humidity for Trento from the free NASA POWER API.
    Returns (dataframe or None, message)."""
    try:
        import requests
        url = "https://power.larc.nasa.gov/api/temporal/monthly/point"
        params = {"parameters": "PRECTOTCORR,T2M,RH2M", "community": "AG", "longitude": lon, "latitude": lat,
                  "start": start_year, "end": end_year, "format": "JSON"}
        r = requests.get(url, params=params, timeout=40)
        r.raise_for_status()
        par = r.json()["properties"]["parameter"]
        rows = []
        for key, rain_day in par["PRECTOTCORR"].items():
            y, m = int(key[:4]), int(key[4:])
            if m < 1 or m > 12:          # 13 = annual mean
                continue
            if rain_day is None or rain_day < -900:
                continue
            rows.append({"Year": y, "Month": m,
                         "Rainfall (mm)": round(rain_day * calendar.monthrange(y, m)[1], 1),
                         "Temperature (C)": par["T2M"].get(key), "Humidity (%)": par["RH2M"].get(key)})
        df = pd.DataFrame(rows)
        if df.empty:
            return None, "NASA POWER returned no data for this period."
        return df, f"Loaded {len(df)} months of weather from NASA POWER."
    except Exception as e:
        return None, f"Could not reach NASA POWER ({type(e).__name__}). Upload a weather CSV instead."


def parse_weather_csv(file_bytes: bytes) -> Tuple[Optional[pd.DataFrame], str]:
    """CSV with columns Year, Month and any of Rainfall / Temperature / Humidity (names are matched loosely)."""
    try:
        df = pd.read_csv(BytesIO(file_bytes))
    except Exception as e:
        return None, f"Could not read the CSV ({e})."
    low = {c: c.lower() for c in df.columns}
    ren = {}
    for c, l in low.items():
        if l == "year": ren[c] = "Year"
        elif l in ("month", "month_no", "month number"): ren[c] = "Month"
        elif "rain" in l or "precip" in l: ren[c] = "Rainfall (mm)"
        elif "temp" in l: ren[c] = "Temperature (C)"
        elif "humid" in l or l.startswith("rh"): ren[c] = "Humidity (%)"
    df = df.rename(columns=ren)
    if "Year" not in df or "Month" not in df:
        return None, "The CSV needs Year and Month columns."
    keep = ["Year", "Month"] + [c for c in WEATHER_COLS if c in df.columns]
    if len(keep) == 2:
        return None, "No rainfall, temperature or humidity column found."
    return df[keep].copy(), f"Loaded {len(df)} rows with {', '.join(keep[2:])}."


def population_frame(pop_by_year: Dict[int, float]) -> pd.DataFrame:
    return pd.DataFrame({"Year": list(pop_by_year.keys()), "Population": list(pop_by_year.values())})


def join_external(df: pd.DataFrame, weather: Optional[pd.DataFrame], population: Optional[Dict[int, float]]):
    """Adds weather and population columns to the case table. Population is only kept if it varies by year."""
    out = df
    used = []
    if weather is not None and not weather.empty:
        out = out.merge(weather, on=["Year", "Month"], how="left")
        used += [c for c in WEATHER_COLS if c in out.columns and out[c].notna().any()]
    if population:
        vals = set(population.values())
        if len(vals) > 1:
            out = out.merge(population_frame(population), on="Year", how="left"); used.append("Population")
    return out, used


def weather_association(df: pd.DataFrame, weather: pd.DataFrame, diseases=None) -> pd.DataFrame:
    """Spearman correlation between monthly cases and each weather variable (association only)."""
    rows = []
    tot = df.groupby(["Year", "Month"])["Cases"].sum().reset_index()
    targets = [("All diseases", tot)]
    for d in (diseases or []):
        s = df[df["Disease"] == d].groupby(["Year", "Month"])["Cases"].sum().reset_index()
        targets.append((d, s))
    for name, t in targets:
        m = t.merge(weather, on=["Year", "Month"], how="inner")
        for col in WEATHER_COLS:
            if col not in m or m[col].notna().sum() < 8 or m["Cases"].nunique() < 2:
                continue
            x = m.dropna(subset=[col])
            rho, p = stats.spearmanr(x[col], x["Cases"])
            rows.append({"Disease": name, "Weather variable": col, "Months (n)": len(x), "Spearman rho": round(float(rho), 3),
                         "p-value": round(float(p), 4), "Reading": ("supported by the data (p < 0.05)" if p < 0.05 else "not supported by the data")})
    return pd.DataFrame(rows)
