"""Unit tests of the analysis modules on SYNTHETIC data.  Run:  python -m pytest tests -q"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))

import make_synthetic as MS  # noqa: E402
from data_loader import load_workbooks  # noqa: E402
from fhisis_cleaning import resolve_sheet  # noqa: E402
import trends as T, relationships as R, determinants as DET, forecasting as F  # noqa: E402
from disease_selection import major_diseases, pareto_table  # noqa: E402


def _load(paths):
    return load_workbooks(tuple(p.read_bytes() for p in paths), tuple(p.name for p in paths))


@pytest.fixture(scope="module")
def data():
    d = Path(tempfile.mkdtemp())
    return _load(MS.write_separate(d / "s")), _load(MS.write_combined(d / "c"))


def test_sheet_names():
    assert resolve_sheet("JANUARY") == ("JANUARY", None)
    assert resolve_sheet("Jan 2024") == ("JANUARY", 2024)
    assert resolve_sheet("2025 - March") == ("MARCH", 2025)
    assert resolve_sheet("1ST QUARTER 2024") == ("1ST QUARTER", 2024)
    assert resolve_sheet("ANNUAL TOTAL 2025")[0] == "ANNUAL TOTAL"
    assert resolve_sheet("Notes")[0] is None


def test_separate_equals_combined(data):
    a, b = data
    k = ["Year", "Month", "Disease", "Age Group", "Sex"]
    ga = a.monthly.groupby(k, observed=True)["Cases"].sum().sort_index()
    gb = b.monthly.groupby(k, observed=True)["Cases"].sum().sort_index()
    assert ga.equals(gb)


def test_no_triple_counting_and_reconciliation(data):
    a, _ = data
    assert (a.recon["Monthly = Annual?"] == "Match").all()
    assert (a.recon["Monthly = Quarterly?"] == "Match").all()
    r = a.recon.iloc[0]
    assert r["Dashboard would show if all period types were mixed"] == 3 * r["Monthly"]


def test_blank_future_months_dropped(data):
    a, _ = data
    assert a.monthly[a.monthly.Year == 2026].Month.nunique() == 3


def test_trend_classification():
    n = 24
    assert T.classify_trend(np.arange(n) * 2 + 20 + np.tile([1, -1], n // 2))["label"] == "Increasing"
    assert T.classify_trend(60 - np.arange(n) * 2 + np.tile([1, -1], n // 2))["label"] == "Declining"
    assert T.classify_trend(np.full(n, 30) + np.tile([2, -2], n // 2))["label"] == "Plateau"
    assert T.classify_trend([1, 2, 3])["label"] == "Insufficient data"


def test_pareto_rule(data):
    a, _ = data
    p = pareto_table(a.monthly, 0.8, 6)
    maj = major_diseases(p)
    assert maj and p.loc[p["Major disease"], "Share (%)"].sum() >= 80 - 1e-6
    assert p["Cumulative (%)"].iloc[-1] == pytest.approx(100)


def test_chi_square_detects_age_and_sex(data):
    a, _ = data
    maj = major_diseases(pareto_table(a.monthly, 0.8, 6))
    res = R.chi_square(R.crosstab(a.monthly, "Disease", "Age Group", maj))
    assert res["p"] < 1e-6 and res["v"] > 0.2
    sp = R.sex_profile(a.monthly, maj).set_index("Disease")
    assert sp.loc["URINARY TRACT INFECTION", "Pattern"] == "Female-predominant"
    assert sp.loc["INJURIES", "Pattern"] == "Male-predominant"


def test_determinants_rank_age_first(data):
    a, _ = data
    det = DET.score_determinants(DET.build_record_table(a.monthly))
    assert det["scores"].index[0] == "Age Group"
    assert "Age Group" in det["selected"] and len(det["selected"]) >= 2


def test_forecast_has_baseline_and_warns_on_short_series(data):
    a, _ = data
    s = T.monthly_series(a.monthly)
    fc = F.compare_models(s, 3)
    assert fc["ok"] and "Seasonal naive (baseline)" in set(fc["metrics"]["Model"])
    assert len(fc["futures"][fc["best"]]) == 3
    short = F.compare_models(s.iloc[:5], 3)
    assert not short["ok"] and short["warnings"]
