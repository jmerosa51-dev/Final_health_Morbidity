"""Runs every menu with Streamlit and Plotly replaced by recording stubs.
It proves the Python logic of the views runs without error on a synthetic workbook.
It does NOT prove how the charts look: open the real app for that.

Usage: python tests/smoke_views.py <folder with synthetic workbooks>"""
import glob
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Container:
    """A column / tab: widgets called on it behave like st.<widget>, everything else is ignored."""
    def __init__(self, root): self._root = root
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __getattr__(self, name): return getattr(self._root, name)


class FakeSt(types.ModuleType):
    def __init__(self):
        super().__init__("streamlit")
        self.session_state = {}
        self.calls = []
        self.errors = []

    def __getattr__(self, name):
        if name.startswith("__"): raise AttributeError(name)
        m = MagicMock(name=name); setattr(self, name, m); return m

    # decorators
    def cache_data(self, *a, **k): return a[0] if a and callable(a[0]) else (lambda f: f)
    cache_resource = cache_data

    def columns(self, spec, **k):
        n = spec if isinstance(spec, int) else len(spec); return [Container(self) for _ in range(n)]

    def tabs(self, labels): return [Container(self) for _ in labels]
    def selectbox(self, label, options, index=0, **k):
        o = list(options); return o[index] if o else None
    def multiselect(self, label, options, default=None, **k): return default if default is not None else []
    def slider(self, label, min_value=None, max_value=None, value=None, *a, **k):
        return value if value is not None else (a[0] if a else min_value)
    def number_input(self, label, value=0, **k): return value
    def checkbox(self, label, value=False, **k): return value
    def button(self, *a, **k): return False
    def radio(self, label, options, **k): return list(options)[0]
    def data_editor(self, df, **k): return df
    def file_uploader(self, *a, **k): return None
    def dataframe(self, *a, **k): self.calls.append("dataframe")
    def plotly_chart(self, *a, **k): self.calls.append("plotly")
    def stop(self): raise SystemExit
    def rerun(self): raise RuntimeError("rerun")


st = FakeSt()
sys.modules["streamlit"] = st
for n in ("plotly", "plotly.graph_objects", "plotly.express"):
    sys.modules[n] = MagicMock()

import pandas as pd  # noqa: E402
import config as C  # noqa: E402
from context import AppContext  # noqa: E402
from data_loader import load_workbooks  # noqa: E402
from disease_selection import major_diseases, pareto_table  # noqa: E402
from external_data import join_external  # noqa: E402
from views import MENUS  # noqa: E402


def build_ctx(folder):
    fs = [folder] if Path(folder).is_file() else sorted(glob.glob(str(Path(folder) / "*.xlsx")))
    b = load_workbooks(tuple(open(f, "rb").read() for f in fs), tuple(Path(f).name for f in fs))
    if b.granularity == "period":
        df, ext = b.monthly, []                       # same as app.py: no months, weather compared by period
    else:
        df, ext = join_external(b.monthly, None, {2024: 54492.0, 2025: 54492.0, 2026: 54492.0})
    p = pareto_table(df, 0.8, 0 if b.granularity == "period" else 6)
    return AppContext(bundle=b, df_all=df, df=df, pareto=p, major=major_diseases(p),
                      params={"pareto": 0.8, "min_months": 6, "alert_pct": 20}, ext_cols=ext)


def run(folder):
    ctx = build_ctx(folder)
    for name, mod in MENUS:
        st.calls.clear()
        if name == "Predictive Model": st.session_state["pm_ready"] = None
        try:
            mod.render(ctx)
            print(f"OK   {name:30s} plotly charts: {st.calls.count('plotly')}")
        except SystemExit:
            print(f"STOP {name}")
        except Exception as e:
            import traceback; traceback.print_exc(); print(f"FAIL {name}: {e}"); raise
    # predictive model path (button pressed)
    st.button = lambda *a, **k: True
    st.session_state.clear()
    from views import predictive
    predictive.render(ctx); print("OK   Predictive Model (trained)")
    from views import decision_support
    decision_support.render(ctx); print("OK   Decision Support (with model verdict)")


if __name__ == "__main__":
    for sub in sys.argv[1:]:
        print("==", sub); run(sub)
