"""Runs app.py itself (sidebar, filters, menu bar, router, previous/next) once per menu,
with Streamlit and Plotly replaced by stubs. It proves every menu can be reached and renders without error,
using the bundled data folder and, optionally, an uploaded file.

Usage:  python tests/smoke_app.py                    (bundled data/ folder)
        python tests/smoke_app.py some_file.xlsx     (as if uploaded in the sidebar)"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_views import ROOT, st  # noqa: E402  (installs the stubs)

from views import MENUS  # noqa: E402


class Upload:
    def __init__(self, path): self.name, self._b = Path(path).name, Path(path).read_bytes()
    def getvalue(self): return self._b


def run(uploads):
    failed = []
    for name, _ in MENUS:
        st.session_state.clear(); st.calls.clear(); st.markdown.reset_mock()
        st.radio = lambda label, options, key=None, **k: st.session_state.get(key, list(options)[0])
        st.session_state["nav"] = name                       # same as clicking the menu
        st.file_uploader = lambda *a, **k: ([Upload(u) for u in uploads] or None) if k.get("accept_multiple_files") else None
        try:
            runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
            head = " ".join(str(c) for c in st.markdown.call_args_list)
            assert f"Menu {[n for n, _ in MENUS].index(name) + 1} of {len(MENUS)}" in head and name in head, "page header missing"
            print(f"OK   {name:30s} charts: {st.calls.count('plotly')}")
        except SystemExit:
            print(f"STOP {name}"); failed.append(name)
        except Exception as e:
            import traceback; traceback.print_exc(); print(f"FAIL {name}: {e}"); failed.append(name)
    return failed


def check_prev_next():
    """Every page has the right Previous / Next button, and pressing it changes the menu."""
    names = [n for n, _ in MENUS]; bad = []
    for i, name in enumerate(names):
        pressed = {}
        st.session_state.clear(); st.session_state["nav"] = name
        st.radio = lambda label, options, key=None, **k: st.session_state.get(key, list(options)[0])
        st.file_uploader = lambda *a, **k: None
        st.button = lambda label, key=None, on_click=None, args=(), **k: pressed.__setitem__(key, (label, on_click, args)) or False
        runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
        want = {"nav_prev": names[i - 1] if i > 0 else None, "nav_next": names[i + 1] if i < len(names) - 1 else None}
        for key, target in want.items():
            if target is None:
                if key in pressed: bad.append(f"{name}: unexpected {key}")
                continue
            if key not in pressed: bad.append(f"{name}: missing {key}"); continue
            _, cb, args = pressed[key]; cb(*args)
            if st.session_state["nav"] != target: bad.append(f"{name}: {key} went to {st.session_state['nav']}")
            st.session_state["nav"] = name
    print("Previous/Next buttons: " + ("OK" if not bad else "FAIL " + str(bad)))
    return bad


if __name__ == "__main__":
    bad = run(sys.argv[1:]) + check_prev_next()
    print("\nAll menus reachable." if not bad else f"\nFAILED: {bad}")
    sys.exit(1 if bad else 0)
