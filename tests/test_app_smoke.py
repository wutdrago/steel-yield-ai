"""Headless smoke test of app.py (Streamlit AppTest): both main tabs render without exceptions, every v2 number is
quoted from a committed file, and the app neither imports the training stack nor opens anything under data/external/."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
HEAVY = ("pycalphad", "torch", "transformers", "timm", "shap")   # not sklearn: xgboost imports it when it is installed


def v2_sources() -> dict[str, tuple[str, str]]:
    """V2_SRC read from app.py's source (no Streamlit run needed)."""
    for node in ast.parse(APP.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "V2_SRC":
            return ast.literal_eval(node.value)
    raise AssertionError("V2_SRC not found in app.py")


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    return at


def test_app_runs_without_exceptions(app):
    assert not app.exception, [e.value for e in app.exception]


def test_tabs_in_order(app):
    assert [t.label for t in app.tabs][:2] == ["v1 NETL Predictor", "v2 Multi-Lab Research"]


def test_v1_predictor_still_predicts(app):
    m = app.tabs[0].metric
    assert m and m[0].label.startswith("Predicted yield strength") and m[0].value.endswith("MPa")


def test_v2_tab_content(app):
    v2 = app.tabs[1]
    assert [m.value for m in v2.metric][0::3] == ["313", "2"]
    assert len(v2.table) == 1 and "CONTRIBUTING_DATA.md" in " ".join(i.value for i in v2.info)


# ---------------------------------------------------------------- audit 905d370 findings 2 + 3: chart provenance, claims
def _md_table(rel: str, heading: str) -> list[dict]:
    """Independent of app.py: rows of the first pipe table after an exact heading line."""
    lines = (ROOT / rel).read_text(encoding="utf-8").splitlines()
    start = lines.index(heading)
    tbl = []
    for ln in lines[start + 1:]:
        if ln.startswith("|"):
            tbl.append([c.strip() for c in ln.strip().strip("|").split("|")])
        elif tbl:
            break
    return [dict(zip(tbl[0], r)) for r in tbl[2:]]


def _report_value(source: str, cohort: str, metric: str) -> float:
    rel, heading, model = (x.strip() for x in source.split(" | "))
    rows = [r for r in _md_table(rel, heading) if r["model"] == model and r.get("cohort", cohort) == cohort]
    assert len(rows) == 1, (source, cohort)
    assert (rows[0]["n_rows"], rows[0]["n_papers"]) == {"broad_base": ("1482", "313")}[cohort], source
    return float(rows[0][metric])


def _chart_data(app) -> "pd.DataFrame":
    import pyarrow as pa
    charts = app.tabs[1].get("vega_lite_chart")
    assert len(charts) == 1
    pr = charts[0].proto
    spec = json.loads(pr.spec)
    (ds,) = pr.datasets
    assert spec["data"]["name"] == ds.name
    return pa.ipc.open_stream(ds.data.data).read_all().to_pandas(), spec


def test_every_plotted_ladder_value_matches_its_report_row(app):
    """The RENDERED chart data (not app constants): every bar's value, metric and cohort equal the cited report row."""
    df, spec = _chart_data(app)
    assert spec["encoding"]["x"]["field"] == "MPa"
    assert len(df) == 6 and set(df.cohort) == {"broad_base"} and set(df.metric) == {"macro_paper_MAE"}
    models = [s.split(" | ")[-1] for s in df.source]
    assert models == ["mean_baseline", "comp_only", "comp_physics", "comp_physics_ht", "comp_physics_ht_tmp",
                      "LEAKY_random_rows(contrast_only)"]
    for r in df.itertuples():
        want = _report_value(r.source, r.cohort, r.metric)
        assert r.MPa == pytest.approx(want, abs=1e-9), (r.step, r.MPa, want)
        assert r.step.endswith(f"{want:.1f}"), r.step                 # axis label shows the same number
    assert "macro_paper_MAE" in spec["encoding"]["x"]["title"] and "broad_base" in spec["encoding"]["x"]["title"]


def test_kpis_follow_the_report_tables(app):
    v2 = app.tabs[1]
    comp = _report_value("reports/v2_tabular_benchmark.md | ### broad_base | comp_only", "broad_base", "macro_paper_MAE")
    tmp = _report_value("reports/v2_milestone15.md | ### `comp_physics_ht` (06) vs `comp_physics_ht_tmp` | comp_physics_ht_tmp",
                        "broad_base", "macro_paper_MAE")
    assert v2.metric[1].value == f"−{comp - tmp:.0f} MPa"
    gaps = []
    for cohort in ("broad_base", "strict_base"):
        rows = {r["model"]: r for r in _md_table("reports/v2_tabular_benchmark.md", f"### {cohort}")}
        gaps.append(float(rows["comp_physics_ht"]["MAE"]) - float(rows["LEAKY_random_rows(contrast_only)"]["MAE"]))
    lo, hi = sorted(gaps)
    assert v2.metric[2].value == f"{lo:.0f}–{hi:.0f}"


def test_paper_holdout_is_not_described_as_lab_transfer(app):
    text = " ".join(c.value for c in app.tabs[1].caption)
    assert "a lab it has never seen" not in text
    assert "papers the model has never seen" in text and "not a new-lab test" in text
    assert "leave-one-lab-out" in text


def test_every_v2_number_is_quoted_from_a_committed_file():
    srcs = v2_sources()
    assert len(srcs) >= 20
    for key, (rel, excerpt) in srcs.items():
        assert not rel.startswith("data/"), f"{key}: v2 tab must not depend on data/"
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert excerpt in text, f"{key}: excerpt no longer in {rel} (benchmark re-run? update V2_SRC and the tab)"


def test_v2_sources_are_tracked_by_git():
    files = sorted({rel for rel, _ in v2_sources().values()})
    r = subprocess.run(["git", "ls-files", "--error-unmatch", *files], cwd=ROOT, capture_output=True, text=True)
    if r.returncode and "not a git repository" in r.stderr:
        pytest.skip("not a git checkout")
    assert r.returncode == 0, r.stderr   # Streamlit Cloud only sees tracked files


_PROBE = r"""
import json, sys
opened = []
sys.addaudithook(lambda ev, args: opened.append(str(args[0])) if ev == "open" and args and isinstance(args[0], (str, bytes)) else None)
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(sys.argv[1], default_timeout=120); at.run()
heavy = [m for m in sys.argv[2].split(",") if m in sys.modules]
ext = sorted({p for p in opened if "data/external" in p.replace("\\", "/")})
print(json.dumps({"exceptions": [str(e.value) for e in at.exception], "heavy": heavy, "external": ext}))
"""


def test_no_heavy_imports_and_no_data_external_access():
    """Fresh interpreter (audit hooks can't be removed): Streamlit Cloud has neither the GPU/CALPHAD stack nor data/external/."""
    r = subprocess.run([sys.executable, "-c", _PROBE, str(APP), ",".join(HEAVY)], cwd=ROOT, capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out == {"exceptions": [], "heavy": [], "external": []}, out
