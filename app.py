"""Steel Yield Strength AI - local web UI on top of src/predict.py.

    .venv\\Scripts\\python.exe -m streamlit run app.py        (then open http://localhost:8501)

All model logic lives in src/predict.py (shared with the CLI): composition parsing, the tabular XGBoost
prediction, training-range checks, native TreeSHAP contributions and micrograph QC. This file only draws.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import predict as P  # noqa: E402

BLUE, ORANGE, RED, GRAY = "#257de0", "#f47230", "#ec4647", "#8a8a8a"  # validated pairs (dataviz palette)
T_MIN, T_MAX, T_STEP = 25, 650, 5
MAJOR = ["Fe", "C", "Cr", "Mo", "W", "Co", "Ni", "Mn", "Si", "V", "Nb"]
QC_INFO = {  # unit, meaning (QC only - none of these is a model input)
    "d_um": ("µm", "mean equivalent diameter of interior regions: grains (high-mag) or orientation domains / packets (low-mag)"),
    "d_inv_sqrt": ("µm^-½", "Hall-Petch term d^-½"),
    "d_std_um": ("µm", "spread of region diameters"),
    "d_p90_um": ("µm", "90th percentile region diameter"),
    "aspect_ratio": ("-", "median major / minor axis ratio of interior regions"),
    "mean_linear_intercept_um": ("µm", "mean linear intercept on the boundary map (low-mag: the lath-boundary ridge network, finer than d)"),
    "orientation_coherence": ("0-1", "structure-tensor coherence, 2.5 µm window: how strongly aligned the texture is"),
    "precipitate_area_frac": ("fraction", "compact particles + pores (undercounts inclusions in low-mag images)"),
    "pore_area_frac": ("fraction", "near-black pores / inclusions, masked out before segmentation"),
    "n_interior": ("count", "regions not touching the image edge (the d statistics use only these)"),
}
OVERLAY_LEGEND = {
    "100um_low_mag": "orientation colour · packet boundaries red · lath network yellow · particles cyan · pores magenta",
    "10um_high_mag": "grain boundaries red · particles cyan · pores magenta",
}

st.set_page_config(page_title="Steel Yield Strength AI", layout="wide")


# ---------------------------------------------------------------- cached model / data access
@st.cache_resource
def model(setting: str):
    return P.load_card(setting)


@st.cache_data
def presets() -> dict[str, dict[str, float]]:
    out = {f"Example: {p.stem} (hypothetical)": P.composition_from_json(p) for p in sorted((ROOT / "examples").glob("*.json"))}
    heats = set(model("all_32")[0]["heats"])
    for alloy in P.known_alloys():  # only if the NETL tensile CSV has been downloaded into data/
        if alloy in heats:
            out[f"Training heat: {alloy} (in-sample)"] = P.composition_from_alloy(alloy)
    return out


def run_qc(data: bytes, name: str, upx: float | None, cohort: str | None) -> dict:
    """Analyse one micrograph without persisting it: no server-wide cache, no files left on disk
    (analyze_micrograph(keep_overlay=False) deletes its temp folder). The last result is kept only in this
    browser session's st.session_state, so sidebar changes don't re-run the pipeline."""
    key = (hashlib.sha256(data).hexdigest(), name, upx, cohort)
    last = st.session_state.get("qc_last")
    if last is not None and last[0] == key:
        return last[1]
    with st.spinner("Detecting the scale bar and running the classical CV pipeline..."):
        result = _analyse(data, name, upx, cohort)
    st.session_state.qc_last = (key, result)
    return result


def _analyse(data: bytes, name: str, upx: float | None, cohort: str | None) -> dict:
    try:
        gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) if data else None
    except cv2.error:
        gray = None
    if gray is None:
        return {"qc": {"status": "unreadable image"}, "body": None, "overlay": None}
    return P.analyze_micrograph(gray, name, upx, cohort, keep_overlay=False)


def sample_images() -> list[Path]:
    raw = ROOT / "data" / "raw_images"
    return [next(iter(sorted(d.glob("*.bmp")))) for d in sorted(raw.iterdir()) if d.is_dir() and any(d.glob("*.bmp"))] if raw.exists() else []


# ---------------------------------------------------------------- sidebar
card0, _ = model("all_32")
ELEMENTS = [f for f in card0["features"] if f != P.TEMP]
MINOR = [e for e in ELEMENTS if e not in MAJOR]


def load_composition(comp: dict[str, float]) -> None:
    for el in ELEMENTS:
        v = comp.get(el, np.nan)
        st.session_state[f"el_{el}"] = "" if v is None or np.isnan(v) else f"{v:g}"


def on_preset() -> None:
    load_composition(presets()[st.session_state.preset])


def on_json_upload() -> None:
    f = st.session_state.get("preset_json")
    if f is None:
        return
    try:
        comp = {k: P.wt_pct(v) for k, v in json.loads(f.getvalue()).items()}
    except (ValueError, AttributeError) as e:
        st.session_state.json_error = f"Could not read {f.name}: {e}"
        return
    st.session_state.json_error = ""
    load_composition(comp)


if "preset" not in st.session_state:
    st.session_state.preset = next(iter(presets()))
    on_preset()

sb = st.sidebar
sb.title("Steel Yield Strength AI")
sb.caption("9 % Cr steels · tabular XGBoost (composition + test temperature)")
setting = sb.radio("Model", list(P.MODEL_CHOICES), format_func=lambda s: {"all_32": "all_32 (32 heats)", "low_mag": "low_mag (22 heats)"}[s],
                   help="\n\n".join(f"**{k}**: {v}" for k, v in P.MODEL_CHOICES.items()))
card, booster = model(setting)
mae = card["loho_metrics"]["MAE_MPa"]

sb.selectbox("Preset", list(presets()), key="preset", on_change=on_preset,
             help="Training heats appear only if data/tensile*.csv has been downloaded.")
sb.file_uploader("...or load a composition JSON", type="json", key="preset_json", on_change=on_json_upload,
                 help='Same format as the CLI\'s --composition: {"C": 0.12, "Cr": 9.5, "Nb": "<0.01", ...} in wt%.')
if st.session_state.get("json_error"):
    sb.error(st.session_state.json_error)

temperature = sb.slider("Test temperature (°C)", T_MIN, T_MAX, 25, T_STEP)

sb.markdown("**Composition (wt %)** · blank = missing and `<0.01` = below detection limit (read as half), as in training")
for title, group, expanded in [("Major elements", MAJOR, True), ("Minor and trace elements", MINOR, False)]:
    with sb.expander(title, expanded=expanded):
        cols = st.columns(2)
        for i, el in enumerate(group):
            cols[i % 2].text_input(el, key=f"el_{el}", placeholder="blank")

comp, bad = {}, []
for el in ELEMENTS:
    try:
        v = P.wt_pct(st.session_state[f"el_{el}"])
        if not np.isnan(v) and not 0 <= v <= 100:
            raise ValueError
        comp[el] = v
    except ValueError:
        comp[el] = np.nan
        bad.append(el)
if bad:
    sb.error(f"Not a wt % value, treated as blank: {', '.join(bad)}")
checks = {c["feature"]: c for c in P.check_inputs(card, comp, [temperature])}
flagged = [c for c in checks.values() if c["status"] != "ok"]
for c in flagged:
    unit = "°C" if c["feature"] == P.TEMP else "wt %"
    msg = f"**{c['feature']} = {c['values'][0]:g}**: training range {c['lo']:g} to {c['hi']:g} {unit}"
    (sb.warning if c["status"] == "out" else sb.info)(msg + (" - outside it, trees extrapolate flat." if c["status"] == "out" else " - near the edge."))
blank_family = [e for e in ("B", "N", "O") if np.isnan(comp[e])]
if blank_family:
    sb.caption(f"Blank {', '.join(blank_family)}: in training these were blank only for the HR family, "
               "so the model reads blanks there as 'HR-like'.")

# ---------------------------------------------------------------- v2 research tab (static: committed reports only)
REPO_URL = "https://github.com/wutdrago/steel-yield-ai"
# Every number on the v2 tab, quoted verbatim from a committed file. The app never reads data/external/ or imports a
# training stack; tests/test_app_smoke.py asserts each excerpt still occurs in its file (re-run a benchmark -> update).
V2_SRC: dict[str, tuple[str, str]] = {
    "broad": ("reports/v2_tabular_benchmark.md", "**broad_base** (1482 rows, 313 papers)"),
    "ladder": ("reports/v2_tabular_benchmark.md", "predict-mean 343 -> composition + T 272 -> + physics 266 -> + heat treatment 252"),
    "ht": ("reports/v2_tabular_benchmark.md", "Heat-treatment features vs composition-only: -20.3 MPa (Wilcoxon p = 0.0005)"),
    "tmp": ("reports/v2_milestone15.md", "macro per-paper MAE 251.6 -> 239.6 MPa"),
    "tmp_holm": ("reports/v2_milestone15.md", "| broad_base | comp_physics_ht_tmp vs comp_physics_ht | 313 | -12.0443 | 186 | 127 | 0.0014 | 0.0028 |"),
    "leak_strict": ("reports/v2_tabular_benchmark.md", "MAE 133 vs 263 with paper grouping"),
    "leak_broad": ("reports/v2_tabular_benchmark.md", "MAE 149 vs 250 with paper grouping"),
    "leak_macro": ("reports/v2_tabular_benchmark.md", "| LEAKY_random_rows(contrast_only) | 1482 | 313 | 149.23 | 0.68 | 217.24 | 0.73 | 178.91 |"),
    "conf_strict": ("reports/v2_milestone15.md", "coverage 0.897 / 0.906 / 0.907"),
    "conf_broad": ("reports/v2_milestone15.md", "coverage 0.892 / 0.893 / 0.891"),
    "phys7": ("reports/v2_milestone15.md", "**Pre-registered physics_7** (8 tests, Holm): 0 significant after correction."),
    "phys7_netl": ("reports/v2_milestone15.md", "NETL all_32: -12.3 MPa macro (p 0.007, Holm 0.055"),
    "calphad": ("reports/v2_calphad_physics.md", "**Verdict: 0/3 pre-specified tests significant after Holm.**"),
    "calphad_pp": ("reports/v2_calphad_physics.md", "steel_pp broad_base|base_comp_ht_tmp: -0.7 MPa macro MAE"),
    "calphad_netl": ("reports/v2_calphad_physics.md", "NETL all_32: -8.1 MPa macro MAE (19 heats better / 13 worse), Wilcoxon p 0.129"),
    "calphad_keys_pp": ("reports/v2_calphad_physics.md", "steel_pp broad_base  1482          678"),
    "calphad_keys_netl": ("reports/v2_calphad_physics.md", "NETL   250          133"),
    "vision": ("reports/v2_physical_scale_vision.md", "**Benchmark 2 verdict: 0/2 primary tests significant after Holm.**"),
    "vision_all32": ("reports/v2_physical_scale_vision.md", "all_32: -3.5 MPa macro MAE (20 heats better / 12 worse, 22/32 heats have patches), Wilcoxon p 0.062"),
    "vision_mae": ("reports/v2_physical_scale_vision.md", "63.838386 61.018720"),
    "vision_rho": ("reports/v2_physical_scale_vision.md", "0.33 (image) / 0.43 (heat); v1 B1 stretch had 0.58 / 0.64"),
    "audit_n": ("reports/v2_physical_scale_vision.md", "24522 particles in 374 spheroidite"),
    "audit_iso": ("reports/v2_physical_scale_vision.md", "as_is -0.058, stretch_y_1.078 +0.002"),
    "audit_frame": ("reports/v2_physical_scale_vision.md", "frame size [(481, 645)] is not the documented (484, 645)"),
    "netl_imgs": ("README.md", "837 BMPs, 33 folders"),
    "epfl": ("CLAUDE.md", "the 8 clean conditions only"),
    "epfl_tests": ("CLAUDE.md", "-> **11 tests**"),
}


# Every bar of the error ladder is READ from a committed report table at run time (no copied numbers):
# (bar label, split, report, exact heading line above the table, row filter, cohort, metric column).
ABL06, M15 = "reports/v2_tabular_benchmark.md", "reports/v2_milestone15.md"
TMP_HEAD = "### `comp_physics_ht` (06) vs `comp_physics_ht_tmp`"
LADDER_COHORT, LADDER_METRIC = "broad_base", "macro_paper_MAE"
LADDER_SPEC: list[tuple[str, str, str, str, dict]] = [
    ("Predict the mean", "paper-grouped", ABL06, "### broad_base", {"model": "mean_baseline"}),
    ("Composition + T", "paper-grouped", ABL06, "### broad_base", {"model": "comp_only"}),
    ("+ physics descriptors", "paper-grouped", ABL06, "### broad_base", {"model": "comp_physics"}),
    ("+ heat treatment", "paper-grouped", ABL06, "### broad_base", {"model": "comp_physics_ht"}),
    ("+ TMP route", "paper-grouped", M15, TMP_HEAD, {"cohort": "broad_base", "model": "comp_physics_ht_tmp"}),
    ("Random row split (leaky)", "random rows (leaky)", ABL06, "### broad_base", {"model": "LEAKY_random_rows(contrast_only)"}),
]
COHORT_SIZE = {"broad_base": ("1482", "313"), "strict_base": ("690", "161")}   # (n_rows, n_papers) per cohort


def report_table(rel: str, heading: str) -> pd.DataFrame:
    """The first markdown pipe table after the exact heading line `heading` in a committed report (cells as str)."""
    lines = (ROOT / rel).read_text(encoding="utf-8").splitlines()
    i = [k for k, ln in enumerate(lines) if ln.strip() == heading]
    if len(i) != 1:
        raise ValueError(f"{rel}: heading {heading!r} found {len(i)} times")
    k = i[0] + 1
    while k < len(lines) and not lines[k].startswith("|"):
        k += 1
    rows = []
    while k < len(lines) and lines[k].startswith("|"):
        rows.append([c.strip() for c in lines[k].strip().strip("|").split("|")])
        k += 1
    if len(rows) < 3:
        raise ValueError(f"{rel}: no table under {heading!r}")
    return pd.DataFrame(rows[2:], columns=rows[0])


def report_row(rel: str, heading: str, cohort: str, filt: dict) -> pd.Series:
    """Exactly one row of a report table, checked to belong to `cohort` (by its cohort column or its row/paper counts)."""
    t = report_table(rel, heading)
    m = np.logical_and.reduce([t[c] == v for c, v in filt.items()])
    if m.sum() != 1:
        raise ValueError(f"{rel} {heading}: {filt} matches {int(m.sum())} rows")
    row = t[m].iloc[0]
    if "cohort" in row and row["cohort"] != cohort:
        raise ValueError(f"{rel}: row {filt} is cohort {row['cohort']}, expected {cohort}")
    if (row["n_rows"], row["n_papers"]) != COHORT_SIZE[cohort]:
        raise ValueError(f"{rel}: row {filt} has {row['n_rows']} rows / {row['n_papers']} papers, not {cohort}")
    return row


def v2_ladder() -> pd.DataFrame:
    """Chart data for the error ladder, one row per bar, with where each value was read from."""
    out = []
    for step, split, rel, heading, filt in LADDER_SPEC:
        row = report_row(rel, heading, LADDER_COHORT, filt)
        out.append({"step": step, "MPa": float(row[LADDER_METRIC]), "split": split, "cohort": LADDER_COHORT,
                    "metric": LADDER_METRIC, "source": f"{rel} | {heading} | {filt['model']}"})
    return pd.DataFrame(out)


def v2_leak_gap(cohort: str) -> tuple[float, float]:
    """(leaky random-row MAE, paper-grouped comp_physics_ht MAE) in row MAE from 06's ablation table."""
    leaky = report_row(ABL06, f"### {cohort}", cohort, {"model": "LEAKY_random_rows(contrast_only)"})
    grouped = report_row(ABL06, f"### {cohort}", cohort, {"model": "comp_physics_ht"})
    return float(leaky["MAE"]), float(grouped["MAE"])


def src(*keys: str) -> str:
    """Tooltip text: where a number comes from, quoted."""
    return "  \n".join(f"`{V2_SRC[k][0]}`: “{V2_SRC[k][1].strip('*| ')}”" for k in keys)


def render_v2() -> None:
    st.subheader("v2: does anything beat composition + processing text across 313 independent papers?")
    st.caption("Static summary of the committed v2 reports. Nothing is recomputed here; hover the ⓘ icons for the "
               "quoted source of each number. The sidebar controls only the v1 predictor.")

    ladder = v2_ladder()
    mpa = dict(zip(ladder.step, ladder.MPa))
    comp, tmp = mpa["Composition + T"], mpa["+ TMP route"]
    (lb, gb), (ls, gs) = v2_leak_gap("broad_base"), v2_leak_gap("strict_base")
    gaps = sorted([gb - lb, gs - ls])
    kpis = [  # label, value, subtext, tooltip
        ("Open papers", "313", "benchmarked · 1,482 yield-strength rows (steel_pp_v1)",
         "Literature-extracted dataset, split strictly by paper (GroupKFold, 10 folds x 5 seeds).  \n" + src("broad")),
        ("Processing gain", f"−{comp - tmp:.0f} MPa",
         f"heat treatment + TMP text ({comp:.1f} → {tmp:.1f}); TMP step alone −12.0 MPa, Holm p 0.0028",
         f"Macro per-paper MAE, composition + T {comp:.1f} → + physics + heat treatment + TMP {tmp:.1f} MPa. Heat treatment vs "
         "composition-only: −20.3 MPa (p 0.0005).  \n" + src("ladder", "ht", "tmp", "tmp_holm")),
        ("Leakage mirage", f"{gaps[0]:.0f}–{gaps[1]:.0f}",
         f"MPa too optimistic with a random row split (row MAE {lb:.0f} vs {gb:.0f}, {ls:.0f} vs {gs:.0f})",
         f"Same model, leaky random row split vs paper-grouped split: {lb:.2f} vs {gb:.2f} MPa (broad), {ls:.2f} vs "
         f"{gs:.2f} MPa (strict), row MAE from the ablation tables of `{ABL06}`.  \n" + src("leak_broad", "leak_strict")),
        ("Labs onboarded", "2", "NETL (837 BMPs) + EPFL 316L-Al in the open 3-table schema; offline Docker QC",
         "NETL 9 % Cr steels (exported and validated) and EPFL LPBF 316L-Al (8 clean conditions, 11 tensile tests).  \n"
         + src("netl_imgs", "epfl", "epfl_tests")),
    ]
    for col, (label, value, sub, tip) in zip(st.columns(4), kpis):
        col.metric(label, value, help=tip)
        col.caption(sub)

    st.markdown("#### Paper-grouped error ladder vs the random-split mirage")
    ladder["step"] = ladder.step + " · " + ladder.MPa.map("{:.1f}".format)   # value in the axis label: themed text ink
    bars = alt.Chart(ladder).mark_bar(height=22, cornerRadiusEnd=4).encode(
        y=alt.Y("step:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X("MPa:Q", title=f"Macro per-paper MAE ({LADDER_METRIC}), {LADDER_COHORT} (MPa) - lower is better",
                scale=alt.Scale(domain=[0, 380])),
        color=alt.Color("split:N", scale=alt.Scale(domain=["paper-grouped", "random rows (leaky)"], range=[BLUE, ORANGE]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("step:N", title="model"), alt.Tooltip("MPa:Q", format=".1f", title="macro MAE (MPa)"),
                 alt.Tooltip("split:N", title="validation"), alt.Tooltip("source:N", title="read from")])
    st.altair_chart(bars.properties(height=alt.Step(38)), width="stretch")
    st.caption("A random row split lets rows from the same paper (same lab, same test machine, same steel family) sit in "
               f"train and test at once, so the model memorises papers: it scores {mpa['Random row split (leaky)']:.0f} "
               f"instead of {mpa['+ heat treatment']:.0f} MPa here, and {lb:.0f} vs {gb:.0f} MPa in row MAE. Paper-grouped "
               "splits measure performance on papers the model has never seen. That is not a new-lab test: several papers "
               "can come from one lab. Transfer to an unseen lab is only probed by the NETL/EPFL leave-one-lab-out "
               "diagnostic (`reports/v2_multilab_attention_mil.md`), with two labs and no claim of generalisation.")
    with st.expander("Sources for this chart"):
        st.markdown("Bars are read at run time from these report tables (cohort "
                    f"`{LADDER_COHORT}`, column `{LADDER_METRIC}`):  \n"
                    + "  \n".join(f"`{s}`" for s in ladder.source) + "  \n" + src("ladder", "tmp", "leak_macro"))

    st.markdown("#### Phase 1: physics and vision add-ons (pre-registered, Holm-corrected)")
    st.table(pd.DataFrame([
        {"study": "Milestone 1.5 · 7 physics descriptors", "what was added": "CE, Ms, Cr/Ni equivalents, solid solution, MX formers, total alloy",
         "best effect": "NETL all_32 −12.3 MPa (p 0.007, Holm 0.055)", "Holm-significant": "0 / 8",
         "note": "Conformal 90 % intervals cover 89–91 % of rows (strict 0.897–0.907, broad 0.891–0.893)"},
        {"study": "Track A · CALPHAD (pycalphad, MatCalc TDB)", "what was added": "equilibrium phase fractions at the heat-treatment temperatures, 811 states (678 steel_pp + 133 NETL)",
         "best effect": "steel_pp −0.7 MPa (p 0.64); NETL all_32 −8.1 MPa (p 0.13)", "Holm-significant": "0 / 3",
         "note": "Equilibrium fractions alone do not move the ~240 MPa cross-paper error"},
        {"study": "Track B · physical-scale DINOv2", "what was added": "frozen DINOv2-small on 224 px patches at a fixed 0.5 µm/px, 8 in-fold PCs per heat",
         "best effect": "NETL all_32 63.84 → 61.02 MPa (p 0.062)", "Holm-significant": "0 / 2",
         "note": "Contrast leak down to |ρ| 0.33 / 0.43 (image / heat) from v1's 0.58 / 0.64"},
        {"study": "Track B · data audit", "what was added": "carbide-roundness check of a third-party UHCSDB mirror (24,522 particles, 374 images)",
         "best effect": "mean ln(σy/σx) −0.058; a 1.078× vertical stretch restores +0.002", "Holm-significant": "n/a",
         "note": "Non-square pixels → mirror refused; UHCSDB benchmark waits for the NIST originals"},
    ]).set_index("study"))
    with st.expander("Sources for this table"):
        st.markdown(src("phys7", "phys7_netl", "conf_strict", "conf_broad", "calphad", "calphad_pp", "calphad_netl",
                        "calphad_keys_pp", "calphad_keys_netl", "vision", "vision_all32", "vision_mae", "vision_rho",
                        "audit_n", "audit_iso", "audit_frame"))

    st.info(f"""
**For research labs and collaborators**

- **Open 3-table schema:** `specimens`, `mechanical_tests`, `micrographs`, keyed by `lab_id` / `heat_id` / `specimen_id`.
  The validator checks units, ranges and calibration before anything is pooled, and splits stay grouped by heat or paper.
- **Offline Docker QC:** predictions and micrograph QC run in a CPU container started with `--network none` and the data
  mounted read-only. Nothing is uploaded, so NDA micrographs never leave the lab.
- **How to contribute:** [CONTRIBUTING_DATA.md]({REPO_URL}/blob/main/CONTRIBUTING_DATA.md) · [GitHub repository]({REPO_URL})
""")


# ---------------------------------------------------------------- tabs
tab_pred, tab_v2, tab_qc, tab_bench = st.tabs(["v1 NETL Predictor", "v2 Multi-Lab Research", "Micrograph QC", "Audit & benchmark"])

with tab_v2:
    render_v2()

with tab_pred:
    grid = list(range(T_MIN, T_MAX + 1, T_STEP))
    curve, _ = P.predict(card, booster, comp, grid)
    curve = curve.rename(columns={P.TEMP: "T", "predicted_yield_MPa": "MPa"})
    curve["lo"], curve["hi"] = curve.MPa - mae, curve.MPa + mae
    point, notes = P.predict(card, booster, comp, [temperature])
    y = float(point.predicted_yield_MPa.iloc[0])

    c1, c2 = st.columns([1, 2.2])
    with c1:
        st.metric(f"Predicted yield strength at {temperature} °C", f"{y:.0f} MPa")
        st.markdown(f"**± {mae:.0f} MPa** typical error on an unseen alloy  \n"
                    f"(leave-one-heat-out MAE of `{setting}`; RMSE {card['loho_metrics']['RMSE_MPa']:.0f} MPa, "
                    f"R² {card['loho_metrics']['R2']:.2f})")
        for n in notes:
            if n.startswith("OUT OF TRAINING RANGE"):
                st.warning(n)
        if st.session_state.preset.startswith("Training heat"):
            st.info("This alloy is in the training set: the prediction is an in-sample fit, so expect it to look "
                    "better than the ± error above.")
    with c2:
        x = alt.X("T:Q", title="Test temperature (°C)", scale=alt.Scale(domain=[T_MIN, T_MAX], nice=False))
        base = alt.Chart(curve).encode(x=x)
        y_top = float(curve.hi.max()) * 1.05
        band = base.mark_area(color=BLUE, opacity=0.16).encode(
            y=alt.Y("lo:Q", title="Yield strength (MPa)", scale=alt.Scale(domain=[0, y_top], nice=False)), y2="hi:Q")
        line = base.mark_line(color=BLUE, strokeWidth=2).encode(y="MPa:Q")
        hover = alt.selection_point(fields=["T"], nearest=True, on="pointerover", empty=False, clear="pointerout")
        tips = [alt.Tooltip("T:Q", title="°C"), alt.Tooltip("MPa:Q", format=".0f", title="predicted MPa"),
                alt.Tooltip("lo:Q", format=".0f", title="- MAE"), alt.Tooltip("hi:Q", format=".0f", title="+ MAE")]
        rule = base.mark_rule(color=GRAY, strokeWidth=1).encode(
            opacity=alt.condition(hover, alt.value(0.7), alt.value(0)), tooltip=tips).add_params(hover)
        dot = base.mark_circle(color=BLUE, size=70).encode(y="MPa:Q", opacity=alt.condition(hover, alt.value(1), alt.value(0)))
        sel = alt.Chart(pd.DataFrame({"T": [temperature], "MPa": [y], "lo": [y - mae], "hi": [y + mae],
                                      })).encode(x="T:Q", tooltip=[alt.Tooltip("T:Q", title="selected °C"), alt.Tooltip("MPa:Q", format=".0f", title="predicted MPa")])
        err = sel.mark_rule(color=ORANGE, strokeWidth=2).encode(y="lo:Q", y2="hi:Q")
        sel_pt = sel.mark_point(color=ORANGE, filled=True, size=110, stroke="white", strokeWidth=2, opacity=1).encode(y="MPa:Q")
        st.altair_chart((band + line + rule + dot + err + sel_pt).properties(height=340), width="stretch")
        st.caption(f"Blue line: prediction from {T_MIN} to {T_MAX} °C; orange point: the selected temperature. Shaded band and orange bar: ± {mae:.0f} MPa "
                   "leave-one-heat-out MAE, an average error on unseen alloys, not a confidence interval. "
                   "The steps are real: tree models are piecewise constant in temperature.")

    st.subheader(f"Why {y:.0f} MPa? Feature contributions at {temperature} °C")
    phi = P.contributions(card, booster, comp, temperature)
    bias, phi = float(phi["bias"]), phi.drop("bias")
    top = phi.reindex(phi.abs().sort_values(ascending=False).index)
    n_top = 10
    rows = [{"feature": f, "value": comp.get(f, temperature) if f != P.TEMP else temperature, "MPa": float(v)} for f, v in top.head(n_top).items()]
    if len(top) > n_top:
        rows.append({"feature": f"{len(top) - n_top} other features", "value": np.nan, "MPa": float(top.iloc[n_top:].sum())})
    contrib = pd.DataFrame(rows)

    def label(r):
        if np.isnan(r.value):
            return r.feature if r.feature.endswith("features") else f"{r.feature} = blank"
        return f"Temperature = {r.value:g} °C" if r.feature == P.TEMP else f"{r.feature} = {r.value:g} wt %"

    contrib["label"] = contrib.apply(label, axis=1)
    contrib["effect"] = np.where(contrib.MPa >= 0, "raises strength", "lowers strength")
    bars = alt.Chart(contrib).mark_bar(height=16, cornerRadiusEnd=4).encode(
        y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("MPa:Q", title="Contribution to the prediction (MPa)"),
        color=alt.Color("effect:N", scale=alt.Scale(domain=["raises strength", "lowers strength"], range=[BLUE, RED]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("label:N", title="input"), alt.Tooltip("MPa:Q", format="+.1f", title="MPa")])
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=GRAY).encode(x="x:Q")
    st.altair_chart((bars + zero).properties(height=34 * len(contrib) + 40), width="stretch")
    st.caption(f"XGBoost native TreeSHAP (`pred_contribs=True`). Base value {bias:.0f} MPa (average model output) "
               f"+ contributions = {bias + phi.sum():.0f} MPa. In `all_32`, B, N and O mostly act as an "
               "HR-family flag through their missing values, not as chemistry.")
    with st.expander("Contributions as a table"):
        st.dataframe(contrib[["label", "MPa"]].rename(columns={"label": "input", "MPa": "contribution (MPa)"})
                     .round(2), hide_index=True)

with tab_qc:
    st.info("**QC only - these metrics are not model inputs.** In leave-one-heat-out tests, neither the classical "
            "grain features nor MicroNet embeddings improved on composition + temperature (see the last tab). "
            "This tab checks calibration and segmentation of a micrograph.")
    up = st.file_uploader("Upload a micrograph (NETL layout: title strip + scale-bar footer)", type=["bmp", "png", "tif", "tiff"])
    samples = sample_images()
    pick = st.selectbox("...or analyse a local NETL image", ["-"] + [p.relative_to(ROOT / "data" / "raw_images").as_posix() for p in samples],
                        disabled=not samples, help="Lists data/raw_images/ when the NETL images have been downloaded.")
    with st.expander("Manual calibration (only for images without a readable scale bar)"):
        manual = st.checkbox("Set microns per pixel by hand")
        m_upx = st.number_input("microns per pixel", min_value=0.001, max_value=10.0, value=0.41, step=0.001, format="%.4f", disabled=not manual)
        m_cohort = st.selectbox("cohort (decides the segmentation method)", ["100um_low_mag", "10um_high_mag"], disabled=not manual)
    src = (up.getvalue(), Path(up.name).stem) if up else \
          ((ROOT / "data" / "raw_images" / pick).read_bytes(), pick.replace("/", "_").rsplit(".", 1)[0]) if pick != "-" else None
    if src is None:
        st.session_state.pop("qc_last", None)  # upload removed: drop its result too
    if src:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", src[1])[:60] or "upload"
        r = run_qc(src[0], name, m_upx if manual else None, m_cohort if manual else None)
        qc = r["qc"]
        status = qc.get("status", "")
        if r["body"] is None:
            st.error(f"Could not analyse this image: {status}")
        elif r["overlay"] is None:
            st.warning("Could not produce a segmentation overlay. Check the calibration and cohort, "
                       "or try a micrograph with clearer features.")
        else:
            (st.success if status == "ok" else st.warning)(f"Status: **{status}** · cohort `{qc['scale_cohort']}` · "
                                                           f"{qc['microns_per_px']:.4f} µm/px ({qc['calibration']})")
            h, w = r["body"].shape
            i1, i2 = st.columns(2)
            i1.image(r["body"], caption=f"Cropped micrograph, title and footer removed · field of view "
                                        f"{w * qc['microns_per_px']:.0f} × {h * qc['microns_per_px']:.0f} µm", width="stretch")
            i2.image(r["overlay"][:, :, ::-1], caption=f"Segmentation overlay: {OVERLAY_LEGEND.get(qc['scale_cohort'], '')}", width="stretch")
            table = pd.DataFrame([{"QC metric": k, "value": qc.get(k), "unit": u, "meaning": m} for k, (u, m) in QC_INFO.items()])
            table["value"] = table["value"].map(lambda v: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.4g}")
            st.dataframe(table, hide_index=True, width="stretch")

with tab_bench:
    st.subheader("Do micrographs add signal over chemistry? Not at 0.41 µm/px.")
    fig = ROOT / "reports" / "figures" / "master_comparison.png"
    if fig.exists():
        st.image(str(fig), width="stretch")
    st.markdown("""
- **Tabular XGBoost** (composition + temperature) reaches **31.6 MPa MAE, R² 0.917** on the 19 clean low-mag heats, and
  70.8 MPa on all 22 (leave-one-heat-out, fixed hyper-parameters, 5 seeds).
- **Classical grain features** looked like a gain on all 22 heats (62.6 MPa), but the gain came entirely from three
  suspect-label heats (CPJ-4/5/6). Without them it ties: 31.7 vs 31.6 MPa.
- **Frozen NASA MicroNet embeddings** failed the pre-registered pass criteria under all three photometric
  normalizations. The best variant (stretch → noise-scaled denoise → histogram match, all 22: 68.3 MPa) misses
  Wilcoxon significance (p 0.050; shuffled-embedding permutation p 0.048) and ties on the clean 19 (31.6 vs 31.6).
- **Contrast leak:** once image-level correlation with raw contrast fell from 0.58 to 0.28, the image signal
  without chemistry fell from 84.2 to 97.4 MPa MAE (temperature only: 95.2).
- **Decision:** end-to-end CNN fine-tuning (B2) was skipped. With 22 heats it would mostly learn imaging-session
  fingerprints.
""")
    md = ROOT / "reports" / "master_comparison.md"
    if md.exists():
        with st.expander("Full master comparison table"):
            st.markdown("\n".join(l for l in md.read_text(encoding="utf-8").splitlines() if not l.startswith("![")))
    with st.expander("More figures"):
        f1, f2 = st.columns(2)
        for col, name, cap in [(f1, "parity.png", "Parity, leave-one-heat-out"), (f2, "shap_top10.png", "TreeSHAP top 10 (training)")]:
            if (ROOT / "reports" / "figures" / name).exists():
                col.image(str(ROOT / "reports" / "figures" / name), caption=cap, width="stretch")
