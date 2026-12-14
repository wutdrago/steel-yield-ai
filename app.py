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

# ---------------------------------------------------------------- tabs
tab_pred, tab_qc, tab_bench = st.tabs(["Yield strength predictor", "Micrograph QC", "Audit & benchmark"])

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
  normalizations. The only Wilcoxon-significant gain (all 22, 68.4 MPa, p 0.017) is no better than shuffled
  embeddings (permutation p 0.095) and disappears on the clean 19.
- **Contrast leak:** once image-level correlation with raw contrast fell from 0.58 to 0.28, the image signal
  without chemistry fell from 84.2 to 101.8 MPa MAE (temperature only: 95.2).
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
