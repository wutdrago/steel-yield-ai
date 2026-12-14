"""Predict steel yield strength (MPa) with the Approach-A tabular XGBoost model.

The model is the tabular one (composition + test temperature). In leave-one-heat-out tests, neither
classical grain features (03) nor frozen MicroNet embeddings (04) improved on it. A micrograph can
optionally be passed for QC: its calibrated grain / intercept / orientation statistics are printed next to
the prediction, but they are NOT model inputs.

Examples
  python src/predict.py --alloy CPJ-7 --temperature 24 300 600
  python src/predict.py --set C=0.12 --set Cr=9.5 --set Mo=1.0 --set "Nb=<0.01" --temperature 550
  python src/predict.py --composition my_alloy.json --temperature 24 --model low_mag
  python src/predict.py --alloy CPJ-7 --temperature 24 --image data/raw_images/CPJ7/1.bmp   # + micrograph QC

Composition: wt%; missing elements are allowed (treated as missing, like blanks in training);
"<x" (below detection limit) is read as x/2, as in training. Out-of-range inputs are flagged against the
training ranges stored in the model card (models/xgb_<setting>_tabular_card.json, written by 03).
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
MODELS, DATA = ROOT / "models", ROOT / "data"
TEMP = "Temperature, [C]"
EDGE_MARGIN = 0.05  # fraction of the training span that counts as "near the edge"
MODEL_CHOICES = {"all_32": "all 32 heats with micrographs (HR + CPJ + P92 + TAF), 250 rows",
                 "low_mag": "22 low-magnification heats (CPJ + P92 + TAF), 221 rows"}


class InputError(ValueError):
    """Bad or missing user input. The CLI prints it and exits 1; app.py shows it in the page."""


def wt_pct(v) -> float:
    """Composition value -> wt% float, using the training convention: '<x' -> x/2, blank/None -> NaN."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    s = str(v).strip()
    if not s:
        return np.nan
    return float(s[1:]) / 2 if s.startswith("<") else float(s)


def load_card(setting: str) -> tuple[dict, xgb.Booster]:
    card_path = MODELS / f"xgb_{setting}_tabular_card.json"
    if not card_path.exists():
        raise InputError(f"{card_path.relative_to(ROOT)} not found - run src/03_train_xgb.py (in WSL) and pull_from_wsl.sh")
    card = json.loads(card_path.read_text())
    booster = xgb.Booster()
    booster.load_model(MODELS / card["model_file"])
    return card, booster


# ---------------------------------------------------------------- composition input
def tensile_csv() -> Path | None:
    """The NETL tensile CSV if it has been downloaded into data/ (it is not redistributed with the repo)."""
    found = sorted(DATA.glob("tensile*.csv"))
    return found[0] if len(found) == 1 else None


def known_alloys() -> list[str]:
    path = tensile_csv()
    return [] if path is None else sorted(pd.read_csv(path, dtype=str)["Alloy"].dropna().str.strip().unique())


def composition_from_alloy(alloy: str) -> dict[str, float]:
    path = tensile_csv()
    if path is None:
        raise InputError(f"--alloy needs exactly one data/tensile*.csv, found {len(sorted(DATA.glob('tensile*.csv')))}")
    t = pd.read_csv(path, dtype=str)
    rows = t[t["Alloy"].str.strip() == alloy]
    if rows.empty:
        raise InputError(f"alloy {alloy!r} not in {path.name}")
    return {e: wt_pct(rows.iloc[0][e]) for e in t.columns[t.columns.get_loc("Fe"):]}


def composition_from_json(path: Path | str) -> dict[str, float]:
    return {k: wt_pct(v) for k, v in json.loads(Path(path).read_text()).items()}


def parse_set(kv: str) -> tuple[str, float]:
    k, sep, v = kv.partition("=")
    if not sep:
        raise InputError(f"--set expects ELEMENT=VALUE, got {kv!r}")
    return k.strip(), wt_pct(v)


# ---------------------------------------------------------------- model inputs, checks, prediction
def design_matrix(card: dict, comp: dict[str, float], temps: list[float]) -> pd.DataFrame:
    """One row per temperature, columns in the model card's feature order; absent elements -> NaN."""
    feats = card["features"]
    return pd.DataFrame([{f: (t if f == TEMP else comp.get(f, np.nan)) for f in feats} for t in temps],
                        columns=feats, dtype=float)


def range_status(value: float, lo: float, hi: float, check_low: bool = True) -> str:
    """Where one input sits relative to the training range [lo, hi]: 'ok', 'edge' or 'out'.
    Trees extrapolate flat, so 'out' means the model has never seen this value; 'edge' means within 5 % of
    the range span from a bound, where few training heats support the prediction. check_low=False skips the
    lower edge (used for temperature: room temperature sits at the bound but is densely tested).
    app.py shows 'edge' as an info box and 'out' as a warning; the CLI notes only 'out'."""
    if np.isnan(value):
        return "ok"
    if value < lo or value > hi:
        return "out"
    if lo == hi:  # constant in training: an exact match is not a boundary case
        return "ok"
    margin = EDGE_MARGIN * (hi - lo)
    if value > hi - margin or (check_low and value < lo + margin):
        return "edge"
    return "ok"


def check_inputs(card: dict, comp: dict[str, float], temps: list[float]) -> list[dict]:
    """Structured range check for every model input: feature, values, training lo/hi, worst status."""
    X, order = design_matrix(card, comp, temps), {"ok": 0, "edge": 1, "out": 2}
    rows = []
    for f in card["features"]:
        lo_hi, vals = card["feature_ranges"].get(f), X[f].dropna().unique()
        if not lo_hi or not len(vals):
            continue
        status = max((range_status(float(v), *lo_hi, check_low=f != TEMP) for v in vals), key=order.get)
        rows.append({"feature": f, "values": [float(v) for v in vals], "lo": lo_hi[0], "hi": lo_hi[1], "status": status})
    return rows


def input_notes(card: dict, comp: dict[str, float], temps: list[float]) -> list[str]:
    feats = card["features"]
    notes = []
    unknown = sorted(set(comp) - set(feats))
    if unknown:
        notes.append(f"ignored (not model inputs): {', '.join(unknown)}")
    missing = [f for f in feats if f != TEMP and np.isnan(comp.get(f, np.nan))]
    if missing:
        notes.append(f"missing -> treated as missing: {', '.join(missing)}")
    for c in check_inputs(card, comp, temps):
        if c["status"] == "out":
            notes.append(f"OUT OF TRAINING RANGE: {c['feature']} = {', '.join(f'{v:g}' for v in c['values'])} "
                         f"(trained on {c['lo']:g} to {c['hi']:g}); trees extrapolate flat, treat with caution")
    return notes


def predict(card: dict, booster: xgb.Booster, comp: dict[str, float], temps: list[float]) -> tuple[pd.DataFrame, list[str]]:
    X = design_matrix(card, comp, temps)
    pred = booster.predict(xgb.DMatrix(X.to_numpy(float), missing=np.nan))
    out = pd.DataFrame({TEMP: temps, "predicted_yield_MPa": np.round(pred.astype(np.float64), 1)})
    return out, input_notes(card, comp, temps)


def contributions(card: dict, booster: xgb.Booster, comp: dict[str, float], temp: float) -> pd.Series:
    """Native TreeSHAP for one prediction (MPa per feature, plus 'bias'); the values sum to the prediction."""
    X = design_matrix(card, comp, [temp])
    phi = booster.predict(xgb.DMatrix(X.to_numpy(float), missing=np.nan), pred_contribs=True)[0]
    return pd.Series(phi.astype(np.float64), index=card["features"] + ["bias"])


# ---------------------------------------------------------------- micrograph QC (not a model input)
@functools.lru_cache(maxsize=1)
def _pipeline_modules():
    def load(name, file):
        spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
        mod = sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    return load("pre01", "01_preprocess.py"), load("grains02", "02_extract_grains.py")


def analyze_micrograph(gray: np.ndarray, name: str, upx: float | None = None, cohort: str | None = None,
                       keep_overlay: bool = True) -> dict:
    """Calibrated classical features of one grayscale micrograph, reusing 01 (crop + scale bar) and 02 (features).
    Returns {"qc": dict, "body": cropped image or None, "overlay": BGR overlay or None}.
    02 needs skimage.graph, which Smart App Control has blocked on some Windows setups: then run in WSL.
    With keep_overlay (the CLI default) the overlay is also saved to data/overlays/predict/<name>.jpg (gitignored).
    Without it (app.py) every intermediate file lives in one temp folder that is deleted before returning."""
    try:
        m01, m02 = _pipeline_modules()
    except ImportError as e:
        return {"qc": {"status": f"unavailable on this machine ({e}); run in WSL"}, "body": None, "overlay": None}
    import cv2
    um = None
    try:
        top, bottom, left, right = m01.find_body(gray)
        footer = gray[bottom:]
        bar_px, bar_row, x0, x1 = m01.find_scale_bar(footer) if footer.size else (0, -1, 0, 0)
        um = m01.label_to_um(m01.label_width(footer, bar_row, x0, x1)) if bar_px >= m01.MIN_BAR_PX else None
    except Exception:  # not the NETL title/footer layout: only manual calibration can work
        pass
    if upx is None:  # calibration rule: measured from the image's own scale bar, never a default
        if um is None:
            return {"qc": {"status": "no readable scale bar: give microns_per_px and cohort explicitly"}, "body": None, "overlay": None}
        upx, cohort = round(um / bar_px, 6), m01.SCALE_COHORTS.get(um)  # same rounding as 01 -> identical features
        source = f"scale bar {um:g} um / {bar_px} px"
    else:
        if cohort is None:
            return {"qc": {"status": "a manual microns_per_px also needs a cohort"}, "body": None, "overlay": None}
        source = "given manually"
    body = gray[top:bottom, left:right] if um is not None else gray
    tmp = Path(tempfile.mkdtemp(prefix="predict_qc_"))
    try:
        clean = tmp / f"{name}.png"
        cv2.imwrite(str(clean), body)
        # an absolute folder replaces 02's data/overlays/ root, so the overlay lands in tmp too
        rec = {"image_id": f"predict/{name}", "folder": "predict" if keep_overlay else str(tmp / "overlay"),
               "heat_id": "", "alloy": "", "scale_cohort": cohort, "microns_per_px": upx, "clean_path": str(clean)}
        feats = m02.process(rec)
        overlay = cv2.imread(str(ROOT / feats["overlay_path"])) if feats.get("overlay_path") else None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if not keep_overlay:
        feats["overlay_path"] = ""
    keep = ["status", "scale_cohort", "microns_per_px"] + m02.FEATURES + ["pore_area_frac", "n_interior", "overlay_path"]
    return {"qc": {k: feats.get(k) for k in keep} | {"calibration": source}, "body": body, "overlay": overlay}


def micrograph_qc(image: Path, upx: float | None, cohort: str | None) -> dict:
    import cv2
    gray = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return {"status": "unreadable image"}
    return analyze_micrograph(gray, image.stem, upx, cohort)["qc"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=__doc__.split("\n\n", 1)[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alloy", help="take the composition of this Alloy from data/tensile*.csv")
    ap.add_argument("--composition", help="JSON file {element: wt%%}")
    ap.add_argument("--set", action="append", metavar="EL=WT", help="set/override one element (repeatable)")
    ap.add_argument("--temperature", "-t", type=float, nargs="+", required=True, help="test temperature(s), degC")
    ap.add_argument("--model", choices=MODEL_CHOICES, default="all_32", help="training set (default all_32)")
    ap.add_argument("--image", type=Path, help="optional raw micrograph (with scale-bar footer) for QC statistics")
    ap.add_argument("--microns-per-px", type=float, help="only if the image has no readable scale bar")
    ap.add_argument("--cohort", choices=["10um_high_mag", "100um_low_mag"], help="with --microns-per-px")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args()

    try:
        card, booster = load_card(args.model)
        comp, source = {}, []
        if args.alloy:
            comp |= composition_from_alloy(args.alloy)
            source.append(f"alloy {args.alloy} ({tensile_csv().name})")
        if args.composition:
            comp |= composition_from_json(args.composition)
            source.append(args.composition)
        for kv in args.set or []:
            el, val = parse_set(kv)
            comp[el] = val
            source.append(f"--set {el}")
        if not source:
            raise InputError("give a composition: --alloy, --composition and/or --set")
    except InputError as e:
        print(e, file=sys.stderr)
        return 1
    source = ", ".join(source)
    table, notes = predict(card, booster, comp, args.temperature)
    if args.alloy and args.alloy in card["heats"]:
        notes.append(f"{args.alloy} is a training heat: this is an in-sample fit, not an estimate of error on new "
                     f"alloys (use the leave-one-heat-out numbers above for that)")
    qc = micrograph_qc(args.image, args.microns_per_px, args.cohort) if args.image else None
    m = card["loho_metrics"]
    if args.json:
        print(json.dumps({"model": card["model_file"], "composition_source": source, "predictions": table.to_dict("records"),
                          "loho_metrics": {k: round(v, 3) for k, v in m.items()}, "notes": notes, "micrograph_qc": qc}, indent=1, default=float))
        return 0
    print(f"Model: {card['model_file']} - {MODEL_CHOICES[args.model]}")
    print(f"Expected error (leave-one-heat-out on unseen heats): MAE {m['MAE_MPa']:.0f} MPa, "
          f"RMSE {m['RMSE_MPa']:.0f} MPa, R2 {m['R2']:.2f}")
    print(f"Composition from: {source}\n")
    print(table.to_string(index=False))
    for n in notes:
        print(f"  note: {n}")
    if qc:
        print("\nMicrograph QC (not a model input):")
        for k, v in qc.items():
            print(f"  {k:28s} {v:.4g}" if isinstance(v, (float, np.floating)) else f"  {k:28s} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
