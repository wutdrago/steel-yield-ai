"""Export real predictions for the exhibit page. Nothing in the parent project is changed.

  python -B exhibit/export.py                        # writes data/predictions.json
  python -B exhibit/export.py --lab tensile.csv      # also refreshes data/steel.json from the lab table
  python -B exhibit/export.py --heldout oof.csv      # also writes data/heldout.json

It runs src/predict.py exactly as a person would on the command line, so the page can only ever show
what the real model said. --heldout takes models/oof_predictions.csv, which 03_train_xgb.py writes in WSL;
only counts are exported from it, never individual measurements.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# A real steel the model never trained on. Of the unseen steels whose recipe is inside the training range and
# that were tested from room temperature to 650 C, its average miss is the closest to the model's overall one.
STEEL = "CPJ-7G"
RECIPE = "exhibit/data/recipe.json"
CARD = "models/xgb_all_32_tabular_card.json"
TEMP = "Temperature, [C]"
T_MIN, T_MAX = 24, 650


def run_predict(temps):
    cmd = [sys.executable, "-B", "src/predict.py", "--composition", RECIPE, "--json", "--temperature", *map(str, temps)]
    return json.loads(subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True).stdout)


def sha(path):
    # line endings are normalised, so Windows and Linux checkouts give the same fingerprint
    return hashlib.sha256((ROOT / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write(name, data):
    (HERE / "data" / name).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")


def export_steel(card, path):
    """Copy one real steel's recipe and lab strengths from the lab table, unchanged."""
    if STEEL in card["heats"]:
        raise SystemExit(f"{STEEL} was used to train the model, so it can't show an honest miss")
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8-sig")) if (r["Alloy"] or "").strip() == STEEL]
    cols = list(rows[0])
    recipe = {e: rows[0][e].strip() for e in cols[cols.index("Fe"):] if rows[0][e].strip()}
    if any(r[e].strip() != v for r in rows for e, v in recipe.items()):
        raise SystemExit("the recipe differs between rows of the same steel")
    write("recipe.json", {e: float(v) for e, v in recipe.items()})
    write("steel.json", {
        "made_by": "exhibit/export.py, copied from the NETL lab table",
        "source_file": Path(path).name,
        "source_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "name": STEEL,
        "lab_tests": [[float(r[TEMP]), float(r["Yield Stress, [MPa]"])] for r in rows],
    })


def export_predictions(card):
    out = run_predict(range(T_MIN, T_MAX + 1))
    if any("OUT OF TRAINING RANGE" in n for n in out["notes"]):
        raise SystemExit(f"predict.py raised warnings inside the exhibit's range: {out['notes']}")
    # Probed one at a time: predict.py's warning names every temperature in the call, good ones included.
    outside = {}
    for t in (T_MIN - 1, T_MAX + 1):
        notes = [n for n in run_predict([t])["notes"] if "OUT OF TRAINING RANGE" in n]
        if not notes:
            raise SystemExit(f"expected predict.py to warn at {t} C")
        outside[str(t)] = notes
    write("predictions.json", {
        "made_by": "exhibit/export.py running src/predict.py",
        "model": out["model"],
        "composition_source": out["composition_source"],
        "composition_wt_pct": json.loads((ROOT / RECIPE).read_text()),
        "notes": out["notes"],
        "average_error_MPa": out["loho_metrics"]["MAE_MPa"],
        "n_steels": len(card["heats"]),
        "n_tests": card["n_rows"],
        "training_range_C": card["feature_ranges"][TEMP],
        "outside_range_warnings": outside,
        "sha256": {p: sha(p) for p in ("src/predict.py", RECIPE, CARD, "models/" + card["model_file"])},
        "predictions": [[int(r[TEMP]), r["predicted_yield_MPa"]] for r in out["predictions"]],
    })


def export_leak():
    """The four results behind "Spot the leak", copied from the project's own comparison table."""
    path = "reports/master_comparison.csv"
    names = {"Tabular XGBoost": False, "+ grain features (classical CV)": True}
    rows = [r for r in csv.DictReader(open(ROOT / path, encoding="utf-8"))
            if r["block"] == "with_chemistry" and r["short_name"] in names and r["view"] in ("all22", "clean19")]
    if len(rows) != 4:
        raise SystemExit(f"expected 4 results in {path}, found {len(rows)}")
    write("leak.json", {
        "made_by": "exhibit/export.py, copied from " + path,
        "sha256": sha(path),
        "results": [{
            "photos": names[r["short_name"]],
            "steels": int(r["n_heats"]),
            "tests": int(r["n_rows"]),
            "error_MPa": float(r["MAE_MPa"]),
            "steels_helped": int(float(r["heats_better_than_base"])) if r["heats_better_than_base"] else None,
        } for r in rows],
    })


def export_heldout(card, path):
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["setting"] == "all_32"]
    err = [float(r["abs_err_tabular"]) for r in rows]
    mae = sum(err) / len(err)
    if len(err) != card["n_rows"] or abs(mae - card["loho_metrics"]["MAE_MPa"]) > 1e-6:
        raise SystemExit("this file does not reproduce the model card's average error; refusing to export it")
    write("heldout.json", {
        "made_by": "exhibit/export.py from models/oof_predictions.csv (written by src/03_train_xgb.py)",
        "source_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        "n_tests": len(err),
        "average_error_MPa": round(mae, 3),
        "within_average": sum(e <= mae for e in err),
        "worst_error_MPa": round(max(err), 1),
        "count_by_100_MPa": [sum(lo <= e < lo + 100 for e in err) for lo in range(0, 500, 100)],
        "tested_temperatures_C": sorted({float(r[TEMP]) for r in rows}),
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", help="path to a copy of models/oof_predictions.csv")
    ap.add_argument("--lab", help="path to the NETL tensile CSV")
    args = ap.parse_args()
    the_card = json.loads((ROOT / CARD).read_text())
    if args.lab:
        export_steel(the_card, args.lab)
    export_predictions(the_card)
    export_leak()
    if args.heldout:
        export_heldout(the_card, args.heldout)
    print("wrote", ", ".join(p.name for p in sorted((HERE / "data").glob("*.json"))))
