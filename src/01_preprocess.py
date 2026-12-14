"""Stage 0: crop microscope overlays and calibrate every micrograph.

Scans data/raw_images/ for every directory that directly contains images (nesting such as
"P92 OTHER/P92" is fine) and, for each image:
  1. finds the micrograph body (largest run of mostly non-white rows/cols),
  2. finds the scale bar in the footer below the body and measures it in pixels,
  3. reads the bar's label ("10µm" / "100µm") from the label text width between the bar ticks,
  4. writes the cropped grayscale body to data/clean_images/<folder>/<stem>.png,
  5. records one row in data/metadata.csv (alloy, heat_id, microns_per_px, scale_cohort, ...).

Folder -> tensile CSV `Alloy`: dash/space-insensitive exact match, the HR rule
(HRxx-<anything> -> HRxx-T1), or FOLDER_ALIASES. heat_id == Alloy (the GroupKFold group).
An unrecognised scale label is an error (status unknown_scale_label), never a silent default;
data/scale_bar_overrides.csv (columns: folder,scale_bar_um) can force a value per folder.

Exit code 1 if any image is not status "ok" (metadata.csv is still written for inspection).
Run from anywhere:  python src/01_preprocess.py
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw_images"
CLEAN_DIR = ROOT / "data" / "clean_images"
META_CSV = ROOT / "data" / "metadata.csv"
OVERRIDES_CSV = ROOT / "data" / "scale_bar_overrides.csv"
TENSILE_GLOB = "tensile*.csv"

IMAGE_EXTS = {".bmp", ".tif", ".tiff", ".png", ".jpg", ".jpeg"}

# Folder name -> CSV Alloy, where the name doesn't match after normalization.
FOLDER_ALIASES = {"P92": "P92STD"}   # "P92 OTHER/P92" = standard P92 (confirmed 2026-12-14)

# Label text width in px (between the bar's end ticks) -> bar length in µm.
# NETL SEM footers: "10µm" = 28 px, "100µm" = 35-36 px.
LABEL_WIDTH_TO_UM = [((26, 31), 10.0), ((33, 39), 100.0)]
SCALE_COHORTS = {10.0: "10um_high_mag", 100.0: "100um_low_mag"}

WHITE_LEVEL = 245             # pixel >= this is overlay background
BODY_MAX_WHITE_FRAC = 0.5     # a row/col is micrograph if < 50% of it is white
BAR_DARK_LEVEL = 128          # scale-bar and label pixels are darker than this
MIN_BAR_PX = 40               # shorter dark runs are text, not a bar
TICK_MARGIN = 8               # px excluded at each bar end so the end ticks aren't read as text
BAR_SPREAD_WARN = 0.02        # warn if a folder's bar length varies by more than 2%


def norm(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", name.upper())


def load_alloys() -> dict[str, str]:
    """{normalized name: CSV Alloy} from the single tensile CSV in data/."""
    paths = sorted((ROOT / "data").glob(TENSILE_GLOB))
    if len(paths) != 1:
        raise SystemExit(f"expected exactly one data/{TENSILE_GLOB}, found {[p.name for p in paths]}")
    return {norm(a): a for a in pd.read_csv(paths[0])["Alloy"].dropna().unique()}


def alloy_for_folder(folder: str, alloys: dict[str, str]) -> str | None:
    """CSV Alloy whose specimen a folder of images shows, or None if no match."""
    key = norm(FOLDER_ALIASES.get(folder.strip(), folder))
    if key in alloys:
        return alloys[key]
    m = re.match(r"(HR\d+)", key)  # "HR61-B", "HR61-B2", "HR60 - b" -> "HRxx-T1"
    if m and m.group(1) + "T1" in alloys:
        return alloys[m.group(1) + "T1"]
    return None


def largest_true_run(mask: np.ndarray) -> tuple[int, int]:
    """[start, stop) of the longest run of True values in a 1-D mask; (0, 0) if none."""
    edges = np.diff(np.r_[0, mask.astype(np.int8), 0])
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    if starts.size == 0:
        return 0, 0
    i = int((stops - starts).argmax())
    return int(starts[i]), int(stops[i])


def find_body(gray: np.ndarray) -> tuple[int, int, int, int]:
    """(top, bottom, left, right) of the micrograph, excluding white overlay margins."""
    top, bottom = largest_true_run((gray >= WHITE_LEVEL).mean(axis=1) < BODY_MAX_WHITE_FRAC)
    left, right = largest_true_run((gray[top:bottom] >= WHITE_LEVEL).mean(axis=0) < BODY_MAX_WHITE_FRAC)
    return top, bottom, left, right


def find_scale_bar(footer: np.ndarray) -> tuple[int, int, int, int]:
    """(length_px, row, x_start, x_stop) of the longest horizontal dark run in the footer."""
    best = (0, -1, 0, 0)
    for y, row in enumerate(footer < BAR_DARK_LEVEL):
        start, stop = largest_true_run(row)
        if stop - start > best[0]:
            best = (stop - start, y, start, stop)
    return best


def label_width(footer: np.ndarray, bar_row: int, x0: int, x1: int) -> int:
    """Width in px of the label text under the bar, between its end ticks (0 if none)."""
    text = footer[bar_row + 2:, x0 + TICK_MARGIN: x1 - TICK_MARGIN] < BAR_DARK_LEVEL
    cols = np.flatnonzero(text.any(axis=0))
    return int(cols[-1] - cols[0] + 1) if cols.size else 0


def label_to_um(width: int) -> float | None:
    for (lo, hi), um in LABEL_WIDTH_TO_UM:
        if lo <= width <= hi:
            return um
    return None


def load_overrides() -> dict[str, float]:
    if not OVERRIDES_CSV.exists():
        return {}
    df = pd.read_csv(OVERRIDES_CSV)
    return dict(zip(df["folder"].astype(str), df["scale_bar_um"].astype(float)))


def process_image(path: Path, folder: str, alloy: str | None, override_um: float | None) -> dict:
    rel = lambda p: p.relative_to(ROOT).as_posix()
    rec = {
        "image_id": f"{folder}/{path.stem}",
        "folder": folder,
        "alloy": alloy,
        "heat_id": alloy if alloy else norm(Path(folder).name),
        "raw_path": rel(path),
        "clean_path": "",
        "status": "ok",
    }
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return rec | {"status": "unreadable"}
    H, W = gray.shape
    top, bottom, left, right = find_body(gray)
    footer = gray[bottom:]
    bar_px, bar_row, x0, x1 = find_scale_bar(footer) if footer.size else (0, -1, 0, 0)
    lw = label_width(footer, bar_row, x0, x1) if bar_px >= MIN_BAR_PX else 0
    um = override_um if override_um is not None else label_to_um(lw)
    rec |= {"raw_h": H, "raw_w": W, "crop_top": top, "crop_bottom": bottom,
            "crop_left": left, "crop_right": right, "bar_px": bar_px, "label_px": lw,
            "scale_bar_um": um, "scale_source": "override" if override_um is not None else "label",
            "scale_cohort": SCALE_COHORTS.get(um, f"{um:g}um") if um else ""}
    if bottom - top < 0.5 * H or right - left < 0.5 * W:
        return rec | {"status": "body_not_found"}
    if bar_px < MIN_BAR_PX:
        return rec | {"status": "no_scale_bar"}
    if um is None:
        return rec | {"status": "unknown_scale_label"}

    um_per_px = um / bar_px
    out = CLEAN_DIR / folder / f"{path.stem}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), gray[top:bottom, left:right])
    return rec | {
        "clean_path": rel(out),
        "clean_h": bottom - top,
        "clean_w": right - left,
        "microns_per_px": round(um_per_px, 6),
        "fov_h_um": round((bottom - top) * um_per_px, 2),
        "fov_w_um": round((right - left) * um_per_px, 2),
    }


def main() -> int:
    alloys, overrides = load_alloys(), load_overrides()
    image_dirs = sorted({p.parent for p in RAW_DIR.rglob("*")
                         if p.is_file() and p.suffix.lower() in IMAGE_EXTS})
    if not image_dirs:
        print(f"No images under {RAW_DIR}", file=sys.stderr)
        return 1

    records, unmatched = [], []
    for d in image_dirs:
        folder = d.relative_to(RAW_DIR).as_posix()
        alloy = alloy_for_folder(d.name, alloys)
        if alloy is None:
            unmatched.append(folder)
        images = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        records += [process_image(p, folder, alloy, overrides.get(folder)) for p in images]

    meta = pd.DataFrame(records)
    meta.to_csv(META_CSV, index=False)

    ok = meta[meta["status"] == "ok"]
    print(f"Wrote {META_CSV.relative_to(ROOT)}: {len(meta)} images, {len(ok)} ok, "
          f"{ok['alloy'].nunique()} matched heats from {len(image_dirs)} folders")
    print(f"status: {dict(Counter(meta['status']))}")
    print(ok.groupby("scale_cohort").agg(
        images=("image_id", "size"), heats=("heat_id", "nunique"),
        um_per_px_min=("microns_per_px", "min"), um_per_px_max=("microns_per_px", "max"),
        label_px=("label_px", lambda s: sorted(s.unique().tolist()))).to_string())
    print(ok.groupby(["scale_cohort", "heat_id"]).agg(
        folders=("folder", lambda s: sorted(s.unique().tolist())), n=("image_id", "size"),
        bar_px=("bar_px", lambda s: f"{s.min()}-{s.max()}"),
        crop=("crop_top", lambda s: f"{s.min()}..{ok.loc[s.index, 'crop_bottom'].max() - 1}")).to_string())

    # Bar length varying >2% within a folder means mixed magnifications: flag for review.
    spread = ok.groupby("folder")["bar_px"].agg(lambda s: (s.max() - s.min()) / s.median())
    for folder, d in spread[spread > BAR_SPREAD_WARN].items():
        print(f"WARNING: {folder!r} scale bar varies by {d:.1%} across images - check magnification",
              file=sys.stderr)
    for folder in unmatched:
        print(f"WARNING: {folder!r} matches no tensile CSV Alloy (add to FOLDER_ALIASES?)", file=sys.stderr)
    bad = meta[meta["status"] != "ok"]
    for _, r in bad.iterrows():
        print(f"ERROR: {r['raw_path']}: {r['status']} (label_px={r.get('label_px')})", file=sys.stderr)
    return 1 if len(bad) else 0


if __name__ == "__main__":
    sys.exit(main())
