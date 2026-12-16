"""Batch micrograph QC: calibrated 01/02 statistics for every image under a folder (no prediction).

Each image goes through the same code as `predict.py --image` and the app's QC tab (predict.analyze_micrograph):
the scale bar is read from the image's own footer (or --microns-per-px + --cohort are given), overlays are
cropped, and the 02 grain / intercept / orientation / pore statistics are computed in microns.
These are QC metrics, NOT model inputs.

Nothing is written next to the images (the folder can be mounted read-only) and every intermediate file
lives in a temp folder that is deleted per image. The CSV goes to stdout (or --out); progress and the
summary go to stderr, so `python src/qc_folder.py /data > qc.csv` gives a clean CSV.
Exit code (the CSV is always written first): 0 = every image ok, 1 = at least one image not ok (see its
`status`), 2 = no images found (wrong folder or mount path).

Examples
  python src/qc_folder.py data/raw_images/CPJ7 > qc_cpj7.csv
  python src/qc_folder.py /data --out /out/qc.csv --overlays /out/overlays   # CSV column overlay_file names each JPEG
  python src/qc_folder.py /data --microns-per-px 0.41 --cohort 100um_low_mag    # images without a scale bar
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict as P  # noqa: E402

IMAGE_EXTS = {".bmp", ".tif", ".tiff", ".png", ".jpg", ".jpeg"}  # == 01_preprocess.IMAGE_EXTS


def overlay_name(rel: str) -> str:
    """Readable flat overlay name: 'a/sample.tif' -> 'a__sample_tif.jpg' (keeps the extension, so sample.tif and
    sample.png in one folder do not overwrite each other). NOT injective on its own: 'a/sample.tif' and
    'a__sample.tif' (or 'x.TIF' / 'x.tif' on a case-sensitive file system) give the same name; overlay_names()
    resolves that for a whole batch."""
    stem, _, ext = rel.rpartition(".")
    return f"{stem.replace('/', '__')}_{ext.lower()}.jpg"


def overlay_names(rels: list[str]) -> dict[str, str]:
    """Overlay file name for every input of one batch, unique even on a case-insensitive file system (Windows,
    macOS). Inputs whose readable name is unique keep it; every input of a colliding group gets the first 10 hex
    digits of SHA-256(relative path) appended, so the name depends only on the input's own path, not on the
    order or on which other files happen to be in the batch with it."""
    base = {r: overlay_name(r) for r in rels}
    groups: dict[str, list[str]] = {}
    for r, n in base.items():
        groups.setdefault(n.casefold(), []).append(r)
    out = {}
    for members in groups.values():
        for r in members:
            n = base[r]
            out[r] = n if len(members) == 1 else f"{n[:-4]}_{hashlib.sha256(r.encode('utf-8')).hexdigest()[:10]}.jpg"
    if len({n.casefold() for n in out.values()}) != len(out):   # a hashed name hit another input's readable name
        raise RuntimeError("overlay name collision could not be resolved; rename the input files")
    return out


def qc_folder(folder: Path, upx: float | None, cohort: str | None, overlays: Path | None) -> pd.DataFrame:
    paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    rels = [p.relative_to(folder).as_posix() for p in paths]
    names = overlay_names(rels)   # one output file per input: no silent overwrite inside a batch
    rows = []
    for i, (path, rel) in enumerate(zip(paths, rels), 1):
        print(f"[{i}/{len(paths)}] {rel}", file=sys.stderr)
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            rows.append({"file": rel, "status": "unreadable image"})
            continue
        res = P.analyze_micrograph(gray, path.stem, upx, cohort, keep_overlay=False)
        rows.append({"file": rel} | {k: v for k, v in res["qc"].items() if k != "overlay_path"})
        if overlays is not None and res["overlay"] is not None:
            out = overlays / names[rel]
            out.parent.mkdir(parents=True, exist_ok=True)
            rows[-1]["overlay_file"] = names[rel]
            if not cv2.imwrite(str(out), res["overlay"], [cv2.IMWRITE_JPEG_QUALITY, 85]):
                rows[-1]["status"] = f"overlay write failed: {out}"
    return pd.DataFrame(rows, columns=None if rows else ["file", "status"])


def exit_code(df: pd.DataFrame) -> int:
    """Process exit status after the CSV has been written: 0 = success, non-zero = a caller should look."""
    if df.empty:
        return 2  # no images found (likely wrong folder or mount path)
    if (df["status"] != "ok").any():
        return 1  # partial or full failure; CSV still written for inspection
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=__doc__.split("\n\n", 1)[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="folder searched recursively for .bmp/.tif/.png/.jpg micrographs")
    ap.add_argument("--out", type=Path, help="CSV path (default: stdout)")
    ap.add_argument("--overlays", type=Path, help="also save segmentation overlays (JPEG) to this folder")
    ap.add_argument("--microns-per-px", type=float, help="only for images without a readable scale bar")
    ap.add_argument("--cohort", choices=["10um_high_mag", "100um_low_mag"], help="required with --microns-per-px")
    args = ap.parse_args()
    if (args.microns_per_px is None) != (args.cohort is None):
        ap.error("--microns-per-px and --cohort go together")
    if not args.folder.is_dir():
        ap.error(f"not a folder: {args.folder}")

    df = qc_folder(args.folder, args.microns_per_px, args.cohort, args.overlays)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
    else:
        df.to_csv(sys.stdout, index=False, lineterminator="\n")
    counts = df["status"].astype(str).str.split(":").str[0].value_counts().to_dict() if len(df) else {}
    print(f"{len(df)} images; status: {counts}", file=sys.stderr)
    return exit_code(df)


if __name__ == "__main__":
    sys.exit(main())
