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
  python src/qc_folder.py /data --out /out/qc.csv --overlays /out/overlays
  python src/qc_folder.py /data --microns-per-px 0.41 --cohort 100um_low_mag    # images without a scale bar
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict as P  # noqa: E402

IMAGE_EXTS = {".bmp", ".tif", ".tiff", ".png", ".jpg", ".jpeg"}  # == 01_preprocess.IMAGE_EXTS


def overlay_name(rel: str) -> str:
    """Flat, collision-free overlay name: 'a/sample.tif' -> 'a__sample_tif.jpg' (keeps the extension, so
    sample.tif and sample.png in one folder do not overwrite each other)."""
    stem, _, ext = rel.rpartition(".")
    return f"{stem.replace('/', '__')}_{ext.lower()}.jpg"


def qc_folder(folder: Path, upx: float | None, cohort: str | None, overlays: Path | None) -> pd.DataFrame:
    paths = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    rows = []
    for i, path in enumerate(paths, 1):
        rel = path.relative_to(folder).as_posix()
        print(f"[{i}/{len(paths)}] {rel}", file=sys.stderr)
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            rows.append({"file": rel, "status": "unreadable image"})
            continue
        res = P.analyze_micrograph(gray, path.stem, upx, cohort, keep_overlay=False)
        rows.append({"file": rel} | {k: v for k, v in res["qc"].items() if k != "overlay_path"})
        if overlays is not None and res["overlay"] is not None:
            out = overlays / overlay_name(rel)
            out.parent.mkdir(parents=True, exist_ok=True)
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
