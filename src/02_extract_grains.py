"""Stage 1: cohort-specific microstructure features from the clean micrographs.

Reads data/metadata.csv (written by 01_preprocess.py) and, per image, by scale_cohort:

  10um_high_mag  (HR, ~0.041 µm/px) - grains show as patches of uniform BSE orientation-contrast gray:
      mask + fill particles -> NL-means -> Gaussian -> Sobel -> watershed from h-minima markers
      -> greedy RAG merge of neighbours with similar mean gray -> absorb fragments < 0.3 µm².
      mean_linear_intercept_um is measured on that grain-boundary map.
  100um_low_mag  (CPJ/P92/TAF, ~0.41 µm/px) - tempered martensite; laths are ~1 px wide, so the
      "grains" are orientation domains (packets / prior-austenite grains) of the structure-tensor
      lath-orientation field: watershed on its gradient -> merge neighbours < 20° apart.
      mean_linear_intercept_um is measured on the dark lath-boundary ridge network (Sato filter).

Eight shared per-image features (FEATURES): d_um, d_inv_sqrt, d_std_um, d_p90_um, aspect_ratio,
mean_linear_intercept_um, orientation_coherence, precipitate_area_frac. Region-size features use
interior regions only (not touching the image edge). All length scales are set in µm and converted
with each image's own microns_per_px.

Outputs: data/grain_features.csv (per image), data/heat_grain_features.csv (per heat: mean/std/p90
of each feature), data/overlays/<folder>/<stem>.jpg, data/audit_<scale_cohort>.png.
Prints a per-heat sanity table; exit code 1 if any image failed.

Run in WSL: skimage.graph's compiled module is blocked by Smart App Control on Windows.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per worker process

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import feature, filters, graph, measure, morphology, segmentation

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
META_CSV = DATA / "metadata.csv"
FEAT_CSV = DATA / "grain_features.csv"
HEAT_CSV = DATA / "heat_grain_features.csv"
OVERLAY_DIR = DATA / "overlays"

FEATURES = ["d_um", "d_inv_sqrt", "d_std_um", "d_p90_um", "aspect_ratio",
            "mean_linear_intercept_um", "orientation_coherence", "precipitate_area_frac"]
HIGH, LOW = "10um_high_mag", "100um_low_mag"

# shared (physical units, both cohorts)
PRE_SMOOTH_UM = 0.3        # derivative scale for the orientation field
COH_INT_UM = 2.5           # structure-tensor integration window
PART_BG_PX = 31            # median-background window for small-particle detection
PART_K = 4.0               # small particle = |residual| > K * MAD ...
PART_MIN_PX = 4            # ... of at least this many px (resolution-limited, so in px) ...
PART_MIN_SOLIDITY = 0.7    # ... and compact (opening with disk(1) already drops 1-2 px lath ridges)
PORE_LOW, PORE_HIGH = 0.30, 0.12   # pores/inclusions: hysteresis on raw / image median (grow to LOW, seed < HIGH)
PORE_MEAN_MAX = 0.20       # ... and the whole component must be near-black (dark *grains* are ~0.3-0.45)
PORE_MIN_PX = 4            # no shape filter: elongated stringers count
INTERCEPT_STEP_PX = 8      # spacing of horizontal/vertical test lines
MIN_INTERIOR = 5           # fewer interior regions -> too_few_regions

# 10um_high_mag grains
HR_NLM_H = 15
HR_SMOOTH_UM = 0.06
HR_H_K = 1.0               # h-minima depth = H_K * MAD of the gradient
HR_MERGE_T = 14.0          # merge neighbours whose mean gray (1-99% stretched to 0-255) differs < T
HR_AMIN_UM2 = 0.3

# 100um_low_mag orientation domains + lath network
LO_PACKET_SMOOTH_UM = 3.0
LO_H_K = 1.0
LO_ANGLE_T = 20.0          # degrees
LO_AMIN_UM2 = 20.0
LO_RIDGE_T = 0.06          # Sato response threshold (~2x its noise floor) on the stretched image
LO_RIDGE_MIN_UM = 1.5

# sanity check
PLAUSIBLE_D_UM = {HIGH: (0.3, 5.0), LOW: (5.0, 100.0)}
ROBUST_Z_MAX = 3.5


# ---------------------------------------------------------------- helpers
def stretch(gray: np.ndarray) -> np.ndarray:
    """1-99 percentile contrast stretch to float 0..255 (makes thresholds comparable across images)."""
    lo, hi = np.percentile(gray, [1, 99])
    return np.clip((gray.astype(np.float32) - lo) / max(hi - lo, 1.0) * 255, 0, 255)


def find_pores(raw: np.ndarray) -> np.ndarray:
    """Large near-black pores / inclusions / stringers of any shape (raw intensity vs image median)."""
    rel = raw.astype(np.float32) / max(float(np.median(raw)), 1.0)
    lab = measure.label(filters.apply_hysteresis_threshold(-rel, -PORE_LOW, -PORE_HIGH))
    keep = np.zeros(lab.max() + 1, bool)
    for p in measure.regionprops(lab, intensity_image=rel):
        keep[p.label] = p.area >= PORE_MIN_PX and p.intensity_mean < PORE_MEAN_MAX
    return keep[lab]


def find_particles(g: np.ndarray) -> np.ndarray:
    """Small compact dark/bright blobs far from the local median background."""
    resid = g - ndi.median_filter(g, size=PART_BG_PX)
    mad = 1.4826 * np.median(np.abs(resid)) + 1e-6
    lab = measure.label(morphology.opening(np.abs(resid) > PART_K * mad, morphology.disk(1)))
    keep = np.zeros(lab.max() + 1, bool)
    for p in measure.regionprops(lab):
        keep[p.label] = p.area >= PART_MIN_PX and p.solidity >= PART_MIN_SOLIDITY
    return keep[lab]


def orientation_field(g01: np.ndarray, upx: float) -> tuple[np.ndarray, np.ndarray]:
    """(theta, coherence) from the structure tensor at physical scales."""
    gs = filters.gaussian(g01, sigma=PRE_SMOOTH_UM / upx)
    arr, arc, acc = feature.structure_tensor(gs, sigma=COH_INT_UM / upx, mode="reflect", order="rc")
    l1, l2 = feature.structure_tensor_eigenvalues([arr, arc, acc])
    coh = np.where(l1 + l2 > 1e-12, (l1 - l2) / (l1 + l2 + 1e-12), 0.0)
    return 0.5 * np.arctan2(2 * arc, acc - arr), coh


def linear_intercept_um(boundary: np.ndarray, upx: float, valid: np.ndarray | None = None) -> float:
    """Mean linear intercept: test-line length (valid pixels only) / number of boundary crossings."""
    if valid is None:
        valid = np.ones_like(boundary, bool)
    b = boundary & valid
    lines = list(b[::INTERCEPT_STEP_PX, :]) + list(b[:, ::INTERCEPT_STEP_PX].T)
    hits = sum(int(np.count_nonzero(np.diff(l.astype(np.int8)) == 1)) for l in lines)
    length = int(valid[::INTERCEPT_STEP_PX, :].sum() + valid[:, ::INTERCEPT_STEP_PX].sum())
    return length * upx / hits if hits else np.nan


def watershed_regions(grad: np.ndarray, h_k: float) -> np.ndarray:
    gnoise = 1.4826 * np.median(np.abs(grad - np.median(grad))) + 1e-9
    return segmentation.watershed(grad, measure.label(morphology.h_minima(grad, h_k * gnoise)))


def _merge_mean(g, src, dst):
    a, b = g.nodes[dst], g.nodes[src]
    a["total color"] += b["total color"]
    a["pixel count"] += b["pixel count"]
    a["mean color"] = a["total color"] / a["pixel count"]


def _gray_dist(g, src, dst, n):
    return {"weight": float(np.linalg.norm(g.nodes[dst]["mean color"] - g.nodes[n]["mean color"]))}


def _angle_dist(g, src, dst, n):
    u, v = g.nodes[dst]["mean color"], g.nodes[n]["mean color"]  # doubled-angle vectors
    d = abs(np.arctan2(u[1], u[0]) - np.arctan2(v[1], v[0])) / 2
    return {"weight": float(np.degrees(min(d, np.pi - d)))}


def rag_merge(values: np.ndarray, labels: np.ndarray, thresh: float, weight_func) -> np.ndarray:
    """Greedy hierarchical merge of adjacent regions by mean of `values` (H x W x C)."""
    if values.shape[-1] < 3:  # rag_mean_color expects 3 channels
        values = np.dstack([values, np.zeros(values.shape[:2] + (3 - values.shape[-1],))])
    rag = graph.rag_mean_color(values, labels, connectivity=2)
    return graph.merge_hierarchical(labels, rag, thresh=thresh, rag_copy=False, in_place_merge=True,
                                    merge_func=_merge_mean, weight_func=weight_func) + 1


def absorb_small(lab: np.ndarray, img: np.ndarray, amin_px: float) -> np.ndarray:
    """Merge regions smaller than amin_px into their most similar (mean gray) touching neighbour."""
    for _ in range(10):
        lab = segmentation.relabel_sequential(lab)[0]
        n = lab.max()
        area = np.bincount(lab.ravel(), minlength=n + 1)
        mean = np.bincount(lab.ravel(), img.ravel(), n + 1) / np.maximum(area, 1)
        is_small = (area < amin_px) & (np.arange(n + 1) > 0)
        if not is_small.any():
            break
        a = np.r_[lab[:, :-1].ravel(), lab[:-1, :].ravel()]
        b = np.r_[lab[:, 1:].ravel(), lab[1:, :].ravel()]
        k = a != b
        a, b = np.r_[a[k], b[k]], np.r_[b[k], a[k]]
        a, b = a[is_small[a]], b[is_small[a]]
        order = np.lexsort((np.abs(mean[a] - mean[b]), a))
        a, b = a[order], b[order]
        first = np.r_[True, a[1:] != a[:-1]]
        target = np.arange(n + 1)
        target[a[first]] = b[first]
        lab = target[lab]
    return segmentation.relabel_sequential(lab)[0]


def region_stats(lab: np.ndarray, upx: float) -> dict:
    H, W = lab.shape
    inner = [p for p in measure.regionprops(lab)
             if p.bbox[0] > 0 and p.bbox[1] > 0 and p.bbox[2] < H and p.bbox[3] < W]
    out = {"n_regions": int(lab.max()), "n_interior": len(inner)}
    if len(inner) < MIN_INTERIOR:
        return out
    d = np.array([p.equivalent_diameter_area for p in inner]) * upx
    ar = [p.axis_major_length / p.axis_minor_length for p in inner if p.axis_minor_length > 0]
    return out | {"d_um": d.mean(), "d_inv_sqrt": d.mean() ** -0.5, "d_std_um": d.std(),
                  "d_p90_um": np.percentile(d, 90), "aspect_ratio": float(np.median(ar)) if ar else np.nan}


# ---------------------------------------------------------------- per-cohort segmentation
def segment_high_mag(g: np.ndarray, filled: np.ndarray, upx: float, pores: np.ndarray) -> tuple[np.ndarray, float, dict]:
    den = cv2.fastNlMeansDenoising(filled.astype(np.uint8), None, h=HR_NLM_H,
                                   templateWindowSize=7, searchWindowSize=21).astype(np.float32)
    sm = filters.gaussian(den, sigma=HR_SMOOTH_UM / upx, preserve_range=True)
    lab = rag_merge(sm[..., None], watershed_regions(filters.sobel(sm), HR_H_K), HR_MERGE_T, _gray_dist)
    lab = absorb_small(lab, sm, HR_AMIN_UM2 / upx ** 2)
    # pores are not grains: cut them out (label 0 is ignored by regionprops) and off the test lines
    pore_zone = morphology.dilation(pores, morphology.disk(2))
    lab[pore_zone] = 0
    boundary = segmentation.find_boundaries(lab, mode="thick", background=0)
    valid = ~morphology.dilation(pore_zone, morphology.disk(1))
    return lab, linear_intercept_um(boundary, upx, valid), {"boundary": boundary}


def segment_low_mag(g: np.ndarray, filled: np.ndarray, upx: float, theta, coh) -> tuple[np.ndarray, float, dict]:
    gs = filters.gaussian(filled / 255.0, sigma=PRE_SMOOTH_UM / upx)
    ridge = filters.sato(gs, sigmas=[1, 2], black_ridges=True)
    skel = morphology.skeletonize(ridge > LO_RIDGE_T)
    skel = morphology.remove_small_objects(skel, max_size=int(LO_RIDGE_MIN_UM / upx), connectivity=2)
    mli = linear_intercept_um(morphology.dilation(skel, morphology.disk(1)), upx)

    sig = LO_PACKET_SMOOTH_UM / upx
    v = np.stack([filters.gaussian(coh * np.cos(2 * theta), sigma=sig, mode="reflect"),
                  filters.gaussian(coh * np.sin(2 * theta), sigma=sig, mode="reflect")], -1)
    grad = filters.sobel(v[..., 0]) + filters.sobel(v[..., 1])
    lab = rag_merge(v, watershed_regions(grad, LO_H_K), LO_ANGLE_T, _angle_dist)
    lab = morphology.remove_small_objects(measure.label(lab), max_size=int(LO_AMIN_UM2 / upx ** 2))
    lab = segmentation.relabel_sequential(segmentation.expand_labels(lab, distance=50))[0]
    return lab, mli, {"skeleton": skel, "theta": theta, "coh": coh}


# ---------------------------------------------------------------- per image
def process(rec: dict) -> dict:
    out = {k: rec[k] for k in ("image_id", "folder", "heat_id", "alloy", "scale_cohort", "microns_per_px", "clean_path")}
    out |= {f: np.nan for f in FEATURES} | {"status": "ok", "overlay_path": ""}
    try:
        cv2.setNumThreads(1)
        raw = cv2.imread(str(ROOT / rec["clean_path"]), cv2.IMREAD_GRAYSCALE)
        upx = float(rec["microns_per_px"])
        g = stretch(raw)
        pores = find_pores(raw)
        part = find_particles(g) | pores
        # inpaint (not median-fill) so large pores don't leave dark holes for the segmenters
        filled = cv2.inpaint(g.astype(np.uint8), morphology.dilation(part, morphology.disk(1)).astype(np.uint8),
                             3, cv2.INPAINT_TELEA).astype(np.float32)
        theta, coh = orientation_field(filled / 255.0, upx)
        if rec["scale_cohort"] == HIGH:
            lab, mli, extra = segment_high_mag(g, filled, upx, pores)
        elif rec["scale_cohort"] == LOW:
            lab, mli, extra = segment_low_mag(g, filled, upx, theta, coh)
        else:
            return out | {"status": f"unknown_cohort:{rec['scale_cohort']}"}
        out |= region_stats(lab, upx) | {"mean_linear_intercept_um": mli,
                                          "orientation_coherence": float(coh.mean()),
                                          "precipitate_area_frac": float(part.mean()),
                                          "pore_area_frac": float(pores.mean()),          # diagnostic only
                                          "pores_in_grains_px": int(np.count_nonzero(lab[pores]))}
        if out["n_interior"] < MIN_INTERIOR:
            out["status"] = "too_few_regions"
        out["overlay_path"] = write_overlay(raw, lab, part, rec, extra, pores)
    except Exception as e:  # keep going; the failure is reported per image
        out["status"] = f"failed:{type(e).__name__}:{e}"[:200]
    return out


def write_overlay(raw, lab, part, rec, extra, pores) -> str:
    base = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    if rec["scale_cohort"] == LOW:
        hsv = np.dstack([((extra["theta"] % np.pi) / np.pi * 179).astype(np.uint8),
                         (np.clip(extra["coh"] * 2, 0, 1) * 255).astype(np.uint8),
                         np.full(raw.shape, 230, np.uint8)])
        base = cv2.addWeighted(base, 0.65, cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), 0.35, 0)
        base[extra["skeleton"]] = (0, 220, 255)                                     # lath network: yellow
        base[segmentation.find_boundaries(lab, mode="thick")] = (0, 0, 255)         # packets: red
    else:
        base[segmentation.find_boundaries(lab, mode="inner")] = (0, 0, 255)         # grains: red
    base[part] = (255, 200, 0)                                                      # particles: cyan
    base[pores] = (255, 0, 255)                                                     # pores/inclusions: magenta
    out = OVERLAY_DIR / rec["folder"] / (Path(rec["clean_path"]).stem + ".jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), base, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out.relative_to(ROOT).as_posix() if out.is_relative_to(ROOT) else str(out)  # absolute: a caller's temp dir


# ---------------------------------------------------------------- per heat
def aggregate_heats(df: pd.DataFrame) -> pd.DataFrame:
    def p90(s: pd.Series) -> float:
        return s.quantile(0.9)

    ok = df[df["status"] == "ok"]
    agg = ok.groupby("heat_id")[FEATURES].agg(["mean", "median", "std", p90])
    agg.columns = [f"{f}_{s}" for f, s in agg.columns]
    info = df.groupby("heat_id").agg(alloy=("alloy", "first"), scale_cohort=("scale_cohort", "first"),
                                     n_images=("image_id", "size"),
                                     n_ok=("status", lambda s: int((s == "ok").sum())))
    return info.join(agg).reset_index()


def sanity_table(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["status"] == "ok"]
    t = df.groupby("heat_id").agg(scale_cohort=("scale_cohort", "first"), images=("image_id", "size"),
                                  failed=("status", lambda s: int((s != "ok").sum())))
    t["median_d_um"] = ok.groupby("heat_id")["d_um"].median()
    t["median_mli_um"] = ok.groupby("heat_id")["mean_linear_intercept_um"].median()
    t["median_interior"] = ok.groupby("heat_id")["n_interior"].median()
    t["nan_features"] = ok.groupby("heat_id")[FEATURES].apply(lambda x: int(x.isna().sum().sum()))
    flags = {h: [] for h in t.index}
    for cohort, g in t.groupby("scale_cohort"):
        lo, hi = PLAUSIBLE_D_UM.get(cohort, (0, np.inf))
        for col in ("median_d_um", "median_mli_um"):
            med, mad = g[col].median(), 1.4826 * (g[col] - g[col].median()).abs().median() + 1e-9
            for h, z in ((g[col] - med) / mad).items():
                if abs(z) > ROBUST_Z_MAX:
                    flags[h].append(f"{col} z={z:+.1f} vs cohort")
        for h, r in g.iterrows():
            if r.failed: flags[h].append(f"{r.failed} failed")
            if r.nan_features: flags[h].append(f"{r.nan_features} NaN")
            if not lo <= r.median_d_um <= hi: flags[h].append(f"d outside {lo}-{hi} µm")
            if r.median_interior < 2 * MIN_INTERIOR: flags[h].append("few regions")
    t["flags"] = [", ".join(flags[h]) or "-" for h in t.index]
    return t.reset_index().sort_values(["scale_cohort", "heat_id"])


def montage(df: pd.DataFrame, cohort: str, path: Path, scale: float = 0.5) -> None:
    """Raw | overlay for the most typical image of each heat (closest to heat medians of d and MLI)."""
    ok = df[(df["status"] == "ok") & (df["scale_cohort"] == cohort)].copy()
    if ok.empty:
        return
    for c in ("d_um", "mean_linear_intercept_um"):
        ok[c + "_dev"] = np.abs(np.log(ok[c] / ok.groupby("heat_id")[c].transform("median")))
    reps = ok.loc[(ok["d_um_dev"] + ok["mean_linear_intercept_um_dev"]).groupby(ok["heat_id"]).idxmin()]
    tiles = []
    for r in reps.sort_values("heat_id").itertuples():
        raw = cv2.cvtColor(cv2.imread(str(ROOT / r.clean_path), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
        ov = cv2.imread(str(ROOT / r.overlay_path))
        pair = cv2.resize(np.hstack([raw, np.full((raw.shape[0], 4, 3), 255, np.uint8), ov]), None,
                          fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        bar = np.full((22, pair.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, f"{r.heat_id}  {Path(r.clean_path).name}  d={r.d_um:.2f}um  MLI={r.mean_linear_intercept_um:.2f}um"
                    f"  coh={r.orientation_coherence:.2f}  ppt={r.precipitate_area_frac:.3f}",
                    (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 160), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, pair]))
    h, w = tiles[0].shape[:2]
    cols = 2
    tiles += [np.full((h, w, 3), 255, np.uint8)] * (-len(tiles) % cols)
    gap_v, gap_h = np.full((h, 10, 3), 255, np.uint8), np.full((10, cols * w + (cols - 1) * 10, 3), 255, np.uint8)
    rows = [np.hstack(sum([[t, gap_v] for t in tiles[i:i + cols]], [])[:-1]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(path), np.vstack(sum([[r, gap_h] for r in rows], [])[:-1]))


def main() -> int:
    meta = pd.read_csv(META_CSV)
    meta = meta[meta["status"] == "ok"]
    records = meta.to_dict("records")
    workers = max(1, min(16, (os.cpu_count() or 2) - 2))
    print(f"Extracting features from {len(records)} images with {workers} workers ...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(process, records, chunksize=4))
    df = pd.DataFrame(rows)
    df.to_csv(FEAT_CSV, index=False)
    aggregate_heats(df).to_csv(HEAT_CSV, index=False)
    for cohort in (HIGH, LOW):
        montage(df, cohort, DATA / f"audit_{cohort}.png")

    print(f"Wrote {FEAT_CSV.relative_to(ROOT)} ({len(df)} images), {HEAT_CSV.relative_to(ROOT)} "
          f"({df['heat_id'].nunique()} heats), overlays in {OVERLAY_DIR.relative_to(ROOT)}/, "
          f"audit_{HIGH}.png, audit_{LOW}.png")
    print("status:", df["status"].str.split(":").str[0].value_counts().to_dict())
    pd.set_option("display.width", 200)
    print(sanity_table(df).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\nPer-cohort feature medians (images):")
    print(df[df.status == "ok"].groupby("scale_cohort")[FEATURES].median().T.to_string(float_format=lambda x: f"{x:.3f}"))
    for r in df[df["status"] != "ok"].itertuples():
        print(f"ERROR: {r.image_id}: {r.status}", file=sys.stderr)
    return int((df["status"] != "ok").any())


if __name__ == "__main__":
    sys.exit(main())
