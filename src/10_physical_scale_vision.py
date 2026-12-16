"""Phase 1, Track B: physical-scale microscope features with a frozen DINOv2 (WSL GPU).

Every micrograph is resampled to ONE physical pixel size (TARGET_UM_PER_PX) before it is cut into non-overlapping
PATCH_PX patches, so a patch always covers the same area in microns. Images that would need more than MAX_UPSCALE
upsampling, or that are smaller than one physical patch, are skipped, never stretched.

Run in WSL (.venv: torch cu132 + transformers; DINOv2 weights cached by huggingface_hub):
  .venv/bin/python -I src/10_physical_scale_vision.py stage-uhcs <micrographs.zip>  # safe extract -> data/external/uhcsdb/micrographs/
  .venv/bin/python -I src/10_physical_scale_vision.py audit-uhcs-copy <dir>  # is a third-party copy unscaled? (exit 1 = refuse)
  .venv/bin/python -I src/10_physical_scale_vision.py coverage   # no GPU: how many images/patches each target scale keeps
  .venv/bin/python -I src/10_physical_scale_vision.py uhcs       # Benchmark 1: UHCSDB microstructure classification
  .venv/bin/python -I src/10_physical_scale_vision.py netl       # Benchmark 2: NETL yield strength, LOHO
  .venv/bin/python -I src/10_physical_scale_vision.py all        # both -> reports/v2_physical_scale_vision.md

Guardrails (CLAUDE.md "Magnification-confound strategy" + "Milestone 3 guardrails"), each enforced in code:
  * microns_per_px / magnification / scale columns are NEVER model features (check_features). They only set the
    resampling factor. The UHCSDB scale-only classifier is a labelled leakage PROBE, reported next to DINOv2.
  * Photometric normalisation is per image (its own 1-99 % stretch, no cross-image reference) plus fixed ImageNet
    constants. Everything data-derived (standardisation, PCA) is fitted on the training fold only (FoldTransform).
  * Embedding cache keys = SHA-256 of the decoded pixels the model sees + the full patcher/model config. Filenames
    never enter a key, so changed pixels under the same name always miss the cache.
  * UHCSDB: per-image microns_per_px = scale bar (um) / bar length (px) from the authors' metadata, cross-checked
    against magnification (um/px x mag = 190.4 +- 2 % for this SEM); mismatch or missing -> image skipped.
    Bottom 38 px data bar cropped (authors' mfeat.io.load_image). Folds grouped by sample_key.
  * NETL: data/clean_images (01's crop + calibration). Leave-one-heat-out; base = 07's 17 elements + T.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
UHCS_DIR = DATA / "external" / "uhcsdb"
UHCS_META = UHCS_DIR / "uhcs-metadata.csv"          # github.com/bdecost/uhcsdb data/ (see SOURCE.txt)
UHCS_IMG_DIR = UHCS_DIR / "micrographs"
CACHE_DIR = DATA / "external" / "vision_cache"
SMOKE = bool(os.environ.get("V2_SMOKE"))
REPORT = ROOT / "reports" / ("_v2_physical_scale_smoke.md" if SMOKE else "v2_physical_scale_vision.md")

# -------------------------------------------------------------------- patcher / model config (all in cache keys)
TARGET_UM_PER_PX = 0.50
PATCH_PX = 224
MAX_UPSCALE = 1.5
UHCS_TARGETS = (0.05, 0.25, 0.50, 1.00)     # Benchmark 1 sweep: each target is its own task on the images it keeps
MODEL_ID = "facebook/dinov2-small"
MODEL_REV = "ed25f3a31f01632728cabb09d1542f84ab7b0056"   # pinned; safetensors only
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
STRETCH_PCT = (1.0, 99.0)
BATCH = 128
PIPELINE_VERSION = "10.v1"                   # bump when preprocessing code changes meaning

# -------------------------------------------------------------------- data rules
UHCS_BAR_PX = 38
UHCS_DOC_SHAPE = (484, 645)                   # DeCost et al. 2017: "961 labeled 645 x 484 pixel micrographs" (incl. bar)
UHCS_ISOTROPY_TOL = 0.02                      # |ln(sigma_y/sigma_x)| of spheroidite carbides; a 7.8 % resample moves it ~0.055
UHCS_K_UM_X = 190.4                           # um/px x magnification for this SEM (median of 1487 images)
UHCS_K_TOL = 0.02
UM_PER_PX_RANGE = (1e-5, 100.0)
UNIT_TO_UM = {"um": 1.0, "nm": 1e-3, "mm": 1e3}
MICROSTRUCTURES = ["spheroidite", "network", "pearlite", "pearlite+spheroidite", "spheroidite+widmanstatten",
                   "martensite", "pearlite+widmanstatten"]   # 'quality', 'crack', 'hole', 'indent', 'sample', 'figure' excluded
MIN_GROUPS_PER_CLASS = 3                      # a class needs >= 3 samples at a target to be classified there
N_PCS = 8                                     # NETL: in-fold PCA of pooled heat embeddings (as 04's B1)
CTRL_SEEDS = [0, 1] if SMOKE else list(range(5))
FORBIDDEN_FEATURE = re.compile(r"micron|um_per_px|magnif|\bmag\b|scale|fov|bar_px|label_px|cohort|zoom|detector", re.I)


# ============================================================================ physical grid
def compute_physical_grid(height_px: int, width_px: int, microns_per_px: float, target_um_per_px: float = TARGET_UM_PER_PX,
                          patch_px: int = PATCH_PX, max_upscale: float = MAX_UPSCALE) -> tuple[tuple[int, int], list[tuple[int, int]]]:
    """Where to cut physical-scale patches from one image.

    The image (height_px x width_px pixels of microns_per_px each) is resampled by s = microns_per_px / target_um_per_px
    so that one output pixel = target_um_per_px microns (s > 1 = upsampling, s < 1 = downsampling).

    Returns ((new_h, new_w), coords):
      (new_h, new_w): the resampled image size in pixels (round(height_px * s), round(width_px * s)).
      coords: top-left (y, x) of non-overlapping patch_px x patch_px patches that lie fully inside the resampled image.
    Skips cleanly with ((0, 0), []) when the inputs are not a valid calibration, when s > max_upscale (never invent
    detail), or when the resampled image cannot hold a single patch.
    """
    if (height_px <= 0 or width_px <= 0 or patch_px <= 0
            or not all(math.isfinite(v) and v > 0 for v in (microns_per_px, target_um_per_px, max_upscale))):
        return ((0, 0), [])

    s = microns_per_px / target_um_per_px
    if not math.isfinite(s) or s > max_upscale:
        return ((0, 0), [])

    new_h = int(round(height_px * s))
    new_w = int(round(width_px * s))
    n_rows = new_h // patch_px
    n_cols = new_w // patch_px
    if n_rows < 1 or n_cols < 1:
        return ((0, 0), [])

    y0 = (new_h - n_rows * patch_px) // 2          # centred grid: the leftover margin is split between both edges
    x0 = (new_w - n_cols * patch_px) // 2
    coords = [(y0 + r * patch_px, x0 + c * patch_px) for r in range(n_rows) for c in range(n_cols)]
    return ((new_h, new_w), coords)


def resample(img: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    import cv2
    h, w = size_hw
    interp = cv2.INTER_AREA if h <= img.shape[0] else cv2.INTER_CUBIC   # area for shrinking, cubic for <= 1.5x growth
    return cv2.resize(img, (w, h), interpolation=interp)


def extract_patches(img: np.ndarray, coords: list[tuple[int, int]], patch_px: int = PATCH_PX) -> np.ndarray:
    out = np.stack([img[y:y + patch_px, x:x + patch_px] for y, x in coords]) if coords else np.zeros((0, patch_px, patch_px), img.dtype)
    if out.shape[1:3] != (patch_px, patch_px):
        raise ValueError(f"patch outside image: {out.shape}")
    return out


def stretch(img: np.ndarray) -> np.ndarray:
    """Per-image 1-99 % percentile stretch to [0, 1] (no cross-image reference: fold-safe by construction)."""
    lo, hi = np.percentile(img, STRETCH_PCT)
    return np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


# ============================================================================ hashing + cache
def pixel_sha256(img: np.ndarray) -> str:
    """SHA-256 of the decoded pixels (shape + dtype + bytes): what the model sees, independent of filename/encoding."""
    a = np.ascontiguousarray(img)
    h = hashlib.sha256(f"{a.shape}|{a.dtype}|".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def patcher_config(microns_per_px: float, target_um_per_px: float = TARGET_UM_PER_PX) -> dict:
    return {"pipeline": PIPELINE_VERSION, "model": MODEL_ID, "revision": MODEL_REV, "patch_px": PATCH_PX,
            "target_um_per_px": round(float(target_um_per_px), 6), "max_upscale": MAX_UPSCALE,
            "microns_per_px": round(float(microns_per_px), 8), "stretch": STRETCH_PCT, "norm": [IMAGENET_MEAN, IMAGENET_STD],
            "pool": "pooler_output(CLS)"}


def cache_key(image_sha: str, config: dict) -> str:
    return hashlib.sha256((image_sha + "|" + json.dumps(config, sort_keys=True)).encode()).hexdigest()


def cache_path(key: str, cache_dir: Path | None = None) -> Path:
    return (cache_dir or CACHE_DIR) / key[:2] / f"{key}.npz"


def cache_load(key: str, cache_dir: Path | None = None):
    p = cache_path(key, cache_dir)
    if not p.exists():
        return None
    with np.load(p) as z:
        return {"emb": z["emb"], "coords": z["coords"], "size_hw": tuple(z["size_hw"])}


def cache_save(key: str, emb: np.ndarray, coords: list, size_hw, cache_dir: Path | None = None) -> None:
    p = cache_path(key, cache_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, emb=emb.astype(np.float32), coords=np.asarray(coords, np.int32).reshape(-1, 2),
                        size_hw=np.asarray(size_hw, np.int32))
    os.replace(tmp, p)


# ============================================================================ guardrails
def check_features(names: list[str]) -> None:
    bad = [n for n in names if FORBIDDEN_FEATURE.search(str(n))]
    if bad:
        raise AssertionError(f"scale/magnification columns must never be model features: {bad}")


class FoldTransform:
    """Standardise (+ optional PCA) fitted on TRAINING rows only; NaN rows (no patches) pass through as NaN."""

    def __init__(self, n_pcs: int | None = None):
        self.n_pcs = n_pcs

    def fit(self, X: np.ndarray) -> "FoldTransform":
        X = X[~np.isnan(X).any(1)]
        self.mean_, self.std_ = X.mean(0), X.std(0) + 1e-8
        Z = (X - self.mean_) / self.std_
        if self.n_pcs:
            k = min(self.n_pcs, Z.shape[0] - 1, Z.shape[1])
            _, _, vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
            self.zmean_, self.components_ = Z.mean(0), vt[:k]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean_) / self.std_
        if self.n_pcs:
            Z = (Z - self.zmean_) @ self.components_.T
        return Z


# ============================================================================ calibration (UHCSDB)
def uhcs_um_per_px(micron_bar, units, bar_px, magnification) -> tuple[float, str]:
    """Per-image scale from the authors' scale-bar measurement, cross-checked against magnification."""
    try:
        bar, px = float(micron_bar), float(bar_px)
    except (TypeError, ValueError):
        return math.nan, "no_scale_bar"
    u = UNIT_TO_UM.get(str(units).strip().lower())
    if u is None or not (np.isfinite(bar) and np.isfinite(px)) or bar <= 0 or px <= 0:
        return math.nan, "no_scale_bar"
    v = bar * u / px
    if not UM_PER_PX_RANGE[0] <= v <= UM_PER_PX_RANGE[1]:
        return math.nan, "implausible_scale"
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*[xX]?\s*", str(magnification)) if magnification is not None else None
    if m and float(m.group(1)) > 0 and abs(v * float(m.group(1)) / UHCS_K_UM_X - 1) > UHCS_K_TOL:
        return math.nan, "scale_magnification_mismatch"
    return v, "ok"


def load_uhcs_meta() -> pd.DataFrame:
    m = pd.read_csv(UHCS_META, index_col=0)
    cal = [uhcs_um_per_px(*r) for r in m[["micron_bar", "micron_bar_units", "micron_bar_px", "magnification"]].itertuples(index=False)]
    m["um_per_px"], m["cal_status"] = [c[0] for c in cal], [c[1] for c in cal]
    m["image_path"] = [find_uhcs_image(i) for i in m.micrograph_id]
    return m


def find_uhcs_image(micrograph_id: int) -> Path | None:
    hits = sorted(UHCS_IMG_DIR.glob(f"micrograph{int(micrograph_id)}.*")) if UHCS_IMG_DIR.exists() else []
    return hits[0] if hits else None


def read_uhcs(path: Path) -> np.ndarray | None:
    """An original UHCSDB micrograph minus its data bar, or None if it is not the documented 645 x 484 frame
    (a resized / re-cropped copy would make the horizontal scale bar wrong for the image)."""
    a = read_gray(path)
    return a[:-UHCS_BAR_PX] if a.shape == UHCS_DOC_SHAPE else None


def particle_log_aspects(img: np.ndarray) -> np.ndarray:
    """ln(sigma_y / sigma_x) of compact bright particles (spheroidite carbides); ~0 for square, unscaled pixels."""
    from skimage import filters, measure
    a = filters.gaussian(img.astype(float), 1.0)
    lab = measure.label(a > a.mean() + 1.5 * a.std())
    out = []
    for p in measure.regionprops(lab):
        y0, x0, y1, x1 = p.bbox
        if not 30 <= p.area <= 3000 or p.solidity < 0.9 or y0 == 0 or x0 == 0 or y1 == a.shape[0] or x1 == a.shape[1]:
            continue
        mu = p.moments_central                       # mu[2, 0] = row (y) variance, mu[0, 2] = column (x) variance
        if mu[2, 0] > 0 and mu[0, 2] > 0:
            out.append(0.5 * np.log(mu[2, 0] / mu[0, 2]))
    return np.asarray(out)


def image_cluster_bootstrap(per_image: list[np.ndarray], n_boot: int = 10000, seed: int = 0) -> dict:
    """Pooled per-particle mean with a cluster bootstrap over IMAGES (particles of one micrograph share its scan and
    any resize, so they are not independent). Images with no particles stay in the resampling pool."""
    sizes = np.array([len(v) for v in per_image], float)
    sums = np.array([float(np.sum(v)) for v in per_image])
    if not len(sizes) or sizes.sum() == 0:
        return {"images": len(sizes), "pooled_mean": math.nan, "se": math.nan, "ci95": [math.nan, math.nan]}
    k = np.random.default_rng(seed).integers(0, len(sizes), (n_boot, len(sizes)))
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = sums[k].sum(1) / sizes[k].sum(1)          # a resample of only empty images gives NaN: dropped below
    boot = boot[np.isfinite(boot)]
    return {"images": len(sizes), "images_without_particles": int((sizes == 0).sum()),
            "pooled_mean": float(sums.sum() / sizes.sum()), "se": float(boot.std(ddof=1)),
            "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))], "n_boot": n_boot, "seed": seed}


def audit_uhcs_copy(img_dir: Path, pattern: str = "*.png") -> dict:
    """Is a third-party UHCSDB copy the unscaled original? IDs vs official metadata, frame size vs the documented
    645 x 484 (or 645 x 446 after the 38 px bar), and carbide isotropy with stretch/squash positive controls."""
    import cv2
    from collections import Counter
    off = pd.read_csv(UHCS_META, index_col=0).set_index("micrograph_id")
    files = {int(re.search(r"(\d+)\.\w+$", p.name).group(1)): p for p in sorted(img_dir.glob(pattern))
             if re.search(r"(\d+)\.\w+$", p.name)}
    shapes = Counter(read_gray(p).shape for p in files.values())
    ok_shapes = {UHCS_DOC_SHAPE, (UHCS_DOC_SHAPE[0] - UHCS_BAR_PX, UHCS_DOC_SHAPE[1])}
    sph = [i for i in files if i in off.index and off.loc[i, "primary_microconstituent"] == "spheroidite"]
    iso = {"as_is": [], "stretch_y_1.078": [], "squash_y_0.928": []}
    for i in sph:
        a = read_gray(files[i])
        h, w = a.shape
        iso["as_is"].append(particle_log_aspects(a))
        iso["stretch_y_1.078"].append(particle_log_aspects(cv2.resize(a, (w, round(h * 1.078)), interpolation=cv2.INTER_CUBIC)))
        iso["squash_y_0.928"].append(particle_log_aspects(cv2.resize(a, (w, round(h * 0.928)), interpolation=cv2.INTER_AREA)))
    iso_mean = {k: float(np.concatenate(v).mean()) if v else math.nan for k, v in iso.items()}
    reasons = []
    if set(shapes) - ok_shapes:
        reasons.append(f"frame size {sorted(set(shapes) - ok_shapes)} is not the documented {UHCS_DOC_SHAPE} (or 446 x 645 without the bar)")
    if not abs(iso_mean["as_is"]) <= UHCS_ISOTROPY_TOL:
        reasons.append(f"carbides anisotropic: mean ln(sy/sx) {iso_mean['as_is']:+.3f} (tolerance {UHCS_ISOTROPY_TOL})")
    out = {"dir": str(img_dir), "images": len(files), "ids_in_official_metadata": int(sum(i in off.index for i in files)),
           "shapes": {f"{h}x{w}": n for (h, w), n in shapes.items()}, "spheroidite_images": len(sph),
           "particles": int(sum(len(v) for v in iso["as_is"])), "mean_ln_sy_over_sx": iso_mean,
           "as_is_image_bootstrap": image_cluster_bootstrap(iso["as_is"]),
           "verdict": "refuse" if reasons else "accept", "reasons": reasons}
    (UHCS_DIR / "copy_audit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def read_gray(path: Path, crop_bottom: int = 0) -> np.ndarray:
    from PIL import Image
    a = np.asarray(Image.open(path).convert("L"))
    return a[:-crop_bottom] if crop_bottom else a


# ============================================================================ embedding (GPU, lazy imports)
_MODEL = None


def load_model():
    global _MODEL
    if _MODEL is None:
        import torch
        from transformers import AutoModel
        _MODEL = AutoModel.from_pretrained(MODEL_ID, revision=MODEL_REV, use_safetensors=True).eval()
        _MODEL = _MODEL.to("cuda" if torch.cuda.is_available() else "cpu")
    return _MODEL


def embed_patches(patches: np.ndarray) -> np.ndarray:
    """(n, P, P) float [0,1] gray -> (n, 384) DINOv2 CLS (pooler_output), fp16 autocast on GPU."""
    import torch
    m = load_model()
    dev = next(m.parameters()).device
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
    out = []
    with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        for i in range(0, len(patches), BATCH):
            x = torch.from_numpy(patches[i:i + BATCH]).to(dev).float().unsqueeze(1).repeat(1, 3, 1, 1)
            out.append(m(pixel_values=(x - mean) / std).pooler_output.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, m.config.hidden_size), np.float32)


def image_embeddings(img: np.ndarray, microns_per_px: float, target_um_per_px: float = TARGET_UM_PER_PX,
                     cache_dir: Path | None = None) -> dict:
    """Cached per-patch embeddings of one (overlay-free, gray) image at one physical target scale."""
    cfg = patcher_config(microns_per_px, target_um_per_px)
    key = cache_key(pixel_sha256(img), cfg)
    hit = cache_load(key, cache_dir)
    if hit is not None:
        return {**hit, "key": key, "cached": True}
    size_hw, coords = compute_physical_grid(img.shape[0], img.shape[1], microns_per_px, target_um_per_px, PATCH_PX, MAX_UPSCALE)
    if coords:
        patches = extract_patches(stretch(resample(img, size_hw)), coords)
        emb = embed_patches(patches)
    else:
        emb = np.zeros((0, 384), np.float32)
    cache_save(key, emb, coords, size_hw, cache_dir)
    return {"emb": emb, "coords": np.asarray(coords, np.int32).reshape(-1, 2), "size_hw": size_hw, "key": key, "cached": False}


# ============================================================================ staging
def stage_uhcs(zip_path: Path) -> int:
    """Extract micrographs.zip into UHCS_IMG_DIR (zip-slip / symlink checked; image files only)."""
    UHCS_IMG_DIR.mkdir(parents=True, exist_ok=True)
    root = UHCS_IMG_DIR.resolve()
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            if info.is_dir() or not re.fullmatch(r"micrograph\d+\.(tif|tiff|png|jpg|jpeg|bmp)", name, re.I):
                continue
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"symlink in zip: {info.filename}")
            dest = (root / name).resolve()
            if dest.parent != root:
                raise ValueError(f"unsafe path in zip: {info.filename}")
            with z.open(info) as src, open(dest, "wb") as dst:
                dst.write(src.read())
            n += 1
    print(f"staged {n} micrographs -> {UHCS_IMG_DIR}")
    return 0


# ============================================================================ benchmarks
def coverage() -> pd.DataFrame:
    """How many images / patches each target scale keeps (no GPU, no model)."""
    rows = []
    if UHCS_META.exists():
        m = load_uhcs_meta()
        m = m[m.primary_microconstituent.isin(MICROSTRUCTURES) & (m.cal_status == "ok") & m.image_path.notna()]
        imgs = [read_uhcs(p) for p in m.image_path]
        shapes = [a.shape if a is not None else None for a in imgs]
        for t in UHCS_TARGETS:
            for hw, r in zip(shapes, m.itertuples(index=False)):
                _, c = compute_physical_grid(*hw, r.um_per_px, t) if hw else (None, [])
                rows.append({"dataset": "UHCSDB", "target_um_per_px": t, "label": r.primary_microconstituent, "patches": len(c)})
    meta = pd.read_csv(DATA / "metadata.csv")
    meta = meta[meta.status == "ok"]
    for r in meta.itertuples(index=False):
        _, c = compute_physical_grid(int(r.clean_h), int(r.clean_w), float(r.microns_per_px), TARGET_UM_PER_PX)
        rows.append({"dataset": "NETL", "target_um_per_px": TARGET_UM_PER_PX, "label": r.scale_cohort, "patches": len(c)})
    d = pd.DataFrame(rows)
    out = (d.assign(kept=d.patches > 0).groupby(["dataset", "target_um_per_px", "label"])
           .agg(images=("kept", "size"), images_kept=("kept", "sum"), patches=("patches", "sum")).reset_index())
    print(out.to_string(index=False))
    return out


def uhcs_benchmark() -> pd.DataFrame:
    """Benchmark 1: frozen DINOv2 mean-pooled patch embeddings -> logistic regression, StratifiedGroupKFold by
    sample_key, per target scale. Same images/folds: majority class and a scale-only leakage probe."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold
    m = load_uhcs_meta()
    base = m[m.primary_microconstituent.isin(MICROSTRUCTURES)]
    print(f"UHCSDB microstructure images: {len(base)}; calibration {base.cal_status.value_counts().to_dict()}; "
          f"with image file {base.image_path.notna().sum()}; with sample_key {base.sample_key.notna().sum()}")
    base = base[(base.cal_status == "ok") & base.image_path.notna() & base.sample_key.notna()]
    rows = []
    for t in UHCS_TARGETS:
        emb, keep = [], []
        for r in base.itertuples():
            img = read_uhcs(r.image_path)
            if img is None:            # not the documented 645 x 484 frame: never calibrate a resized copy
                continue
            e = image_embeddings(img, r.um_per_px, t)["emb"]
            if len(e):
                emb.append(e.mean(0))
                keep.append(r.Index)
        d = base.loc[keep]
        X = np.asarray(emb)
        ok_cls = d.groupby("primary_microconstituent").sample_key.nunique()
        ok_cls = ok_cls[ok_cls >= MIN_GROUPS_PER_CLASS].index
        sel = d.primary_microconstituent.isin(ok_cls).to_numpy()
        d, X = d[sel], X[sel] if len(X) else X
        if d.primary_microconstituent.nunique() < 2:
            rows.append({"target_um_per_px": t, "images": len(d), "classes": d.primary_microconstituent.nunique(), "note": "too few classes"})
            continue
        y, g = d.primary_microconstituent.to_numpy(), d.sample_key.to_numpy()
        n_splits = min(5, int(d.groupby("primary_microconstituent").sample_key.nunique().min()))   # >= MIN_GROUPS_PER_CLASS
        probe = np.log10(d.um_per_px.to_numpy())[:, None]           # leakage probe only, never in the DINOv2 model
        preds = {k: np.empty(len(y), object) for k in ("dinov2", "majority", "scale_probe")}
        for tr, te in StratifiedGroupKFold(n_splits, shuffle=True, random_state=0).split(X, y, g):
            assert not set(g[tr]) & set(g[te]), "sample in train and test"
            ft = FoldTransform().fit(X[tr])
            clf = LogisticRegression(max_iter=5000, class_weight="balanced").fit(ft.transform(X[tr]), y[tr])
            preds["dinov2"][te] = clf.predict(ft.transform(X[te]))
            vals, cnt = np.unique(y[tr], return_counts=True)
            preds["majority"][te] = vals[cnt.argmax()]
            pt = FoldTransform().fit(probe[tr])
            preds["scale_probe"][te] = LogisticRegression(max_iter=5000, class_weight="balanced").fit(pt.transform(probe[tr]), y[tr]).predict(pt.transform(probe[te]))
        r = {"target_um_per_px": t, "images": len(d), "samples": len(set(g)), "classes": len(ok_cls), "folds": n_splits,
             "class_counts": d.primary_microconstituent.value_counts().to_dict()}
        for k, p in preds.items():
            r[f"{k}_bal_acc"] = balanced_accuracy_score(y, p)
            r[f"{k}_macro_f1"] = f1_score(y, p, average="macro")
        rows.append(r)
        print(f"  target {t}: {len(d)} images, {len(ok_cls)} classes; DINOv2 bal acc {r['dinov2_bal_acc']:.3f} | "
              f"scale probe {r['scale_probe_bal_acc']:.3f} | majority {r['majority_bal_acc']:.3f}")
    return pd.DataFrame(rows)


def netl_heat_embeddings() -> pd.DataFrame:
    """Mean of all physical-scale patch embeddings of a heat's images (NaN row for heats with no usable patches)."""
    meta = pd.read_csv(DATA / "metadata.csv")
    meta = meta[meta.status == "ok"]
    sums, counts, imgs = {}, {}, {}
    for r in meta.itertuples(index=False):
        e = image_embeddings(read_gray(ROOT / r.clean_path), float(r.microns_per_px))["emb"]
        imgs[r.heat_id] = imgs.get(r.heat_id, 0) + 1
        if len(e):
            sums[r.heat_id] = sums.get(r.heat_id, 0) + e.sum(0)
            counts[r.heat_id] = counts.get(r.heat_id, 0) + len(e)
    heats = sorted(imgs)
    E = np.full((len(heats), 384), np.nan)
    for i, h in enumerate(heats):
        if counts.get(h):
            E[i] = sums[h] / counts[h]
    out = pd.DataFrame(E, index=heats, columns=[f"dino_{i}" for i in range(E.shape[1])])
    out["n_images"], out["n_patches"] = [imgs[h] for h in heats], [counts.get(h, 0) for h in heats]
    return out


def netl_benchmark() -> pd.DataFrame:
    """Benchmark 2: Tabular (07 base_comp) vs Tabular + in-fold PCA of heat-pooled DINOv2, LOHO, 5 seeds."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("m07", Path(__file__).with_name("07_v2_tmp_family_physics.py"))
    m07 = importlib.util.module_from_spec(spec)
    sys.modules["m07"] = m07
    spec.loader.exec_module(m07)
    m06, m03 = m07.m06, m07.m03
    params, seeds = {**m03.XGB_PARAMS}, m06.SEEDS
    nf, _ = m07.netl_frame()
    he = netl_heat_embeddings()
    dcols = [c for c in he.columns if c.startswith("dino_")]
    pcs = [f"dino_pc{i}" for i in range(N_PCS)]
    check_features(m07.FS["base_comp"] + pcs)
    ref = None if SMOKE else pd.read_csv(m06.OUT / "m15_physics7_preregistered.csv").set_index("setting")
    sens = np.isin(nf.heat.to_numpy(), m03.SENSITIVITY_HEATS)
    low = nf.scale_cohort.to_numpy() == "100um_low_mag"
    sets = {"all_32": np.ones(len(nf), bool), "clean_29": ~sens, "low_mag_all_22": low, "low_mag_clean_19": low & ~sens}
    rows = []

    from joblib import Parallel, delayed

    def loho(Xb, use_dino, y, h, perm=None):
        """LOHO, seed-averaged (07's protocol). The PCA is fitted per held-out heat on the TRAINING heats' pooled
        embeddings only (one row per heat); heats without patches stay NaN (XGBoost missing)."""
        heats = np.unique(h)
        Eh = he.loc[heats, dcols].to_numpy(float)
        if perm is not None:
            Eh = Eh[perm]
        tasks, meta = [], []
        for hi, held in enumerate(heats):
            te, tr = np.where(h == held)[0], np.where(h != held)[0]
            m06.leak("netl_heldout_heat_not_in_training", held not in set(h[tr]))
            X = Xb
            if use_dino:
                Z = FoldTransform(N_PCS).fit(np.delete(Eh, hi, axis=0)).transform(Eh)   # (n_heats, k)
                Z = np.pad(Z, ((0, 0), (0, N_PCS - Z.shape[1])), constant_values=np.nan)
                X = np.column_stack([Xb, Z[np.searchsorted(heats, h)]])
            for si, s in enumerate(seeds):
                tasks.append(delayed(m06._fit_predict)(X[tr], y[tr], [X[te]], s, params))
                meta.append((si, te))
        P = np.full((len(seeds), len(y)), np.nan)
        for (si, te), r in zip(meta, Parallel(n_jobs=m06.N_JOBS)(tasks)):
            P[si, te] = r[0]
        m06.leak("netl_every_row_predicted_once_per_seed", not np.isnan(P).any(), n=len(seeds))
        return P.mean(0)

    for label, keep in sets.items():
        d = nf[keep].reset_index(drop=True)
        y, h = d.y.to_numpy(float), d.heat.to_numpy()
        Xb = d[m07.FS["base_comp"]].to_numpy(float)
        Pb, Pd = loho(Xb, False, y, h), loho(Xb, True, y, h)
        pb = pd.Series(np.abs(Pb - y)).groupby(h).mean()
        pd_ = pd.Series(np.abs(Pd - y)).groupby(h).mean()
        if ref is not None and label in ref.index:
            m06.leak(f"m15_netl_{label}_base_reproduced", abs(np.abs(Pb - y).mean() - ref.loc[label].base_MAE) < 1e-6)
        cd = []
        for cs in CTRL_SEEDS:
            perm = np.random.default_rng(20_261_217 + cs).permutation(len(np.unique(h)))
            pc = pd.Series(np.abs(loho(Xb, True, y, h, perm) - y)).groupby(h).mean()
            cd.append(pc.mean() - pb.mean())
        dd = pd_.mean() - pb.mean()
        heats_with_img = int((he.loc[np.unique(h), "n_patches"] > 0).sum())
        rows.append({"setting": label, "heats": len(pb), "heats_with_patches": heats_with_img, "base_MAE": np.abs(Pb - y).mean(),
                     "dino_MAE": np.abs(Pd - y).mean(), "base_macro_MAE": pb.mean(), "dino_macro_MAE": pd_.mean(),
                     "d_macro(dino-base)": dd, "heats_improved": int((pd_ < pb).sum()), "heats_worse": int((pd_ > pb).sum()),
                     "wilcoxon_p": m06.safe_wilcoxon(pd_, pb), "ctrl_d_mean": float(np.mean(cd)),
                     "p_vs_shuffled": (1 + sum(c <= dd for c in cd)) / (1 + len(cd))})
        print(f"  NETL {label}: base {rows[-1]['base_MAE']:.2f} +DINOv2 {rows[-1]['dino_MAE']:.2f} p {rows[-1]['wilcoxon_p']:.3f} "
              f"({heats_with_img}/{len(pb)} heats have patches)")
    out = pd.DataFrame(rows)
    prim = out.setting.isin(["all_32", "clean_29"])
    out.loc[prim, "holm_p(2 primary)"] = m07.holm(out.loc[prim, "wilcoxon_p"]).to_numpy()
    return out


def netl_contrast_diagnostic(k: int = N_PCS) -> pd.DataFrame:
    """Acquisition-contrast confound (v1 B1 lesson): Spearman rho between DINOv2 PCs and the RAW image body's mean /
    std, at image level and at heat level (low-mag only; HR has no patches). Diagnostic only, never a feature."""
    from PIL import Image
    from scipy.stats import spearmanr
    meta = pd.read_csv(DATA / "metadata.csv")
    meta = meta[(meta.status == "ok") & (meta.scale_cohort == "100um_low_mag")]
    E, st = [], []
    for r in meta.itertuples(index=False):
        E.append(image_embeddings(read_gray(ROOT / r.clean_path), float(r.microns_per_px))["emb"].mean(0))
        raw = np.asarray(Image.open(ROOT / r.raw_path).convert("L"))[r.crop_top:r.crop_bottom, r.crop_left:r.crop_right].astype(float)
        st.append({"heat": r.heat_id, "raw_mean": raw.mean(), "raw_std": raw.std()})
    st = pd.DataFrame(st)
    he = st.groupby("heat")[["raw_mean", "raw_std"]].median()
    Eh = np.vstack([np.mean([e for e, h in zip(E, st.heat) if h == heat], 0) for heat in he.index])
    rows = []
    for level, X, S in (("image", np.asarray(E), st), ("heat", Eh, he)):
        Z = FoldTransform(k).fit(X).transform(X)
        for c in ("raw_mean", "raw_std"):
            res = [spearmanr(Z[:, i], S[c]) for i in range(Z.shape[1])]
            i = int(np.argmax([abs(r.statistic) for r in res]))
            rows.append({"level": level, "n": len(X), "raw_stat": c, "max_abs_rho": abs(res[i].statistic), "pc": i,
                         "p_uncorrected": res[i].pvalue})
    return pd.DataFrame(rows)


def headline(b2: pd.DataFrame, con: pd.DataFrame | None) -> list[str]:
    prim = b2[b2.setting.isin(["all_32", "clean_29"])]
    n_sig = int((prim["holm_p(2 primary)"] < 0.05).sum())
    out = [f"**Benchmark 2 verdict: {n_sig}/2 primary tests significant after Holm.**"]
    for r in b2.to_dict("records"):
        out.append(f"- {r['setting']}: {r['d_macro(dino-base)']:+.1f} MPa macro MAE ({r['heats_improved']} heats better / "
                   f"{r['heats_worse']} worse, {r['heats_with_patches']}/{r['heats']} heats have patches), Wilcoxon p "
                   f"{r['wilcoxon_p']:.3f}; shuffled-embedding control mean {r['ctrl_d_mean']:+.1f} MPa.")
    if con is not None:
        h = con[con.level == "heat"].max_abs_rho.max()
        i = con[con.level == "image"].max_abs_rho.max()
        out.append(f"- Contrast confound: max |rho| of DINOv2 PCs vs raw image mean/std = {i:.2f} (image) / {h:.2f} (heat); "
                   "v1 B1 stretch had 0.58 / 0.64, v1 `reordered` 0.28 / 0.47.")
    return out


def write_report(cov: pd.DataFrame | None, b1: pd.DataFrame | None, b2: pd.DataFrame | None,
                 con: pd.DataFrame | None = None) -> None:
    md = lambda d: "```\n" + d.to_string(index=False) + "\n```"
    lines = ["# v2 Phase 1 Track B: physical-scale DINOv2 features\n",
             f"Frozen `{MODEL_ID}` @ `{MODEL_REV[:7]}` (CLS), patches {PATCH_PX} px at a fixed physical pixel size, "
             f"max upscale {MAX_UPSCALE}x, per-image 1-99 % stretch, in-fold standardisation/PCA. microns_per_px and magnification "
             "set the resampling only; they are never model features (the UHCSDB scale probe is a leakage control).\n"]
    if b2 is not None:
        lines += headline(b2, con) + [""]
    audit_p = UHCS_DIR / "copy_audit.json"
    if b1 is None:
        lines += ["**Benchmark 1 (UHCSDB) not run:** the NIST original micrographs (hdl 11256/940) were unreachable "
                  "(404/502 to scripts and browsers on 2026-12-15), and the only local copy failed the unscaled-image audit below.\n"]
    if audit_p.exists():
        a = json.loads(audit_p.read_text())
        lines += ["## UHCSDB third-party copy audit\n",
                  f"Copy: a Kaggle repackaging (`For Training/Cropped/Croppedmicrograph<ID>.png` + `new_metadata.xlsx`), paired by ID "
                  f"with the authors' metadata (github.com/bdecost/uhcsdb, `data/uhcs-metadata.csv`). {a['ids_in_official_metadata']}/"
                  f"{a['images']} IDs are official micrograph IDs. Frame sizes: {a['shapes']} vs the documented 645 x 484 "
                  f"(645 x 446 after the {UHCS_BAR_PX} px data bar). Carbide isotropy over {a['particles']} particles in "
                  f"{a['spheroidite_images']} spheroidite images, mean ln(sigma_y/sigma_x): "
                  + ", ".join(f"{k} {v:+.3f}" for k, v in a["mean_ln_sy_over_sx"].items())
                  + " (stretch/squash = positive controls of a 7.8 % vertical resample)"
                  + ("; as-is image-level cluster bootstrap 95% CI [{:+.3f}, {:+.3f}], SE {:.3f}, {} resamples of {} images".format(
                      *a["as_is_image_bootstrap"]["ci95"], a["as_is_image_bootstrap"]["se"],
                      a["as_is_image_bootstrap"]["n_boot"], a["as_is_image_bootstrap"]["images"])
                     if "as_is_image_bootstrap" in a else "") + ".\n",
                  f"**Verdict: {a['verdict']}.** " + "; ".join(a["reasons"]) + ". The horizontal scale bar cannot calibrate "
                  "these images, so they are never used (`read_uhcs` also refuses any frame that is not 645 x 484).\n"]
    if cov is not None:
        lines += ["## Coverage (images / patches kept per target scale)\n", md(cov)]
    if b1 is not None:
        lines += ["\n## Benchmark 1: UHCSDB microstructure classification (StratifiedGroupKFold by sample_key)\n",
                  "Balanced accuracy / macro F1 on the same images and folds. `scale_probe` = log10(um/px) alone: if it is close to "
                  "DINOv2, the labels are mostly predictable from magnification and the classification is not evidence of "
                  "microstructure understanding.\n", md(b1)]
    if b2 is not None:
        lines += ["\n## Benchmark 2: NETL yield strength, leave-one-heat-out\n",
                  "Base = 07 `base_comp` (17 elements + T). +DINOv2 = 8 PCs of heat-pooled patch embeddings, PCA fitted on "
                  "training heats only. Heats without usable patches (HR at 0.5 um/px) get NaN. Primary = all_32, clean_29 "
                  f"(Holm over 2); low-mag rows descriptive. `p_vs_shuffled`: heat embeddings permuted ({len(CTRL_SEEDS)} seeds; "
                  f"floor {1 / (1 + len(CTRL_SEEDS)):.3f}).\n", md(b2)]
    if con is not None:
        lines += ["\n## Contrast confound diagnostic (low-mag NETL)\n",
                  "Spearman rho between DINOv2 PCs (fitted on all low-mag rows; diagnostic only) and the raw image body's mean/std.\n",
                  md(con)]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else ""
    t0 = time.perf_counter()
    if cmd == "stage-uhcs" and len(argv) > 2:
        return stage_uhcs(Path(argv[2]))
    if cmd == "coverage":
        coverage()
        return 0
    if cmd == "audit-uhcs-copy" and len(argv) > 2:
        return 0 if audit_uhcs_copy(Path(argv[2]))["verdict"] == "accept" else 1
    if cmd in ("uhcs", "netl", "all"):
        cov = coverage()
        b1 = uhcs_benchmark() if cmd in ("uhcs", "all") else None
        b2 = netl_benchmark() if cmd in ("netl", "all") else None
        con = netl_contrast_diagnostic() if b2 is not None else None
        if con is not None:
            print(con.round(3).to_string(index=False))
        write_report(cov, b1, b2, con)
        print(f"done in {time.perf_counter() - t0:.0f}s")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
