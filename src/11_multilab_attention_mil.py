"""Phase 1.5 / Milestone 3 prep: Gated Attention MIL over physical-scale DINOv2 patches, NETL + EPFL (WSL GPU).

A specimen is a BAG of frozen DINOv2 patch embeddings (src/10's physical-scale patcher + SHA-256 cache, 0.50 um/px).
A Gated Attention MIL pool (Ilse et al. 2018, ICML, arXiv 1802.04712) learns which patches matter; its weights give
an attention-pooled specimen vector that replaces 10's plain mean pool. Downstream is IDENTICAL for both pools
(in-fold standardise + 8-PC PCA + 03's XGBoost, leave-one-heat-out, 5 seeds), so the comparison isolates the pooling.

Bags: NETL = one bag per heat (all its 100um_low_mag images; NETL has no specimen ids). EPFL = one bag per specimen
(= alloy x heat treatment; one SE electron image each); EPFL heats = alloys, so LOHO keeps an alloy's conditions together.

Run:
  # scratch venv (h5py; no torch needed):
  /root/epfl_scratch/venv/bin/python -I src/11_multilab_attention_mil.py stage-epfl-images
        # reads data/external/epfl_v2/micrographs.csv + the .h5oina maps -> data/external/epfl_v2/electron_images/*.npz
        # + inventory.csv (dimensions, um/px, square check, tilt, saturation, patches per target scale)
  # GPU venv (torch cu132 + transformers; no h5py needed):
  .venv/bin/python -I src/11_multilab_attention_mil.py netl       # Benchmark A only -> reports/_v2_multilab_attention_mil_netl_partial.md
  .venv/bin/python -I src/11_multilab_attention_mil.py multilab   # Benchmark B only -> reports/_v2_multilab_attention_mil_multilab_partial.md
  .venv/bin/python -I src/11_multilab_attention_mil.py all [--overlays]   # both -> reports/v2_multilab_attention_mil.md
  Only `all` writes the combined report; a partial command never touches it (or the other partial).
  V2_SMOKE=1 ... = 2 XGB seeds, 1 MIL seed, 2 control seeds.

Guardrails (CLAUDE.md "Magnification-confound strategy" + "Milestone 3 guardrails"), enforced in code:
  * microns_per_px / magnification / lab never enter a model: only the resampling factor (check_features + the MIL
    only ever sees embeddings and the tabular base columns).
  * Everything data-derived is fitted inside the training fold: patch-embedding standardisation, tabular
    standardisation, the MIL weights (incl. early stopping on an INNER split of training heats), PCA, XGBoost.
    When the inner split is active, the MIL's standardisers (patch embeddings, tabular mu/sd + missing-indicator
    columns, target mu/sd) are fitted on the inner-TRAINING heats only; the inner-validation heats only score epochs.
    The held-out heat's attention uses only its own patches and the fold's frozen weights (no target).
  * Embeddings come from 10's image_embeddings: cache key = SHA-256 of decoded pixels + patcher/model config.
  * Never upscale past MAX_UPSCALE (10's compute_physical_grid refuses; nothing here resizes on its own).
  * Attention overlays are written only under data/external/vision_cache/attn_overlays/ (gitignored).
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

try:  # torch only exists in the WSL GPU venv (and Windows CPU .venv); stage-epfl-images must run without it
    import torch
    from torch import nn
    _Module = nn.Module
except ImportError:  # pragma: no cover
    torch = nn = None
    _Module = object

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SMOKE = bool(os.environ.get("V2_SMOKE"))
REPORT = ROOT / "reports" / ("_v2_multilab_attention_mil_smoke.md" if SMOKE else "v2_multilab_attention_mil.md")
PARTIAL_CMDS = ("netl", "multilab")


def report_path(cmd: str) -> Path:
    """`all` -> the combined REPORT; a partial command -> its own file next to it, so it never replaces the combined
    report (or the other partial) with half the results."""
    if cmd == "all":
        return REPORT
    if cmd not in PARTIAL_CMDS:
        raise ValueError(f"no report for command {cmd!r}")
    return REPORT.with_name(f"_{REPORT.stem.lstrip('_')}_{cmd}_partial.md")
EPFL_DIR = DATA / "external" / "epfl"                      # raw Mendeley extraction (image_path is relative to it)
EPFL_V2 = DATA / "external" / "epfl_v2"                    # 08 export-epfl 3 tables
EPFL_IMG = EPFL_V2 / "electron_images"                     # stage-epfl-images output (npz + inventory.csv)


def _load(name: str, fname: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


V10 = _load("m10", "10_physical_scale_vision.py")         # patcher, cache, FoldTransform, check_features
CACHE_DIR = V10.CACHE_DIR
OVERLAY_DIR = CACHE_DIR / "attn_overlays"
TARGET_UM_PER_PX = V10.TARGET_UM_PER_PX                   # 0.50: the only target both labs share (see inventory)
INSPECT_TARGETS = (0.50, 0.25, 0.10)
EMB_DIM = 384
N_PCS = V10.N_PCS
SQUARE_TOL = 0.01
EPFL_CHANNEL = "SE"                                        # the only detector present in all 8 maps (316L, Al1.2: SE only)

# MIL: small and heavily regularised (22-26 heats). Fixed a priori, never tuned on outer folds.
MIL_CFG = {"proj_dim": 64, "attn_dim": 32, "tab_hidden": 32, "input_dropout": 0.25, "dropout": 0.25,
           "patch_dropout": 0.25, "lr": 1e-3, "weight_decay": 1e-2, "max_epochs": 300, "min_epochs": 20,
           "patience": 30, "inner_val_frac": 0.2, "huber_delta": 1.0}
MIL_SEEDS = [0] if SMOKE else [0, 1, 2]
CTRL_SEEDS = [0, 1] if SMOKE else list(range(5))
REF10 = {"low_mag_all_22": (70.906917, 64.368592), "low_mag_clean_19": (35.362927, 33.264366)}  # 10 report: base, DINOv2 macro
TAB_CLIP = 5.0                                   # |z| cap on standardised tabular inputs: a new lab can sit
                                                 # hundreds of training SDs away (EPFL: one T, one alloy family)


# ============================================================================ EPFL electron images (h5py, scratch venv)
def _h5val(ds):
    v = ds[()]
    v = v.tolist() if hasattr(v, "tolist") else v
    v = v[0] if isinstance(v, list) and len(v) == 1 else v
    return v.decode("utf-8", "replace") if isinstance(v, bytes) else v


def read_h5oina_electron_image(path: Path, channel: str = EPFL_CHANNEL) -> tuple[np.ndarray, dict]:
    """The embedded electron image of an Oxford .h5oina map: (H, W) array + its OWN calibration (not the EBSD step).
    Raises ValueError for a missing/ambiguous channel, a size mismatch, or non-square pixels (never resampled)."""
    import h5py
    with h5py.File(path, "r") as f:
        h = f["1/Electron Image/Header"]
        W, H = int(_h5val(h["X Cells"])), int(_h5val(h["Y Cells"]))
        sx, sy = float(_h5val(h["X Step"])), float(_h5val(h["Y Step"]))
        grp = f["1/Electron Image/Data"]
        if channel not in grp:
            raise ValueError(f"{path.name}: no {channel} electron image (have {list(grp)})")
        names = list(grp[channel])
        if len(names) != 1:
            raise ValueError(f"{path.name}: {len(names)} {channel} images, expected 1: {names}")
        flat = grp[channel][names[0]][()]
        meta = {"specimen_label": _h5val(h["Specimen Label"]), "x_step_um": sx, "y_step_um": sy, "height_px": H,
                "width_px": W, "tilt_deg": math.degrees(float(_h5val(h["Tilt Angle"]))), "detector": f"{channel}/{names[0]}",
                "magnification": float(_h5val(h["Magnification"])), "dtype": str(flat.dtype),
                "ebsd_step_um": float(_h5val(f["1/EBSD/Header/X Step"]))}
    if flat.size != H * W:
        raise ValueError(f"{path.name}: {flat.size} values for {H}x{W} cells")
    if not (sx > 0 and sy > 0) or abs(sx - sy) > SQUARE_TOL * sx:
        raise ValueError(f"{path.name}: non-square electron-image pixels {sx} x {sy} um")
    img = flat.reshape(H, W)
    if np.issubdtype(img.dtype, np.integer):
        meta["saturated_frac"] = float(np.mean(img >= np.iinfo(img.dtype).max))
    return img, meta


def grid_counts(h: int, w: int, um_per_px: float) -> dict:
    out = {}
    for t in INSPECT_TARGETS:
        _, c = V10.compute_physical_grid(h, w, um_per_px, t)
        out[f"s@{t}"] = round(um_per_px / t, 3)
        out[f"patches@{t}"] = len(c)                      # 0 with s > MAX_UPSCALE = refused, never upscaled
    return out


def stage_epfl_images() -> int:
    """Electron images of the 8 clean EPFL maps -> npz (gitignored) + inventory.csv. Asserts the internal Specimen
    Label still matches 08's export (the same rule as export-epfl: never match on filename alone)."""
    micro = pd.read_csv(EPFL_V2 / "micrographs.csv")
    EPFL_IMG.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in micro.itertuples(index=False):
        img, meta = read_h5oina_electron_image(EPFL_DIR / r.image_path)
        expect = r.notes.split("specimen label '")[1].rstrip("'")
        if meta["specimen_label"] != expect:
            raise ValueError(f"{r.image_path}: electron-image label {meta['specimen_label']!r} != export {expect!r}")
        np.savez_compressed(EPFL_IMG / f"{r.specimen_id}.npz", img=img, meta=json.dumps(meta))
        rows.append({"specimen_id": r.specimen_id, "heat_id": r.heat_id, "map": r.image_path, **meta,
                     **grid_counts(meta["height_px"], meta["width_px"], meta["x_step_um"])})
    inv = pd.DataFrame(rows)
    inv.to_csv(EPFL_IMG / "inventory.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(inv.drop(columns=["map", "dtype"]).to_string(index=False))
    print(f"total patches: " + ", ".join(f"{t} um/px {inv[f'patches@{t}'].sum()}" for t in INSPECT_TARGETS))
    return 0


def load_epfl_image(specimen_id: str) -> tuple[np.ndarray, dict]:
    with np.load(EPFL_IMG / f"{specimen_id}.npz") as z:
        return z["img"].astype(np.float32), json.loads(str(z["meta"]))


# ============================================================================ Gated Attention MIL (torch)
class GatedAttentionPool(_Module):
    """Gated attention pooling (Ilse, Tomczak & Welling 2018, eq. 9):

        a_k = softmax_k( w^T ( tanh(V h_k) * sigmoid(U h_k) ) ),   z = sum_k a_k h_k

    V, U: Linear(in_dim -> attn_dim); w: Linear(attn_dim -> 1). The tanh branch says how strongly a patch speaks, the
    sigmoid gate how much to trust it (tanh alone is nearly linear around 0 and saturates).
    """

    def __init__(self, in_dim: int, attn_dim: int = 32):
        super().__init__()
        self.V = nn.Linear(in_dim, attn_dim)
        self.U = nn.Linear(in_dim, attn_dim)
        self.w = nn.Linear(attn_dim, 1)

    def forward(self, h: "torch.Tensor", mask: "torch.Tensor | None" = None) -> tuple["torch.Tensor", "torch.Tensor"]:
        """h: (B, N, D) padded bags of patch features; mask: (B, N) bool, True = real patch (None = all real).

        Returns (z, a): z (B, D) attention-pooled bag vectors, a (B, N) weights >= 0 that sum to 1 over each bag's
        real patches and are exactly 0.0 on padding. Callers never pass a bag with zero real patches.
        """
        logits = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1)   # (B, N)
        if mask is not None:
            logits = logits.masked_fill(~mask, float("-inf"))      # exp(-inf) = 0.0 exactly: padding gets no weight
        a = torch.softmax(logits, dim=1)
        z = (a.unsqueeze(-1) * h).sum(dim=1)
        return z, a


class AttentionMILRegressor(_Module):
    """patch embeddings -> projector -> GatedAttentionPool -> z ; tabular -> 2-layer MLP ; concat -> linear -> y."""

    def __init__(self, in_dim: int, tab_dim: int, cfg: dict = MIL_CFG):
        super().__init__()
        self.project = nn.Sequential(nn.Dropout(cfg["input_dropout"]), nn.Linear(in_dim, cfg["proj_dim"]), nn.ReLU(),
                                     nn.Dropout(cfg["dropout"]))
        self.pool = GatedAttentionPool(cfg["proj_dim"], cfg["attn_dim"])
        self.tab = nn.Sequential(nn.Linear(tab_dim, cfg["tab_hidden"]), nn.ReLU(), nn.Dropout(cfg["dropout"]),
                                 nn.Linear(cfg["tab_hidden"], cfg["tab_hidden"]), nn.ReLU())
        self.head = nn.Linear(cfg["proj_dim"] + cfg["tab_hidden"], 1)

    def forward(self, bags, mask, tab, row_bag):
        z, a = self.pool(self.project(bags), mask)
        return self.head(torch.cat([z[row_bag], self.tab(tab)], dim=1)).squeeze(1), a


def pad_bags(bags: list[np.ndarray], device=None) -> tuple["torch.Tensor", "torch.Tensor"]:
    """list of (n_i, D) -> zero-padded (B, N_max, D) float tensor + (B, N_max) bool mask (True = real patch)."""
    if any(len(b) == 0 for b in bags):
        raise ValueError("empty bag: drop specimens without patches before MIL")
    n = max(len(b) for b in bags)
    X = np.zeros((len(bags), n, bags[0].shape[1]), np.float32)
    M = np.zeros((len(bags), n), bool)
    for i, b in enumerate(bags):
        X[i, :len(b)], M[i, :len(b)] = b, True
    return torch.from_numpy(X).to(device), torch.from_numpy(M).to(device)


def drop_patches(mask: "torch.Tensor", p: float, gen: "torch.Generator") -> "torch.Tensor":
    """Instance dropout (training only): drop each real patch with prob p, but always keep >= 1 per bag."""
    r = torch.rand(mask.shape, generator=gen, device="cpu").to(mask.device)
    r = torch.where(mask, r, torch.full_like(r, -1.0))
    keep = (r >= p) & mask
    keep[torch.arange(len(mask), device=mask.device), r.argmax(1)] = True
    return keep


def attention_stats(a: np.ndarray) -> dict:
    """Summary of one bag's attention weights (real patches only)."""
    a = np.asarray(a, float)
    n = len(a)
    ent = float(-(a[a > 0] * np.log(a[a > 0])).sum())
    return {"n_patches": n, "max_weight": float(a.max()), "eff_patches": float(1.0 / np.sum(a ** 2)),
            "norm_entropy": ent / math.log(n) if n > 1 else 1.0}


class FittedMIL:
    """An AttentionMILRegressor + the training-fold standardisers it was fitted with."""

    def __init__(self, model, emb_mu, emb_sd, tab_mu, tab_sd, tab_cols_nan, y_mu, y_sd, device, best_epoch):
        self.model, self.device, self.best_epoch = model, device, best_epoch
        self.emb_mu, self.emb_sd, self.tab_mu, self.tab_sd = emb_mu, emb_sd, tab_mu, tab_sd
        self.tab_cols_nan, self.y_mu, self.y_sd = tab_cols_nan, y_mu, y_sd

    def _bags(self, bags):
        return pad_bags([(b - self.emb_mu) / self.emb_sd for b in bags], self.device)

    def _tab(self, tab):
        return torch.from_numpy(prep_tab(tab, self.tab_mu, self.tab_sd, self.tab_cols_nan)).to(self.device)

    @torch.no_grad() if torch else (lambda f: f)
    def attention(self, bags: list[np.ndarray]) -> list[np.ndarray]:
        self.model.eval()
        X, M = self._bags(bags)
        _, a = self.model.pool(self.model.project(X), M)
        a = a.cpu().numpy()
        return [a[i, :len(b)] for i, b in enumerate(bags)]

    @torch.no_grad() if torch else (lambda f: f)
    def predict(self, bags, tab, row_bag) -> np.ndarray:
        self.model.eval()
        X, M = self._bags(bags)
        yz, _ = self.model(X, M, self._tab(tab), torch.as_tensor(row_bag, device=self.device))
        return yz.cpu().numpy() * self.y_sd + self.y_mu


def prep_tab(tab: np.ndarray, mu: np.ndarray, sd: np.ndarray, nan_cols: np.ndarray) -> np.ndarray:
    """Standardise with TRAINING mu/sd (clipped to +-TAB_CLIP), NaN -> 0 (= training mean), + missing indicators for columns that had NaN in
    training (B/N/O style missingness stays visible, as XGBoost sees it)."""
    Z = np.clip((tab - mu) / sd, -TAB_CLIP, TAB_CLIP)
    ind = np.isnan(tab[:, nan_cols]).astype(np.float32)
    return np.column_stack([np.nan_to_num(Z, nan=0.0), ind]).astype(np.float32)


def inner_val_heats(bag_heat: np.ndarray, seed: int, cfg: dict = MIL_CFG) -> set:
    """The training heats held back for early stopping (empty with < 3 heats or a 0 fraction). Depends only on the
    set of heat ids and the seed, never on any observation."""
    heats = np.unique(bag_heat)
    n_val = int(round(cfg["inner_val_frac"] * len(heats))) if len(heats) >= 3 else 0
    return set(np.random.default_rng(seed).choice(heats, n_val, replace=False)) if n_val else set()


def fit_standardisers(bags: list[np.ndarray], tab: np.ndarray, y: np.ndarray) -> dict:
    """Patch-embedding, tabular and target standardisers + tabular missing-indicator columns from the given
    (inner-training) observations only."""
    allp = np.concatenate(bags)
    with np.errstate(all="ignore"), warnings.catch_warnings():   # all-NaN columns (elements a lab never reports)
        warnings.simplefilter("ignore", RuntimeWarning)
        tab_mu, tab_sd = np.nanmean(tab, 0), np.nanstd(tab, 0)
    return {"emb_mu": allp.mean(0), "emb_sd": allp.std(0) + 1e-6, "tab_mu": np.nan_to_num(tab_mu),
            "tab_sd": np.where(np.nan_to_num(tab_sd) > 0, np.nan_to_num(tab_sd), 1.0),
            "nan_cols": np.where(np.isnan(tab).any(0))[0], "y_mu": float(y.mean()), "y_sd": float(y.std() + 1e-6)}


def fit_mil(bags: list[np.ndarray], bag_heat: np.ndarray, tab: np.ndarray, y: np.ndarray, row_bag: np.ndarray,
            seed: int, cfg: dict = MIL_CFG, device=None) -> FittedMIL:
    """Fit on TRAINING data only (every argument belongs to the training fold). Early stopping on an inner split of
    whole training heats; with < 3 training heats there is no inner split and min_epochs is used. With an inner
    split, every standardiser is fitted on the inner-training heats only (inner-validation observations can change
    the validation loss and the selected epoch, never the training statistics)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    val_heats = inner_val_heats(bag_heat, seed, cfg)
    row_heat = bag_heat[row_bag]
    tr_rows = np.where(~np.isin(row_heat, list(val_heats)))[0]
    va_rows = np.where(np.isin(row_heat, list(val_heats)))[0]
    tr_bag_idx = [i for i, h in enumerate(bag_heat) if h not in val_heats]
    st = fit_standardisers([bags[i] for i in tr_bag_idx], tab[tr_rows], y[tr_rows])
    y_mu, y_sd = st["y_mu"], st["y_sd"]

    model = AttentionMILRegressor(bags[0].shape[1], len(st["tab_mu"]) + len(st["nan_cols"]), cfg).to(device)
    fm = FittedMIL(model, st["emb_mu"], st["emb_sd"], st["tab_mu"], st["tab_sd"], st["nan_cols"], y_mu, y_sd, device, None)
    X, M = fm._bags(bags)
    T = fm._tab(tab)
    Y = torch.from_numpy(((y - y_mu) / y_sd).astype(np.float32)).to(device)
    RB = torch.as_tensor(row_bag, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.HuberLoss(delta=cfg["huber_delta"])
    tr_i, va_i = torch.as_tensor(tr_rows, device=device), torch.as_tensor(va_rows, device=device)
    best, best_state, best_epoch, bad = math.inf, None, cfg["min_epochs"], 0
    epochs = cfg["max_epochs"] if len(va_rows) else cfg["min_epochs"]
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        yhat, _ = model(X, drop_patches(M, cfg["patch_dropout"], gen), T, RB)
        loss_fn(yhat[tr_i], Y[tr_i]).backward()
        opt.step()
        if len(va_rows):
            model.eval()
            with torch.no_grad():
                v = float(loss_fn(model(X, M, T, RB)[0][va_i], Y[va_i]))
            if v < best - 1e-6:
                best, bad, best_epoch = v, 0, ep
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            elif ep >= cfg["min_epochs"]:
                bad += 1
                if bad >= cfg["patience"]:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    fm.best_epoch = best_epoch if len(va_rows) else epochs
    model.eval()
    return fm


# ============================================================================ bags
def netl_bags() -> dict[str, dict]:
    """One bag per NETL low-mag heat: all physical-scale patches of all its clean images (10's cached embeddings)."""
    meta = pd.read_csv(DATA / "metadata.csv")
    meta = meta[(meta.status == "ok") & (meta.scale_cohort == "100um_low_mag")]
    bags: dict[str, dict] = {}
    for r in meta.itertuples(index=False):
        out = V10.image_embeddings(V10.read_gray(ROOT / r.clean_path), float(r.microns_per_px))
        if not len(out["emb"]):
            continue
        b = bags.setdefault(r.heat_id, {"heat": r.heat_id, "lab": "NETL", "emb": [], "prov": []})
        b["emb"].append(out["emb"])
        b["prov"] += [{"image": r.clean_path, "um_per_px": float(r.microns_per_px), "y": int(y), "x": int(x)}
                      for y, x in out["coords"]]
    for b in bags.values():
        b["emb"] = np.concatenate(b["emb"]).astype(np.float32)
    return bags


def epfl_bags() -> dict[str, dict]:
    """One bag per EPFL specimen (alloy x HT): the patches of its staged SE electron image."""
    inv = pd.read_csv(EPFL_IMG / "inventory.csv")
    bags = {}
    for r in inv.itertuples(index=False):
        img, meta = load_epfl_image(r.specimen_id)
        out = V10.image_embeddings(img, meta["x_step_um"])
        if not len(out["emb"]):
            continue
        bags[r.specimen_id] = {"heat": r.heat_id, "lab": "EPFL", "emb": out["emb"].astype(np.float32),
                               "prov": [{"image": f"epfl:{r.specimen_id}", "um_per_px": meta["x_step_um"], "y": int(y),
                                         "x": int(x)} for y, x in out["coords"]]}
    return bags


def epfl_rows(ELEMENTS: list[str], TEMP: str) -> pd.DataFrame:
    spec = pd.read_csv(EPFL_V2 / "specimens.csv")
    mech = pd.read_csv(EPFL_V2 / "mechanical_tests.csv").merge(spec, on=["lab_id", "heat_id", "specimen_id"])
    f = pd.DataFrame({e: mech[e].to_numpy(float) if e in mech else np.full(len(mech), np.nan) for e in ELEMENTS})
    f[TEMP] = mech["test_temperature_C"].to_numpy(float)
    f["heat"], f["bag"], f["lab"] = mech.heat_id.to_numpy(), mech.specimen_id.to_numpy(), "EPFL"
    f["y"] = mech.yield_strength_MPa.to_numpy(float)
    return f


# ============================================================================ fold machinery
def tabular_modules():
    m07 = _load("m07", "07_v2_tmp_family_physics.py")
    return m07, m07.m06, m07.m03


def fold_pooled_vectors(bag_ids: list[str], bags: dict, rows: pd.DataFrame, base_cols: list[str], held: str | None,
                        train_heats: set, seeds=MIL_SEEDS, emb_override: dict | None = None):
    """Fit the MIL on the training heats' bags + rows (one model per seed), then attention-pool EVERY bag with those
    frozen weights. Returns (V (n_bags, D) attention-weighted means of the RAW embeddings, per-bag seed-averaged
    attention, direct MIL predictions for every row, best epochs)."""
    emb = emb_override or {k: bags[k]["emb"] for k in bag_ids}
    heat_of = np.array([bags[k]["heat"] for k in bag_ids])
    tr_bags = [i for i, k in enumerate(bag_ids) if heat_of[i] in train_heats]
    idx = {k: i for i, k in enumerate(bag_ids)}
    tr_rows = rows[rows.heat.isin(train_heats)]
    local = {bi: j for j, bi in enumerate(tr_bags)}
    att = [np.zeros(len(emb[k])) for k in bag_ids]
    direct = np.zeros(len(rows))
    epochs = []
    for s in seeds:
        fm = fit_mil([emb[bag_ids[i]] for i in tr_bags], heat_of[tr_bags], tr_rows[base_cols].to_numpy(float),
                     tr_rows.y.to_numpy(float), np.array([local[idx[b]] for b in tr_rows.bag]), seed=s)
        epochs.append(fm.best_epoch)
        for i, a in enumerate(fm.attention([emb[k] for k in bag_ids])):
            att[i] += a / len(seeds)
        direct += fm.predict([emb[k] for k in bag_ids], rows[base_cols].to_numpy(float),
                             np.array([idx[b] for b in rows.bag])) / len(seeds)
    V = np.vstack([a @ emb[k] for a, k in zip(att, bag_ids)])
    return V, att, direct, epochs


def pcs_for_rows(V: np.ndarray, bag_ids: list[str], bags: dict, train_heats: set, rows: pd.DataFrame) -> np.ndarray:
    """In-fold standardise + PCA of bag vectors (fitted on training bags only) -> (n_rows, N_PCS)."""
    tr = [i for i, k in enumerate(bag_ids) if bags[k]["heat"] in train_heats]
    Z = V10.FoldTransform(N_PCS).fit(V[tr]).transform(V)
    Z = np.pad(Z, ((0, 0), (0, N_PCS - Z.shape[1])), constant_values=np.nan)
    idx = {k: i for i, k in enumerate(bag_ids)}
    return Z[[idx[b] for b in rows.bag]]


def xgb_fold(Xtr, ytr, Xte, m06, params) -> np.ndarray:
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=min(m06.N_JOBS, len(m06.SEEDS)))(delayed(m06._fit_predict)(Xtr, ytr, [Xte], s, params)
                                                           for s in m06.SEEDS)
    return np.mean([r[0] for r in res], 0)


def run_splits(rows: pd.DataFrame, bags: dict, base_cols: list[str], splits: list[tuple[str, np.ndarray, np.ndarray]],
               arms=("base", "mean", "attn", "mil_direct"), perm: np.ndarray | None = None, keep_attention=False):
    """Generic outer loop. splits = [(name, train_row_mask, test_row_mask)]. Every fitted object sees training rows
    / heats only. perm (optional) permutes bag embeddings among bags (shuffled-embedding control)."""
    m07, m06, m03 = tabular_modules()
    params = {**m03.XGB_PARAMS}
    V10.check_features(base_cols)
    m06.leak("m11_no_lab_or_scale_feature", not any(c in ("lab", "bag", "heat") for c in base_cols), detail=str(base_cols))
    bag_ids = sorted(set(rows.bag))
    emb = {k: bags[k]["emb"] for k in bag_ids}
    if perm is not None:
        emb = {k: emb[bag_ids[p]] for k, p in zip(bag_ids, perm)}
    Vmean = np.vstack([emb[k].mean(0) for k in bag_ids])
    y = rows.y.to_numpy(float)
    Xb = rows[base_cols].to_numpy(float)
    P = {a: np.full(len(rows), np.nan) for a in arms}
    att_log, ep_log = [], []
    for name, trm, tem in splits:
        train_heats = set(rows.heat[trm])
        m06.leak("m11_test_heats_not_in_training", not (set(rows.heat[tem]) & train_heats), detail=name)
        Xtr_b, Xte_b = Xb[trm], Xb[tem]
        if "base" in arms:
            P["base"][tem] = xgb_fold(Xtr_b, y[trm], Xte_b, m06, params)
        if "mean" in arms:
            Z = pcs_for_rows(Vmean, bag_ids, bags, train_heats, rows)
            P["mean"][tem] = xgb_fold(np.column_stack([Xtr_b, Z[trm]]), y[trm], np.column_stack([Xte_b, Z[tem]]), m06, params)
        if "attn" in arms or "mil_direct" in arms:
            Va, att, direct, eps = fold_pooled_vectors(bag_ids, bags, rows, base_cols, name, train_heats, emb_override=emb)
            ep_log += eps
            if "attn" in arms:
                Z = pcs_for_rows(Va, bag_ids, bags, train_heats, rows)
                P["attn"][tem] = xgb_fold(np.column_stack([Xtr_b, Z[trm]]), y[trm], np.column_stack([Xte_b, Z[tem]]), m06, params)
            if "mil_direct" in arms:
                P["mil_direct"][tem] = direct[tem]
            if keep_attention:
                test_bags = set(rows.bag[tem])
                att_log += [(k, att[i]) for i, k in enumerate(bag_ids) if k in test_bags]
    return P, att_log, ep_log


def loho_splits(rows: pd.DataFrame):
    h = rows.heat.to_numpy()
    return [(held, h != held, h == held) for held in np.unique(h)]


def per_heat_mae(y, p, h) -> pd.Series:
    return pd.Series(np.abs(p - y)).groupby(np.asarray(h)).mean()


def compare(rows, P, a, b, m06) -> dict:
    y, h = rows.y.to_numpy(float), rows.heat.to_numpy()
    ma, mb = per_heat_mae(y, P[a], h), per_heat_mae(y, P[b], h)
    return {f"{a}_macro": ma.mean(), f"{b}_macro": mb.mean(), f"d({a}-{b})": ma.mean() - mb.mean(),
            "heats_better": int((ma < mb).sum()), "heats_worse": int((ma > mb).sum()), "wilcoxon_p": m06.safe_wilcoxon(ma, mb)}


# ============================================================================ Benchmark A: NETL low-mag
def netl_rows(m07, m03) -> tuple[pd.DataFrame, list[str]]:
    nf, _ = m07.netl_frame()
    base = m07.FS["base_comp"]
    d = nf[base + ["heat", "y", "scale_cohort"]].copy()
    d["bag"], d["lab"] = d.heat, "NETL"
    d["sensitivity"] = np.isin(d.heat, m03.SENSITIVITY_HEATS)
    return d, base


def benchmark_a(bags: dict) -> tuple[pd.DataFrame, list]:
    m07, m06, m03 = tabular_modules()
    nf, base = netl_rows(m07, m03)
    low = nf[nf.scale_cohort == "100um_low_mag"]
    sets = {"low_mag_all_22": low, "low_mag_clean_19": low[~low.sensitivity]}
    out, att_all = [], []
    for label, d in sets.items():
        d = d[d.bag.isin(bags)].reset_index(drop=True)
        m06.leak(f"m11_{label}_every_heat_has_a_bag", d.heat.nunique() == (22 if label.endswith("22") else 19))
        t0 = time.perf_counter()
        P, att, eps = run_splits(d, bags, base, loho_splits(d), keep_attention=(label == "low_mag_all_22"))
        att_all += att
        r = {"setting": label, "heats": d.heat.nunique(), "rows": len(d), **compare(d, P, "attn", "mean", m06)}
        r["base_macro"] = per_heat_mae(d.y, P["base"], d.heat).mean()
        r["p(attn vs base)"] = compare(d, P, "attn", "base", m06)["wilcoxon_p"]
        r["mil_direct_macro"] = per_heat_mae(d.y, P["mil_direct"], d.heat).mean()
        if not SMOKE:   # same rows, folds, seeds and features as 10's Benchmark 2: must reproduce its macro MAEs
            r["reproduces_10"] = bool(abs(r["base_macro"] - REF10[label][0]) < 1e-4 and abs(r["mean_macro"] - REF10[label][1]) < 1e-4)
        r["median_best_epoch"] = float(np.median(eps))
        ctrl = []
        for cs in CTRL_SEEDS:     # shuffled-embedding control: bags permuted among heats, MIL refitted per fold
            perm = np.random.default_rng(20_261_215 + cs).permutation(d.bag.nunique())
            Pc, _, _ = run_splits(d, bags, base, loho_splits(d), arms=("attn",), perm=perm)
            ctrl.append(per_heat_mae(d.y, Pc["attn"], d.heat).mean() - r["mean_macro"])
        r["ctrl_d(attn_shuffled-mean)"] = float(np.mean(ctrl))
        r["p_vs_shuffled"] = (1 + sum(c <= r["d(attn-mean)"] for c in ctrl)) / (1 + len(ctrl))
        out.append(r)
        print(f"  A {label}: base {r['base_macro']:.1f} | mean {r['mean_macro']:.1f} | attn {r['attn_macro']:.1f} "
              f"(p {r['wilcoxon_p']:.3f}) | MIL direct {r['mil_direct_macro']:.1f} | {time.perf_counter() - t0:.0f}s")
    out = pd.DataFrame(out)
    out["holm_p(2 primary)"] = m07.holm(out.set_index("setting").wilcoxon_p).to_numpy()
    return out, att_all


# ============================================================================ Benchmark B: NETL + EPFL
def multilab_rows() -> tuple[pd.DataFrame, list[str]]:
    m07, m06, m03 = tabular_modules()
    nf, base = netl_rows(m07, m03)
    netl = nf[nf.scale_cohort == "100um_low_mag"].drop(columns=["scale_cohort", "sensitivity"])
    epfl = epfl_rows(m06.ELEMENTS, m06.TEMP)
    rows = pd.concat([netl, epfl[base + ["heat", "bag", "lab", "y"]]], ignore_index=True)
    m06.leak("m11_heat_ids_unique_per_lab", rows.groupby("heat").lab.nunique().max() == 1)
    return rows, base


def benchmark_b(bags: dict) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    _, m06, _ = tabular_modules()
    rows, base = multilab_rows()
    rows = rows[rows.bag.isin(bags)].reset_index(drop=True)
    P, att, _ = run_splits(rows, bags, base, loho_splits(rows), keep_attention=True)
    y, h, lab = rows.y.to_numpy(float), rows.heat.to_numpy(), rows.lab.to_numpy()
    res = []
    for scope, m in (("all", np.ones(len(rows), bool)), ("NETL", lab == "NETL"), ("EPFL", lab == "EPFL")):
        d = rows[m].reset_index(drop=True)
        Pm = {k: v[m] for k, v in P.items()}
        r = {"split": "LOHO", "scope": scope, "heats": d.heat.nunique(), "rows": len(d)}
        for a in ("base", "mean", "attn", "mil_direct"):
            r[f"{a}_macro"] = per_heat_mae(d.y, Pm[a], d.heat).mean()
        if d.heat.nunique() >= 6:
            r["p(attn vs mean)"] = compare(d, Pm, "attn", "mean", m06)["wilcoxon_p"]
            r["p(attn vs base)"] = compare(d, Pm, "attn", "base", m06)["wilcoxon_p"]
        res.append(r)
    # leave-one-lab-out (diagnostic): train on one lab, predict the other
    for train_lab, test_lab in (("NETL", "EPFL"), ("EPFL", "NETL")):
        trm, tem = lab == train_lab, lab == test_lab
        Pl, _, _ = run_splits(rows, bags, base, [(f"LOLO_{test_lab}", trm, tem)])
        d = rows[tem].reset_index(drop=True)
        r = {"split": f"LOLO train {train_lab}", "scope": test_lab, "heats": d.heat.nunique(), "rows": len(d)}
        for a in ("base", "mean", "attn", "mil_direct"):
            r[f"{a}_macro"] = per_heat_mae(d.y, Pl[a][tem], d.heat).mean()
        res.append(r)
    return pd.DataFrame(res), contrast_and_lab_probe(rows, bags), att


def bag_raw_stats(bags: dict) -> pd.DataFrame:
    """Per-bag median of each image's raw (pre-stretch) mean / std: NETL raw BMP body, EPFL raw SE counts."""
    from PIL import Image
    meta = pd.read_csv(DATA / "metadata.csv").set_index("clean_path")
    out = []
    for k, b in bags.items():
        stats = []
        for img in sorted({p["image"] for p in b["prov"]}):
            if img.startswith("epfl:"):
                a = load_epfl_image(img[5:])[0]
            else:
                r = meta.loc[img]
                a = np.asarray(Image.open(ROOT / r.raw_path).convert("L"))[r.crop_top:r.crop_bottom, r.crop_left:r.crop_right]
            a = a.astype(float)
            stats.append((a.mean(), a.std()))
        s = np.median(np.array(stats), 0)
        out.append({"bag": k, "lab": b["lab"], "raw_mean": s[0], "raw_std": s[1]})
    return pd.DataFrame(out).set_index("bag")


def contrast_and_lab_probe(rows: pd.DataFrame, bags: dict) -> pd.DataFrame:
    """Diagnostics only (never features): (1) Spearman rho of mean-pooled PCs vs raw brightness/contrast, within each
    lab and pooled (stats z-scored per lab: detectors differ); (2) can the image PCs tell the labs apart (LOHO
    logistic regression, balanced accuracy)? 1.0 = images carry a lab fingerprint the downstream model could use."""
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    bag_ids = sorted(set(rows.bag))
    V = np.vstack([bags[k]["emb"].mean(0) for k in bag_ids])
    st = bag_raw_stats({k: bags[k] for k in bag_ids}).loc[bag_ids]
    lab = st.lab.to_numpy()
    out = []
    for scope in ("NETL", "EPFL", "pooled"):
        m = np.ones(len(lab), bool) if scope == "pooled" else lab == scope
        if m.sum() < 5:
            out.append({"diagnostic": "contrast_rho", "scope": scope, "n_bags": int(m.sum()), "note": "too few bags"})
            continue
        Z = V10.FoldTransform(min(N_PCS, m.sum() - 1)).fit(V[m]).transform(V[m])
        for c in ("raw_mean", "raw_std"):
            s = st[c].to_numpy(float)[m]
            if scope == "pooled":
                s = pd.Series(s).groupby(lab[m]).transform(lambda x: (x - x.mean()) / (x.std() + 1e-9)).to_numpy()
            res = [spearmanr(Z[:, i], s) for i in range(Z.shape[1])]
            i = int(np.argmax([abs(r.statistic) for r in res]))
            out.append({"diagnostic": "contrast_rho", "scope": scope, "n_bags": int(m.sum()), "stat": c,
                        "max_abs_rho": abs(res[i].statistic), "pc": i, "p_uncorrected": res[i].pvalue})
    heat = np.array([bags[k]["heat"] for k in bag_ids])
    pred = np.empty(len(bag_ids), object)
    for held in np.unique(heat):
        tr, te = heat != held, heat == held
        ft = V10.FoldTransform(N_PCS).fit(V[tr])
        pred[te] = LogisticRegression(max_iter=5000, class_weight="balanced").fit(ft.transform(V[tr]), lab[tr]).predict(ft.transform(V[te]))
    out.append({"diagnostic": "lab_probe_bal_acc (LOHO, mean-pool PCs)", "scope": "pooled", "n_bags": len(bag_ids),
                "max_abs_rho": balanced_accuracy_score(lab, pred)})
    return pd.DataFrame(out)


# ============================================================================ attention summaries + overlays
def attention_summary(att_log: list, bags: dict) -> pd.DataFrame:
    rows = []
    for k, a in att_log:
        prov = bags[k]["prov"]
        top = np.argsort(a)[::-1][:3]
        rows.append({"bag": k, "lab": bags[k]["lab"], **attention_stats(a),
                     "top3": "; ".join(f"{Path(prov[i]['image']).name}@({prov[i]['y']},{prov[i]['x']}) {a[i]:.3f}" for i in top)})
    return pd.DataFrame(rows)


def write_overlays(att_log: list, bags: dict) -> int:
    """For each bag: the image holding its top-weighted patch, at physical scale, patches shaded by weight.
    Written ONLY under OVERLAY_DIR (data/external/vision_cache/, gitignored)."""
    from PIL import Image, ImageDraw
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
    n = 0
    for k, a in att_log:
        prov = bags[k]["prov"]
        img_id = prov[int(np.argmax(a))]["image"]
        if img_id.startswith("epfl:"):
            img, meta = load_epfl_image(img_id[5:])
            mpp = meta["x_step_um"]
        else:
            img, mpp = V10.read_gray(ROOT / img_id), prov[int(np.argmax(a))]["um_per_px"]
        size_hw, _ = V10.compute_physical_grid(img.shape[0], img.shape[1], mpp)
        base = Image.fromarray((V10.stretch(V10.resample(np.asarray(img, np.float32), size_hw)) * 255).astype(np.uint8)).convert("RGB")
        layer = Image.new("RGBA", base.size)
        draw = ImageDraw.Draw(layer)
        amax = float(a.max())
        for i, p in enumerate(prov):
            if p["image"] == img_id:
                w = a[i] / amax
                draw.rectangle([p["x"], p["y"], p["x"] + V10.PATCH_PX - 1, p["y"] + V10.PATCH_PX - 1],
                               fill=(255, 64, 0, int(150 * w)), outline=(255, 255, 0, 255))
                draw.text((p["x"] + 4, p["y"] + 4), f"{a[i]:.3f}", fill=(255, 255, 255, 255))
        dest = (OVERLAY_DIR / f"{k.replace('/', '_')}.png").resolve()
        if OVERLAY_DIR.resolve() not in dest.parents:
            raise ValueError(f"overlay outside {OVERLAY_DIR}: {dest}")
        Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB").save(dest)
        n += 1
    print(f"wrote {n} attention overlays -> {OVERLAY_DIR}")
    return n


# ============================================================================ report
def write_report(a: pd.DataFrame | None, b: pd.DataFrame | None, diag: pd.DataFrame | None,
                 att: pd.DataFrame | None, path: Path | None = None, provenance: str = "") -> Path:
    """Write the markdown report to `path` (default: the combined REPORT, which needs both benchmarks)."""
    path = path or REPORT
    if path == REPORT and (a is None or b is None):
        raise ValueError(f"{REPORT.name} is the combined report: it needs Benchmark A and B (run `all`)")
    md = lambda d: "```\n" + d.to_string(index=False, float_format=lambda v: f"{v:.3f}") + "\n```"
    lines = ["# v2 Phase 1.5: Gated Attention MIL over physical-scale DINOv2 (NETL + EPFL)\n",
             f"Frozen `{V10.MODEL_ID}` patch CLS embeddings at {TARGET_UM_PER_PX} um/px (src/10 patcher + cache). Gated "
             f"attention MIL (Ilse et al. 2018) fitted per training fold (AdamW wd {MIL_CFG['weight_decay']}, dropout "
             f"{MIL_CFG['dropout']}, patch dropout {MIL_CFG['patch_dropout']}, early stopping on an inner split of training "
             f"heats, {len(MIL_SEEDS)} seed(s) averaged). Attention-pooled and mean-pooled vectors go through the SAME "
             f"in-fold {N_PCS}-PC PCA + XGBoost. microns_per_px and lab are never features.\n"]
    if path != REPORT:
        lines.insert(1, f"**PARTIAL report** ({'Benchmark A only' if b is None else 'Benchmark B only'}); the combined "
                        f"report is `{REPORT.name}` (`all`).\n")
    if provenance:
        lines.insert(1, provenance + "\n")
    inv_p = EPFL_IMG / "inventory.csv"
    if inv_p.exists():
        inv = pd.read_csv(inv_p)
        cols = ["specimen_id", "height_px", "width_px", "x_step_um", "y_step_um", "tilt_deg", "detector", "saturated_frac"]
        cols += [c for c in inv.columns if c.startswith(("s@", "patches@"))]
        lines += ["## EPFL electron images (SE channel of the .h5oina maps)\n",
                  "Patches per target scale under `compute_physical_grid` (max upscale "
                  f"{V10.MAX_UPSCALE}x; 0 with s > {V10.MAX_UPSCALE} = refused, never upscaled).\n", md(inv[cols])]
    if a is not None:
        lines += ["\n## Benchmark A: NETL low-mag, attention MIL vs mean pool (LOHO)\n",
                  "Per-heat macro MAE (MPa). Primary: attn vs mean on both settings (Holm over 2). `p_vs_shuffled`: bag "
                  f"embeddings permuted among heats and the MIL refitted ({len(CTRL_SEEDS)} seeds, floor "
                  f"{1 / (1 + len(CTRL_SEEDS)):.3f}). `mil_direct` = the MIL head's own prediction (descriptive).\n", md(a)]
    if b is not None:
        lines += ["\n## Benchmark B: NETL low-mag + EPFL (LOHO over both labs; leave-one-lab-out diagnostic)\n",
                  "EPFL yield strengths are computed from raw curves (+-10 %, see CLAUDE.md); EPFL heats = 4 alloys with 8 "
                  "specimen bags. Base = 17 elements + T (no heat-treatment column: within an EPFL alloy only the image "
                  "differs between conditions). Elements EPFL does not report stay NaN, so missingness can act as a lab "
                  "flag (as B/N/O did for HR in v1).\n", md(b)]
    if diag is not None:
        lines += ["\n## Confound diagnostics (never features)\n", md(diag)]
    if att is not None and len(att):
        lines += ["\n## Attention summaries (held-out bags, Benchmark B LOHO)\n",
                  "`eff_patches` = 1 / sum(a^2) (= n_patches for uniform attention); `norm_entropy` 1 = uniform.\n",
                  md(att.drop(columns=["top3"])), "\nTop-3 patches per bag:\n",
                  "\n".join(f"- {r.bag}: {r.top3}" for r in att.itertuples())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return path


def provenance(argv: list[str]) -> str:
    """Which code produced a report: the command, the SHA-256 of every script it executes (the WSL copy has no .git),
    and M11_PROVENANCE (free text, e.g. the git revision + diff the scripts were copied from)."""
    import hashlib
    files = ["11_multilab_attention_mil.py", "10_physical_scale_vision.py", "07_v2_tmp_family_physics.py",
             "06_v2_tabular_benchmark.py", "03_train_xgb.py"]
    sums = ", ".join(f"{f[:2]} {hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()[:12]}"
                     for f in files if Path(__file__).with_name(f).exists())
    note = os.environ.get("M11_PROVENANCE", "").strip()
    return (f"_Provenance: `python src/{Path(argv[0]).name} {' '.join(argv[1:])}`"
            f"{' (V2_SMOKE)' if SMOKE else ''}; script sha256[:12]: {sums}" + (f"; {note}" if note else "") + "._")


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else ""
    t0 = time.perf_counter()
    if cmd == "stage-epfl-images":
        return stage_epfl_images()
    if cmd in ("netl", "multilab", "all"):
        if torch is None:
            print("torch is required (WSL GPU venv)", file=sys.stderr)
            return 2
        nb = netl_bags()
        a = att_df = b = diag = None
        if cmd in ("netl", "all"):
            a, _ = benchmark_a(nb)
            print(a.round(3).to_string(index=False))
        if cmd in ("multilab", "all"):
            bags = {**nb, **epfl_bags()}
            b, diag, att = benchmark_b(bags)
            att_df = attention_summary(att, bags)
            _, m06, _ = tabular_modules()
            m06.OUT.mkdir(parents=True, exist_ok=True)
            att_df.to_csv(m06.OUT / "m11_attention_summary.csv", index=False)
            print(b.round(1).to_string(index=False))
            print(diag.round(3).to_string(index=False))
            if "--overlays" in argv:
                write_overlays(att, bags)
        write_report(a, b, diag, att_df, path=report_path(cmd), provenance=provenance(argv))
        print(f"done in {time.perf_counter() - t0:.0f}s")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
