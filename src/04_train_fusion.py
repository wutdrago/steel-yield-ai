"""Approach B, stage B1: frozen NASA MicroNet (ResNet50) embeddings + XGBoost, with controls.

Cohort: 100um_low_mag only (uniform scale, native 0.41 um/px, no rescaling). Same leave-one-heat-out
folds, XGBoost params, seeds and tabular columns as 03 (imported from 03_train_xgb.py), scored in two views:
  all22   - all 22 low-mag heats (03 main benchmark)
  clean19 - retrained and scored without CPJ-4/5/6 (03 sensitivity variant c)

Model families (each family = base, base + MicroNet, controls):
  with_chem  tabular (composition + temperature; must reproduce 03 exactly)
             tab_micronet   tabular + K_PCS PCs of the per-heat MicroNet embedding (PCA fit inside each
                            fold on the training heats only)
             tab_contrast   control: tabular + per-heat median raw image brightness (mean) / contrast (std)
             tab_shuffled   control: tab_micronet with heat->embedding assignment permuted, N_SHUFFLES times
  no_chem    temp_only, temp_micronet, temp_shuffled - the same without composition: do micrographs carry
             strength signal that is merely redundant with chemistry, or none at all?

Photometric modes (--photometric), each with its own embedding cache data/embeddings_micronet_<mode>.npz:
  stretch    1-99 percentile stretch to [0, 1]
  histmatch  fixed-strength NLM denoise, then histogram matching to ONE cohort reference image (the image
             whose raw intensity CDF is closest to the cohort median CDF; chosen without labels).
             Fixed-h denoise on raw intensities turned out contrast-dependent (leak got worse).
  reordered  stretch -> NLM with h = 0.8 x each image's own post-stretch noise sigma (Immerkaer) ->
             histogram match to the same reference image, processed identically (default)
Then grey -> 3 channels -> ImageNet mean/std (MicroNet's convention) -> 8 rotations/flips of the full
551x630 body -> ResNet50 global-average-pool (2048-d) -> mean over D4 -> median over the heat's images.
Diagnostic: Spearman rho between embedding PCs and raw image brightness/contrast (image and heat level).

Outputs: models/fusion/b1_<mode>_*.csv and b1_<mode>_report.md.
Run in WSL:  python -B src/04_train_fusion.py --stage b1 --photometric reordered
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per pool worker; parallelism comes from processes

import argparse
import importlib.util
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr, wilcoxon
from skimage import exposure
from skimage.restoration import denoise_nl_means
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("xgb03", ROOT / "src" / "03_train_xgb.py")
x03 = sys.modules["xgb03"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x03)  # reuse 03's loader, columns, params, seeds and metrics verbatim

DATA, OUT = ROOT / "data", ROOT / "models" / "fusion"
COHORT = "100um_low_mag"
GROUP, TARGET, TEMP = x03.GROUP, x03.TARGET, x03.TEMP
VIEWS = {"all22": [], "clean19": x03.SENSITIVITY_HEATS}
K_PCS = 3            # fixed a priori (21 training heats -> keep the embedding to a few dimensions)
N_SHUFFLES = 20
NLM_H = 10           # light, fixed-strength denoise (02 used h=15 on the 10x finer HR images)
CLEAN_BAR_MPA = 31.642  # 03 tabular, retrained without CPJ-4/5/6 (models/sensitivity_cpj456.csv)

# MicroNet input convention, confirmed in NASA's examples/classification_models_example.ipynb and in
# pmm.segmentation_training.load_segmentation_model: RGB in [0, 1], then ImageNet mean/std.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


# ----------------------------------------------------------------------------- photometric normalization
def stretch01(gray: np.ndarray) -> np.ndarray:
    """1-99 percentile stretch to [0, 1] (rescales brightness/contrast, keeps noise level and histogram shape)."""
    g = gray.astype(np.float32)
    lo, hi = np.percentile(g, (1, 99))
    return np.clip((g - lo) / max(hi - lo, 1e-6), 0.0, 1.0)


def denoise(gray: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoising(gray, None, h=NLM_H, templateWindowSize=7, searchWindowSize=21)


def histmatch01(gray: np.ndarray, ref_denoised: np.ndarray) -> np.ndarray:
    """Denoise, then map the intensity distribution onto the reference's: every image gets the same
    histogram, so neither raw contrast nor histogram shape can identify the imaging session."""
    m = exposure.match_histograms(denoise(gray), ref_denoised)
    return np.clip(m.astype(np.float32) / 255.0, 0.0, 1.0)


_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def noise_sigma(x: np.ndarray) -> float:
    """Immerkaer (1996) fast noise std estimate (Laplacian-difference mask); needs no PyWavelets."""
    h, w = x.shape
    r = cv2.filter2D(x.astype(np.float32), -1, _IMMERKAER, borderType=cv2.BORDER_REFLECT)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(r).sum() / (6 * (w - 2) * (h - 2)))


def stretch_denoise01(gray: np.ndarray) -> np.ndarray:
    """Stretch first, then NLM with strength proportional to the image's own (post-stretch) noise level,
    so every image is denoised by the same *relative* amount (skimage's recommended h = 0.8 sigma)."""
    x = stretch01(gray)
    s = noise_sigma(x)
    return denoise_nl_means(x, h=0.8 * s, sigma=s, fast_mode=True, patch_size=5, patch_distance=6).astype(np.float32)


def reordered01(gray: np.ndarray, ref01: np.ndarray) -> np.ndarray:
    """stretch -> noise-scaled denoise -> histogram match to the identically processed reference."""
    return np.clip(exposure.match_histograms(stretch_denoise01(gray), ref01), 0.0, 1.0).astype(np.float32)


def _prep(path: str, mode: str, ref: np.ndarray | None) -> np.ndarray:
    """Photometric normalization of one image (module-level so the process pool can pickle it)."""
    gray = cv2.imread(str(ROOT / path), cv2.IMREAD_GRAYSCALE)
    return {"stretch": lambda: stretch01(gray), "histmatch": lambda: histmatch01(gray, ref),
            "reordered": lambda: reordered01(gray, ref)}[mode]()


def to_micronet_input(x01: np.ndarray) -> np.ndarray:
    """HxW [0, 1] -> 3xHxW float32 with the ImageNet channel normalization MicroNet expects."""
    x = np.repeat(x01[None], 3, axis=0)
    return ((x - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]).astype(np.float32)


def choose_reference(paths: list[str]) -> int:
    """Index of the image whose raw intensity CDF is closest (L1 = 1-D Wasserstein) to the cohort median CDF."""
    cdfs = np.stack([np.cumsum(np.bincount(cv2.imread(str(ROOT / p), cv2.IMREAD_GRAYSCALE).ravel(), minlength=256))
                     for p in paths]).astype(np.float64)
    cdfs /= cdfs[:, -1:]
    return int(np.abs(cdfs - np.median(cdfs, axis=0)).sum(axis=1).argmin())


# ----------------------------------------------------------------------------- embeddings
def image_table() -> pd.DataFrame:
    meta = pd.read_csv(DATA / "metadata.csv")
    meta = meta[(meta.status == "ok") & (meta.scale_cohort == COHORT)]
    return meta[["image_id", "heat_id", "clean_path"]].sort_values(["heat_id", "image_id"]).reset_index(drop=True)


def extract_embeddings(imgs: pd.DataFrame, mode: str) -> dict:
    cache = DATA / f"embeddings_micronet_{mode}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if list(z["image_id"]) == list(imgs.image_id):
            print(f"using cached {cache.relative_to(ROOT)}")
            return dict(z)
    import torch, torchvision
    import pretrained_microscopy_models as pmm
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available - run 04 in WSL")
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda")
    model = torchvision.models.resnet50(weights=None)
    url = pmm.util.get_pretrained_microscopynet_url("resnet50", "micronet")
    model.load_state_dict(torch.hub.load_state_dict_from_url(url, map_location="cpu", progress=False))
    model.fc = torch.nn.Identity()  # -> 2048-d global-average-pooled features
    model = model.eval().to(dev)

    ref_idx, ref = -1, None
    if mode in ("histmatch", "reordered"):
        ref_idx = choose_reference(list(imgs.clean_path))
        ref_gray = cv2.imread(str(ROOT / imgs.clean_path[ref_idx]), cv2.IMREAD_GRAYSCALE)
        ref = denoise(ref_gray) if mode == "histmatch" else stretch_denoise01(ref_gray)
        print(f"histogram reference: {imgs.image_id[ref_idx]}")
    paths = list(imgs.clean_path)
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 2), mp_context=mp.get_context("spawn")) as pool:
        x01s = list(pool.map(_prep, paths, [mode] * len(paths), [ref] * len(paths), chunksize=8))
    emb, raw_mean, raw_std = [], [], []
    with torch.inference_mode():
        for i, (p, x01) in enumerate(zip(paths, x01s)):
            gray = cv2.imread(str(ROOT / p), cv2.IMREAD_GRAYSCALE)
            raw_mean.append(gray.mean()); raw_std.append(gray.std())
            x = torch.from_numpy(to_micronet_input(x01)).to(dev)
            views = []
            for t in (x, torch.flip(x, dims=(-1,))):
                views += [torch.rot90(t, k, dims=(-2, -1)) for k in range(4)]
            f = [model(torch.stack(views[j::2])) for j in (0, 1)]  # even k: HxW, odd k: WxH
            emb.append(torch.cat(f).mean(0).float().cpu().numpy())
            if (i + 1) % 100 == 0:
                print(f"  embedded {i + 1}/{len(imgs)} images")
    z = {"image_id": imgs.image_id.to_numpy(str), "heat_id": imgs.heat_id.to_numpy(str),
         "emb": np.stack(emb).astype(np.float32), "raw_mean": np.array(raw_mean), "raw_std": np.array(raw_std),
         "ref_image_id": np.array(imgs.image_id[ref_idx] if ref_idx >= 0 else "")}
    np.savez_compressed(cache, **z)
    return z


def heat_tables(z: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-heat median embedding (heat x 2048) and per-heat median raw brightness/contrast."""
    e = pd.DataFrame(z["emb"]).assign(heat_id=z["heat_id"]).groupby("heat_id").median()
    c = (pd.DataFrame({"heat_id": z["heat_id"], "img_raw_mean": z["raw_mean"], "img_raw_std": z["raw_std"]})
         .groupby("heat_id").median())
    return e, c


# ----------------------------------------------------------------------------- leave-one-heat-out
def loho(df: pd.DataFrame, cols: list[str], extra: tuple | None) -> np.ndarray:
    """03's leave-one-heat-out loop with optional heat-level extras:
    None | ("static", heat-indexed DataFrame) | ("pca", heat x 2048 embedding, PCA fit on training heats)."""
    heats = df[GROUP].to_numpy()
    y = df[TARGET].to_numpy(float)
    pred = np.zeros(len(df))
    for h in np.unique(heats):
        te, tr = heats == h, heats != h
        X = df[cols]
        if extra is not None:
            kind, tab = extra
            if kind == "pca":
                p = PCA(n_components=K_PCS).fit(tab.loc[np.unique(heats[tr])].to_numpy())
                tab = pd.DataFrame(p.transform(tab.to_numpy()), index=tab.index,
                                   columns=[f"micronet_pc{i + 1}" for i in range(K_PCS)])
            X = pd.concat([X, tab.reindex(heats).set_axis(df.index)], axis=1)
        assert not x03.FORBIDDEN & set(X.columns)
        X = X.to_numpy(float)
        for seed in x03.SEEDS:
            m = xgb.XGBRegressor(**(x03.XGB_PARAMS | {"n_jobs": 1}), random_state=seed).fit(X[tr], y[tr])
            pred[te] += m.predict(X[te]) / len(x03.SEEDS)
    return pred


def _job(key: tuple, df: pd.DataFrame, cols: list[str], extra: tuple | None) -> tuple[tuple, np.ndarray]:
    return key, loho(df, cols, extra)  # module-level so the process pool can pickle it


def contrast_diagnostic(z: dict, emb_h: pd.DataFrame, con_h: pd.DataFrame) -> pd.DataFrame:
    """Spearman rho of embedding PCs (diagnostic PCA on all low-mag data) vs raw brightness/contrast."""
    out = []
    pi = PCA(n_components=K_PCS).fit_transform(z["emb"])
    ph = PCA(n_components=K_PCS).fit_transform(emb_h.to_numpy())
    for level, pcs, stats in [("image", pi, {"raw_mean": z["raw_mean"], "raw_std": z["raw_std"]}),
                              ("heat", ph, {"raw_mean": con_h.img_raw_mean.to_numpy(), "raw_std": con_h.img_raw_std.to_numpy()})]:
        for k in range(K_PCS):
            for s, v in stats.items():
                r = spearmanr(pcs[:, k], v)
                out.append({"level": level, "pc": f"pc{k + 1}", "raw_stat": s, "spearman_rho": r.statistic, "p": r.pvalue})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- stage B1
FAMILIES = {"with_chem": ("tabular", "tab_micronet", "tab_shuffled"),
            "no_chem": ("temp_only", "temp_micronet", "temp_shuffled")}


def run_b1(mode: str) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    imgs = image_table()
    z = extract_embeddings(imgs, mode)
    emb_h, con_h = heat_tables(z)
    rows, elements = x03.load_rows()
    rows = rows[rows.scale_cohort == COHORT]

    jobs, frames = [], {}
    for view, drop in VIEWS.items():
        df = rows[~rows[GROUP].isin(drop)].reset_index(drop=True)
        heats = sorted(df[GROUP].unique())
        assert set(heats) <= set(emb_h.index), "every labelled heat needs images"
        frames[view] = df
        e = emb_h.loc[heats]
        for fam, cols in {"with_chem": x03.tabular_columns(df, elements), "no_chem": [TEMP]}.items():
            base, b1, shuf = FAMILIES[fam]
            jobs += [((view, base, -1), df, cols, None), ((view, b1, -1), df, cols, ("pca", e))]
            if fam == "with_chem":
                jobs.append(((view, "tab_contrast", -1), df, cols, ("static", con_h.loc[heats])))
            for i in range(N_SHUFFLES):
                perm = np.random.default_rng(1000 + i).permutation(len(heats))  # same permutations in both families
                jobs.append(((view, shuf, i), df, cols, ("pca", e.iloc[perm].set_axis(e.index))))
    workers = max(1, min(len(jobs), (os.cpu_count() or 2) - 2))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        preds = dict(pool.map(_job, *zip(*jobs)))
    print(f"{len(jobs)} leave-one-heat-out jobs on {workers} processes")

    met, heat_rows, shuf_rows = [], [], []
    for view, df in frames.items():
        y = df[TARGET].to_numpy(float)
        def heat_mae(p):
            return pd.Series(np.abs(p - y), index=df.index).groupby(df[GROUP]).mean()
        for fam, (base, b1, shuf) in FAMILIES.items():
            singles = [base, b1] + (["tab_contrast"] if fam == "with_chem" else [])
            ph = pd.DataFrame({m: heat_mae(preds[(view, m, -1)]) for m in singles})
            for m in singles:
                w = None if m == base else wilcoxon(ph[m], ph[base])
                met.append({"view": view, "family": fam, "model": m, "n_heats": df[GROUP].nunique(), "n_rows": len(df),
                            **x03.metrics(y, preds[(view, m, -1)]),
                            "heats_better_than_base": None if w is None else int((ph[m] < ph[base]).sum()),
                            "wilcoxon_p_vs_base": None if w is None else w.pvalue})
            s = pd.DataFrame([x03.metrics(y, preds[(view, shuf, i)]) for i in range(N_SHUFFLES)])
            shuf_rows.append(s.assign(view=view, family=fam, shuffle=range(N_SHUFFLES)))
            b1_mae = x03.metrics(y, preds[(view, b1, -1)])["MAE_MPa"]
            met.append({"view": view, "family": fam, "model": f"{shuf} (mean of {N_SHUFFLES})", "n_heats": df[GROUP].nunique(),
                        "n_rows": len(df), "MAE_MPa": s.MAE_MPa.mean(), "RMSE_MPa": s.RMSE_MPa.mean(), "R2": s.R2.mean(),
                        "shuffle_sd_MAE": s.MAE_MPa.std(),
                        "perm_p_micronet": (1 + (s.MAE_MPa <= b1_mae).sum()) / (N_SHUFFLES + 1)})
            heat_rows.append(ph.reset_index().assign(view=view, family=fam))
    met = pd.DataFrame(met)

    # the tabular baseline must reproduce 03 exactly (same rows, folds, params, seeds)
    ref = pd.read_csv(ROOT / "models" / "sensitivity_cpj456.csv")
    ref = ref[(ref.setting == "low_mag") & (ref.model == "tabular")].set_index("variant").MAE_MPa
    for view, variant in [("all22", "a_main_all_heats"), ("clean19", "c_retrained_without")]:
        got = met[(met.view == view) & (met.model == "tabular")].MAE_MPa.item()
        assert abs(got - ref[variant]) < 1e-6, f"tabular {view} MAE {got} != 03 {ref[variant]}"

    diag = contrast_diagnostic(z, emb_h, con_h)
    tag = f"b1_{mode}"
    met.to_csv(OUT / f"{tag}_metrics.csv", index=False)
    pd.concat(heat_rows).to_csv(OUT / f"{tag}_per_heat_mae.csv", index=False)
    pd.concat(shuf_rows).to_csv(OUT / f"{tag}_shuffles.csv", index=False)
    diag.to_csv(OUT / f"{tag}_contrast_diagnostic.csv", index=False)

    # contrast leak summary: max |rho| per level, this mode vs every other mode already run
    leak = []
    for f in sorted(OUT.glob("b1_*_contrast_diagnostic.csv")):
        d = pd.read_csv(f)
        for (lvl, stat), g in d.groupby(["level", "raw_stat"]):
            leak.append({"photometric": f.name.split("_")[1], "level": lvl, "raw_stat": stat,
                         "max_abs_rho": g.spearman_rho.abs().max()})
    leak = pd.DataFrame(leak).pivot_table(index=["level", "raw_stat"], columns="photometric", values="max_abs_rho")

    verdict = []
    for view in VIEWS:
        m = met[(met.view == view) & (met.family == "with_chem")].set_index("model")
        b1, tab, con = m.loc["tab_micronet"], m.loc["tabular"], m.loc["tab_contrast"]
        sh = m[m.index.str.startswith("tab_shuffled")].iloc[0]
        verdict.append({"view": view, "beats_tabular": b1.MAE_MPa < tab.MAE_MPa,
                        "wilcoxon_p<0.05": b1.wilcoxon_p_vs_base < 0.05,
                        "beats_contrast_control": b1.MAE_MPa < con.MAE_MPa,
                        "beats_shuffles(perm_p<0.05)": sh.perm_p_micronet < 0.05})
    verdict = pd.DataFrame(verdict)
    passed = bool(verdict.drop(columns="view").to_numpy().all())
    show = ["view", "model", "n_heats", "n_rows", "MAE_MPa", "RMSE_MPa", "R2", "heats_better_than_base",
            "wilcoxon_p_vs_base", "shuffle_sd_MAE", "perm_p_micronet"]
    ref_id = str(z.get("ref_image_id", ""))
    report = "\n".join([
        f"# Approach B, stage B1 - frozen MicroNet ResNet50 embeddings + XGBoost (100um_low_mag), photometric = {mode}\n",
        f"Embeddings: {len(imgs)} images, {emb_h.shape[0]} heats, 2048-d -> {K_PCS} PCs fit per fold on training heats."
        + (f" Histogram reference image: {ref_id} (NLM h={NLM_H} denoise first)." if ref_id else "")
        + f" XGBoost params/seeds identical to 03; the tabular rows reproduce 03 exactly (asserted)."
        f" Clean-cohort bar (03 tabular, without CPJ-4/5/6): {CLEAN_BAR_MPA} MPa.\n",
        "## Contrast leak: max |Spearman rho| of embedding PCs 1-3 vs raw image stats\n", leak.round(3).to_string(), "",
        "## Scoreboard - with chemistry\n", met[met.family == "with_chem"][show].round(4).to_string(index=False), "",
        "## Pass criteria (all must hold in both views)\n", verdict.to_string(index=False), "",
        f"**B1 verdict ({mode}): {'PASS' if passed else 'FAIL'}**\n",
        "## No-Chemistry diagnostic (temperature only vs + MicroNet)\n",
        met[met.family == "no_chem"][show].round(4).to_string(index=False), "",
        "## Embedding vs raw image brightness/contrast (Spearman)\n", diag.round(3).to_string(index=False), "",
        "## Per-heat MAE (MPa)\n", pd.concat(heat_rows).round(1).to_string(index=False)])
    (OUT / f"{tag}_report.md").write_text(report)
    print(report.split("## Embedding vs raw")[0])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=["b1"], required=True,
                    help="b1 = frozen MicroNet embeddings + controls (B2 fine-tuning only if B1 passes)")
    ap.add_argument("--photometric", choices=["stretch", "histmatch", "reordered"], default="reordered")
    args = ap.parse_args()
    return run_b1(args.photometric)


if __name__ == "__main__":
    sys.exit(main())
