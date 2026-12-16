# steel-yield-ai

## Project Goal
Build a multimodal AI that predicts **steel yield strength (MPa)** from:
- **Microstructure images** (grain size, phases), combined with
- **Tabular data** (chemical composition, heat treatment, test temperature).

## Layout
```
data/raw_images/        # original micrographs (untouched)
data/clean_images/      # scale-bar/text cropped, calibrated images
src/01_preprocess.py    # crop overlays, calibrate microns_per_px, write clean_images
src/02_extract_grains.py# Stage 1: grain metrics per image -> table
src/03_train_xgb.py     # Stage 2: XGBoost on grain metrics + tabular (Approach A)
src/04_train_fusion.py  # Approach B, stage B1: frozen MicroNet embeddings + controls (B2 skipped, see below)
src/05_make_report.py   # Phase 5: master comparison CSV/MD/PNG -> reports/ (runs on Windows)
src/06_v2_tabular_benchmark.py  # v2 Milestone 1 (WSL): steel_pp_v1 paper-grouped benchmark -> reports/v2_tabular_benchmark.md
src/07_v2_tmp_family_physics.py # v2 Milestone 1.5 (WSL): TMP features, families + Mondrian, pre-registered physics -> reports/v2_milestone15.md
src/09_calphad_physics.py # Phase 1 Track A (WSL): pycalphad equilibrium phase fractions + benchmark -> reports/v2_calphad_physics.md
src/10_physical_scale_vision.py # Phase 1 Track B (WSL GPU): frozen DINOv2 on physical-scale patches -> reports/v2_physical_scale_vision.md
src/predict.py          # CLI + shared library: prediction, range checks, TreeSHAP contributions, micrograph QC
src/qc_folder.py        # batch micrograph QC of a folder -> CSV (stdout/--out); reuses predict.analyze_micrograph; overlay names unique per batch (hash suffix on collision, CSV column overlay_file)
src/11_multilab_attention_mil.py # Phase 1.5 (WSL GPU): gated attention MIL over 10's DINOv2 patches, NETL + EPFL -> reports/v2_multilab_attention_mil.md
src/calibration.py      # universal microns_per_px: override > FEI/Zeiss/ImageJ/plain TIFF metadata > NETL footer; else unknown_calibration
src/08_multilab_ingest.py # validate a lab's 3-table bundle; export-netl (golden test); stage-epfl [--extract]; export-epfl
tests/                  # pytest (python -m pytest tests -q; Windows .venv has pytest); synthetic data only
app.py                  # Streamlit web UI (Windows .venv): imports src/predict.py, no ML logic of its own
Dockerfile, requirements-docker.txt, .dockerignore  # lightweight CPU image (predict/QC/app) for labs with NDA data
models/                 # saved model artifacts (gitignored; xgb_*_card.json = model cards for predict.py)
reports/                # tracked, GitHub-ready results (master_comparison.*)
data/metadata.csv       # written by 01: one row per image (alloy, heat_id, microns_per_px, scale_cohort, clean_path, status, ...)
data/grain_masks/       # Zenodo Grain.zip: train/val/test images + masks (segmentation training data)
data/grain_features.csv       # written by 02 (in WSL): 8 features per image + status/overlay_path
data/heat_grain_features.csv  # written by 02: per heat, <feature>_{mean,std,p90} + n_images/n_ok
data/overlays/, data/audit_<scale_cohort>.png  # 02 QA: per-image overlays, one raw|overlay pair per heat
```

## Environments & workflow
- **Edit here (Windows):** `C:\dev\steel-yield-ai` is the source of truth for `src/`, `CLAUDE.md`, `requirements.txt`, and everything under `data/` (raw downloads, tensile CSV, and the `01_preprocess.py` outputs `clean_images/` + `metadata.csv`). Run `01_preprocess.py` here (`.venv\Scripts\python src\01_preprocess.py`; CPU-only, needs only OpenCV/pandas).
- **Run GPU work in WSL2 (Ubuntu-24.04, user `root`):** `/root/steel-yield-ai` on the native ext4 filesystem (avoids slow 9P I/O on `/mnt/c`). Python 3.12 `.venv` with `torch 2.15.0+cu132` — **CUDA works on the RTX 5070 only here**. `import shap` also works here.
  - Push code + data one way, Windows -> WSL: `wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/steel-yield-ai/sync_to_wsl.sh` (mirrors `clean_images/` with `--delete`).
  - `models/` and training outputs are produced in WSL; never edit `src/` or `data/` inputs inside WSL (the next sync overwrites them).
  - **`02_extract_grains.py` and later run in WSL** (Smart App Control on Windows blocks `skimage.graph`'s compiled module). Pull their outputs back for review: `wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/steel-yield-ai/pull_from_wsl.sh` (feature CSVs, `audit_*.png`, `overlays/`). The push only sends input CSVs (`tensile*.csv`, `metadata.csv`, `scale_bar_overrides.csv`), so it never overwrites WSL-made outputs.
  - When calling `wsl.exe` from Git Bash, set `MSYS_NO_PATHCONV=1` and put multi-line commands in a script file: wsl re-parses arguments, which mangles nested quotes.
- **Windows `.venv`** (Python 3.13, CPU torch) exists but Smart App Control blocks CUDA torch and scikit-learn's `_loss` DLL (so `sklearn.linear_model` / `shap` fail). Don't rely on it for training.
- NASA `pretrained-microscopy-models` pins `segmentation-models-pytorch==0.2.1`, which forces **`timm==0.4.12`** (no ConvNeXt). `six` is required by its `pretrainedmodels` dependency. `opencv-python-headless` is deliberately uninstalled (conflicts with `opencv-python`; albumentations' pip-check warning about it is expected).

## Architecture Roadmap

### Approach A — Baseline (build first)
Two-stage hybrid:
1. **Stage 1 – Grain metrics** from micrographs using OpenCV / `scikit-image` (or segmentation models):
   - mean equivalent grain diameter `d` (microns)
   - Hall-Petch feature `d^(-1/2)`
   - grain size std and 90th percentile
   - grain aspect ratio
   - **Implemented in `02_extract_grains.py` (cohort-specific, shared 8-feature schema):**
     - `10um_high_mag` (HR): grains = uniform-gray BSE orientation-contrast patches; watershed (h-minima) + greedy RAG merge on mean gray; `mean_linear_intercept_um` on the grain-boundary map.
     - `100um_low_mag` (CPJ/P92/TAF): laths are ~1 px, so `d_*` describe **orientation domains (packets / prior-austenite grains)** from the structure-tensor orientation field (merge < 20°); `mean_linear_intercept_um` is measured on the **dark lath-boundary ridge network** (Sato), i.e. a finer scale than `d_um`.
     - Shared: `orientation_coherence` (structure tensor, 2.5 µm window), `precipitate_area_frac` (compact blobs, |residual| > 4 MAD). `d_*` and `aspect_ratio` (median) use interior regions only. All scales in µm via each image's `microns_per_px`.
     - Features therefore mean different physical things per cohort — another reason to report the `100um_low_mag` cohort separately.
   - **Known 02 limitations (audit 2026-12-14):** `precipitate_area_frac` misses most inclusions/stringers in `100um_low_mag` (25% of images = 0) — don't trust it there. Large HR pores (HR59/60/61/67) are not masked and get counted as grains. HR54's light matrix under-segments; HR60/HR61 fragment in scratched areas. `d_um` heat medians span only 1.2× (HR) / 1.4× (low-mag), so check whether the grain features add anything over the tabular baseline. Features correlate |ρ| 0.2–0.4 with raw image contrast.
2. **Stage 2 – Regression:** merge grain metrics with tabular features and train an **XGBoost Regressor**.
   - **Aggregate grain features per heat first** (mean, std, p90 across all micrographs of a heat), *then* join to the tensile rows. Heats with more photos (e.g. HR61: 50) must not outweigh heats with fewer (25).
   - **Always run a tabular-only baseline** (composition + test temperature, no grain features) side by side with the same folds, so the value of micrograph features is measured on MAE/RMSE/R².
   - Evaluate with **MAE (MPa)**, **RMSE (MPa)**, **R²**, and explain with **SHAP**.
   - **SHAP implementation:** use XGBoost's native TreeSHAP — `model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)` — **not** `import shap`. Output shape is `(n_samples, n_features + 1)`; the **last column is the bias** and each row sums to the raw prediction. Reason: keeps the code runnable on Windows, where Smart App Control blocks scikit-learn's `_loss` DLL that `import shap` pulls in.

### Approach B — Upgrade
End-to-end multimodal PyTorch model:
- Image branch: pretrained microscopy CNN backbone (**NASA MicroNet** or `timm` ResNet34 / ConvNeXt).
- Tabular branch: **2-layer MLP**.
- Fuse by concatenation, regress yield strength, train with **Huber Loss**.

## Strict Data & Physics Rules (non-negotiable)
1. **Calibrate pixels:** always convert pixel measurements with `microns_per_px` so all grain sizes are in real microns. `microns_per_px` is **measured per image** = (bar label µm, read from the footer) / (bar length px). Never a global constant: labels differ 10× between cohorts ("10µm" vs "100µm" at the same ~243 px), HR60 is 0.0549 vs 0.0412 µm/px for other HR, and bar lengths vary ±0.5% between sessions. An unreadable label must fail (`unknown_scale_label`), never default.
2. **Remove overlays:** always crop out microscope scale bars and text overlays before training. Downstream code reads only `data/clean_images/` via `data/metadata.csv`.
3. **No data leakage:** split train/test with `GroupKFold` grouped by `batch_id` = **`heat_id`** from `metadata.csv`, which equals the tensile CSV `Alloy` (e.g. `HR61-T1` — folders `HR61-B` and `HR61-B2` are the same heat; `CPJ-7`; `P92STD`). Join images to tensile rows on `heat_id == Alloy`. Use **Leave-One-Heat-Out** (`n_splits = n_heats`). Never use random image-level splits.
4. **Microstructure-safe augmentations only:** 90° rotations, horizontal/vertical flips, random crops. **No uncalibrated zooming/rescaling** (it changes apparent grain size).

## Dataset facts (DOE NETL, current download)
- Tensile CSV: `data/tensile-properties-from-jeffs-ml-sheet-20220208.csv` — 400 rows (row 362 blank), keyed by `Alloy` + `Temperature, [C]`. HR heats appear as `Alloy = HRxx-T1` with empty `Alloy ID`. 33 rows are replicate tests (same alloy + temperature).
- Images: 837 BMPs in 33 folders under `data/raw_images/` (HR from the first download; `cpj_alloys.zip`, `p92_alloys.zip` — the latter's `P92 OTHER/` wrapper was flattened on extraction). All are SEM backscatter, 592×630, gray stored as 3 channels, with a white title strip ("Electron Image N") and a white footer holding the scale bar. Micrograph body = rows 21–571 for every image; the bar is searched only in footer rows ≥572 (searching higher picks up dark particles).
- Folder → `Alloy` (= `heat_id`): dash/space-insensitive exact match (`CPJ7J` → `CPJ-7J`), the HR rule (`HRxx-<suffix>` → `HRxx-T1`), or `FOLDER_ALIASES` in `01_preprocess.py` (`P92` → `P92STD`). One folder's images pair with **every** test-temperature row of that heat.
- Matched: **32 heats, 250 labelled rows, 837 images**. 21 CSV alloys (149 rows) have no images (CPJ-7B…7N, CPJ-10A, JMP-*, HR62/63/64).
- **Two magnification cohorts** (`scale_cohort` column in `metadata.csv`):
  - `10um_high_mag`: HR only — 10 heats, 29 rows, 311 images, 0.041 µm/px (HR60: 0.055), field of view ~26×23 µm.
  - `100um_low_mag`: CPJ + P92 + TAF — 22 heats, 221 rows, 526 images, ~0.41 µm/px, field of view ~259×227 µm.
- **New alloy folders must work automatically:** 01/02 scan `data/raw_images/` dynamically and detect each image's body/footer/scale bar/label; the only per-name knowledge allowed is `FOLDER_ALIASES` and the HR rule in `01_preprocess.py`.

## 03 baseline facts (Approach A, 2026-12-14)
- Composition cells like `<0.010` (below detection limit; HR heats and JMP-05..08) are parsed as **half the detection limit**; blanks stay NaN (XGBoost missing handling). UTS / elongation / reduction of area are never inputs (same tensile test as the target).
- Micro features in 03 = the 8 **heat medians** (`<feature>_median` in `heat_grain_features.csv`). XGBoost params are fixed a priori (no tuning without nested CV); 5 seeds averaged; out-of-fold TreeSHAP.
- **Family proxy via missingness:** B, N, O are blank for 100% of HR rows, so in `all_32` they act as an "is HR" flag (B was #2 by |SHAP|). Treat `all_32` importance of B/N/O as family identity, not chemistry.
- **Suspect labels CPJ-4/5/6 — audited 2026-12-14, KEPT (unverifiable, not proven wrong):**
  - Evidence of mixed conditions: they are the only alloys in the CSV whose 100–550 °C UTS exceeds RT UTS (+53–82%; YS +44–65%). CPJ-4's two RT replicates differ by 71% in UTS (median replicate spread 0.5%). The 1389-MPa RT row matches the hot rows, the 813-MPa row doesn't.
  - No objective error: YS < UTS in every row; the 550→600 °C cliff also occurs in HR61/CPJ-2. The NETL Data in Brief (PMC9679698) only says "hot-rolled, normalized and tempered plate", tested in house. It has no per-alloy heat treatment, no unit-conversion notes and no errata, and is silent on multiple conditions per alloy.
  - Rule: they stay in the main benchmark; `03` reports a with/without sensitivity check (`SENSITIVITY_HEATS`, `models/sensitivity_cpj456.csv`). Do not drop them unless a source (e.g. Pei et al. 2021, Adv. Sci., doi 10.1002/advs.202101207, or NETL EDX metadata) confirms a different condition.
  - **Finding:** retrained without them, tabular-only and tabular+micro tie (low_mag MAE 31.6 vs 31.7; all_32 35.7 vs 35.2). The main-run micro "gain" (70.8→62.6) comes from these heats, not from microstructure generalising.
- CPJ-1 is checked and looks valid (monotonic decrease, normal YS/UTS 0.75–0.91); its large error is a genuine model miss.
- Results: `models/report.md` (metrics, worst heats, SHAP), `models/*.png`, `models/xgb_<setting>_<model>.json`.

## 04 B1 facts (frozen MicroNet, 2026-12-14)
- Weights: `resnet50_pretrained_microscopynet_v1.1.pth.tar` (NASA S3 URL from `pmm.util.get_pretrained_microscopynet_url('resnet50','micronet')`), cached in WSL `~/.cache/torch/hub/checkpoints/`. It is a plain torchvision ResNet50 state dict.
- Input convention (NASA classification notebook + `pmm.segmentation_training`): RGB in [0,1], then **ImageNet** mean/std. `pmm.util.get_special_preprocessing_fn`'s values are unused by NASA's own examples.
- `04_train_fusion.py --stage b1` imports 03 (loader, columns, params, seeds) and asserts its tabular rows reproduce 03 exactly. Embeddings are cached in `data/embeddings_micronet.npz`. Runtime is ~23 min, mostly the 20× shuffle controls (GIL-bound threads).
- **Result: FAIL.** MicroNet PCs add nothing:
  - all22: MAE 69.4 vs 70.8 tabular, Wilcoxon p 0.18; shuffled-embedding permutation p 0.19.
  - clean19: 31.64 vs 31.64, p 0.54; permutation p 0.33.
- `--photometric histmatch` (NLM h=10 on raw, then `match_histograms` to reference `P92/10`) **made the contrast leak worse**: max |ρ| vs raw std went 0.64 → 0.93 (heat level) and 0.58 → 0.90 (image level). Likely cause (unverified): a fixed-h denoise applied *before* normalization smooths low-contrast images relatively more, which leaves a sharpness fingerprint. B1 still FAILs: all22 71.0 vs 70.8 (p 0.73), clean19 31.5 vs 31.6 (p 0.86).
- **No-Chemistry diagnostic** (temperature ± MicroNet): images don't beat temperature-only (all22 histmatch 88.8 vs 95.2, p 0.63; stretch 84.2 vs 95.2 MAE but RMSE worse, p 0.11). Shuffled embeddings are far *worse* than temperature-only (~120). So "beats shuffles" alone is a weak bar there: random heat-level features let the trees overfit.
- Runtime: the whole leave-one-heat-out grid (90 jobs) runs in a spawn process pool, ~1 min. The `--photometric` modes have separate caches/outputs (`b1_<mode>_*`).
- `--photometric reordered` (stretch → NLM with h = 0.8 × the image's own Immerkær noise σ → histogram match to the fold's reference, processed identically):
  - Contrast leak mostly closed: image-level max |ρ| 0.28 (raw std) / 0.19 (raw mean), heat-level 0.47 / 0.25.
  - B1 still **FAILs**: all22 68.3 vs 70.8 (Wilcoxon p 0.050, shuffle permutation p 0.048); clean19 31.6 vs 31.6 (p 0.54, perm p 0.24).
  - No-Chemistry: 97.4 vs 95.2 temperature-only (worse); clean19 71.0 vs 75.4 (p 0.65).
  - Figures above are the 2026-12-15 rerun with training-fold-only references (stretch reproduced exactly); the pre-audit values (cohort-wide reference `P92/10`) are in `reports/regeneration_audit_905d370.md`.
- **DECISION (2026-12-14): B2 (end-to-end fine-tuned CNN) is skipped.** Rationale:
  - B1 failed the pre-registered criteria under all three photometric normalizations, including the one that closes the image-level contrast leak.
  - The classical grain features (03) also tie tabular on the clean cohort (31.7 vs 31.6).
  - With 22 heats (= 22 image labels), a fine-tuned CNN has more capacity to learn imaging-session fingerprints, not less.
  - Revisit only with more heats or higher-magnification images of the low-mag alloys.

## Literature check of CPJ-4/5/6 (2026-12-14)
- Pei et al., Adv. Sci. 2021, 8, 2101207 (PMC8655171, read via Europe PMC; OSTI accepted manuscript 1847250) gives no per-alloy heat treatment. It defers "detailed processing procedures" to its Supporting Information and to Jablonski & Hawk 2017.
  - It mentions CPJ4 only as the starting alloy of an inverse-design example; CPJ5/CPJ6 are not mentioned.
  - It also notes the raw SEM images "have low contrast with biased brightness" (their Fig. S1), consistent with our contrast confound.
- The Supporting Information (ADVS-8-2101207-s001.pdf) could not be fetched (Wiley 403, PMC captcha, Europe PMC timeout). **CPJ-4/5/6 remain unverifiable → kept, with the sensitivity check.** Next source to check by hand: that SI (Fig. S2 = mechanical data) or Jablonski & Hawk 2017.

## Phase 5 artifacts
- `src/predict.py`: tabular XGBoost CLI (default `all_32`, option `low_mag`).
  - Reads the `models/xgb_<setting>_tabular_card.json` written by 03 (feature order, training ranges, leave-one-heat-out metrics).
  - Flags out-of-range inputs, and flags in-sample alloys.
  - `--image` adds calibrated 02 QC stats that reproduce `grain_features.csv` exactly. It worked on Windows in the 2026-12-14 test despite the earlier skimage.graph block.
- `app.py` (Streamlit 1.68, Windows `.venv`; pyarrow imports fine under Smart App Control): `.venv\Scripts\python.exe -m streamlit run app.py` → http://localhost:8501.
  - All model logic is in `src/predict.py` (`design_matrix`, `range_status`/`check_inputs`, `predict`, `contributions`, `analyze_micrograph`). The CLI and the app share it, and CLI output stayed byte-identical through the refactor.
  - `range_status`: 'out' outside [lo, hi]; 'edge' within 5 % of the span from a bound (`EDGE_MARGIN`), except no lower edge for temperature (RT 24–25 °C sits on the 23.9 °C bound but is densely tested); constant features (lo == hi) never 'edge'. Only 'out' produces CLI notes.
  - Uploads are not persisted, and the README's live-demo text promises this. `run_qc` calls `analyze_micrograph(keep_overlay=False)`, which puts the clean PNG and the overlay in one temp folder that is deleted before returning; 02's `write_overlay` returns an absolute path for folders outside ROOT. There is no `st.cache_data`: only the last result is kept, in `st.session_state.qc_last`, and it is dropped when the image is cleared. The CLI keeps writing `data/overlays/predict/`.
  - Composition fields are `text_input`, not `number_input`: a cleared `number_input` falls back to 0.0, which would turn "missing" B/N/O (the HR-family flag) into 0 wt%. Text also accepts `<0.01` via `wt_pct`.
  - Smoke test: `streamlit.testing.v1.AppTest` (model switch, presets, out-of-range, blanks); `.claude/launch.json` holds the preview config.
- `src/05_make_report.py` (Windows): `reports/master_comparison.{csv,md}` and `reports/figures/*` (each < 1 MB, asserted) from the saved 03/04 outputs.

## Docker image (2026-12-15)
- `python:3.12-slim` + `requirements-docker.txt` (pinned: numpy, pandas, scipy, scikit-image, opencv-python-headless, `xgboost-cpu` == the cards' `xgboost_version`, streamlit, altair). No torch/timm/shap/sklearn: the image only predicts and runs QC, it never trains.
  - `xgboost-cpu`, not `xgboost`: the Linux `xgboost` wheel pulls `nvidia-nccl-cu12` (~300 MB). Bump it together with the model cards.
  - **No apt packages.** Headless OpenCV needs no libGL/GLib, and every wheel bundles its native libs (libgomp, OpenBLAS, codecs). `LD_DEBUG=files` over predict + QC + the app import loaded only glibc/libgcc/libstdc++/zlib + CPython's own libs. If a future wheel fails on slim with a missing `.so`, add only that package.
- Copies `src/ models/ examples/ reports/ app.py CONTRIBUTING_DATA.md`; non-root user `steel` (uid 10001); only `/app/data` is writable (predict.py `--image` overlays). Default CMD `python src/predict.py --help`, no ENTRYPOINT so any command can be run.
- `.dockerignore` repeats the `.gitignore` models whitelist, so a dev checkout with a full `models/` builds the same image as a fresh clone.
- Docs (`CONTRIBUTING_DATA.md`, "Run locally with Docker"): `--network none` for predict/QC, `-v ...:/data:ro`, app published on `127.0.0.1:8501` only.
- Docker is not installed on the dev machine (Windows or WSL): the image was validated by replaying its steps in a clean Python 3.12 venv in WSL, not by `docker build`.

## Multi-lab ingest (calibration.py + 08, 2026-12-15)
- `calibration.calibrate(path, microns_per_px=None, gray=None)` -> `{microns_per_px, source, crop_box, status, detail}`. A source that is present but unusable (an FEI tag without PixelWidth, an override <= 0, non-square pixels, a value outside 1e-5..100 µm/px) fails with `unknown_calibration`; it does not fall through to the next source.
  - ImageJ `unit=pixel` means "uncalibrated" and blocks the generic XResolution path (ImageJ also writes dpi-like tags).
  - Plain TIFF (`generic_tiff_um_per_px`, user-written policy): trusted **only with ResolutionUnit = 3 (cm)**, both X/YResolution present and square within 1 % -> 10000 / XResolution. Inch units are rejected (72/96/300-dpi print defaults: 300 dpi = 84.7 µm/px would pass the plausibility range). Unit "none" is rejected too. A rejected plain TIFF returns None and falls through to the footer / `unknown_calibration`; it does not fail with its own message.
  - The NETL footer path copies 01's measurement line by line (01 itself is untouched). Golden result: **837/837 identical `microns_per_px` and `crop_box`** vs `metadata.csv` (2026-12-15).
- 3-table schema (`specimens`, `mechanical_tests`, `micrographs`; keys `lab_id`, `heat_id`, `specimen_id`; element columns = wt%, `<x` allowed). Validator exit codes are the same as `qc_folder.py` (0 / 1 errors / 2 missing-or-empty table). Elongation is only `>= 0` (warning above 100 %); reduction of area must be 0–100.
- `export-netl` -> `data/external/netl_v2/` (main checkout, gitignored): 53 specimens (one per heat; NETL has no specimen ids), 399 tests, 837 micrographs (`image_path` relative to `data/raw_images`). VALID; 1 warning: **HR60-T1 at 650 °C has 129.4 % elongation (RA 85.9 %)**. It is kept as real: other HR heats reach 60–94 % at 650 °C.
## EPFL Mendeley data, read-only exploration (2026-12-15)
- Location: `data/external/epfl/` in the main checkout (gitignored), extracted into `mechanical/` and `ebsd_maps/`. The 7 EDS `.raw` cubes (0.3–1.2 GB each) were not extracted. Per-map summary: `ebsd_map_summary.csv`. h5py and openpyxl are installed only in a throwaway WSL venv `/root/epfl_scratch/venv`, not in the project venvs.
- **Naming:** `<x>p` = alloy (316L + x %, presumably wt% Al: bcc fraction rises with x: 0.8p ~0.4 %, 1.2p AB 38 %, 1.5p 72–78 % and 1.8p 94–97 % in AB/450/600 — **composition not in the data, unconfirmed**). Suffix = heat-treatment temperature (presumably °C); durations are not given. AB = as-built.
- **Tensile xlsx** (`tensile_all_dir_paper.xlsx`, sheet `long_machined_april`): 28 **raw** curves (Time s, Force N, Stroke mm, Ext.1 mm), with no summary YS/UTS table. 24 distinct alloy × HT conditions: 1_2p ×5, 1_5p ×5 (4 with two replicates from two series), 1_8p ×4, 2p ×4, 316LAl ×5, 316L ×1. `Sheet1` = 1305 unlabelled rows, 2 columns (both 0–0.12), unknown meaning.
  - **0.2 % yield in MPa cannot be computed from the file:** there is no cross-section area or extensometer gauge length anywhere. Elastic slopes also vary 2.5× (46–113 kN/mm) where one geometry and one modulus should be near-constant, and `1_5hp22_800`'s elastic segment is unusable (R² 0.21). Area and gauge length must come from the paper.
- **EBSD:** 26 `.h5oina` files = 25 acquisitions (`fig2/2p` and `fig8-9/single_LHT` share an analysis UID and identical Euler data). Step 0.05–0.65 µm, square. Phases: `Iron fcc`, `Iron bcc (old)` (+ Al-Fe in `fig2/0_8p`). Each file has `1/EBSD/Header` (Specimen Label, X/Y Step, X/Y Cells, Phases) and an FSE `Electron Image` with its own step.
  - **The internal `Specimen Label` often contradicts the filename:** `fig2/1_5p` = `550deg_3h`; `fig2/1_8p` = `p2_flat_tensile`; `fig3/ebsd_1-8p` = `2p7_ebsd`; `fig2/2p` = an LHT map; `supp5/0_8p_800` = `0_8p_850`; `fig4/1_8p800_*` = `800_1h` / `800_5min`. Match on both name and label, never on the filename alone.
- **Paper** (Navarre et al., Addit. Manuf. 97 (2025) 104620, CC BY 4.0, doi 10.1016/j.addma.2024.104620; Mendeley doi 10.17632/6ck9wvyp2f.2). ScienceDirect blocks automated fetches (403) and Infoscience returns 405; the user supplied the PDF.
  - **Tensile:** ASTM E8-16a specimen 5, round, gauge length 10 mm, Ø 2.5 mm -> **A0 = 4.909 mm²**. LPBF then machined, 10 mm extensometer, 0.001 s⁻¹, room temperature, 3 specimens per condition (the file holds 1–2). V = loading along the build direction (Al0.8–1.8); H = perpendicular (Al1.5, Al1.8 only). The paper **does not state how YS was determined**. Its figures use true stress; true UTS and necking strain are in Supplementary Table S1 (not in the PDF).
  - **Heat treatments (Table 3):** A450 = 450 °C / 180 min, A600 = 600 °C / 60 min, A800 = 800 °C / 10 min, A1200 = 1200 °C / 10 min, all water-quenched. Other times in labels (`550deg_3h`, `800_1h`, `800_5min`) come from the exploratory 450–1200 °C × 10 min–3 h grid. 316LAl's 760 °C is not in Table 3 (duration unknown). LHT = in-situ laser heat treatment on 316L-Al2 (Figs 8–10).
  - **Composition (Table 1, wt%):** 316L powder = Fe bal., C 0.01, Cr 17.60, Mn 1.40, Mo 2.43, Ni 12.88, Si 0.51, N 0.08, O 0.05. Blends Al1 / Al2 are that powder diluted by 1 / 2 wt% Al. Alloy Al contents (0.8 / 1.2 / 1.5 / 1.8 / 2) are EDS bulk values after LPBF; the other elements per alloy are not given (dilution is a derivation). Bulk ferrite: Al0.8 1.9 %, Al1.2 38.2 %, Al1.5 85 %, Al1.8 95.8 %.
- **Data names decoded (checked against numbers in the paper text):** `1_2p` = Al1.2 V; `1-5p_…s` = Al1.5 **V**, `1_5hp…` = Al1.5 **H** (true UTS 1358 V / 1465 vs 1485 H); `1_8p…` = Al1.8 V; **`2hp…` = Al1.8 H** (its elongations 11.2 / 28.1 % are the paper's Al1.8 endpoints, and only Al1.5/Al1.8 were tested H); `316L_5` = 316L. `316LAl` = **probably Al0.8 V** (elongations 40–60 % vs the paper's 42.4–61 %; EBSD `fig2/0_8p` is internally `316L_al_ebsd`), unconfirmed.
- **Computed YS** (0.2 % offset, engineering, fitted elastic slope; scratch output in `data/external/epfl/tensile_computed.csv`). It reproduces the paper's *relative* values: Al1.5 AB V +552 vs paper +547 MPa over 316L; A450 strengthening +32.3 % vs +32 %. Absolute anchors are **6–9 % low**: 316L 395 vs 434, Al1.2 AB 647 vs 708, 316LAl AB 437 vs 467 (Al0.8). Cause unknown (replicate choice, real diameters, method).
  - Fitted moduli are 94–230 GPa (extensometer seating). A nominal E of 193 GPa shifts YS by up to 159 MPa (`1-5p_450s_2`, which broke at 1.2 %). `1_5hp22_800`'s elastic fit has R² 0.21.
  - Treat YS from this file as `ys_definition = "0.2% offset, computed from raw curve, nominal geometry"` with roughly ±10 % uncertainty.
- **Matching** (condition level: EBSD cubes are separate cross-sections, not the tensile bars; Fig 2 = as-built series, Fig 4 = Al1.8 furnace series):
  - **Clean: 8 conditions / 13 curves:** Al1.5 AB (map specimen 25 = `1_5hp25_AB`, + V), Al1.5 800 (22 = `1_5hp22_800`, + V), Al1.5 1200, Al1.8 600 / 800 (`zoom_retained`) / 1200 (each V + H), Al1.2 AB, 316L AB.
  - **Probable:** +2 Al1.5 450 / 600 (the map specimen numbers 24 / 23 are swapped vs `1_5hp23_450` / `1_5hp24_600`); +1 Al1.8 AB (`fig2/1_8p` labelled `p2_flat_tensile`); +4 Al0.8 AB / 450 / 600 / 1200 if `316LAl` = Al0.8.
  - **Excluded:** `fig2/1_5p` (labelled `550deg_3h`, but Fig 2 calls it as-built), the LHT maps, Al1.8 450 (brittle, no tensile), Al1.2 450–1200 (no EBSD).
  - EBSD calibration for export = `microns_per_px` = the header X Step of a map rendered 1 px per cell (calibration.py does not read `.h5oina`).
- **`export-epfl` (08, 2026-12-15)** -> `data/external/epfl_v2/` (gitignored): the 8 clean conditions only (`EPFL_CLEAN`: curve names + V/H, map path, expected internal Specimen Label, which is asserted on export). Needs openpyxl + h5py, so run it in the WSL scratch venv: `stage-epfl --extract` (zip-slip/symlink-checked; .raw EDS cubes skipped), then `export-epfl <out> --epfl-dir data/external/epfl`.
  - Tables: 8 specimens = alloy x HT (`heat_id` = alloy: `EPFL-316L`, `EPFL-316L-Al1.2/1.5/1.8` -> 4 heats, so heat-grouped splits keep an alloy's conditions together). Composition = Table 1 powder diluted by the EDS Al (`composition_basis = nominal`; reproduces the Al1/Al2 blend rows within 0.006 wt%). Test temperature 23 C (paper: "room temperature"). New optional column `loading_direction` (V/H).
  - YS = `tensile_from_curve` (0.2 % offset, engineering, fitted elastic slope over 15-45 % of max stress, linear interpolation at the crossing); `ys_definition` says "computed ... NOT a paper-reported value". UTS is engineering (paper: true).
  - **`curve_quality_issue` (user-written gate):** reject YS NaN/<= 0, elastic R2 < 0.98, YS >= UTS, E_fit outside 80-250 GPa. It drops `1_5hp22_800` (R2 0.21) and `2hp5_1200` (R2 0.974) -> **11 tests** (Al1.5 800 and Al1.8 1200 keep their V curve). `validate`: VALID, exit 0.
  - EBSD `microns_per_px` spans 0.095-0.65 um/px (7x) across the 8 maps: same magnification-confound rule as NETL (never a feature).

## v2 Milestone 1 facts (06, 2026-12-15)
- Data: `data/external/steel_pp_v1/` (literature-extracted YS with per-value provenance, CC BY 4.0, Zenodo doi 10.5281/zenodo.24231683) and `data/external/steelbench/` (aux training rows only). Gitignored, never redistributed; synced one way to WSL. Outputs in `models/v2/` (WSL, gitignored) and `reports/v2_tabular_benchmark.md`.
- Cohorts: YS, `measured_this_work`, `parsed_ok`, `specimen_type == "base"`, `ht_status == explicit`. `strict_base` 690 rows / 161 papers (no printed means); `broad_base` 1482 rows / 313 papers (+ printed means, one row per state, only for states without replicates). 11 rows with YS >= UTS are dropped and logged.
- **Leakage rules (v2):** split ONLY by paper: `GroupKFold(10, shuffle)` grouped by `source_id`, 5 seeds, v1's fixed XGBoost params, every fold asserts disjoint papers. Features are pure row-level functions of the state's own text (asserted). Composition stays NaN (no imputer). Aux data only in training folds. UTS/target never features. NETL heat ids must not appear in steel_pp text (0 hits). NETL is evaluated leave-one-heat-out only.
- Results (macro per-paper MAE, broad): predict-mean 343 -> composition + T 272 -> + physics 266 -> + heat treatment 252 (R2 0.39; vs comp-only p 0.0005). A random row split puts 93-96% of test rows in seen papers and fakes MAE 133 / 149 MPa (strict / broad) vs 263 / 250 grouped.
- Conformal 90% (paper-level calibration): coverage ~0.89-0.90, median width 1156 (strict) / 998 (broad) MPa.
- NETL transfer: zero-shot from steel_pp MAE 171-246 MPa (vs v1 NETL-only 62.1). Only 11 broad papers (47 rows) have 7-13% Cr. Joint training with that subset roughly ties the NETL-only model; the physics-descriptor gain on NETL was exploratory and is NOT confirmed under Holm correction (see 1.5).

## v2 Milestone 1.5 facts (07, 2026-12-15)
- `07_v2_tmp_family_physics.py` imports 06 (and 03) unchanged via `importlib` and asserts it reproduces them exactly (06 `comp_physics_ht` MAE + conformal widths; 03 NETL baselines 62.0752 / 35.6644 / 70.8132 / 31.6424). Needs 06's `models/v2/ablation_metrics.csv`, `conformal.csv`, `netl_joint_summary.csv` in WSL (full mode only). Runtime ~2.5 min; `V2_SMOKE=1` = 2-seed shakeout.
  - Modules loaded by file path are not importable in joblib's loky workers: 07 calls `cloudpickle.register_pickle_by_value(m06/m03)` (standalone `cloudpickle`; this joblib has no `joblib.externals.cloudpickle`).
- **TMP parsing** reads `processing_route` then `heat_treatment` in time order. `is_cold_worked` = cold work *retained* (no later austenitise/solution/intercritical/quench/CAL/CGL/anneal >= 600 C, or keyword-less soak >= 600 C with a hold time). `is_forged` = forging was the last hot deformation. Finish/coiling T are read designation -> HT -> route. Audit: `models/v2/m15_tmp_parse_audit.csv`.
  - Result: +TMP improves both cohorts (macro per-paper MAE strict 267.3 -> 250.0, p 0.0045; broad 251.6 -> 239.6, p 0.0014).
- **`assign_family()`** (user-written rules, composition only, `np.select` first match): austenitic (Cr >= 10.5 and Ni >= 6 or Ni_eq >= 0.6 Cr_eq) > tool/maraging (Ni >= 8 & C < 0.1, or C >= 0.3 & Cr+Mo+W+V >= 5) > ferritic_martensitic_cr (Cr >= 7) > ahss_mn_si (Mn >= 3, or Mn >= 1.5 & Si+Al >= 1) > carbon_low_alloy. High-C martensitic stainless (e.g. 420) lands in tool/maraging.
  - Broad papers: carbon 171, Mn/Si 86, austenitic 34, Cr 19, tool/maraging 6. The Cr family is below both the 25-paper specialist bar and the 20-paper Mondrian bar.
  - Specialists: no significant gain (pooled -5.1 MPa, p 0.058). Mondrian moves width between families but does not shrink it (strict 1069 global -> 1082; broad 963 -> 993 MPa); the ~1000 MPa width is within-family spread. tool/maraging (3-6 papers) is covered only ~55%.
- **Pre-registered physics_7** (8 Wilcoxon tests, Holm): 0 significant. Best: NETL all_32 -12.3 MPa (p 0.007, Holm 0.055), steel_pp broad comp-only -7.0 (p 0.015, Holm 0.108). With HT+TMP present the gain shrinks to +1.2 / -3.1 MPa. Random-combination controls never help (7/8 settings: physics beats all 10, but p floor 0.09). M1's uncorrected NETL physics gain is therefore not confirmed.
  - `solid_solution_MPa` uses 5544 MPa/wt% on total C+N, so ρ = 0.94 with C. The coefficient table is unverified against Pickering's text; W/V/Co/Nb values are assumptions.

## Audit 905d370 fixes (2026-12-15, `reports/code_audit_905d370.md`)
- 04: histogram references (histmatch/reordered) are chosen per fold from training heats only (`fold_references`); every image is embedded with each distinct fold reference. Embedding cache = `data/embeddings_micronet_cache/` (gitignored), one file per image keyed on pixel SHA-256 + mode + preprocessing config + reference pixels + weights-file SHA-256. Heat ids and raw stats are never cached. The old `data/embeddings_micronet_<mode>.npz` files are unused. Per-fold references: `models/fusion/b1_<mode>_fold_references.csv`.
- 11: `fit_mil` fits every standardiser on the inner-training heats only (`inner_val_heats` depends only on heat ids + seed). `netl` / `multilab` write `reports/_v2_multilab_attention_mil_<cmd>_partial.md`; only `all` writes the combined report, with a provenance line (command, script SHA-256s, `M11_PROVENANCE`).
- 06: SteelBench checks renamed `aux_grade_ids_disjoint_from_steel_pp_source_ids` / `aux_grade_ids_disjoint_from_test_source_ids` (ID-string disjointness only; underlying paper overlap unknown).
- app v2 tab: ladder bars and the processing-gain / leakage KPIs are read at run time from the report tables (`report_row`, cohort + metric checked); paper-grouped CV is described as held-out papers, not a new lab.
- Historical WSL outputs from before the reruns: `/root/steel-yield-ai_hist_905d370/`; rerun logs (command, date, script SHA-256): WSL `models/rerun_audit905/`.

## Milestone 3 guardrails (audit 2026-12-15)
- Any image normalization / histogram-matching reference (e.g. `P92/10`) must be chosen strictly inside each training fold, never from the full dataset.
- Embedding caches must be keyed on image content hashes (e.g. SHA-256 of the clean PNG), not on ordered filename lists.

## Phase 1 Track A: CALPHAD features (09, 2026-12-15)
- TDB: `data/external/calphad/steel_database_fix.tdb` = MatCalc mc_fe v2.059 (ODbL; gitignored, never commit). pycalphad 0.12.1 + pyarrow are in the WSL venv only. The "fix" file still fails pycalphad's grammar on 4 `BCC_DISL` lines (`REF:TEST KOZE10`); 09 patches it **in memory** (count asserted), the file is untouched. No `GP_MAT` in this TDB.
- Excluded phases: `BCC_DISL`, `H_BCC`, `ALN` (model-only / kinetic twin of `ALN_EQU`), `GRAPHITE`, `DIAMOND_A4` (else plain carbon steels give graphite instead of cementite).
- Elements (user decision): C and N always kept when reported > 0, others > 0.02 wt%, max 10 alloying elements by wt%; Fe balance; only the 17 v2 ELEMENTS (NETL too). No C or Mn reported -> NaN. Top-7-by-wt% was rejected: it dropped Nb + N from P92 (no MX / Z-phase) and C from 316L.
- MatCalc has no MX phase: NbC/VN = 2nd `FCC_A1` composition set, Cr2N = `HCP_A3`. 09 relabels vertices with x(C+N) > 0.25 as `FCC_A1#MX` / `HCP_A3#M2X` before bucketing. `bucket_phase_fractions` (user-written): MX/M2X/cementite/M23C6/M7C3/M6C/M3C2/WC/K_CARB -> carbide; LIQUID dropped; anything unknown -> other_precip (sigma, Z, G, AlN, MnS land there). The report's phase -> bucket audit lists every phase seen.
- T_high = aust_T else 1050 C; T_low = temper_T, else age_T, else test T > 300 C, else 600 C. 136 steel_pp rows have T_low < 673 K (below the TDB's optimised range). Fractions are equilibrium (316L: 10 % sigma at 600 C), i.e. driving forces, not the measured microstructure.
- Cache `data/external/calphad/calphad_features_cache.parquet` stores RAW phase dicts keyed by composition + T_high + T_low and a config hash (TDB bytes + exclusions + MX split), so re-bucketing never recomputes. 811 keys, 16 fork workers, ~1.8 keys/s, 9 min; 21 keys (2.6 %) non-converged -> NaN, 0 timeouts. Rerun with a warm cache: ~40 s.
- **Result: 0/3 significant after Holm.** steel_pp broad_base Comp+T+HT+TMP -0.7 MPa macro (p 0.64); NETL all_32 -8.1 (p 0.13); clean_29 -4.0 (p 0.38). Smaller than M1.5's physics_7 on NETL all_32 (-12.3). NETL has no HT text, so its CALPHAD block is a fixed function of composition + test T. The 5-seed permuted control has a p floor of 0.167.
- Tests: `tests/test_calphad_physics.py`. The pycalphad smoke tests (Fe-9Cr-0.1C, worker pool, timeout kill) skip without pycalphad/TDB; in WSL, copy `src/09*` + the test into `/root/steel-yield-ai` (sync_to_wsl.sh syncs from the main checkout, not a worktree).

## Phase 1 Track B: physical-scale DINOv2 (10, 2026-12-15)
- WSL venv: `transformers` 5.27.1 added (dry-run: no torch/numpy/timm change; timm stays 0.4.12 for NASA pmm). `facebook/dinov2-small` pinned to `ed25f3a`, safetensors only (Apache-2.0, 88 MB, HF cache). ~1100 patches/s fp16, 0.35 GB.
- `compute_physical_grid` (user-written): s = um_per_px / target; refuse invalid calibration, s > max_upscale (1.5), or < 1 patch; round() size; full centred non-overlapping grid. At 0.5 um/px NETL low-mag gives 4 patches/image (551x630 -> 453x519); HR shrinks ~12x -> 0 patches, which enforces the no-10x-resampling rule.
- Cache `data/external/vision_cache/`: key = SHA-256 of decoded pixels + patcher/model config (no filenames). Photometrics: per-image 1-99 % stretch + ImageNet constants; standardisation/PCA fitted in-fold.
- UHCSDB: `data/external/uhcsdb/uhcs-metadata.csv` = authors' export (github bdecost/uhcsdb @ c30ca7a, MIT): 1732 micrographs, per-image `micron_bar`/`micron_bar_px` (um/px x magnification = 190.4 +- 0.4 for all 1487 with both -> 10 refuses > 2 % mismatch), 47 `sample_key` groups, 7 microstructure labels (+ quality/crack/hole/indent/sample/figure, excluded). Data bar = bottom 38 px (authors' `mfeat.io`). NIST `micrographs.zip` (hdl 11256/940) returns 404/502 to curl and the in-app browser: download by hand, then `stage-uhcs`. `For Training/` + `new_metadata.xlsx` in that folder = Kaggle cropped copy (no calibration), to delete once NIST images are in.
- **Kaggle UHCSDB copy REFUSED (`audit-uhcs-copy`, 2026-12-15):** IDs and labels match the official metadata, but all 961 images are 645x481 (paper: 645x484 incl. the 38 px bar) and spheroidite carbides are anisotropic (mean ln(sy/sx) -0.058, 24.5k particles; a 1.078 vertical stretch -> +0.002). Non-square pixels -> the horizontal scale bar can't calibrate them. `read_uhcs` only accepts 645x484 frames. Benchmark 1 waits for the NIST originals.
- Label scale confound: classes are imaged at their own magnification (network ~98X, pearlite ~4910-7856X), so one target scale keeps few classes (0.5 um/px: 0 network, 1 pearlite). Benchmark 1 sweeps 0.05/0.25/0.5/1.0 um/px with a log(um/px)-only probe on the same folds.
- **Benchmark 2 (NETL, LOHO, base = 07 base_comp, 8 in-fold PCs of heat-pooled CLS): 0/2 significant after Holm.** all_32 -3.5 MPa macro (p 0.062), clean_29 -1.7 (p 0.19); low_mag_all_22 -6.5 (p 0.063) but shuffled embeddings also give -2.9 there. Contrast confound max |rho| 0.33 image / 0.43 heat (v1 stretch 0.58 / 0.64). Runtime ~50 s with a warm cache.

## Phase 1.5: Gated Attention MIL, NETL + EPFL (11, 2026-12-15)
- **EPFL images = the SE electron image inside each .h5oina** (`1/Electron Image/Data/SE`, flat int16, own `X/Y Step`, which is NOT the EBSD step: e.g. 0.278 vs 0.200 um/px). All 8 square; tilt header 0/20/70 deg; 2 images saturate (1.6 %, 0.6 % at 32767). 316L and Al1.2 have SE only (others also 5 FSE) -> SE is the shared channel; NETL is BSE, so lab = detector = alloy family.
  - `stage-epfl-images` (scratch venv, h5py) -> `data/external/epfl_v2/electron_images/*.npz` + `inventory.csv`; label checked against the export. The GPU venv needs no h5py.
  - Patches: 0.50 um/px 43 total (3 specimens have 1 patch), 0.25 168 (Al1.8 A600 refused, s 1.59), 0.10 only 316L. **0.50 is the only shared target:** NETL low-mag (~0.41 um/px) needs 1.64x at 0.25 -> refused.
- MIL: proj 64 -> gated attention (attn 32) + 2-layer tab MLP -> linear, Huber, AdamW wd 1e-2, dropout 0.25, patch dropout 0.25, early stopping on an inner split of training heats, 3 seeds averaged. Attention re-weights the RAW embeddings -> same in-fold 8-PC PCA + XGBoost as 10's mean pool. Standardised tabular inputs are clipped to +-5 SD (EPFL->NETL LOLO otherwise extrapolated to ~1e17 MPa).
- **Result: attention = mean pool.** Held-out attention is uniform (normalised entropy >= 0.998, eff. patches ~ n for every bag), so the attention-pooled vector is the mean pool plus noise. Benchmark A (reproduces 10 exactly): low_mag_all_22 attn 64.0 vs mean 64.4 (p 0.44), clean_19 33.4 vs 33.3 (p 0.92); Holm 0/2; shuffled-bag control p 0.167 (floor). MIL head direct: 104.7 / 79.4 MPa (worse than tabular 70.9 / 35.4).
- Benchmark B (26-heat LOHO, descriptive): all 92.0 base / 88.1 mean / 97.9 attn; NETL scope 68.6 / 59.8 / 58.0 (attn vs base p 0.014 uncorrected); EPFL scope 221 / 244 / 318 (images hurt). LOLO attn: 220 (train NETL -> EPFL) / 204 (train EPFL -> NETL). **Lab probe (LOHO logistic on mean-pool PCs) = 1.00**: images identify the lab. Contrast |rho| NETL 0.43, EPFL 0.64 (n 8). LOLO train-EPFL base 441 MPa (11 rows) is extrapolation, not evidence.
- These are the 2026-12-15 rerun with MIL standardisers fitted on inner-training heats only; pre-audit values are in `reports/regeneration_audit_905d370.md`.
- Runtime ~18 min (`all --overlays`); overlays (30 PNG, 16 MB) only in WSL `data/external/vision_cache/attn_overlays/`.

## Git / GitHub (Phase 6, 2026-12-14)
- Local repo on `main` with MIT `LICENSE` and a portfolio `README.md`. Not pushed yet; pushing is the user's call.
- Tracked: `src/`, `examples/`, `reports/`, the derived `data/*.csv` tables, and **only** the two tabular models + cards in `models/` (whitelisted in `.gitignore`). The NETL source data (`data/tensile*.csv`, `raw_images/`) is deliberately not redistributed.
- `.gitattributes` forces LF (`* text=auto eol=lf`): the `.sh` helpers run in WSL bash and break with CRLF under the global `core.autocrlf`.
- After re-running 05 or 01 on Windows, `git status` may show the regenerated files. Git normalizes their line endings, so only real changes appear as diffs.
- **Contrast leaks through the 1–99% stretch:** heat-level PC2 vs raw image std ρ = 0.64 (p 0.001); image-level |ρ| up to 0.58. Stretching rescales the histogram but keeps the acquisition fingerprint (noise amplified in low-contrast images, histogram shape). B2 needs stronger photometric invariance (e.g. histogram matching/CLAHE plus noise jitter), or it will learn imaging sessions.

## Magnification-confound strategy (non-negotiable)
Magnification is perfectly confounded with alloy family (every HR image is ~10× higher magnification than every CPJ/P92/TAF image), so a model can learn "zoom level → strength" instead of microstructure.
1. **Do NOT resample images ~10× across cohorts** to equalize µm/px — downsampling HR destroys its resolution and upsampling CPJ invents detail. (Small within-cohort corrections are fine, e.g. HR60's 0.055 → 0.041 µm/px.)
2. **Never pass `microns_per_px`** (or `scale_cohort`, `fov_*`, `bar_px`, `label_px`, `scale_bar_um`) **as a model feature** — they leak alloy family. Use them only to convert pixel measurements into µm.
3. **`03_train_xgb.py` (Approach A):** report Leave-One-Heat-Out CV metrics (MAE, RMSE, R²) for BOTH (a) all 32 heats and (b) the 22-heat `100um_low_mag` cohort (CPJ + P92 + TAF, 221 rows) separately, each with and without grain features (tabular-only baseline).
4. **`04_train_fusion.py` (Approach B CNN):** train primarily on the uniform-scale `100um_low_mag` cohort so the CNN learns microstructure, not zoom level. Treat HR as a separate experiment.

## Target Open-Source Datasets & Resources
- **Paired images + yield strength (primary):** U.S. DOE NETL 9% Cr Steel Dataset
  - https://edx.netl.doe.gov/dataset/machine-learning-microstructures-9crsteel-data-in-brief
  - Data guide: https://pmc.ncbi.nlm.nih.gov/articles/PMC9679698/
- **Grain segmentation masks:** Zenodo Microscopy Bundle (`Grain.zip`) — https://zenodo.org/records/24402746
- **Pretrained microscopy backbone:** NASA MicroNet — https://github.com/nasa/pretrained-microscopy-models
