# steel-yield-ai

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://steel-yield-ai.streamlit.app/) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25216180.svg)](https://doi.org/10.5281/zenodo.25216180)

**A leakage-controlled multimodal benchmark for predicting the yield strength (MPa) of 9 % Cr martensitic steels from SEM micrographs + chemical composition + test temperature.**

On alloys it has never seen, a tabular XGBoost model reaches **31.6 MPa MAE (R² = 0.917)** across the 19 clean low-magnification heats (leave-one-heat-out). Classical grain-size and texture metrics and frozen NASA MicroNet CNN embeddings were tested against shuffled-embedding, contrast-only and no-chemistry controls. Neither adds independent signal over chemistry: at 0.41 µm/px the micrographs mostly encode alloy family (already known from composition) and imaging contrast. Every apparent "image gain" traced back to one of the leaks documented below.

![Master comparison](reports/figures/master_comparison.png)

*Mean absolute error on held-out heats. Blue = all 22 low-mag heats; orange = the 19 heats left after removing three suspect-label heats (CPJ-4/5/6). Dashed lines = the no-image baseline; bars = shuffled-embedding control, mean ± 1 SD over 20 permutations. Full table: [`reports/master_comparison.md`](reports/master_comparison.md).*

---

## Key results

Cohort: 100 µm low-magnification micrographs (CPJ + P92 + TAF; 22 heats, 221 tensile tests, 526 images). All models share the same leave-one-heat-out folds, XGBoost hyper-parameters (fixed in advance, no tuning) and 5 averaged seeds.

| Model | MAE, all 22 heats | MAE, clean 19 heats | R², clean 19 | Verdict |
|---|---|---|---|---|
| **Tabular XGBoost** (composition + temperature) | 70.8 | **31.6** | **0.917** | baseline |
| + classical grain features (02, 8 heat medians) | 62.6 | 31.7 | 0.916 | the gain exists only while CPJ-4/5/6 are in training |
| + MicroNet B1 · percentile stretch | 69.4 | 31.6 | 0.910 | no better than shuffled (perm. p 0.19 / 0.33) |
| + MicroNet B1 · fixed denoise + histogram match | 71.0 | 31.5 | 0.917 | contrast leak *worse* (\|ρ\| 0.93); no gain (Wilcoxon p 0.73 / 0.86) |
| + MicroNet B1 · stretch → noise-scaled denoise → histogram match | 68.3 | 31.6 | 0.915 | leak mostly closed (\|ρ\| 0.28 image / 0.47 heat); all 22: Wilcoxon p 0.050, perm. p 0.048; ties on clean 19 (p 0.54) |
| control: raw brightness + contrast only | 71.3 | 32.6 | 0.902 | — |
| control: shuffled MicroNet (20 runs, reordered) | 71.3 ± 1.7 | 32.2 ± 1.0 | 0.916 | — |

**No-chemistry diagnostic** (temperature only ± MicroNet): temperature-only scores 95.2 / 75.4 MPa. The best image variant reaches 84.2 / 69.3 MPa with the stretch normalization, but that edge shrinks once the contrast leak is closed: 97.4 / 71.0 MPa, worse than temperature alone on all 22 heats and not significantly better on the clean 19 (Wilcoxon p 0.65).

**Both magnification cohorts (32 heats, 250 tests):** tabular 62.1 MPa MAE (R² 0.816); without CPJ-4/5/6, 35.7 MPa (R² 0.936). Grain features again give no significant gain (Wilcoxon p 0.88 / 0.52).

The pass criteria were fixed before B1 was run. The image model had to beat tabular in both views with a per-heat Wilcoxon p < 0.05, and beat both the contrast-only and the shuffled-embedding controls. Every image variant failed. The end-to-end fine-tuned CNN (stage B2) was **deliberately not run**: with 22 heats there are only 22 independent image labels, and a fine-tuned CNN has more capacity to learn imaging-session fingerprints, not less.

---

## v2 Benchmark: Multi-Paper Processing & Generalization

> **Have a steel dataset?** Paired composition + processing + yield strength + calibrated micrographs from one alloy family are exactly what this benchmark is missing. See [`CONTRIBUTING_DATA.md`](CONTRIBUTING_DATA.md) (no reformatting needed).

v2 asks whether *processing* information generalizes across independent studies. Data: [`steel_pp_v1`](https://doi.org/10.5281/zenodo.24231683) (literature-extracted, CC BY 4.0, not redistributed here), `broad_base` cohort = **1,482 measured base-metal yield strengths from 313 papers**. Validation: 10-fold cross-validation **grouped by paper** (every paper is held out whole), 5 seeds, the same fixed XGBoost parameters as v1. Metric: macro per-paper MAE (each paper weighted equally).

| Features (cumulative) | Macro MAE (MPa) | R² | Paired test (per paper) |
|---|---|---|---|
| predict the training mean | 343 | −0.01 | — |
| composition + test temperature | 272.0 | 0.26 | — |
| + physics descriptors (CE, Mₛ, Schaeffler Cr/Ni eq.) | 265.6 | 0.27 | — |
| + parsed heat treatment | 251.6 | 0.39 | p = 0.0005 vs composition |
| **+ rolling / forging / cold-work / coiling (TMP)** | **239.6** | **0.44** | **Holm p = 0.0028** vs heat treatment |

Processing features cut the error by **32 MPa** over composition + temperature alone. Other findings:

- **The paper-leakage mirage.** A naive random row split puts 93–96 % of test rows in papers already seen in training and fakes the MAE down to 133 / 149 MPa (strict / broad cohort), against 263 / 250 MPa with paper grouping: a 100–130 MPa illusion.
- **Generalization gap.** Trained on the whole literature set, the model fails zero-shot transfer to the DOE NETL 9 % Cr heats (MAE 171–246 MPa vs 62 MPa for the NETL-only v1 model). Only 11 of the 313 papers (47 rows) cover 7–13 % Cr steels. Neither steel-family specialist models nor family-stratified (Mondrian) conformal intervals fix this: 90 % intervals stay ~1,000 MPa wide because the spread is *within* families. **Paired within-family lab data is the missing ingredient.**
- **Pre-registered physics test: negative.** Seven metallurgical descriptors (incl. a Pickering-style solid-solution sum) were fixed in advance and tested on 4 literature and 4 NETL settings with Holm correction and a random-feature control: **0 of 8 significant** after correction.

Full reports: [`reports/v2_tabular_benchmark.md`](reports/v2_tabular_benchmark.md) (Milestone 1: cohorts, anomaly audit, leakage contrast, NETL transfer) and [`reports/v2_milestone15.md`](reports/v2_milestone15.md) (Milestone 1.5: TMP parsing, families, Mondrian intervals, pre-registered physics). Code: [`src/06_v2_tabular_benchmark.py`](src/06_v2_tabular_benchmark.py), [`src/07_v2_tmp_family_physics.py`](src/07_v2_tmp_family_physics.py) (both run with `steel_pp_v1` in `data/external/`).

---

## Pipeline

```mermaid
flowchart LR
  RAW["NETL SEM micrographs<br/>837 BMPs, 33 folders"] --> P01["01_preprocess<br/>crop title/footer overlays<br/>read scale-bar label: µm/px per image"]
  CSV["NETL tensile CSV<br/>composition, T, yield stress"] --> JOIN
  P01 --> P02["02_extract_grains<br/>8 calibrated features per image<br/>median per heat"]
  P02 --> JOIN["join on heat_id = Alloy"]
  JOIN --> P03["03_train_xgb<br/>tabular vs + grain features<br/>leave-one-heat-out, TreeSHAP<br/>CPJ-4/5/6 sensitivity"]
  P01 --> P04["04_train_fusion · B1<br/>frozen MicroNet ResNet50<br/>3 photometric normalizations"]
  P04 --> CTRL["controls: shuffled x20,<br/>contrast-only, no-chemistry"]
  JOIN --> P04
  P03 --> P05["05_make_report<br/>master comparison"]
  CTRL --> P05
  P03 --> PRED["predict.py<br/>tabular model + model card"]
```

| Step | Script | Runs on | What it does |
|---|---|---|---|
| 01 | [`src/01_preprocess.py`](src/01_preprocess.py) | Windows/Linux CPU | Scans `data/raw_images/`, detects the micrograph body, the scale bar and its label width (`10 µm` vs `100 µm`). Writes cropped images and `data/metadata.csv` with a **measured** `microns_per_px` per image. |
| 02 | [`src/02_extract_grains.py`](src/02_extract_grains.py) | Linux | Cohort-specific classical CV: watershed + region merging for high-mag grains; structure-tensor orientation domains and a Sato lath-ridge network for low-mag. Pores and inclusions are masked. Writes features in µm plus QA overlays and montages. |
| 03 | [`src/03_train_xgb.py`](src/03_train_xgb.py) | Linux | Approach A: XGBoost with and without the heat-median grain features, out-of-fold TreeSHAP, the CPJ-4/5/6 sensitivity check, and model cards. |
| 04 | [`src/04_train_fusion.py`](src/04_train_fusion.py) | Linux + CUDA | Approach B, stage B1: frozen MicroNet embeddings, PCA fit inside each fold, and the shuffled / contrast / no-chemistry controls. |
| 05 | [`src/05_make_report.py`](src/05_make_report.py) | Windows/Linux | Builds the master comparison table and chart, and stages the figures in `reports/figures/`. |
| — | [`src/predict.py`](src/predict.py) | Windows/Linux | Inference CLI and shared prediction / range-check / TreeSHAP / QC functions (see Quickstart). |
| — | [`app.py`](app.py) | Windows/Linux | Streamlit web UI on top of `predict.py` (see Web app). |

---

## Five pitfalls this benchmark caught

1. **The 10× scale-bar split.** Almost every image carries a ~241–244 px scale bar (HR60's is 182 px). Its label reads **"10 µm" on the HR alloys but "100 µm" on CPJ/P92/TAF**, so a single global µm/px constant would mis-size half the dataset by 10×. `01` measures each image's bar and reads the label width, and an unreadable label fails loudly instead of falling back to a default. Magnification is also perfectly confounded with alloy family, so `microns_per_px` and the cohort are **never** model inputs, and each cohort is evaluated separately.
2. **Heat-level leakage.** One heat contributes 22–50 micrographs and up to 25 tensile tests at different temperatures. A random image- or row-level split puts the same steel in both train and test. All validation is **leave-one-heat-out** (`GroupKFold`, `n_splits = n_heats`, grouped by `Alloy`); for example, the folders `HR61-B` and `HR61-B2` are the same heat. Grain features are also aggregated per heat first, so a 50-image heat doesn't outweigh a 22-image one.
3. **Missingness as a family flag.** B, N and O are blank in 100 % of the HR rows and filled for CPJ/P92/TAF. In the 32-heat model, **boron ranked #2 by mean |SHAP|**, but it is acting as an "is HR" switch learned through XGBoost's missing-value branch, not as chemistry.
4. **The CPJ-4/5/6 fingerprint illusion.** Adding grain features cut the 22-heat MAE from 70.8 to 62.6 MPa, which looked like a 12 % gain. Three heats (CPJ-4/5/6) are the only alloys whose strength *rises* 53–82 % above room temperature between 100 and 550 °C. CPJ-4's two room-temperature replicates differ by 71 % in UTS, against a median replicate spread of 0.5 %. Retrained without them, tabular and tabular + grain **tie at 31.6 vs 31.7 MPa**. The heat-median features had been acting as heat fingerprints that let the trees isolate these heats. No error could be *proven*: YS < UTS in every row, and the sources are silent on per-alloy processing. So the heats stay in the main benchmark, with the with/without comparison reported.
5. **The contrast leak, and how it was closed.** Frozen MicroNet embeddings correlated with raw image contrast at ρ = 0.64, even after a 1–99 % percentile stretch. A fixed-strength denoise before histogram matching made it *worse* (ρ = 0.93), because the denoise was contrast-dependent. Only **stretch → noise-scaled non-local-means → histogram match** brought image-level |ρ| down to 0.28. As the leak closed, the apparent no-chemistry image signal faded, from 84.2 to 97.4 MPa against 95.2 for temperature only (all 22 heats). The dataset authors noted that the raw SEM images "have low contrast with biased brightness" (Pei et al. 2021).

---

## Figures

| Parity, leave-one-heat-out | TreeSHAP, top 10 features |
|---|---|
| ![Parity plots](reports/figures/parity.png) | ![SHAP top 10](reports/figures/shap_top10.png) |

Per-heat MAE, tabular vs + grain features ([`per_heat_mae.png`](reports/figures/per_heat_mae.png)), and the 02 segmentation audit, one representative micrograph per heat: raw image on the left; overlay on the right showing orientation colour, packet boundaries in red, lath network in yellow, particles in cyan, pores in magenta.

![Low-mag segmentation audit](reports/figures/audit_100um_low_mag.jpg)

The high-magnification (HR) audit is in [`reports/figures/audit_10um_high_mag.jpg`](reports/figures/audit_10um_high_mag.jpg).

---

## Quickstart: predict yield strength

The trained tabular models ship with the repository (`models/xgb_*_tabular.json` + `*_card.json`, ~1 MB). Prediction needs only XGBoost, pandas and NumPy:

```bash
git clone https://github.com/wutdrago/steel-yield-ai.git && cd steel-yield-ai
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install xgboost pandas numpy

python src/predict.py --composition examples/example_9cr_alloy.json --temperature 24 300 550 600 650
```

```text
Model: xgb_all_32_tabular.json - all 32 heats with micrographs (HR + CPJ + P92 + TAF), 250 rows
Expected error (leave-one-heat-out on unseen heats): MAE 62 MPa, RMSE 99 MPa, R2 0.82
Composition from: examples/example_9cr_alloy.json

 Temperature, [C]  predicted_yield_MPa
             24.0                815.0
            300.0                773.3
            550.0                563.0
            600.0                345.2
            650.0                212.8
```

`examples/example_9cr_alloy.json` is a **hypothetical** composition: the per-element median of the 32 training heats, not a real alloy.

Other ways to call it:

```bash
# set elements directly (wt%); "<x" = below detection limit, read as x/2 like in training
python src/predict.py --set C=0.12 --set Cr=9.5 --set Mo=1.0 --set "Nb=<0.01" -t 550
# model trained on the 22 low-mag heats only; machine-readable output
python src/predict.py --composition examples/example_9cr_alloy.json -t 24 --model low_mag --json
# take a composition from the NETL CSV (needs data/tensile*.csv, see below)
python src/predict.py --alloy CPJ-7 -t 24 600
# add calibrated micrograph QC statistics (not a model input; needs the full environment)
python src/predict.py --alloy CPJ-7 -t 24 --image data/raw_images/CPJ7/1.bmp
```

The CLI flags any input outside the training range (trees extrapolate flat), ignored elements, missing elements, and alloys that were part of training (an in-sample fit, not a held-out estimate).

---

## Web app

**Live demo:** <https://steel-yield-ai.streamlit.app/>. Micrographs you upload there are analysed in server memory and a temporary folder that is deleted as soon as the analysis finishes. Only the result is kept, in your browser session's memory, and it is dropped when you remove the image or close the page.

The same Streamlit UI runs locally and wraps the same functions as the CLI (`src/predict.py`), so the numbers match:

```bash
pip install xgboost pandas numpy streamlit altair opencv-python-headless scikit-image
python -m streamlit run app.py          # Windows: .venv\Scripts\python.exe -m streamlit run app.py
```

Then open <http://localhost:8501>.

- **Sidebar:** preset (the example alloy; also the training heats if the NETL CSV is in `data/`) or a composition JSON, model (`all_32` / `low_mag`), test temperature, and per-element inputs. Blank = missing and `<0.01` = half the detection limit, as in training. Out-of-range inputs are flagged live against the model card.
- **Yield strength predictor:** the prediction with its leave-one-heat-out MAE, the 25–650 °C curve with a ± MAE band, and a per-prediction TreeSHAP contribution chart (XGBoost `pred_contribs=True`).
- **Micrograph QC:** upload a `.bmp` / `.png` / `.tif` micrograph. The app reads the scale bar, crops the overlays, runs the classical CV pipeline (02), and shows the crop, the segmentation overlay and calibrated grain / intercept / orientation / pore statistics. These are **QC metrics, not model inputs**.
- **Audit & benchmark:** the master comparison chart and a summary of the findings.

## Run with Docker

A lightweight CPU image (Python 3.12, no CUDA / PyTorch, no training data) runs prediction, batch micrograph QC and the web app locally, for example on private or NDA data that must stay on site:

```bash
docker build -t steel-yield-ai .
docker run --rm --network none steel-yield-ai python src/predict.py --composition examples/example_9cr_alloy.json -t 24 600
docker run --rm --network none -v /lab/data/micrographs:/data:ro steel-yield-ai python src/qc_folder.py /data > qc.csv
docker run --rm -p 127.0.0.1:8501:8501 steel-yield-ai streamlit run app.py --server.address=0.0.0.0
```

All commands (overlays, manual calibration, Windows paths) are in [CONTRIBUTING_DATA.md](CONTRIBUTING_DATA.md#run-locally-with-docker-private--nda-data).

## Reproduce from scratch

### 1. Data (not redistributed here)
Download from the U.S. DOE NETL EDX dataset [*Machine learning microstructures, 9Cr steel (Data in Brief)*](https://edx.netl.doe.gov/dataset/machine-learning-microstructures-9crsteel-data-in-brief) (the site may ask for a captcha):
- `tensile-properties-from-jeffs-ml-sheet-20220208.csv` → `data/`
- the HR, `cpj_alloys.zip` and `p92_alloys.zip` image archives → extract into `data/raw_images/`, one folder per alloy. Flatten wrapper folders such as `P92 OTHER/`.

Folder names map to the CSV's `Alloy` column automatically (dash/space-insensitive, plus an `HRxx-* → HRxx-T1` rule). The only hard-coded alias is `P92 → P92STD`.

### 2. Environments
The project was developed on Windows 11 + WSL2 Ubuntu 24.04 with an RTX 5070. On a single Linux machine, use one environment and skip the sync scripts.

```bash
pip install -r requirements.txt                  # plus the CUDA build of torch on the GPU machine
pip install git+https://github.com/nasa/pretrained-microscopy-models
```

NASA's package pins `segmentation-models-pytorch==0.2.1`, which forces `timm==0.4.12`, and it needs `six`. The MicroNet ResNet50 v1.1 weights (~100 MB) download automatically from NASA's public S3 bucket on the first `04` run.

### 3. Run

```bash
python src/01_preprocess.py                       # ~5 s: crop + calibrate -> data/clean_images, metadata.csv
python -B src/02_extract_grains.py                # ~5 min on 16 cores: grain features, overlays, audit montages
python -B src/03_train_xgb.py                     # ~2 min: Approach A + sensitivity + model cards
python -B src/04_train_fusion.py --stage b1 --photometric stretch     # ~1 min (cached) to ~4 min per mode on GPU
python -B src/04_train_fusion.py --stage b1 --photometric histmatch
python -B src/04_train_fusion.py --stage b1 --photometric reordered
python src/05_make_report.py                      # master table + figures in reports/
```

With the Windows + WSL split: run 01 and 05 on Windows. Push inputs with `wsl -d Ubuntu-24.04 -- bash /mnt/c/dev/steel-yield-ai/sync_to_wsl.sh`, run 02–04 in WSL, and pull results back with `pull_from_wsl.sh`. Both scripts assume the checkout is at `C:\dev\steel-yield-ai`.

---

## Repository layout

```
src/01_preprocess.py … 05_make_report.py, predict.py
src/06_v2_tabular_benchmark.py      v2 Milestone 1: paper-grouped literature benchmark + NETL transfer
src/07_v2_tmp_family_physics.py     v2 Milestone 1.5: processing (TMP) features, families, pre-registered physics
src/qc_folder.py                    batch micrograph QC for a folder (CSV), reuses src/predict.py
app.py                              Streamlit web UI (reuses src/predict.py)
Dockerfile, requirements-docker.txt lightweight CPU image: prediction, QC, web app (no CUDA / PyTorch)
examples/example_9cr_alloy.json     hypothetical composition for the Quickstart
models/xgb_{all_32,low_mag}_tabular{.json,_card.json}   shipped models (rest of models/ is regenerated)
reports/master_comparison.{csv,md}  every approach x view, with tests and controls
reports/figures/                    figures used in this README
reports/v2_*.md                     v2 benchmark reports (Milestones 1 and 1.5)
CONTRIBUTING_DATA.md                how to share a steel dataset with the benchmark
data/metadata.csv, grain_features.csv, heat_grain_features.csv   derived tables (raw data not included)
CLAUDE.md                           detailed engineering log: rules, data facts, decisions, audits
sync_to_wsl.sh, pull_from_wsl.sh    Windows <-> WSL helpers
```

## Limitations

- **22 heats in the low-mag cohort (32 in total)** is the real sample size for anything image-derived: each heat contributes one image label, however many micrographs it has. A small true image effect can't be ruled out, only shown to be undetectable here.
- **CPJ-4/5/6 labels are unverified.** The NETL Data in Brief and the Pei et al. main text give no per-alloy heat treatment. Their Supporting Information (mechanical data, Fig. S2) could not be retrieved and is the next thing to check.
- **0.41 µm/px resolves packets and prior-austenite-scale domains, not martensite laths.** The high-magnification HR cohort (10 heats) was characterised but too small for a separate image benchmark.
- **Approach B stopped at frozen embeddings (B1).** End-to-end fine-tuning (B2) was skipped by a pre-registered decision, not tried and failed.
- The classical precipitate metric undercounts inclusions in the low-mag images, large HR pores are masked heuristically, and a few HR heats are under- or over-segmented in scratched areas (details in `CLAUDE.md`).

## Citations

- **Dataset:** Rozman, K. A., Doğan, Ö. N., Chinn, R., Jablonski, P. D., Detrois, M., Gao, M. C. *Dataset for machine learning of microstructures for 9% Cr steels.* Data in Brief 45, 108714 (2022). doi:[10.1016/j.dib.2022.108714](https://doi.org/10.1016/j.dib.2022.108714) · [PMC9679698](https://pmc.ncbi.nlm.nih.gov/articles/PMC9679698/) · data: [NETL EDX](https://edx.netl.doe.gov/dataset/machine-learning-microstructures-9crsteel-data-in-brief)
- **Companion study:** Pei, Z. et al. *Machine-Learning Microstructure for Inverse Material Design.* Advanced Science 8, 2101207 (2021). doi:[10.1002/advs.202101207](https://doi.org/10.1002/advs.202101207) · [PMC8655171](https://pmc.ncbi.nlm.nih.gov/articles/PMC8655171/)
- **v2 literature data:** `steel_pp_v1`, steel process–property dataset with per-value provenance (CC BY 4.0), doi:[10.5281/zenodo.24231683](https://doi.org/10.5281/zenodo.24231683); every value traces to a CC BY 4.0 article listed in its `sources.csv`.
- **Pretrained backbone:** NASA [`pretrained-microscopy-models`](https://github.com/nasa/pretrained-microscopy-models) (MicroNet). Stuckner, J., Harder, B., Smith, T. M. *Microstructure segmentation with deep learning encoders pre-trained on a large microscopy dataset.* npj Computational Materials (2022).
- XGBoost, scikit-image, OpenCV, PyTorch / torchvision, scikit-learn, SciPy.

## AI assistance

The experimental design, the domain and leakage audits, and the verification of all results were directed by the author. AI coding assistants (Claude Code and Codex) assisted with implementation, refactoring, and documentation drafting.

## License

Code: [MIT](LICENSE). The NETL dataset is not redistributed, except one steel's recipe and 8 strength results in [`exhibit/`](exhibit/CREDITS.md). It and the NASA model weights keep their own terms.
