# Data Contribution Spec

**For university labs and steel researchers who want to share paired processing → microstructure → yield-strength data.**

This project benchmarks how well yield strength (MPa) can be predicted for *unseen* steels from composition, processing and calibrated micrographs, with leakage-controlled validation (whole heats / whole papers are always held out together). The [v2 benchmark](reports/v2_milestone15.md) shows the current limit: broad literature data generalises poorly to a specific alloy family (zero-shot MAE 171–246 MPa on DOE NETL 9 % Cr steels vs 62 MPa when trained within the family). **What is missing is paired, within-family data.** That is what you can help with.

## What helps most

1. **One alloy family, many conditions.** The same steel grade or a few related heats, processed several ways: different austenitizing / tempering temperatures and times, rolling or forging schedules, cold-reduction levels, coiling temperatures. Variation in *processing* within one composition family is far more valuable than many unrelated steels.
2. **Several test temperatures per condition** (room temperature plus elevated, if you have them).
3. **Micrographs from the same specimens** as the tensile tests, with a known scale.
4. **Replicates and "negative" results are welcome.** Conditions that did not reach target strength are as informative as the ones that did.

## No reformatting needed

Send your data **as it is**: the raw Excel/CSV sheets plus the image folder(s), in whatever layout your lab uses. We do the mapping, unit conversion and scale-bar calibration, and we send the parsed table back to you for checking before anything is used.

*Optional:* if you prefer to format the data yourself, the target is three CSV tables (`specimens.csv`, `mechanical_tests.csv`, `micrographs.csv`; columns are listed at the top of [`src/08_multilab_ingest.py`](src/08_multilab_ingest.py)). You can check a bundle locally, without sending anything, with `python src/08_multilab_ingest.py validate <folder>`, or in Docker: `docker run --rm --network none -v /lab/bundle:/data:ro steel-yield-ai python src/08_multilab_ingest.py validate /data`. Pixel sizes are read from FEI / Thermo Fisher, Zeiss and ImageJ TIFF metadata when the `microns_per_px` column is blank. Without a readable source the image is reported as `unknown_calibration`, never given a default.

## Minimum fields

| Field | Notes |
|---|---|
| **Sample / heat ID** | Anything that links tensile rows to micrographs; tells us which specimens come from the same heat. |
| **Composition (wt %)** | Measured or nominal (please say which). Below-detection-limit values like `<0.01` are fine. |
| **Heat treatment / processing** | Free text is fine: e.g. "hot rolled, finish 880 °C, coiled 600 °C; austenitized 1050 °C 1 h, OQ; tempered 760 °C 2 h". Cold reduction %, forging, rolling and cooling details if known. |
| **Yield strength (MPa) + test temperature (°C)** | 0.2 % offset or upper/lower yield point (please say which); one row per test. UTS / elongation optional. |
| **Micrographs (SEM / EBSD / optical)** | Original files with their **scale bar visible or the µm-per-pixel value**, magnification, detector/mode (SE, BSE, EBSD map), and etchant if any. |

Optional but useful: specimen orientation, product thickness, hardness, EBSD grain/phase maps, prior-austenite grain size.

## Credit and privacy

- **Citation:** your paper / dataset DOI is cited in the benchmark report and in any publication that uses your data.
- **Co-authorship:** groups that contribute a dataset that becomes part of a joint benchmark release are offered co-authorship on that benchmark paper.
- **Your licence, your terms:** we only redistribute data that you explicitly release (e.g. under CC BY 4.0). Otherwise the raw data stays private and only aggregate metrics are published. (The DOE NETL and literature datasets used here are also not redistributed in this repository.)
- **NDA / industry-funded data:** prediction and micrograph QC run entirely on your own machines from the Docker image below, so your data never leaves your site and only the metrics you approve are shared.

## Run locally with Docker (private / NDA data)

The image is CPU-only and small (no CUDA / PyTorch): Python 3.12, the two shipped tabular XGBoost models, `src/predict.py`, the micrograph QC pipeline (`01_preprocess.py` + `02_extract_grains.py`, wrapped by `src/qc_folder.py`) and the web app. It contains **no training data**, and nothing is installed on your machine apart from Docker.

**Build** (once, ~2 min):

```bash
git clone https://github.com/wutdrago/steel-yield-ai.git && cd steel-yield-ai
docker build -t steel-yield-ai .
docker run --rm steel-yield-ai            # prints python src/predict.py --help
```

**(a) Predict yield strength.** `--network none` runs the container with no network at all, so nothing can be sent anywhere:

```bash
docker run --rm --network none steel-yield-ai \
  python src/predict.py --composition examples/example_9cr_alloy.json -t 24 300 550 600

# your own composition (JSON {"element": wt%}), mounted read-only; --json for machine-readable output
docker run --rm --network none -v /lab/data:/data:ro steel-yield-ai \
  python src/predict.py --composition /data/my_alloy.json -t 24 550 --json
```

**(b) Micrograph QC on a local folder.** Every `.bmp/.tif/.png/.jpg` under the mounted folder is calibrated from its own scale bar, cropped and measured (grain size, linear intercept, orientation coherence, pores, in µm). These are QC metrics, not model inputs. The folder is mounted read-only and the CSV is written to your terminal. The CSV is always written; the exit code is 0 if every image passed, 1 if any image has a non-`ok` `status` (unreadable file, no readable scale bar, segmentation failure), and 2 if no images were found (check the mount path):

```bash
docker run --rm --network none -v /lab/data/micrographs:/data:ro steel-yield-ai \
  python src/qc_folder.py /data > qc.csv

# also keep the segmentation overlays: mount a writable output folder and run as your own user
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v /lab/data/micrographs:/data:ro -v /lab/qc_out:/out steel-yield-ai \
  python src/qc_folder.py /data --out /out/qc.csv --overlays /out/overlays

# images without a readable scale bar: give the calibration explicitly
docker run --rm --network none -v /lab/data/micrographs:/data:ro steel-yield-ai \
  python src/qc_folder.py /data --microns-per-px 0.41 --cohort 100um_low_mag > qc.csv
```

**(c) Local web app** (prediction, SHAP contributions, micrograph upload + QC):

```bash
docker run --rm -p 127.0.0.1:8501:8501 steel-yield-ai \
  streamlit run app.py --server.address=0.0.0.0
```

Then open <http://localhost:8501>. `--server.address=0.0.0.0` is needed *inside* the container so Docker can forward the port. `127.0.0.1:` on the host side keeps the app off your lab network (drop it to share the app on your LAN). Streamlit usage statistics are switched off in the image. Uploaded micrographs are analysed in a temporary folder that is deleted straight away, and stopping the container (Ctrl+C) discards everything.

**Windows (PowerShell):** write each command on one line (or end lines with `` ` `` instead of `\`), use Windows paths on the left of the mount (`-v C:\lab\micrographs:/data:ro`), leave out `--user`, and prefer `--out /out/qc.csv` with a writable `-v C:\lab\qc_out:/out` mount over `> qc.csv` (Windows PowerShell 5.1 re-encodes redirected output as UTF-16).

## How to get in touch

Open a [GitHub issue](https://github.com/wutdrago/steel-yield-ai/issues) titled "Data contribution" (a short description of the alloy family, number of conditions and image type is enough; no data in the issue), or contact the maintainer through their [GitHub profile](https://github.com/wutdrago).
