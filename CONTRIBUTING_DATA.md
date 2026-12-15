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
- **NDA / industry-funded data:** the pipeline can run entirely on your own machines. We can package it as a Docker image for a local run, so your data never leaves your site and only the metrics you approve are shared.

## How to get in touch

Open a [GitHub issue](https://github.com/wutdrago/steel-yield-ai/issues) titled "Data contribution" (a short description of the alloy family, number of conditions and image type is enough; no data in the issue), or contact the maintainer through their [GitHub profile](https://github.com/wutdrago).
