# Credits

## Used in the exhibit

| What | Source | Licence | Kind |
|---|---|---|---|
| Predictions, model card, `master_comparison.csv` | [steel-yield-ai](https://github.com/wutdrago/steel-yield-ai) | MIT | Estimate (the predictions); adapted (the average error, when applied to this steel) |
| Held-out error counts (250 dots) | steel-yield-ai, `models/oof_predictions.csv` from `src/03_train_xgb.py` (a local file, not in the repository) | MIT for the project; based on the lab data below | Measured |
| CPJ-7G's recipe and 8 yield strengths, and the lab tests behind the model | Rozman et al., *Data in Brief* 45, 108714 (2022), [doi:10.1016/j.dib.2022.108714](https://doi.org/10.1016/j.dib.2022.108714); data from [NETL EDX](https://edx.netl.doe.gov/dataset/machine-learning-microstructures-9crsteel-data-in-brief) | **None stated.** The dataset page says "License Not Specified" (read 31 December 2026). The article is CC BY-NC-ND 4.0, but doesn't say that covers the data files. `data/recipe.json` and `data/steel.json` copy one steel's recipe and 8 strengths. The project's author reports that NETL agreed to the data being used in the steel-yield-ai project on GitHub (reported 31 December 2026). That is permission for this project, not an open licence: **anyone reusing the data should ask NETL** | Measured |
| "Spot the leak" errors (4 results) | steel-yield-ai, `reports/master_comparison.csv` | MIT for the project; based on the lab data above | Measured |
| The "name tag" explanation, and why three steels are doubtful | steel-yield-ai, `README.md` ("the fingerprint illusion") | MIT | Estimate: the likeliest explanation, not proven |
| Drawings (bar, cars, glow colour, the 22 blocks), page design and code | Made for this exhibit | Same as the project (MIT) | **Made up** (illustration, not data) |

## The grain simulation

Written from scratch for this exhibit (MIT, like the project). It is an illustration, not data.

| What | Source | How it was used |
|---|---|---|
| Monte Carlo Potts method | Anderson, Srolovitz, Grest & Sahni, "Computer simulation of grain growth: I. Kinetics", Acta Metallurgica 32 (5), 783-791 (1984), [doi:10.1016/0001-6160(84)90151-2](https://doi.org/10.1016/0001-6160(84)90151-2) | The published idea. Only the paper's listing was read, not its text |
| [microstructure-mas](https://github.com/Neelfrost/microstructure-mas) | GPL-3.0 | Only its description page was read. **Its code was not opened or copied** |

## Facts looked up (no text, images or data files copied)

| Fact | Source | Kind |
|---|---|---|
| Solids begin to glow visibly near 525 °C | [Draper point, Wikipedia](https://en.wikipedia.org/wiki/Draper_point) | Adapted |
| Average new EU car, 2025: 1,599 kg in running order | [ICCT Pocketbook 2026/27](https://theicct.org/wp-content/uploads/2026/12/Pocketbook_2026_27_Web_PDF.pdf), Fig. 1-3 | Adapted |
| P92 steel at 600 °C: estimated to break under 115 MPa held for 100,000 hours (creep) | [Ennis et al., Acta Materialia 45 (12), 1997](https://www.osti.gov/biblio/599686) (abstract only) | Adapted |
| Smaller grains usually mean stronger metal | [Grain boundary strengthening, Wikipedia](https://en.wikipedia.org/wiki/Grain_boundary_strengthening) | Adapted |
| Hot metal loses grain borders to save energy | [Grain growth, Wikipedia](https://en.wikipedia.org/wiki/Grain_growth) | Adapted |
| Standard gravity 9.80665 m/s² | Defined value | Definition |

## Software

The page uses no outside libraries, fonts or images, and contacts no other website. It names fonts already on the visitor's device (Bahnschrift on Windows) and does not include them.
