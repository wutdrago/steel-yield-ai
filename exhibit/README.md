# Forge in glass

A one-page exhibit about the steel-yield-ai strength model. Not for design or safety decisions.
It has three parts: the strength exhibit, the grain view and "Spot the leak".

Run these from the project folder (the one that contains `exhibit/`).

Open the page: start this, then visit <http://127.0.0.1:8010>. (Double-clicking `index.html` won't work: browsers don't let a page opened that way read its data files.)

    python -m http.server 8010 --bind 127.0.0.1 --directory exhibit

Test it (Windows; uses Node and Microsoft Edge, installs nothing):

    node --test exhibit/tests/exhibit.test.mjs

The page shows CPJ-7G, a real steel the model never trained on, with the lab's own results beside the model's. Anything made up (the drawings) is labelled so on the page.

Refresh the data after the model changes (needs the project's Python with xgboost):

    python -B exhibit/export.py

Add `--lab <file>` to copy the steel's recipe and lab results again from the NETL tensile CSV.

Add `--heldout <file>` to refresh the 250 dots too. The file is `models/oof_predictions.csv`, which `src/03_train_xgb.py` writes in WSL. The exporter refuses a file that doesn't reproduce the model card's average error.

| File | Job |
|---|---|
| `export.py` | Runs `src/predict.py` and saves its answers |
| `data/*.json` | The saved answers, the held-out error counts, the four "Spot the leak" results, and the real steel's recipe and 8 lab results |
| `index.html`, `style.css`, `exhibit.js` | The page. It looks answers up and never predicts |
| `potts.js`, `grains.js` | The grain simulation and its part of the page. They share nothing with the prediction |
| `leak.js` | "Spot the leak". Shows four real results from `reports/master_comparison.csv` |
| `tests/` | Compares the page on screen with a fresh `predict.py` run, checks the grains behave, and walks through the puzzle |
| `CREDITS.md` | Every source and its licence |

## License

Code, page text and drawings: [MIT](LICENSE), like the rest of the project.

The MIT license does not cover the NETL lab data shown here: CPJ-7G's recipe and 8 yield strengths, in `data/recipe.json` and `data/steel.json` and repeated in `data/predictions.json` and on the page. That data belongs to its source and has no stated license. See [CREDITS.md](CREDITS.md).
