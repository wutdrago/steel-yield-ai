"""Approach A baseline: XGBoost on tabular data, with vs. without heat-level microstructure features.

Rows: tensile tests (data/tensile-*.csv) of heats that have micrographs, joined on heat_id == Alloy
to data/heat_grain_features.csv (heat medians of the 8 image features from 02_extract_grains.py).

Settings (CLAUDE.md "magnification-confound strategy"):
  low_mag  - the uniform-scale 100um_low_mag cohort (CPJ + P92 + TAF)
  all_32   - every heat with images (both magnification cohorts)
Models per setting (identical hyper-parameters, fixed a priori - no tuning):
  tabular      - test temperature + chemical composition
  tab_micro    - tabular + 8 heat-median microstructure features
Validation: Leave-One-Heat-Out (GroupKFold, n_splits = n_heats, groups = Alloy), predictions averaged
over SEEDS. Never used as inputs: microns_per_px / scale_cohort / any scale column (leak alloy family),
and UTS / elongation / reduction of area (measured in the same tensile test as the target).
Explainability: out-of-fold TreeSHAP via Booster.predict(..., pred_contribs=True) (last column = bias).

Outputs in models/: metrics.csv, per_heat_errors.csv, oof_predictions.csv, shap_importance.csv,
xgb_<setting>_<model>.json (+ _features.json, _card.json; fit on all rows), sensitivity_cpj456.csv,
oof_sensitivity_cpj456.csv, parity.png, per_heat_mae.png,
shap_top10.png, report.md.   Run in WSL.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import wilcoxon
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS = ROOT / "data", ROOT / "models"
HEAT_CSV = DATA / "heat_grain_features.csv"

TARGET, TEMP, GROUP = "Yield Stress, [MPa]", "Temperature, [C]", "Alloy"
LEAKY = ["Ultimate Tensile Stress, [MPa]", "Tensile elongation [%]", "Reduction area [%]"]
MICRO_BASE = ["d_um", "d_inv_sqrt", "d_std_um", "d_p90_um", "aspect_ratio",
              "mean_linear_intercept_um", "orientation_coherence", "precipitate_area_frac"]
MICRO = [f"{f}_median" for f in MICRO_BASE]
FORBIDDEN = {"microns_per_px", "scale_cohort", "fov_w_um", "fov_h_um", "bar_px", "label_px", "scale_bar_um"}

SETTINGS = {"low_mag": "100um_low_mag", "all_32": None}
# Suspect labels (CLAUDE.md "03 baseline facts"): kept in the main benchmark because no data error is
# proven; reported only as a sensitivity check.
SENSITIVITY_HEATS = ["CPJ-4", "CPJ-5", "CPJ-6"]
MODEL_NAMES = {"tabular": "Tabular only", "tab_micro": "Tabular + microstructure"}
SEEDS = [0, 1, 2, 3, 4]
XGB_PARAMS = dict(n_estimators=500, learning_rate=0.03, max_depth=3, min_child_weight=3,
                  subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                  objective="reg:squarederror", tree_method="hist", n_jobs=4)

# chart tokens (dataviz reference palette, light mode; validated: slot 1 blue / slot 2 orange)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLOR = {"tabular": "#257de0", "tab_micro": "#f47230"}


def to_wt_pct(col: pd.Series) -> pd.Series:
    """Composition cell -> float wt%. Below-detection-limit '<x' -> x/2 (half-DL substitution); blank -> NaN."""
    s = col.astype("string").str.strip()
    below = s.str.startswith("<", na=False)
    out = pd.to_numeric(s.str.lstrip("<"), errors="raise")
    return out.where(~below, out / 2).astype(float)


def load_rows() -> tuple[pd.DataFrame, list[str]]:
    tensile = sorted(DATA.glob("tensile*.csv"))
    if len(tensile) != 1:
        raise SystemExit(f"expected one data/tensile*.csv, found {tensile}")
    t = pd.read_csv(tensile[0]).dropna(subset=[GROUP, TARGET, TEMP])
    elements = list(t.columns[t.columns.get_loc("Fe"):])
    t[elements] = t[elements].apply(to_wt_pct)
    heats = pd.read_csv(HEAT_CSV)[["heat_id", "scale_cohort", "n_ok"] + MICRO]
    rows = t.merge(heats, left_on=GROUP, right_on="heat_id", how="inner")
    return rows, elements


def tabular_columns(df: pd.DataFrame, elements: list[str]) -> list[str]:
    """Temperature + elements that vary within these rows (all-NaN / constant columns carry nothing)."""
    keep = [e for e in elements if df[e].notna().any() and df[e].nunique(dropna=False) > 1]
    return [TEMP] + keep


def loho_cv(df: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Seed-averaged out-of-fold predictions and out-of-fold SHAP (n_rows x n_features, bias dropped)."""
    assert not FORBIDDEN & set(cols), f"scale columns must never be features: {FORBIDDEN & set(cols)}"
    X, y, g = df[cols].to_numpy(float), df[TARGET].to_numpy(float), df[GROUP].to_numpy()
    pred, shap = np.zeros(len(df)), np.zeros((len(df), len(cols)))
    folds = list(GroupKFold(n_splits=len(np.unique(g))).split(X, y, g))
    for seed in SEEDS:
        for tr, te in folds:
            assert set(g[tr]).isdisjoint(g[te])  # leave-one-heat-out: held-out heat never in training
            m = xgb.XGBRegressor(**XGB_PARAMS, random_state=seed).fit(X[tr], y[tr])
            pred[te] += m.predict(X[te]) / len(SEEDS)
            contrib = m.get_booster().predict(xgb.DMatrix(X[te]), pred_contribs=True)
            shap[te] += contrib[:, :-1] / len(SEEDS)
    return pred, shap


def metrics(y, p) -> dict:
    return {"MAE_MPa": mean_absolute_error(y, p), "RMSE_MPa": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p)}


def style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_parity(oof: pd.DataFrame, met: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(9, 8.4), dpi=150, sharex=True, sharey=True)
    lo, hi = oof[TARGET].min() - 30, oof[TARGET].max() + 30
    for i, setting in enumerate(SETTINGS):
        for j, model in enumerate(MODEL_NAMES):
            ax, d = axes[i, j], oof[oof.setting == setting]
            style(ax)
            ax.plot([lo, hi], [lo, hi], color=AXIS, lw=1, zorder=1)
            ax.scatter(d[TARGET], d[f"pred_{model}"], s=22, color=COLOR[model], alpha=0.85,
                       edgecolor="white", linewidth=0.8, zorder=2)
            r = met[(met.setting == setting) & (met.model == model)].iloc[0]
            ax.text(0.03, 0.97, f"MAE {r.MAE_MPa:.1f} MPa\nRMSE {r.RMSE_MPa:.1f} MPa\nR² {r.R2:.3f}",
                    transform=ax.transAxes, va="top", fontsize=8, color=INK)
            ax.set_title(f"{MODEL_NAMES[model]} · {setting} ({d[GROUP].nunique()} heats, {len(d)} rows)",
                         fontsize=9, color=INK, loc="left")
            if i == 1: ax.set_xlabel("Measured yield stress (MPa)", fontsize=8, color=INK2)
            if j == 0: ax.set_ylabel("Predicted, leave-one-heat-out (MPa)", fontsize=8, color=INK2)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_per_heat(per_heat: pd.DataFrame, path: Path):
    settings = list(SETTINGS)
    n = [per_heat[per_heat.setting == s].shape[0] for s in settings]
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.22 * max(n) + 1.6), dpi=150,
                             gridspec_kw={"width_ratios": [1, 1]})
    for ax, s in zip(axes, settings):
        style(ax)
        d = per_heat[per_heat.setting == s].sort_values("MAE_tabular")
        y = np.arange(len(d))
        ax.hlines(y, d.MAE_tabular, d.MAE_tab_micro, color=AXIS, lw=1, zorder=1)
        for model, mk in (("tabular", "o"), ("tab_micro", "D")):
            ax.scatter(d[f"MAE_{model}"], y, s=26, marker=mk, color=COLOR[model], edgecolor="white",
                       linewidth=0.8, zorder=2, label=MODEL_NAMES[model])
        ax.set_yticks(y, d[GROUP], fontsize=7, color=INK)
        ax.set_xlabel("Per-heat MAE, leave-one-heat-out (MPa)", fontsize=8, color=INK2)
        ax.set_title(f"{s}: {d[GROUP].nunique()} heats", fontsize=9, color=INK, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="lower right", fontsize=8, frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_shap(shap_imp: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)
    for ax, s in zip(axes, SETTINGS):
        style(ax)
        d = shap_imp[(shap_imp.setting == s) & (shap_imp.model == "tab_micro")].nlargest(10, "mean_abs_shap")[::-1]
        labels = [f"{f}  (image)" if f in MICRO else f for f in d.feature]
        ax.barh(labels, d.mean_abs_shap, color=COLOR["tab_micro"], height=0.6)
        for yy, v in enumerate(d.mean_abs_shap):
            ax.text(v, yy, f" {v:.1f}", va="center", fontsize=7, color=INK)
        ax.tick_params(axis="y", labelsize=7.5, colors=INK)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Mean |SHAP| (MPa), out-of-fold", fontsize=8, color=INK2)
        ax.set_title(f"Top 10 · Tabular + microstructure · {s}", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def write_card(setting: str, model: str, cols: list[str], df: pd.DataFrame, met: dict) -> None:
    """Model card next to xgb_<setting>_<model>.json: everything src/predict.py needs (feature order,
    training ranges for out-of-domain warnings, parsing rules) plus the leave-one-heat-out metrics."""
    def rng(c):
        v = df[c].dropna()
        return [float(v.min()), float(v.max())] if len(v) else None
    card = {"model_file": f"xgb_{setting}_{model}.json", "setting": setting, "model": model, "target": TARGET,
            "features": cols, "feature_ranges": {c: rng(c) for c in cols},
            "feature_missing_in_training": {c: float(df[c].isna().mean()) for c in cols},
            "n_rows": len(df), "heats": sorted(df[GROUP].unique()),
            "loho_metrics": {k: float(met[k]) for k in ("MAE_MPa", "RMSE_MPa", "R2")},
            "xgb_params": XGB_PARAMS, "xgboost_version": xgb.__version__,
            "composition_rules": "wt%; '<x' (below detection limit) -> x/2; blank -> missing (NaN)",
            "never_inputs": LEAKY + sorted(FORBIDDEN)}
    (MODELS / f"xgb_{setting}_{model}_card.json").write_text(json.dumps(card, indent=1))


def sensitivity(rows: pd.DataFrame, elements: list[str], oof: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MAE/RMSE/R² for: (a) main run, all heats; (b) main run scored only on the other heats;
    (c) retrained and scored without SENSITIVITY_HEATS. (b) vs (c) shows whether training on the
    suspect heats hurts the *other* heats, apart from just removing hard heats from the score.
    Also returns the variant-c out-of-fold predictions (for per-heat tests downstream)."""
    out, oof_c = [], []
    for setting, cohort in SETTINGS.items():
        df = rows if cohort is None else rows[rows["scale_cohort"] == cohort]
        keep = ~df[GROUP].isin(SENSITIVITY_HEATS)
        sub = df[keep].reset_index(drop=True)
        tab = tabular_columns(sub, elements)
        o = oof[oof.setting == setting]
        o_keep = o[~o[GROUP].isin(SENSITIVITY_HEATS)]
        for model, cols in {"tabular": tab, "tab_micro": tab + MICRO}.items():
            pred, _ = loho_cv(sub, cols)
            oof_c.append(sub[[GROUP, TEMP, TARGET]].assign(setting=setting, model=model, pred=pred))
            for variant, y, p, n in [("a_main_all_heats", o[TARGET], o[f"pred_{model}"], o[GROUP].nunique()),
                                     ("b_main_scored_without", o_keep[TARGET], o_keep[f"pred_{model}"], o_keep[GROUP].nunique()),
                                     ("c_retrained_without", sub[TARGET], pred, sub[GROUP].nunique())]:
                out.append({"setting": setting, "model": model, "variant": variant, "n_heats": n,
                            "n_rows": len(y), **metrics(y, p)})
    return pd.DataFrame(out), pd.concat(oof_c, ignore_index=True)


def main() -> int:
    MODELS.mkdir(exist_ok=True)
    rows, elements = load_rows()
    met_rows, heat_rows, oof_parts, shap_rows = [], [], [], []
    for setting, cohort in SETTINGS.items():
        df = rows if cohort is None else rows[rows["scale_cohort"] == cohort]
        df = df.reset_index(drop=True)
        tab = tabular_columns(df, elements)
        cols_by_model = {"tabular": tab, "tab_micro": tab + MICRO}
        oof = df[[GROUP, "scale_cohort", TEMP, TARGET]].assign(setting=setting)
        for model, cols in cols_by_model.items():
            pred, shap = loho_cv(df, cols)
            oof[f"pred_{model}"] = pred
            met_rows.append({"setting": setting, "model": model, "n_heats": df[GROUP].nunique(),
                             "n_rows": len(df), "n_features": len(cols), **metrics(df[TARGET], pred)})
            mean_abs = np.abs(shap).mean(axis=0)
            for f, v in zip(cols, mean_abs):
                shap_rows.append({"setting": setting, "model": model, "feature": f, "mean_abs_shap": v,
                                  "is_microstructure": f in MICRO, "share": v / mean_abs.sum()})
            final = xgb.XGBRegressor(**XGB_PARAMS, random_state=0).fit(df[cols].to_numpy(float), df[TARGET])
            final.save_model(MODELS / f"xgb_{setting}_{model}.json")
            (MODELS / f"xgb_{setting}_{model}_features.json").write_text(json.dumps(cols, indent=1))
            write_card(setting, model, cols, df, met_rows[-1])
        for model in cols_by_model:
            oof[f"abs_err_{model}"] = (oof[f"pred_{model}"] - oof[TARGET]).abs()
        ph = oof.groupby(GROUP).agg(scale_cohort=("scale_cohort", "first"), n_rows=(TARGET, "size"),
                                    MAE_tabular=("abs_err_tabular", "mean"),
                                    MAE_tab_micro=("abs_err_tab_micro", "mean")).reset_index()
        heat_rows.append(ph.assign(setting=setting, delta_MAE=ph.MAE_tab_micro - ph.MAE_tabular))
        oof_parts.append(oof)

    met, per_heat = pd.DataFrame(met_rows), pd.concat(heat_rows, ignore_index=True)
    oof, shap_imp = pd.concat(oof_parts, ignore_index=True), pd.DataFrame(shap_rows)
    met.to_csv(MODELS / "metrics.csv", index=False)
    per_heat.to_csv(MODELS / "per_heat_errors.csv", index=False)
    oof.to_csv(MODELS / "oof_predictions.csv", index=False)
    shap_imp.to_csv(MODELS / "shap_importance.csv", index=False)
    plot_parity(oof, met, MODELS / "parity.png")
    plot_per_heat(per_heat, MODELS / "per_heat_mae.png")
    plot_shap(shap_imp, MODELS / "shap_top10.png")

    # ------------------------------------------------------------ report (also the table view)
    out = ["# Approach A baseline - leave-one-heat-out XGBoost\n",
           f"Seeds averaged: {SEEDS}. Params: {XGB_PARAMS}\n", "## Overall out-of-fold metrics\n",
           met.round(3).to_string(index=False), ""]
    for s in SETTINGS:
        d = per_heat[per_heat.setting == s]
        stat = wilcoxon(d.MAE_tab_micro, d.MAE_tabular) if (d.delta_MAE != 0).any() else None
        out += [f"## {s}: per-heat comparison\n",
                f"Heats improved by microstructure features: {(d.delta_MAE < 0).sum()} / {len(d)}; "
                f"median per-heat ΔMAE {d.delta_MAE.median():+.1f} MPa; "
                f"Wilcoxon signed-rank p = {stat.pvalue:.3f}" if stat else "no difference", "",
                "Worst-predicted heats (Tabular + microstructure):\n",
                d.nlargest(5, "MAE_tab_micro")[[GROUP, "scale_cohort", "n_rows", "MAE_tabular",
                                                "MAE_tab_micro", "delta_MAE"]].round(1).to_string(index=False), ""]
        si = shap_imp[(shap_imp.setting == s) & (shap_imp.model == "tab_micro")].sort_values("mean_abs_shap", ascending=False)
        out += [f"Top 10 features by mean |SHAP| (Tabular + microstructure, {s}):\n",
                si.head(10)[["feature", "mean_abs_shap", "share", "is_microstructure"]].round(3).to_string(index=False), "",
                f"Microstructure features, all 8 (share of total |SHAP| = {si[si.is_microstructure].share.sum():.1%}):\n",
                si[si.is_microstructure][["feature", "mean_abs_shap", "share"]].round(3).to_string(index=False), ""]
    sens, sens_oof = sensitivity(rows, elements, oof)
    sens.to_csv(MODELS / "sensitivity_cpj456.csv", index=False)
    sens_oof.to_csv(MODELS / "oof_sensitivity_cpj456.csv", index=False)
    out += [f"## Sensitivity check: with vs. without {', '.join(SENSITIVITY_HEATS)}\n",
            "These heats stay in the main benchmark: their yield stress between 100 and 550 C rises 44-65% above "
            "room temperature (CPJ-4's two room-temperature replicates differ by 71% in UTS), but no error is "
            "proven (YS < UTS in every row; the NETL guide reports one normalized + tempered condition).\n"
            "a = main run, all heats | b = main run, scored on the other heats only | "
            "c = retrained and scored without them (leave-one-heat-out)\n",
            sens.round(3).to_string(index=False), ""]
    report = "\n".join(out)
    (MODELS / "report.md").write_text(report)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
