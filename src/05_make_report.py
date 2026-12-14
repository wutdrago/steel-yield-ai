"""Phase 5: one master comparison (CSV + Markdown + chart) of every approach, from the saved 03/04 outputs.

Reads (pulled from WSL): models/sensitivity_cpj456.csv, models/per_heat_errors.csv,
models/oof_sensitivity_cpj456.csv, models/fusion/b1_<mode>_metrics.csv, b1_<mode>_contrast_diagnostic.csv.
Writes (tracked, GitHub-ready): reports/master_comparison.csv, reports/master_comparison.md, and
reports/figures/: master_comparison.png plus lightweight copies of the README figures (parity.png,
shap_top10.png, per_heat_mae.png from 03; JPEG-downscaled 02 audit montages).
Runs on Windows or WSL (pandas, scipy, matplotlib, OpenCV).

Views: all22 = 22 low-mag heats (CPJ + P92 + TAF); clean19 = retrained and scored without CPJ-4/5/6.
"Base" for the Wilcoxon / heats-better columns is the matching model without image features
(tabular for the with-chemistry block, temperature-only for the no-chemistry block).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
MODELS, FUSION, REPORTS = ROOT / "models", ROOT / "models" / "fusion", ROOT / "reports"
FIGURES = REPORTS / "figures"
MAX_FIGURE_BYTES = 1_000_000  # keep every tracked figure under ~1 MB
MODES = {"stretch": "percentile stretch", "histmatch": "fixed denoise + hist. match",
         "reordered": "stretch + noise-scaled denoise + hist. match"}
SUSPECT = ["CPJ-4", "CPJ-5", "CPJ-6"]
GROUP, TARGET = "Alloy", "Yield Stress, [MPa]"
VIEW_OF_VARIANT = {"a_main_all_heats": "all22", "c_retrained_without": "clean19"}

# chart tokens: dataviz reference palette (light); slot 1 blue / slot 2 orange validated as a pair
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
VIEW_STYLE = {"all22": ("#257de0", "o", "all 22 low-mag heats"),
              "clean19": ("#f47230", "D", "19 heats, without CPJ-4/5/6")}


def wil(a: pd.Series, b: pd.Series) -> tuple[int, float]:
    a, b = a.align(b, join="inner")
    return int((a < b).sum()), float(wilcoxon(a, b).pvalue)


def rows_03() -> list[dict]:
    sens = pd.read_csv(MODELS / "sensitivity_cpj456.csv")
    ph = pd.read_csv(MODELS / "per_heat_errors.csv")
    oc = pd.read_csv(MODELS / "oof_sensitivity_cpj456.csv")
    out = []
    for setting, views in [("low_mag", ("all22", "clean19")), ("all_32", ("all32", "clean29"))]:
        for variant, view in zip(VIEW_OF_VARIANT, views):
            for model, name in [("tabular", "Tabular XGBoost (composition + temperature)"),
                                ("tab_micro", "+ classical grain features (8 heat medians)")]:
                r = sens[(sens.setting == setting) & (sens.model == model) & (sens.variant == variant)].iloc[0]
                better = p = np.nan
                if model == "tab_micro":
                    if variant == "a_main_all_heats":
                        d = ph[ph.setting == setting].set_index(GROUP)
                        better, p = wil(d.MAE_tab_micro, d.MAE_tabular)
                    else:
                        d = oc[oc.setting == setting].assign(err=lambda x: (x.pred - x[TARGET]).abs())
                        m = d.pivot_table(index=GROUP, columns="model", values="err", aggfunc="mean")
                        better, p = wil(m.tab_micro, m.tabular)
                out.append({"block": "with_chemistry" if setting == "low_mag" else "all_32_heats (both cohorts)",
                            "approach": name, "source": "03",
                            "short_name": "Tabular XGBoost" if model == "tabular" else "+ grain features (classical CV)", "view": view, "n_heats": r.n_heats, "n_rows": r.n_rows,
                            "MAE_MPa": r.MAE_MPa, "RMSE_MPa": r.RMSE_MPa, "R2": r.R2,
                            "heats_better_than_base": better, "wilcoxon_p_vs_base": p})
    return out


def rows_04() -> list[dict]:
    out = []
    for mode, label in MODES.items():
        f = FUSION / f"b1_{mode}_metrics.csv"
        if not f.exists():
            print(f"warning: {f.relative_to(ROOT)} missing - run 04 --photometric {mode}")
            continue
        met = pd.read_csv(f)
        diag = pd.read_csv(FUSION / f"b1_{mode}_contrast_diagnostic.csv")
        leak = float(diag[diag.raw_stat == "raw_std"].spearman_rho.abs().max())
        for _, r in met.iterrows():
            m = r.model.split(" (")[0]
            block = "with_chemistry" if r.family == "with_chem" else "no_chemistry (temperature only)"
            # tabular comes from 03; temperature-only and the contrast control don't depend on the mode
            if m == "tabular" or (m in ("temp_only", "tab_contrast") and mode != "stretch"):
                continue
            name = {"tab_micronet": f"+ MicroNet B1 [{label}]", "temp_micronet": f"+ MicroNet B1 [{label}]",
                    "tab_shuffled": f"control: shuffled MicroNet [{label}]",
                    "temp_shuffled": f"control: shuffled MicroNet [{label}]",
                    "tab_contrast": "control: raw brightness + contrast only",
                    "temp_only": "Temperature only"}[m]
            short = {"tab_micronet": f"+ MicroNet · {mode}", "temp_micronet": f"+ MicroNet · {mode}",
                     "tab_shuffled": f"   shuffled control · {mode}", "temp_shuffled": f"   shuffled control · {mode}",
                     "tab_contrast": "+ brightness/contrast only (control)", "temp_only": "Temperature only"}[m]
            out.append({"block": block, "approach": name, "short_name": short, "source": f"04 b1 {mode}", "view": r.view,
                        "n_heats": r.n_heats, "n_rows": r.n_rows, "MAE_MPa": r.MAE_MPa, "RMSE_MPa": r.RMSE_MPa,
                        "R2": r.R2, "heats_better_than_base": r.get("heats_better_than_base"),
                        "wilcoxon_p_vs_base": r.get("wilcoxon_p_vs_base"), "shuffle_sd_MAE": r.get("shuffle_sd_MAE"),
                        "perm_p_vs_shuffles": r.get("perm_p_micronet"),
                        "contrast_leak_max_abs_rho": leak if name.startswith("+ MicroNet") else np.nan})
    # the permutation p tests the REAL embedding against its shuffles: report it on the MicroNet row
    for r in out:
        if r["short_name"].strip().startswith("shuffled"):
            twin = next(o for o in out if o["block"] == r["block"] and o["view"] == r["view"]
                        and o["short_name"] == "+ MicroNet · " + r["short_name"].split("· ")[1])
            twin["perm_p_vs_shuffles"], r["perm_p_vs_shuffles"] = r["perm_p_vs_shuffles"], np.nan
    return out


def style(ax):
    ax.set_facecolor("white")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def chart(df: pd.DataFrame, path: Path) -> None:
    blocks = [("with_chemistry", "With chemistry: composition + temperature", "Tabular XGBoost"),
              ("no_chemistry (temperature only)", "Without chemistry: temperature only", "Temperature only")]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), dpi=150)
    fig.subplots_adjust(left=0.19, right=0.985, wspace=0.62, bottom=0.2, top=0.84)
    for ax, (block, title, base) in zip(axes, blocks):
        style(ax)
        d = df[df.block == block]
        order = list(dict.fromkeys(d.short_name))
        y = {a: len(order) - 1 - i for i, a in enumerate(order)}
        for view, (color, marker, _) in VIEW_STYLE.items():
            dv = d[d.view == view]
            ref = dv[dv.short_name == base].MAE_MPa.item()
            ax.axvline(ref, color=color, lw=1, ls=(0, (3, 3)), alpha=0.7, zorder=1)
            off = 0.13 if view == "all22" else -0.13
            for _, r in dv.iterrows():
                yy = y[r.short_name] + off
                if pd.notna(r.get("shuffle_sd_MAE")):
                    ax.hlines(yy, r.MAE_MPa - r.shuffle_sd_MAE, r.MAE_MPa + r.shuffle_sd_MAE, color=color, lw=2, alpha=0.45, zorder=2)
                ax.scatter(r.MAE_MPa, yy, s=34, marker=marker, color=color, edgecolor="white", linewidth=1.0, zorder=3)
            ax.annotate(f"{ref:.1f}", (ref, len(order) - 0.35), ha="center", va="bottom", fontsize=7, color=INK2)
        ax.set_yticks(list(y.values()), list(y.keys()), fontsize=7.5, color=INK)
        ax.set_ylim(-0.7, len(order) - 0.1)
        ax.set_xlabel("MAE on held-out heats, leave-one-heat-out (MPa) - lower is better", fontsize=8, color=INK2)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left", pad=14)
    handles = [plt.Line2D([], [], ls="", marker=m, color=c, markeredgecolor="white", markersize=6, label=l)
               for c, m, l in VIEW_STYLE.values()]
    handles += [plt.Line2D([], [], color=INK2, lw=2, alpha=0.45, label="shuffled control: mean ± 1 SD (20 runs)"),
                plt.Line2D([], [], color=INK2, lw=1, ls=(0, (3, 3)), label="no-image baseline")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Do micrographs improve yield-strength prediction? 100 µm low-mag cohort (CPJ + P92 + TAF)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def stage_figures() -> list[Path]:
    """Copy the README figures out of the gitignored models/ and data/ folders (montages as downscaled JPEG)."""
    import shutil
    import cv2
    out = []
    for name in ("parity.png", "shap_top10.png", "per_heat_mae.png"):
        shutil.copy2(MODELS / name, FIGURES / name)
        out.append(FIGURES / name)
    for cohort in ("100um_low_mag", "10um_high_mag"):
        img = cv2.imread(str(ROOT / "data" / f"audit_{cohort}.png"))
        for scale, q in [(0.8, 85), (0.65, 80), (0.5, 75)]:  # first setting that fits under MAX_FIGURE_BYTES
            small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, q])
            if ok and len(buf) <= MAX_FIGURE_BYTES:
                break
        dst = FIGURES / f"audit_{cohort}.jpg"
        dst.write_bytes(buf.tobytes())
        out.append(dst)
    return out


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows_03() + rows_04())
    block_order = {"with_chemistry": 0, "no_chemistry (temperature only)": 1, "all_32_heats (both cohorts)": 2}
    df = df.sort_values(["block", "view"], key=lambda s: s.map(block_order) if s.name == "block" else s,
                        kind="stable").reset_index(drop=True)
    df.to_csv(REPORTS / "master_comparison.csv", index=False)
    chart(df, FIGURES / "master_comparison.png")
    staged = stage_figures() + [FIGURES / "master_comparison.png"]

    fmt = df.copy()
    for c, nd in [("MAE_MPa", 1), ("RMSE_MPa", 1), ("R2", 3), ("wilcoxon_p_vs_base", 3), ("shuffle_sd_MAE", 2),
                  ("perm_p_vs_shuffles", 3), ("contrast_leak_max_abs_rho", 2)]:
        fmt[c] = fmt[c].map(lambda v: "" if pd.isna(v) else f"{v:.{nd}f}")
    fmt["heats_better_than_base"] = df.apply(lambda r: "" if pd.isna(r.heats_better_than_base)
                                             else f"{int(r.heats_better_than_base)}/{int(r.n_heats)}", axis=1)
    cols = ["approach", "view", "MAE_MPa", "RMSE_MPa", "R2", "heats_better_than_base", "wilcoxon_p_vs_base",
            "shuffle_sd_MAE", "perm_p_vs_shuffles", "contrast_leak_max_abs_rho", "source"]
    md = ["# Master comparison - leave-one-heat-out yield-strength prediction\n",
          "Cohort: 100 µm low-mag micrographs (CPJ + P92 + TAF). Views: **all22** = all 22 heats; "
          "**clean19** = retrained and scored without CPJ-4/5/6 (suspect labels, kept in the main benchmark). "
          "Every model uses the same folds, XGBoost parameters and 5 seeds. *Base* = the same model without image "
          "features. *perm p* = share of 20 shuffled-embedding runs at least as good as the real embedding. "
          "*leak* = max |Spearman ρ| between embedding PCs 1-3 and raw image contrast (std).\n",
          "![master comparison](figures/master_comparison.png)\n"]
    for block in block_order:
        sub = fmt[df.block == block]
        if sub.empty:
            continue
        md += [f"## {block}\n", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        md += ["| " + " | ".join(str(v) for v in r) + " |" for r in sub[cols].itertuples(index=False)]
        md.append("")
    (REPORTS / "master_comparison.md").write_text("\n".join(md), encoding="utf-8")
    for f in staged:
        print(f"{f.relative_to(ROOT).as_posix():45s} {f.stat().st_size / 1e3:7.0f} kB")
        assert f.stat().st_size <= MAX_FIGURE_BYTES, f"{f.name} too large for the repo"
    print(f"wrote reports/master_comparison.csv/.md ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
