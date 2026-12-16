"""Generate the four preprint figures from the committed reports (never from hard-coded numbers or raw data).

Every plotted value is parsed out of reports/*.md at run time, so a re-run benchmark changes the figures and a
number that disappears from a report makes this script fail instead of plotting a stale constant.

    python paper/make_figures.py            # writes paper/figures/fig*.pdf + .png (300 dpi)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = Path(__file__).resolve().parent / "figures"

# Okabe-Ito (colour-blind safe)
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "pdf.fonttype": 42, "svg.hashsalt": "steel-yield-ai", "savefig.dpi": 300,
})
# deterministic PDFs: no creation date in the metadata
PDF_META = {"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None}


# ---------------------------------------------------------------- report parsing
def read(name: str) -> str:
    return (REPORTS / name).read_text(encoding="utf-8")


def md_tables(text: str) -> list[list[dict[str, str]]]:
    """Every pipe table in a markdown text, as a list of row dicts keyed by the header."""
    tables, lines = [], text.splitlines()
    i = 0
    while i < len(lines) - 1:
        if lines[i].startswith("|") and re.match(r"^\|[\s|:-]+\|$", lines[i + 1].strip()):
            header = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            rows, j = [], i + 2
            while j < len(lines) and lines[j].startswith("|"):
                cells = [c.strip() for c in lines[j].strip().strip("|").split("|")]
                rows.append(dict(zip(header, cells)))
                j += 1
            tables.append(rows)
            i = j
        else:
            i += 1
    return tables


def md_val(text: str, col: str, **match: str) -> str:
    """Cell `col` of the single pipe-table row (in a table that has column `col`) whose cells equal every `match`."""
    hits = [r for t in md_tables(text) for r in t if col in r and all(r.get(k) == v for k, v in match.items())]
    if len(hits) != 1:
        raise LookupError(f"expected 1 row with {col!r} matching {match}, found {len(hits)}")
    return hits[0][col]


def fw_rows(text: str, first_header: str) -> list[dict[str, str]]:
    """Rows of the fixed-width (pandas to_string) block whose header line starts with `first_header`."""
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if ln.split()[:1] == [first_header] and i + 1 < len(lines):
            header = re.split(r"\s{2,}", ln.strip())   # pandas pads columns; names like "holm_p(3 primary)" keep one space
            rows = []
            for row in lines[i + 1:]:
                if not row.strip() or row.startswith("```"):
                    break
                cells = row.split()
                if len(cells) == len(header):
                    rows.append(dict(zip(header, cells)))
            return rows
    raise LookupError(f"no fixed-width block starting with {first_header!r}")


def fw_row(text: str, first_header: str, **match: str) -> dict[str, str]:
    hits = [r for r in fw_rows(text, first_header) if all(r.get(k) == v for k, v in match.items())]
    if len(hits) != 1:
        raise LookupError(f"expected 1 row matching {match} under {first_header!r}, found {len(hits)}")
    return hits[0]


def search(text: str, pattern: str) -> re.Match:
    m = re.search(pattern, text)
    if not m:
        raise LookupError(f"pattern not found: {pattern}")
    return m


def numbers() -> dict:
    """Every value the figures plot, parsed from reports/. Also used by tests/test_paper_numbers.py."""
    tab, m15 = read("v2_tabular_benchmark.md"), read("v2_milestone15.md")
    cal, vis, mil = read("v2_calphad_physics.md"), read("v2_physical_scale_vision.md"), read("v2_multilab_attention_mil.md")
    f = float
    n: dict = {}

    # Fig 1: broad_base macro per-paper MAE ladder (06) + TMP (07) + leaky contrast (06, same features as +HT)
    ladder = [("Predict mean", "mean_baseline"), ("Composition + T", "comp_only"), ("+ physics descriptors", "comp_physics"),
              ("+ heat treatment", "comp_physics_ht")]
    n["ladder"] = [(lab, f(md_val(tab, "macro_paper_MAE", model=key, n_rows="1482"))) for lab, key in ladder]
    n["ladder"].append(("+ processing (TMP)", f(md_val(m15, "macro_paper_MAE", cohort="broad_base", model="comp_physics_ht_tmp"))))
    leaky, ht = "LEAKY_random_rows(contrast_only)", "comp_physics_ht"
    n["leaky_macro"] = f(md_val(tab, "macro_paper_MAE", model=leaky, n_rows="1482"))
    n["row_gap_broad"] = (f(md_val(tab, "MAE", model=ht, n_rows="1482")), f(md_val(tab, "MAE", model=leaky, n_rows="1482")))
    n["row_gap_strict"] = (f(md_val(tab, "MAE", model=ht, n_rows="690")), f(md_val(tab, "MAE", model=leaky, n_rows="690")))
    n["tmp_holm_broad"] = f(md_val(m15, "holm_p(2 tests)", cohort="broad_base", comparison="comp_physics_ht_tmp vs comp_physics_ht"))

    # Fig 2: real feature block vs its shuffled/permuted control (delta macro MAE, MPa) + Holm p
    abl = []
    for setting, label in (("broad_base|base_comp_ht_tmp", "steel_pp broad (313 papers)"), ("all_32", "NETL all 32 heats"),
                           ("clean_29", "NETL clean 29 heats")):
        r = fw_row(cal, "dataset", setting=setting)
        abl.append(("A: CALPHAD", label, f(r["d_macro(calphad-base)"]), f(r["ctrl_d_mean"]), f(r["holm_p(3 primary)"])))
    for setting, label in (("all_32", "NETL all 32 heats"), ("clean_29", "NETL clean 29 heats")):
        r = fw_row(vis, "setting", setting=setting)
        abl.append(("B: DINOv2 mean pool", label, f(r["d_macro(dino-base)"]), f(r["ctrl_d_mean"]), f(r["holm_p(2 primary)"])))
    for setting, label in (("low_mag_all_22", "NETL low-mag 22 heats"), ("low_mag_clean_19", "NETL low-mag 19 heats")):
        r = fw_row(mil, "setting", setting=setting)
        abl.append(("C: attention vs mean pool", label, f(r["d(attn-mean)"]), f(r["ctrl_d(attn_shuffled-mean)"]), f(r["holm_p(2 primary)"])))
    n["ablations"] = abl

    # Fig 3: UHCSDB carbide isotropy audit
    m = search(vis, r"Carbide isotropy over (\d+) particles in (\d+) spheroidite images, mean ln\(sigma_y/sigma_x\): "
                    r"as_is ([+-]?[\d.]+), stretch_y_([\d.]+) ([+-]?[\d.]+), squash_y_([\d.]+) ([+-]?[\d.]+)")
    n["uhcs"] = {"particles": int(m[1]), "images": int(m[2]), "as_is": f(m[3]), "stretch": f(m[4]), "stretch_val": f(m[5]),
                 "squash": f(m[6]), "squash_val": f(m[7]),
                 "tolerance": f(search(vis, r"\(tolerance ([\d.]+)\)")[1]),
                 "frames": search(vis, r"Frame sizes: \{'(\d+x\d+)': (\d+)\}").groups()}

    # Fig 4: pipeline facts
    n["lab_probe"] = f(search(mil, r"lab_probe_bal_acc \(LOHO, mean-pool PCs\)\s+pooled\s+\d+\s+NaN\s+([\d.]+)")[1])
    n["target_um_per_px"] = f(fw_row(vis, "dataset", label="100um_low_mag")["target_um_per_px"])
    return n


# ---------------------------------------------------------------- figures
def signed(x: float, fmt: str = "+.1f") -> str:
    return format(x, fmt).replace("-", "\u2212")   # typographic minus


def save(fig, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", metadata=PDF_META)
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def fig1(n: dict) -> None:
    labels = [lab for lab, _ in n["ladder"]] + ["Random row split\n(same features as + heat treatment)"]
    vals = [v for _, v in n["ladder"]] + [n["leaky_macro"]]
    colors = [OI["grey"]] + [OI["blue"]] * (len(n["ladder"]) - 1) + [OI["vermillion"]]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    y = list(range(len(vals)))[::-1]
    bars = ax.barh(y, vals, color=colors, height=0.62)
    bars[-1].set_hatch("///")
    bars[-1].set_edgecolor("white")
    for yi, v in zip(y, vals):
        ax.text(v + 4, yi, f"{v:.1f}", va="center", fontsize=8)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Macro per-paper MAE (MPa), 313 papers, grouped 10-fold CV, 5 seeds")
    ax.set_xlim(0, max(vals) * 1.12)
    ax.axhline(0.5, color=OI["black"], lw=0.6, ls=":")
    (hb, lb), (hs, ls_) = n["row_gap_broad"], n["row_gap_strict"]
    note = (f"Row-level MAE, paper-grouped vs random split (+ heat treatment features): broad {hb:.1f} vs {lb:.1f} MPa "
            f"({signed(lb - hb)}), strict {hs:.1f} vs {ls_:.1f} MPa ({signed(ls_ - hs)}).\n"
            f"+ TMP vs + heat treatment: Holm p = {n['tmp_holm_broad']:.4f}.")
    ax.text(0.0, -0.3, note, transform=ax.transAxes, ha="left", va="top", fontsize=7.2, color=OI["black"])
    save(fig, "fig1_leakage_ladder")


def fig2(n: dict) -> None:
    abl = n["ablations"]
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    y = list(range(len(abl)))[::-1]
    for yi, (_, _, real, ctrl, _) in zip(y, abl):
        ax.plot([real, ctrl], [yi, yi], color=OI["grey"], lw=0.8, zorder=1)
    ax.scatter([a[2] for a in abl], y, s=34, color=OI["blue"], zorder=3, label="real feature block")
    ax.scatter([a[3] for a in abl], y, s=34, facecolor="white", edgecolor=OI["vermillion"], marker="D", lw=1.1, zorder=3,
               label="shuffled / permuted control (mean)")
    ax.axvline(0, color=OI["black"], lw=0.8)
    ax.set_yticks(y, [f"{a[0]}  |  {a[1]}" for a in abl])
    lo = min(min(a[2], a[3]) for a in abl)
    hi = max(max(a[2], a[3]) for a in abl)
    ax.set_xlim(lo - 1.5, hi + 6.5)
    for yi, a in zip(y, abl):
        ax.text(hi + 6.3, yi, f"Holm p {a[4]:.3f}", va="center", ha="right", fontsize=7.4)
    ax.set_xlabel("Change in macro MAE vs base model (MPa); negative = better")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.13), ncol=2, frameon=False, fontsize=7.6)
    ax.text(0.0, -0.2, "A, B: change vs the same model without the block. C: attention pooling vs mean pooling.",
            transform=ax.transAxes, fontsize=7, color=OI["grey"])
    save(fig, "fig2_ablation_controls")


def fig3(n: dict) -> None:
    u = n["uhcs"]
    h, w = u["frames"][0].split("x")   # the report prints frame sizes as height x width
    labels = [f"Kaggle copy as distributed\n({w} × {h} px, {u['frames'][1]} frames)",
              f"Vertical stretch × {u['stretch']}\n(positive control)", f"Vertical squash × {u['squash']}\n(positive control)"]
    vals = [u["as_is"], u["stretch_val"], u["squash_val"]]
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    ax.axhspan(-u["tolerance"], u["tolerance"], color=OI["green"], alpha=0.15, lw=0)
    ax.text(-0.36, u["tolerance"] + 0.004, f"isotropic tolerance ±{u['tolerance']}", ha="left", va="bottom", fontsize=7, color=OI["green"])
    bars = ax.bar(range(3), vals, color=[OI["vermillion"], OI["sky"], OI["purple"]], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.006 if v >= 0 else -0.006), signed(v, "+.3f"), ha="center",
                va="bottom" if v >= 0 else "top", fontsize=8)
    ax.axhline(0, color=OI["black"], lw=0.8)
    ax.set_xticks(range(3), labels, fontsize=7.4)
    ax.set_ylabel("mean ln(σy / σx) of carbides")
    ax.set_ylim(min(vals) - 0.035, 0.05)
    ax.set_title(f"{u['particles']:,} spheroidite carbides in {u['images']} images", fontsize=8.5)
    save(fig, "fig3_uhcs_audit")


def fig4(n: dict) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=color, ec=OI["black"],
                                    lw=0.7, alpha=0.9))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=7.0, weight="bold")
        ax.text(x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=6.0, linespacing=1.25)

    def arrow(x0, y0, x1, y1, color=OI["black"], ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=0.8, color=color, ls=ls))

    light = {"in": "#E8F1F8", "chk": "#FFF4D6", "img": "#E6F5EF", "model": "#F3E6EE", "bad": "#FBE3D6"}
    y0, h, w = 22, 18, 18.4
    xs = [0.5, 20.5, 40.5, 60.5, 80.5]
    box(xs[0], y0, w, h, "Lab bundles", "NETL SEM BMP\nEPFL .h5oina (SE)\nliterature CSV", light["in"])
    box(xs[1], y0, w, h, "3-table schema", "specimens\nmechanical_tests\nmicrographs\nvalidator exit 0/1/2", light["chk"])
    box(xs[2], y0, w, h, "Calibration", "override > FEI / Zeiss\n> ImageJ > TIFF (cm)\n> scale-bar footer\nelse fail loudly", light["chk"])
    box(xs[3], y0, w, h, "Patching", f"{n['target_um_per_px']:.2f} µm/px, 224 px\ncentred grid\nmax upscale 1.5×\nSHA-256 pixel cache",
        light["img"])
    box(xs[4], y0, w, h, "In-fold models", "DINOv2 CLS (frozen)\nmean pool | gated\nattention MIL\nPCA + XGBoost", light["model"])
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(a + w + 0.6, y0 + h / 2, b - 0.6, y0 + h / 2)

    box(xs[2], 1.5, w, 13, "Rejected", "unknown calibration\nnon-square pixels\nresampled copies", light["bad"])
    arrow(xs[2] + w / 2, y0 - 0.6, xs[2] + w / 2, 15.3, color=OI["vermillion"])
    box(xs[1], 1.5, w, 13, "Tensile-curve gate", "elastic R² ≥ 0.98\nYS < UTS\nE 80–250 GPa", light["chk"])
    arrow(xs[1] + w / 2, y0 - 0.6, xs[1] + w / 2, 15.3)
    box(xs[4], 1.5, w, 13, "Diagnostics", f"lab probe = {n['lab_probe']:.2f}\ncontrast |ρ|\nshuffled controls", light["bad"])
    arrow(xs[4] + w / 2, y0 - 0.6, xs[4] + w / 2, 15.3, color=OI["vermillion"], ls="--")
    ax.text(50, 43.5, "Leave-one-heat-out / paper-grouped folds: every fit, PCA and normalisation sees training groups only",
            ha="center", va="top", fontsize=7, style="italic")
    save(fig, "fig4_multilab_pipeline")


def main() -> int:
    n = numbers()
    for fn in (fig1, fig2, fig3, fig4):
        fn(n)
    print(f"wrote 4 figures (pdf + png) to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
