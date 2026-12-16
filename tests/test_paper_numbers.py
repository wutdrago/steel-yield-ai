"""The preprint quotes its numbers; it never retypes them.

Every number in the body of paper/main.tex must sit inside a CLAIMS excerpt, and every claim's numbers must appear
verbatim in an excerpt of a committed source file (reports/*.md, CLAUDE.md, README.md). A handful of numbers are
derived (sums, differences); DERIVED recomputes them from the parsed report tables. make_figures.py must run and
parse the same reports, so the figures cannot drift from the text either.
"""
from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
TEX = PAPER / "main.tex"

pytest.importorskip("matplotlib")

# (excerpt of main.tex, committed source file, excerpt of that file). The numbers in the first excerpt must all occur
# in the third, digit for digit (sign ignored: LaTeX writes ranges as 93--96).
T, M15, CAL, VIS, MIL, CL, RD = ("reports/v2_tabular_benchmark.md", "reports/v2_milestone15.md",
                                 "reports/v2_calphad_physics.md", "reports/v2_physical_scale_vision.md",
                                 "reports/v2_multilab_attention_mil.md", "CLAUDE.md", "README.md")
CLAIMS: list[tuple[str, str, str]] = [
    # abstract
    ("1,482 literature yield strengths from 313 papers", T, "(1482 rows, 313 papers)"),
    ("9\\% Cr steels", CL, "9% Cr"),
    ("250 labelled rows with 837 images", CL, "32 heats, 250 labelled rows, 837 images"),
    ("4 alloys with\n8 specimen bags", MIL, "EPFL heats = 4 alloys with 8 specimen bags"),
    ("MAE from 249.64", T, "| comp_physics_ht | 1482 | 313 | 249.64 |"),
    ("to 149.23~MPa (broad cohort)", T, "| LEAKY_random_rows(contrast_only) | 1482 | 313 | 149.23 |"),
    ("and from 262.91", T, "| comp_physics_ht | 690 | 161 | 262.91 |"),
    ("to 133.22~MPa (strict cohort)", T, "| LEAKY_random_rows(contrast_only) | 690 | 161 | 133.22 |"),
    ("to\n239.6~MPa (Holm", M15, "macro per-paper MAE 251.6 -> 239.6 MPa"),
    ("from 272 to", T, "composition + T 272"),
    ("Holm-adjusted $p = 0.0028$", M15, "| 313 | -12.0443 | 186 | 127 | 0.0014 | 0.0028 |"),
    ("split-conformal 90\\% intervals for that model have a median width\nof 963~MPa", M15,
     "median width 998 (Milestone 1) -> 963 (global, +TMP) -> 993 MPa (Mondrian)"),
    ("CALPHAD equilibrium phase fractions (0/3)", CAL, "0/3 pre-specified tests significant after Holm"),
    ("fixed physical pixel size (0/2)", VIS, "0/2 primary tests significant after Holm"),
    ("balanced accuracy 1.000", MIL, "lab_probe_bal_acc (LOHO, mean-pool PCs) pooled      30      NaN        1.000"),
    # introduction
    ("9\\% Cr dataset", CL, "9% Cr"),
    ("reaches 62.1~MPa", T, "62.1 MPa for v1's NETL-only"),
    ("over\nall 32 heats", T, "NETL all_32, leave-one-heat-out"),
    ("and 35.7~MPa without three heats", T, "35.7 MPa for v1's NETL-only"),
    ("reaches 184-246~MPa", T, "MAE 184-246 MPa over the four steel_pp training sets"),
    ("(171-225~MPa on the 29 cleaner heats)", T, "NETL clean_29, zero-shot** (trained on steel_pp only, predicting NETL blind): MAE 171-225 MPa"),
    ("Only 11 of those papers (47 rows)", T, "| broad_base|Cr7-13 | 47 | 11 | all_32 | all_T |"),
    ("NETL's 7--13\\% Cr range", CL, "Only 11 broad papers (47 rows) have 7-13% Cr"),
    ("trained on 313 literature papers", T, "(1482 rows, 313 papers)"),
    # section 2
    ("The strict cohort (690 rows, 161 papers)", T, "| strict_base | 690 | 609 | 161 |"),
    ("the broad cohort (1,482 rows, 313 papers)", T, "| broad_base | 1482 | 1401 | 313 |"),
    ("11 rows with YS $\\geq$ UTS are dropped", T, "11 rows with YS >= UTS (same state+orientation) are dropped"),
    ("+6.5~MPa ($p = 0.16$, strict)", T, "steelbench aux in training folds: +6.5 MPa (p = 0.16)"),
    ("-1.8~MPa ($p = 0.52$, broad)", T, "steelbench aux in training folds: -1.8 MPa (p = 0.52)"),
    ("32 heats, 250 labelled rows and 837 images", CL, "32 heats, 250 labelled rows, 837 images"),
    ("10 heats, 29 rows, 311 images at\n0.041", CL, "10 heats, 29 rows, 311 images, 0.041 µm/px"),
    ("22 heats, 221 rows, 526 images at about 0.41", CL, "22 heats, 221 rows, 526 images, ~0.41 µm/px"),
    ("\\O{} 2.5~mm, A0 = 4.909\\,\\mmsq, 10~mm gauge", CL, "gauge length 10 mm, Ø 2.5 mm -> **A0 = 4.909 mm²**"),
    ("0.2\\% offset method", CL, "0.2 % offset"),
    ("+552 vs paper +547~MPa", CL, "Al1.5 AB V +552 vs paper +547 MPa over 316L"),
    ("ageing at 450~\\textdegree{}C", CL, "A450 = 450 °C / 180 min"),
    ("C +32.3\\% vs +32\\%", CL, "A450 strengthening +32.3 % vs +32 %"),
    ("absolute values are 6--9\\% low", CL, "Absolute anchors are **6–9 % low**"),
    ("$\\pm$10\\% uncertainty", CL, "roughly ±10 % uncertainty"),
    ("Eight conditions from 4 alloys", MIL, "EPFL heats = 4 alloys with 8 specimen bags"),
    ("300 dpi = 84.7\\umpx", CL, "300 dpi = 84.7 µm/px"),
    ("837/837 images", CL, "**837/837 identical `microns_per_px` and `crop_box`**"),
    ("reject YS NaN/$\\leq$ 0, elastic \\Rsq{} < 0.98, YS $\\geq$ UTS, or a\nfitted modulus outside 80-250 GPa", CL,
     "reject YS NaN/<= 0, elastic R2 < 0.98, YS >= UTS, E_fit outside 80-250 GPa"),
    ("11 tests pass", CL, "-> **11 tests**"),
    ("its 961 frames", VIS, "Frame sizes: {'481x645': 961}"),
    ("645 $\\times$ 481 pixels", VIS, "frame size [(481, 645)] is not the documented"),
    ("documented 645 $\\times$ 484\n(645 $\\times$ 446 after the 38 px data bar)", VIS,
     "the documented 645 x 484 (645 x 446 after the 38 px data bar)"),
    ("Over 24,522 particles\nin 374 spheroidite images", VIS, "Carbide isotropy over 24522 particles in 374 spheroidite images"),
    ("is $-0.058$, outside a tolerance of 0.02", VIS, "mean ln(sy/sx) -0.058 (tolerance 0.02)"),
    ("stretch by 1.078 restores $+0.002$, and a squash by 0.928 gives $-0.112$", VIS,
     "stretch_y_1.078 +0.002, squash_y_0.928 -0.112"),
    # section 3
    ("across 313 papers", T, "(1482 rows, 313 papers)"),
    ("GroupKFold(10, shuffle) over seeds\n[0, 1, 2, 3, 4]", T, "GroupKFold(10, shuffle) grouped by `source_id` (paper), seeds [0, 1, 2, 3, 4]"),
    ("predict-mean 343 $\\to$ composition + T 272\n$\\to$ + physics 266 $\\to$ + heat treatment 252", T,
     "predict-mean 343 -> composition + T 272 -> + physics 266 -> + heat treatment 252"),
    ("from 251.6 $\\to$\n239.6 MPa", M15, "macro per-paper MAE 251.6 -> 239.6 MPa"),
    ("-20.3 MPa (Wilcoxon p = 0.0005)", T, "-20.3 MPa (Wilcoxon p = 0.0005)"),
    ("186/313 papers (Holm-adjusted $p$ 0.0028)", M15, "| 313 | -12.0443 | 186 | 127 | 0.0014 | 0.0028 |"),
    ("267.3 $\\to$ 250.0 MPa (p = 0.0045)", M15, "macro per-paper MAE 267.3 -> 250.0 MPa (row MAE 262.9 -> 242.5, RMSE 349.5 -> 322.4, R2 0.289 -> 0.395); 92/161 papers better, Wilcoxon p = 0.0045"),
    ("Broad cohort (1,482 rows, 313 papers)", T, "(1482 rows, 313 papers)"),
    ("10-fold CV, 5 seeds", CL, "`GroupKFold(10, shuffle)` grouped by `source_id`, 5 seeds"),
    ("342.55 & -0.01 & 342.98", T, "| mean_baseline | 1482 | 313 | 342.55 | 1.48 | 421.01 | -0.01 | 342.98 |"),
    ("269.45 & 0.26  & 272.00", T, "| comp_only | 1482 | 313 | 269.45 | 4.74 | 359.12 | 0.26 | 272.00 |"),
    ("267.75 & 0.27  & 265.57", T, "| comp_physics | 1482 | 313 | 267.75 | 2.23 | 357.30 | 0.27 | 265.57 |"),
    ("249.64 & 0.39  & 251.65", T, "| comp_physics_ht | 1482 | 313 | 249.64 | 1.64 | 327.04 | 0.39 | 251.65 |"),
    ("236.91 & 0.44  & 239.61", M15, "| broad_base | comp_physics_ht_tmp | 1482 | 313 | 236.91 | 0.48 | 313.57 | 0.44 | 239.61 |"),
    ("149.23 & 0.73 & 178.91", T, "| LEAKY_random_rows(contrast_only) | 1482 | 313 | 149.23 | 0.68 | 217.24 | 0.73 | 178.91 |"),
    ("row MAE of 149.23 instead", T, "| LEAKY_random_rows(contrast_only) | 1482 | 313 | 149.23 | 0.68 | 217.24 | 0.73 | 178.91 |"),
    ("of 249.64~MPa on the broad cohort", T, "| comp_physics_ht | 1482 | 313 | 249.64 |"),
    ("and 133.22 instead of", T, "| LEAKY_random_rows(contrast_only) | 690 | 161 | 133.22 |"),
    ("instead of 262.91~MPa", T, "| comp_physics_ht | 690 | 161 | 262.91 |"),
    ("93-96\\% of test rows", CL, "puts 93-96% of test rows in seen papers"),
    ("gives\n178.91", T, "| LEAKY_random_rows(contrast_only) | 1482 | 313 | 149.23 | 0.68 | 217.24 | 0.73 | 178.91 |"),
    ("instead of 251.65~MPa", T, "| comp_physics_ht | 1482 | 313 | 249.64 | 1.64 | 327.04 | 0.39 | 251.65 |"),
    ("(171 papers)", M15, "carbon_low_alloy 1010 MPa (cov 0.89, 171 papers)"),
    ("(86 papers)", M15, "ahss_mn_si 966 MPa (cov 0.90, 86 papers)"),
    ("(34 papers)", M15, "austenitic_stainless 1140 MPa (cov 0.89, 34 papers)"),
    ("(19 papers)", M15, "ferritic_martensitic_cr 969 MPa (cov 0.97, 19 papers)"),
    ("(6 papers)", M15, "high_alloy_tool_maraging 1003 MPa (cov 0.57, 6 papers)"),
    ("ALL\\_ELIGIBLE -5.1 MPa\nmacro vs global, p = 0.058", M15, "ALL_ELIGIBLE -5.1 MPa macro vs global (p = 0.058"),
    ("Split-conformal 90\\% intervals", T, "Conformal 90%"),
    ("median width 998 (Milestone 1) $\\to$ 963 (global, +TMP) $\\to$ 993 MPa (Mondrian),\ncoverage 0.892 / 0.893 / 0.891",
     M15, "median width 998 (Milestone 1) -> 963 (global, +TMP) -> 993 MPa (Mondrian), coverage 0.892 / 0.893 / 0.891"),
    ("range from 966 to 1140~MPa", M15, "ahss_mn_si 966 MPa (cov 0.90, 86 papers); ferritic_martensitic_cr 969 MPa (cov 0.97, 19 papers); austenitic_stainless 1140 MPa"),
    ("covered only 0.57 of the time", M15, "high_alloy_tool_maraging 1003 MPa (cov 0.57, 6 papers)"),
    ("tested in 8 settings with Holm correction: 0 significant after correction", M15,
     "**Pre-registered physics_7** (8 tests, Holm): 0 significant after correction."),
    ("NETL all\\_32 -12.3 MPa macro (p 0.007, Holm 0.055)", M15, "NETL all_32: -12.3 MPa macro (p 0.007, Holm 0.055"),
    ("scores 184-246 MPa on NETL's 32 heats, versus\n62.1 MPa", T,
     "NETL all_32, zero-shot** (trained on steel_pp only, predicting NETL blind): MAE 184-246 MPa over the four steel_pp training sets (best R2 -0.14), versus 62.1 MPa"),
    ("with the 11 Cr papers", T, "| broad_base|Cr7-13 | 47 | 11 | all_32 | all_T |"),
    ("(35.1 vs", T, "joint[broad_base|Cr7-13]_wNETL=1: MAE 35.1; 15/29 heats improved, mean per-heat dMAE -0.3, p = 0.966"),
    ("35.7~MPa on 29 heats", T, "NETL clean_29, leave-one-heat-out** (MAE in MPa; v1 baseline 35.7"),
    ("heats, p = 0.966)", T, "joint[broad_base|Cr7-13]_wNETL=1: MAE 35.1; 15/29 heats improved, mean per-heat dMAE -0.3, p = 0.966"),
    # section 4
    ("mc\\_fe v2.059", CAL, "MatCalc mc_fe v2.059 TDB (ODbL)"),
    ("other elements above 0.02 wt\\%, with at most 10 alloying elements", CL,
     "C and N always kept when reported > 0, others > 0.02 wt%, max 10 alloying elements by wt%"),
    ("grouped into 10 bucketed phase-fraction features", CAL, "+CALPHAD = 10 bucketed phase fractions at T_high and T_low"),
    ("678 unique keys", CAL, "steel_pp broad_base  1482          678"),
    ("and 133 for\nNETL", CAL, "               NETL   250          133"),
    ("94.26\\% of literature rows", CAL, "steel_pp broad_base  1482          678           94.26"),
    ("98.80\\% of NETL rows", CAL, "               NETL   250          133           98.80"),
    ("0/3 pre-specified tests significant after Holm", CAL, "0/3 pre-specified tests significant after Holm"),
    ("-0.7 MPa (159 papers better / 154 worse)", CAL, "-0.7 MPa macro MAE (159 papers better / 154 worse)"),
    ("with 5 permutations its\np-value cannot fall below 0.167", CAL, "p_vs_permuted = 0.167, which is the floor for 5 controls"),
    ("always 1050~\\textdegree{}C and\nthe lower one is the test temperature for 62\\% of rows", CAL,
     "T_high is always 1050 C and T_low is the test temperature for 62% of rows"),
    # section 5
    ("patches 224 px", VIS, "patches 224 px at a fixed physical pixel size"),
    ("pixel size of 0.50\\umpx", CL, "**0.50 is the only shared target:**"),
    ("upscale is at most 1.5x", VIS, "max upscale 1.5x"),
    ("keeps all 526\nlow-magnification NETL images (2,104 patches) and refuses all 311 high-magnification images", VIS,
     "   NETL               0.5 100um_low_mag     526          526     2104\n   NETL               0.5 10um_high_mag     311            0        0"),
    ("an 8-component PCA", VIS, "+DINOv2 = 8 PCs of heat-pooled patch embeddings"),
    ("On all 32 heats the", VIS, "- all_32: -3.5 MPa macro MAE"),
    ("0/2 primary tests significant after Holm", VIS, "0/2 primary tests significant after Holm"),
    ("-3.5 MPa (20 heats better / 12 worse, 22/32 heats have patches),\nWilcoxon p 0.062", VIS,
     "all_32: -3.5 MPa macro MAE (20 heats better / 12 worse, 22/32 heats have patches), Wilcoxon p 0.062"),
    ("On the 22 low-magnification heats the gain is -6.5 MPa", VIS, "low_mag_all_22: -6.5 MPa macro MAE (14 heats better / 8 worse, 22/22 heats"),
    ("also improves by -2.9 MPa", VIS, "shuffled-embedding control mean -2.9 MPa"),
    ("0.33 (image) / 0.43 (heat), from 0.58 / 0.64", VIS, "0.33 (image) / 0.43 (heat); v1 B1 stretch had 0.58 / 0.64"),
    ("normalised entropy $\\geq$ 0.998", CL, "normalised entropy >= 0.998"),
    ("(26 heats in total)", MIL, "           LOHO   all     26   232"),
    ("balanced accuracy 1.000. In these data", MIL, "lab_probe_bal_acc (LOHO, mean-pool PCs) pooled      30      NaN        1.000"),
    ("0.50\\umpx{} is the only scale", CL, "**0.50 is the only shared target:**"),
    ("needs\n1.64x upsampling at 0.25\\umpx", CL, "needs 1.64x at 0.25 -> refused"),
    ("at 0.50\\umpx{} three EPFL specimens yield a single patch (43 patches in total)", CL,
     "0.50 um/px 43 total (3 specimens have 1 patch)"),
    # section 6
    ("composition and temperature reach 35.7~MPa", T, "versus 35.7 MPa for v1's NETL-only leave-one-heat-out baseline"),
    ("the best model is at 239.6~MPa", M15,
     "macro per-paper MAE 251.6 -> 239.6 MPa"),
    ("its 90\\% intervals have a median width of 963~MPa", M15, "median width 998 (Milestone 1) -> 963 (global, +TMP) -> 993 MPa (Mondrian)"),
    ("together provide 26 heats", MIL, "           LOHO   all     26   232"),
    ("cannot fall below 0.167 with 5 permutations", CAL, "p_vs_permuted = 0.167, which is the floor for 5 controls"),
    ("doi:10.5281/zenodo.25216180", RD, "https://doi.org/10.5281/zenodo.25216180"),
]

# Tables 2-3 print rounded values (1 decimal for MPa, 3 for p-values): each cell must equal the report value, from
# the named column of the named row, rounded to that precision. (tex row label, source, header, row match, columns)
_CAL_COLS = [("base_macro_MAE", 1), ("calphad_macro_MAE", 1), ("d_macro(calphad-base)", 1), ("wilcoxon_p", 3),
             ("holm_p(3 primary)", 3)]
_VIS_COLS = [("base_macro_MAE", 1), ("dino_macro_MAE", 1), ("d_macro(dino-base)", 1), ("wilcoxon_p", 3),
             ("ctrl_d_mean", 1), ("holm_p(2 primary)", 3)]
_MIL_COLS = [("mean_macro", 1), ("attn_macro", 1), ("d(attn-mean)", 1), ("wilcoxon_p", 3),
             ("ctrl_d(attn_shuffled-mean)", 1), ("holm_p(2 primary)", 3)]
ROUNDED: list[tuple[str, str, str, dict, list]] = [
    ("Literature, broad (313 papers)", CAL, "dataset", {"setting": "broad_base|base_comp_ht_tmp"}, _CAL_COLS),
    ("NETL, all 32 heats", CAL, "dataset", {"setting": "all_32"}, _CAL_COLS),
    ("NETL, clean 29 heats", CAL, "dataset", {"setting": "clean_29"}, _CAL_COLS),
    ("all 32 heats", VIS, "setting", {"setting": "all_32"}, _VIS_COLS),
    ("clean 29 heats", VIS, "setting", {"setting": "clean_29"}, _VIS_COLS),
    ("low-mag 22 heats", MIL, "setting", {"setting": "low_mag_all_22"}, _MIL_COLS),
    ("low-mag 19 heats", MIL, "setting", {"setting": "low_mag_clean_19"}, _MIL_COLS),
]


def table_row(label: str) -> str:
    """The single main.tex table row (up to \\\\) that starts with `label` followed by spaces and '&'."""
    rows = re.findall(rf"^\s*({re.escape(label)}\s*&[^\n]*?)\s*\\\\", body(), re.M)
    assert len(rows) == 1, f"expected one table row starting {label!r}, found {rows}"
    return rows[0]


# prose that prints report values rounded to `nd` decimals: every number in the tex excerpt must equal a number on
# the quoted source line rounded to that precision. (tex excerpt, source, source excerpt, nd)
ROUNDED_PROSE: list[tuple[str, str, str, int]] = [
    ("gives a macro MAE of 92.0~MPa for the tabular\nbase, 88.1 with mean pooling and 97.9", MIL,
     "           LOHO   all     26   232      91.993      88.127      97.944", 1),
    ("(base 68.6, mean pool 59.8, attention 58.0~MPa)", MIL,
     "           LOHO  NETL     22   221      68.607      59.786      58.009", 1),
    ("(base 220.6, mean pool\n244.0, attention 317.6~MPa)", MIL,
     "           LOHO  EPFL      4    11     220.612     243.999     317.589", 1),
]


# numbers quoted from the literature, not from our reports: the excerpt must be followed (same sentence) by a citation
# of `bibkey`, and `bibkey` must exist in references.bib. (tex excerpt, bibkey)
EXTERNAL: list[tuple[str, str]] = [
    ("mean absolute errors under 100~MPa", "dunn2020matbench"),
]


# numbers the text derives from report values: (excerpt of main.tex, value, function of the parsed figure numbers)
DERIVED: list[tuple[str, str]] = [
    ("differences of 100.41 and\n129.69~MPa", "row-level gaps"),
    ("811 in total", "CALPHAD keys"),
]

# spans blanked out (same length, so offsets still match main.tex) before numbers are scanned
_STRIP = [
    r"(?<!\\)%.*",                                                           # comments
    r"\\(?:cite[pt]?|ref|label|url|includegraphics|bibliography|bibliographystyle|graphicspath)\*?(\[[^\]]*\])*\{[^}]*\}",
    r"\\href\{[^}]*\}",                                                    # the URL; the visible text is scanned
    r"\\begin\{tabular\}\{[^}]*\}",
    r"\\begin\{(?:figure|table)\}\[[^\]]*\]",
    r"\\texttt\{(?:[^{}]|\{[^}]*\})*\}",                                 # identifiers (file names, column names)
]
NUM = re.compile(r"(?<![A-Za-z0-9.,\\])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9]|,\d{3})")


def numbers_in(text: str) -> list[str]:
    return [m.group().lstrip("+-").replace(",", "") for m in NUM.finditer(text)]


def body() -> str:
    tex = TEX.read_text(encoding="utf-8")
    return tex[tex.index("\\begin{document}"):tex.index("\\end{document}")]


def scannable(text: str) -> str:
    for pat in _STRIP:
        text = re.sub(pat, lambda m: " " * len(m.group()), text)
    return text


@pytest.mark.parametrize("label, src, header, match, cols", ROUNDED, ids=[r[0] for r in ROUNDED])
def test_rounded_table_cells_match_the_reports(label, src, header, match, cols, figs):
    cells = [c.strip().strip("$") for c in table_row(label).split("&")[1:]]
    report_row = figs.fw_row((ROOT / src).read_text(encoding="utf-8"), header, **match)
    expected = [f"{float(report_row[col]):.{nd}f}" for col, nd in cols]
    assert cells == expected, f"{label}: main.tex {cells} vs {src} rounded {expected}"


@pytest.fixture(scope="module")
def figs():
    spec = importlib.util.spec_from_file_location("make_figures", PAPER / "make_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_make_figures_runs_and_writes_all_figures(tmp_path):
    r = subprocess.run([sys.executable, str(PAPER / "make_figures.py")], cwd=ROOT, capture_output=True, text=True,
                       timeout=180)
    assert r.returncode == 0, r.stderr
    for stem in ("fig1_leakage_ladder", "fig2_ablation_controls", "fig3_uhcs_audit", "fig4_multilab_pipeline"):
        for ext in ("pdf", "png"):
            f = PAPER / "figures" / f"{stem}.{ext}"
            assert f.is_file() and f.stat().st_size > 5_000, f


def test_every_figure_in_main_tex_exists():
    names = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body())
    assert len(names) == 4
    for n in names:
        assert (PAPER / "figures" / f"{n}.pdf").is_file(), n


@pytest.mark.parametrize("tex_ex, src, src_ex", CLAIMS, ids=[c[0][:40] for c in CLAIMS])
def test_claim_is_quoted_verbatim(tex_ex, src, src_ex):
    assert tex_ex in body(), f"excerpt not in main.tex: {tex_ex!r}"
    text = (ROOT / src).read_text(encoding="utf-8")
    assert src_ex in text, f"excerpt no longer in {src} (benchmark re-run? update the paper): {src_ex!r}"
    i = text.index(src_ex)
    lines = text[text.rfind("\n", 0, i) + 1:text.find("\n", i + len(src_ex)) % (len(text) + 1)]
    missing = [n for n in numbers_in(scannable(tex_ex)) if n not in set(numbers_in(lines))]
    assert not missing, f"{missing} in {tex_ex!r} do not appear in the {src} excerpt"


def test_claim_sources_are_tracked_by_git():
    files = sorted({src for _, src, _ in CLAIMS})
    r = subprocess.run(["git", "ls-files", "--error-unmatch", *files], cwd=ROOT, capture_output=True, text=True)
    if r.returncode and "not a git repository" in r.stderr:
        pytest.skip("not a git checkout")
    assert r.returncode == 0, r.stderr


def test_derived_numbers_match_the_reports(figs):
    n = figs.numbers()
    (hb, lb), (hs, ls) = n["row_gap_broad"], n["row_gap_strict"]
    assert (f"{hb - lb:.2f}", f"{hs - ls:.2f}") == ("100.41", "129.69")
    coverage = figs.read("v2_calphad_physics.md").split("## Coverage", 1)[1]
    # rows: "<dataset>  rows  unique_keys ..."; the steel_pp label holds a space, so read the two columns by regex
    keys = [int(re.search(rf"^\s*{lab}\s+\d+\s+(\d+)", coverage, re.M)[1]) for lab in ("steel_pp broad_base", "NETL")]
    assert keys == [678, 133] and sum(keys) == 811, keys
    for ex, _ in DERIVED:
        assert ex in body(), ex


@pytest.mark.parametrize("tex, src, src_ex, nd", ROUNDED_PROSE, ids=[r[0][:40] for r in ROUNDED_PROSE])
def test_rounded_prose_matches_the_reports(tex, src, src_ex, nd):
    assert tex in body(), f"excerpt not in main.tex: {tex!r}"
    src_text = (ROOT / src).read_text(encoding="utf-8")
    assert src_ex in src_text, f"excerpt no longer in {src} (benchmark re-run? update the paper): {src_ex!r}"
    line = next(ln for ln in src_text.splitlines() if src_ex.strip() in ln)
    allowed = {f"{float(x):.{nd}f}" for x in numbers_in(line)}
    tex_nums = numbers_in(scannable(tex))
    assert tex_nums and all(n in allowed for n in tex_nums), \
        f"{tex!r}: {tex_nums} not all in {src} line rounded to {nd} d.p. {sorted(allowed)}"


@pytest.mark.parametrize("excerpt, bibkey", EXTERNAL, ids=[e[1] for e in EXTERNAL])
def test_literature_numbers_are_cited(excerpt, bibkey):
    text = body()
    assert text.count(excerpt) == 1, f"literature excerpt not found once in main.tex: {excerpt!r}"
    sentence_rest = text[text.index(excerpt) + len(excerpt):].split(".", 1)[0]
    assert re.search(rf"\\cite[pt]?\{{[^}}]*\b{re.escape(bibkey)}\b", sentence_rest), \
        f"{excerpt!r} is not cited with {bibkey} in the same sentence"
    bib = (ROOT / "paper" / "references.bib").read_text(encoding="utf-8")
    assert re.search(rf"@\w+\{{{re.escape(bibkey)},", bib), f"{bibkey} missing from references.bib"


def test_every_number_in_the_body_is_covered_by_a_claim():
    text = body()
    covered = bytearray(len(text))
    for ex in ([c[0] for c in CLAIMS] + [d[0] for d in DERIVED] + [table_row(r[0]) for r in ROUNDED]
               + [e[0] for e in EXTERNAL] + [r[0] for r in ROUNDED_PROSE]):
        start = 0
        while (i := text.find(ex, start)) != -1:
            covered[i:i + len(ex)] = b"\x01" * len(ex)
            start = i + 1
    loose = [f"{m.group()} (body line {text.count(chr(10), 0, m.start()) + 1})"
             for m in NUM.finditer(scannable(text)) if not all(covered[m.start():m.end()])]
    assert not loose, "numbers in main.tex without a quoted source: " + ", ".join(loose)


def test_no_raw_third_party_data_under_paper():
    """Only paper source, bibliography, the figure script and generated figures may be tracked under paper/."""
    r = subprocess.run(["git", "ls-files", "--others", "--cached", "--exclude-standard", "paper"], cwd=ROOT,
                       capture_output=True, text=True)
    if r.returncode and "not a git repository" in r.stderr:
        pytest.skip("not a git checkout")
    tracked = r.stdout.splitlines()
    allowed_sources = {
        "paper/main.tex",
        "paper/references.bib",
        "paper/make_figures.py",
        "paper/.gitignore",
    }
    assert tracked, "git listed nothing under paper/"
    for item in tracked:
        rel = Path(item).as_posix()
        is_source = rel in allowed_sources
        is_fig = bool(re.fullmatch(r"paper/figures/fig[1-9][a-z0-9_]*\.(pdf|png)", rel))
        assert is_source or is_fig, f"Disallowed file under paper/: {rel}"
        f = ROOT / rel   # git paths are repo-relative; don't depend on pytest's working directory
        if rel.endswith(".png") and f.is_file():
            size_kb = f.stat().st_size / 1024
            assert size_kb <= 250, f"Oversized PNG under paper/ ({size_kb:.1f} KB): {rel}"
