"""The preprint quotes its numbers; it never retypes them.

Every number in the body of paper/main.tex must sit inside a CLAIMS excerpt, and every claim's numbers must appear
verbatim in an excerpt of a committed source file (reports/*.md, CLAUDE.md, README.md; fixed settings are quoted from
the src/*.py line that applies them). A handful of numbers are derived (sums, differences, ranges); DERIVED recomputes
them from the parsed report tables. make_figures.py must run and parse the same reports, so the figures cannot drift
from the text either.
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
# in the lines spanned by the third, digit for digit (sign ignored: LaTeX writes ranges as 93--96; 10^{-3} == 1e-3).
T, M15, CAL, VIS, MIL, CL, RD = ("reports/v2_tabular_benchmark.md", "reports/v2_milestone15.md",
                                 "reports/v2_calphad_physics.md", "reports/v2_physical_scale_vision.md",
                                 "reports/v2_multilab_attention_mil.md", "CLAUDE.md", "README.md")
# fixed settings quoted from the code that applies them
S03, S06, S08, S10, S11, SCAL = ("src/03_train_xgb.py", "src/06_v2_tabular_benchmark.py", "src/08_multilab_ingest.py",
                                 "src/10_physical_scale_vision.py", "src/11_multilab_attention_mil.py", "src/calibration.py")
_LADDER_ROW = {"ht": "| comp_physics_ht | 1482 | 313 | 249.64 |", "ht_strict": "| comp_physics_ht | 690 | 161 | 262.91 |",
               "leaky": "| LEAKY_random_rows(contrast_only) | 1482 | 313 | 149.23 | 0.68 | 217.24 | 0.73 | 178.91 |",
               "leaky_strict": "| LEAKY_random_rows(contrast_only) | 690 | 161 | 133.22 |"}
_M15_TMP = "macro per-paper MAE 251.6 -> 239.6 MPa"
_M15_CONF = "median width 998 (Milestone 1) -> 963 (global, +TMP) -> 993 MPa (Mondrian), coverage 0.892 / 0.893 / 0.891"
_M15_HOLM = "| 313 | -12.0443 | 186 | 127 | 0.0014 | 0.0028 |"
_CAL_COV = ("steel_pp broad_base  1482          678           94.26                            50            35",
            "               NETL   250          133           98.80                             3             0")
_CAL_TLOW = "T_low = tempering, else ageing, else test T > 300 C, else 600 C."
_MIL_CFG = ('MIL_CFG = {"proj_dim": 64, "attn_dim": 32, "tab_hidden": 32, "input_dropout": 0.25, "dropout": 0.25,\n'
            '           "patch_dropout": 0.25, "lr": 1e-3, "weight_decay": 1e-2, "max_epochs": 300, "min_epochs": 20,\n'
            '           "patience": 30, "inner_val_frac": 0.2, "huber_delta": 1.0}\n'
            'MIL_SEEDS = [0] if SMOKE else [0, 1, 2]')
_SEGMENT = ("    a = filters.gaussian(img.astype(float), 1.0)\n"
            "    lab = measure.label(a > a.mean() + 1.5 * a.std())\n    out = []\n"
            "    for p in measure.regionprops(lab):\n        y0, x0, y1, x1 = p.bbox\n"
            "        if not 30 <= p.area <= 3000 or p.solidity < 0.9")
_VIS_UHCS = "as_is -0.058, stretch_y_1.078 +0.002, squash_y_0.928 -0.112"
_VIS_BOOT = "as-is image-level cluster bootstrap 95% CI [-0.078, -0.039], SE 0.010, 10000 resamples of 374 images."
_FAMILIES_BROAD = ("| broad_base | carbon_low_alloy | 797 | 171 | 24 | 827 |\n"
                   "| broad_base | ahss_mn_si | 385 | 86 | 14 | 768 |\n"
                   "| broad_base | ferritic_martensitic_cr | 84 | 19 | 8 | 530 |\n"
                   "| broad_base | austenitic_stainless | 181 | 34 | 30 | 547 |\n"
                   "| broad_base | high_alloy_tool_maraging | 35 | 6 | 0 | 1217 |")
CLAIMS: list[tuple[str, str, str]] = [
    # abstract
    ("1,482 literature measurements from 313 papers", T, "(1482 rows, 313 papers)"),
    ("9\\% Cr steels", CL, "9% Cr"),
    ("250 rows, 837 images", CL, "32 heats, 250 labelled rows, 837 images"),
    ("4 alloys, 8 specimens", MIL, "EPFL heats = 4 alloys with 8 specimen bags"),
    ("MAE from 249.64", T, _LADDER_ROW["ht"]),
    ("to 149.23 MPa (broad cohort)", T, _LADDER_ROW["leaky"]),
    ("and 262.91", T, _LADDER_ROW["ht_strict"]),
    ("133.22 MPa (strict cohort)", T, _LADDER_ROW["leaky_strict"]),
    ("from 272 to", T, "composition + T 272"),
    ("to 239.6 MPa", M15, _M15_TMP),
    ("(Holm $p = 0.0028$", M15, _M15_HOLM),
    ("90\\% conformal intervals still span a median width of 963 MPa", M15, "**Conformal 90%, broad_base**: " + _M15_CONF),
    ("CALPHAD equilibrium phases (0/3)", CAL, "0/3 pre-specified tests significant after Holm"),
    ("DINOv2 micrograph embeddings (0/2)", VIS, "0/2 primary tests significant after Holm"),
    ("with 1.000 balanced accuracy", MIL, "lab_probe_bal_acc (LOHO, mean-pool PCs) pooled      30      NaN        1.000"),
    # introduction
    ("9\\% Cr dataset", CL, "9% Cr"),
    ("reaches 62.1~MPa over all 32 heats", T, "NETL all_32, zero-shot** (trained on steel_pp only, predicting NETL blind): MAE 184-246 MPa over the four steel_pp training sets (best R2 -0.14), versus 62.1 MPa"),
    ("and 35.7~MPa without three heats", T, "versus 35.7 MPa for v1's NETL-only"),
    ("trained on 313 literature papers", T, "(1482 rows, 313 papers)"),
    ("its error rises to 184--246~MPa", T, "MAE 184-246 MPa over the four steel_pp training sets"),
    ("(171--225~MPa on the 29 cleaner heats)", T, "NETL clean_29, zero-shot** (trained on steel_pp only, predicting NETL blind): MAE 171-225 MPa"),
    ("Only 11 of those papers (47 rows) cover NETL's 7--13\\% Cr range", CL, "Only 11 broad papers (47 rows) have 7-13% Cr"),
    # section 2
    ("The strict cohort (690 rows, 161 papers)", T, "| strict_base | 690 | 609 | 161 |"),
    ("the broad cohort (1,482 rows, 313 papers)", T, "| broad_base | 1482 | 1401 | 313 |"),
    ("$+6.5$~MPa ($p = 0.16$, strict)", T, "steelbench aux in training folds: +6.5 MPa (p = 0.16)"),
    ("$-1.8$~MPa ($p = 0.52$, broad)", T, "steelbench aux in training folds: -1.8 MPa (p = 0.52)"),
    ("This dataset pairs 32 heats, 250 labelled rows, and 837 SEM", CL, "32 heats, 250 labelled rows, 837 images"),
    ("10 heats (29 rows, 311 images) at 0.041\\umpx", CL, "10 heats, 29 rows, 311 images, 0.041 µm/px"),
    ("22 heats\n(221 rows, 526 images) at about 0.41\\umpx", CL, "22 heats, 221 rows, 526 images, ~0.41 µm/px"),
    ("(\\O{} 2.5~mm, $A_0 = 4.909$\\,\\mmsq, 10~mm gauge)", CL, "gauge length 10 mm, Ø 2.5 mm -> **A0 = 4.909 mm²**"),
    ("via the 0.2\\% offset method", CL, "0.2 % offset"),
    ("$+552$ vs.\\ paper\n$+547$~MPa over 316L", CL, "Al1.5 AB V +552 vs paper +547 MPa over 316L"),
    ("aging at 450~\\textdegree{}C", CL, "A450 = 450 °C / 180 min"),
    ("$+32.3\\%$ vs.\\ $+32\\%$", CL, "A450 strengthening +32.3 % vs +32 %"),
    ("sit 6--9\\% low", CL, "Absolute anchors are **6–9 % low**"),
    ("$\\pm$10\\% uncertainty", CL, "roughly ±10 % uncertainty"),
    ("Eight conditions across 4 alloys", MIL, "EPFL heats = 4 alloys with 8 specimen bags"),
    ("(e.g., $<0.01\\%$)", S08, "('<0.01' -> (0.005, True))"),
    ("(aspect ratio deviation exceeding 1\\%)", SCAL, "ANISOTROPY_TOL = 0.01              # X vs Y pixel size may differ by 1 %"),
    ("$10^{-5}$--100~\\umpx{}", SCAL, "PLAUSIBLE_UPX = (1e-5, 100.0)      # µm/px: 0.01 nm (HRTEM) .. 100 µm"),
    ("300~dpi corresponds to 84.7~\\umpx{}", CL, "300 dpi = 84.7 µm/px"),
    ("837/837 images", CL, "**837/837 identical `microns_per_px` and `crop_box`**"),
    ("common 0.50~\\umpx{} grid", CL, "**0.50 is the only shared target:**"),
    ("(capped at $1.5\\times$)", S10, "MAX_UPSCALE = 1.5"),
    ("EPFL 0.2\\% offset yield strengths", CL, "YS = `tensile_from_curve` (0.2 % offset, engineering, fitted elastic slope over 15-45 % of max stress"),
    ("over 15--45\\% of UTS", CL, "fitted elastic slope over 15-45 % of max stress"),
    ("at least 10 pre-UTS points", S08, "if win.size < 10:"),
    ("before 0.2\\% plastic strain", CL, "0.2 % offset"),
    ("non-positive ($\\mathrm{YS} \\leq 0$)", CL, "reject YS NaN/<= 0, elastic R2 < 0.98, YS >= UTS, E_fit outside 80-250 GPa"),
    ("\\Rsq{} $< 0.98$", CL, "reject YS NaN/<= 0, elastic R2 < 0.98, YS >= UTS, E_fit outside 80-250 GPa"),
    ("outside 80--250~GPa", CL, "reject YS NaN/<= 0, elastic R2 < 0.98, YS >= UTS, E_fit outside 80-250 GPa"),
    # range over all fitted curves of the exploration (CLAUDE.md), not only the 11 that pass the gate
    ("fitted moduli span 94--230~GPa", CL, "Fitted moduli are 94–230 GPa"),
    ("Of the 13 curves from the 8 clean conditions", CL, "**Clean: 8 conditions / 13 curves:**"),
    ("11 pass (two are dropped for elastic \\Rsq{} of 0.21 and 0.974)", CL, "It drops `1_5hp22_800` (R2 0.21) and `2hp5_1200` (R2 0.974) -> **11 tests**"),
    ("its 961 frames", VIS, "Frame sizes: {'481x645': 961}"),
    ("are $645 \\times 481$~pixels", VIS, "frame size [(481, 645)] is not the documented"),
    ("the documented $645 \\times 484$ ($645 \\times 446$ after removing the 38~px data bar)", VIS,
     "the documented 645 x 484 (645 x 446 after the 38 px data bar)"),
    ("24,522 particles across 374 spheroidite images", VIS, "Carbide isotropy over 24522 particles in 374 spheroidite images"),
    ("Gaussian smoothing ($\\sigma = 1$~px) and global thresholding at mean $+\\,1.5$~SD, retaining compact interior "
     "particles (30--3000~px$^2$, solidity $\\geq 0.9$)", S10, _SEGMENT),
    ("The pooled mean $\\ln(\\sigma_y/\\sigma_x)$ is $-0.058$", VIS, _VIS_UHCS),
    ("(image-level cluster bootstrap 95\\% CI $[-0.078, -0.039]$, SE $= 0.010$ across 10,000 resamples of the 374 "
     "micrographs)", VIS, _VIS_BOOT),
    ("$\\pm 0.02$ isotropy tolerance", VIS, "mean ln(sy/sx) -0.058 (tolerance 0.02)"),
    ("frame-height ratio $1.078\\times$", VIS, _VIS_UHCS),
    ("restores the mean to $+0.002$", VIS, _VIS_UHCS),
    ("compression of $0.928\\times$", VIS, _VIS_UHCS),
    ("yields $-0.112$", VIS, _VIS_UHCS),
    ("of 24,522 spheroidite carbides", VIS, "Carbide isotropy over 24522 particles"),
    ("($1.078\\times$ stretch and $0.928\\times$ compression)", VIS, _VIS_UHCS),
    # section 3
    ("across 313 papers", T, "(1482 rows, 313 papers)"),
    ("10-fold cross-validation", T, "GroupKFold(10, shuffle) grouped by `source_id` (paper), seeds [0, 1, 2, 3, 4]"),
    ("five seeds (0--4)", T, "GroupKFold(10, shuffle) grouped by `source_id` (paper), seeds [0, 1, 2, 3, 4]"),
    ("(500 trees, learning rate 0.03, max depth 3, min child weight 3, row and column subsampling 0.8, $L_2$ "
     "regularization 2.0", S03,
     "XGB_PARAMS = dict(n_estimators=500, learning_rate=0.03, max_depth=3, min_child_weight=3,\n"
     "                  subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,"),
    ("scores 347~MPa versus 343~MPa", T, "Missingness-only diagnostic MAE 347 vs predict-mean 343"),
    ("($n = 313$ broad, $161$ strict)", T, "| strict_base | 690 | 609 | 161 | 451 | 620 | 171 |\n"
                                           "| broad_base | 1482 | 1401 | 313 | 1060 | 1312 | 323 |"),
    ("from 343~MPa (predict-mean) to 272~MPa (composition + test temperature $T$), 266~MPa (+ physics descriptors: "
     "$\\mathrm{CE}_{\\mathrm{IIW}}$, Andrews $M_s$, and Schaeffler $\\mathrm{Cr}_{\\mathrm{eq}}$ and "
     "$\\mathrm{Ni}_{\\mathrm{eq}}$), 252~MPa (+ heat treatment)", T,
     "predict-mean 343 -> composition + T 272 -> + physics 266 -> + heat treatment 252"),
    ("from 251.6 to 239.6~MPa when adding TMP", M15, _M15_TMP),
    ("by $-20.3$~MPa (uncorrected Wilcoxon $p = 0.0005$)", T, "-20.3 MPa (Wilcoxon p = 0.0005)"),
    ("in 186/313 papers (raw $p = 0.0014$, Holm-adjusted $p = 0.0028$", M15, _M15_HOLM),
    ("from 267.3 to 250.0~MPa (raw $p = 0.0045$, Holm $p = 0.0045$)", M15,
     "macro per-paper MAE 267.3 -> 250.0 MPa (row MAE 262.9 -> 242.5, RMSE 349.5 -> 322.4, R2 0.289 -> 0.395); 92/161 papers better, Wilcoxon p = 0.0045"),
    ("Broad cohort (1,482 rows, 313 papers)", T, "(1482 rows, 313 papers)"),
    ("paper-grouped 10-fold CV across 5 seeds", CL,
     "`GroupKFold(10, shuffle)` grouped by `source_id`, 5 seeds"),
    ("342.55 & $-0.01$ & 342.98", T, "| mean_baseline | 1482 | 313 | 342.55 | 1.48 | 421.01 | -0.01 | 342.98 |"),
    ("269.45 & 0.26    & 272.00", T, "| comp_only | 1482 | 313 | 269.45 | 4.74 | 359.12 | 0.26 | 272.00 |"),
    ("267.75 & 0.27    & 265.57", T, "| comp_physics | 1482 | 313 | 267.75 | 2.23 | 357.30 | 0.27 | 265.57 |"),
    ("249.64 & 0.39    & 251.65", T, "| comp_physics_ht | 1482 | 313 | 249.64 | 1.64 | 327.04 | 0.39 | 251.65 |"),
    ("236.91 & 0.44    & 239.61", M15, "| broad_base | comp_physics_ht_tmp | 1482 | 313 | 236.91 | 0.48 | 313.57 | 0.44 | 239.61 |"),
    ("149.23 & 0.73   & 178.91", T, _LADDER_ROW["leaky"]),
    ("row MAE from 249.64", T, _LADDER_ROW["ht"]),
    ("to 149.23~MPa on the broad cohort", T, _LADDER_ROW["leaky"]),
    ("from 262.91", T, _LADDER_ROW["ht_strict"]),
    ("to 133.22~MPa on the strict cohort", T, _LADDER_ROW["leaky_strict"]),
    ("93--96\\% of test rows", CL, "puts 93-96% of test rows in seen papers"),
    ("MAE from 251.65", T, "| comp_physics_ht | 1482 | 313 | 249.64 | 1.64 | 327.04 | 0.39 | 251.65 |"),
    ("to 178.91~MPa", T, _LADDER_ROW["leaky"]),
    ("carbon and low-alloy (171 papers), Mn--Si advanced high-strength (86), austenitic stainless (34), "
     "ferritic--martensitic Cr (19), and tool/maraging (6)", M15, "**Conformal 90%, broad_base**: " + _M15_CONF),
    ("at least 25 papers", M15, "families with >= 25 papers"),
    ("288 papers on the broad cohort", M15, "| broad_base | ALL_ELIGIBLE | 288 | -5.0856 | 157 | 0.0580 |"),
    ("($-5.1$~MPa macro MAE vs.\\ global across eligible papers, $p = 0.058$)", M15,
     "ALL_ELIGIBLE -5.1 MPa macro vs global (p = 0.058"),
    ("Split-conformal 90\\% intervals", T, "Conformal 90%"),
    ("($\\lceil(n+1)(1-\\alpha)\\rceil/n$", S06, "math.ceil((len(scores) + 1) * (1 - ALPHA))"),
    ("$\\alpha = 0.10$)", S06, "ALPHA, CAL_FRAC = 0.10, 0.20"),
    ("(0.892 / 0.893 / 0.891)", M15, _M15_CONF),
    ("998~MPa (+ heat treatment, without TMP) to 963~MPa (global, +TMP) and 993~MPa (Mondrian)", M15, _M15_CONF),
    ("test $T > 30^\\circ\\mathrm{C}$, falling back to family or global quantiles below 20 papers or below 9 in-fold "
     "calibration rows", M15, "Mondrian strata = (steel_family, test T > 30 C); a stratum with < 20 papers"),
    ("Per-family widths span 966--1,140~MPa", M15, _M15_CONF),
    ("its 6 papers (35 rows)", M15, "| broad_base | high_alloy_tool_maraging | 35 | 6 | 0 | 1217 |"),
    ("(median 1,217~MPa vs.\\ 547--827~MPa for other families)", M15, _FAMILIES_BROAD),
    ("tested across 8 settings with Holm correction, and 0 are significant after correction", M15,
     "**Pre-registered physics_7** (8 tests, Holm): 0 significant after correction."),
    ("all 32 NETL heats ($-12.3$~MPa macro MAE, raw $p = 0.007$, Holm-adjusted $p = 0.055$)", M15,
     "NETL all_32: -12.3 MPa macro (p 0.007, Holm 0.055"),
    ("only 7--13\\% Cr papers", CL, "Only 11 broad papers (47 rows) have 7-13% Cr"),
    ("versus 62.1~MPa for a NETL-only", T, "versus 62.1 MPa for v1's NETL-only"),
    ("CPJ-4, CPJ-5, and CPJ-6", T, "`clean_29` = without CPJ-4/5/6"),
    ("with the 11 Cr papers", T, "| broad_base|Cr7-13 | 47 | 11 | all_32 | all_T |"),
    ("ties the 29-heat NETL-only model", T, "NETL clean_29, leave-one-heat-out** (MAE in MPa; v1 baseline 35.7"),
    ("(35.1 vs.\\", T, "joint[broad_base|Cr7-13]_wNETL=1: MAE 35.1; 15/29 heats improved, mean per-heat dMAE -0.3, p = 0.966"),
    ("35.7~MPa, $p", T, "NETL clean_29, leave-one-heat-out** (MAE in MPa; v1 baseline 35.7"),
    ("$p = 0.966$)", T, "joint[broad_base|Cr7-13]_wNETL=1: MAE 35.1; 15/29 heats improved, mean per-heat dMAE -0.3, p = 0.966"),
    # section 4
    ("all 17 candidate alloying elements", CL, "only the 17 v2 ELEMENTS (NETL too)"),
    ("remaining elements strictly above 0.02~wt\\% are ranked by weight percent up to a 10-element cap", CL,
     "C and N always kept when reported > 0, others > 0.02 wt%, max 10 alloying elements by wt%"),
    ("defaults to 1050~\\textdegree{}C otherwise", CAL, "T_high = austenitising/solution T else 1050 C"),
    ("test temperature if above 300~\\textdegree{}C", CAL, _CAL_TLOW),
    ("defaults to 600~\\textdegree{}C otherwise", CAL, _CAL_TLOW),
    ("10 bucketed features (five per temperature)", CAL, "+CALPHAD = 10 bucketed phase fractions at T_high and T_low"),
    ("94.26\\% of literature rows (35 non-converged, 50 missing C/Mn)", CAL, _CAL_COV[0]),
    ("98.80\\% of NETL rows (0 non-converged, 3 missing C/Mn)", CAL, _CAL_COV[1]),
    ("the 10-feature CALPHAD block", CAL, "+CALPHAD = 10 bucketed phase fractions at T_high and T_low"),
    ("$p = 0.572$", CAL, "steel_pp broad_base|comp_physics_ht_tmp (M1.5 model) paper    1482      313   236.913      237.227        239.6056           239.7072   313.5661      313.7842   0.4374      0.4365                 0.1017             149          164       0.572"),
    ("the 17 v2 elements + test $T$ under 5-seed LOHO CV", CAL, "NETL = 17 elements + T (07 `base_comp`). +CALPHAD = 10 bucketed phase fractions at T_high and T_low. `p_vs_permuted`: CALPHAD rows permuted (5 seeds)"),
    ("0/3 pre-specified tests are significant after Holm", CAL, "0/3 pre-specified tests significant after Holm"),
    ("$-0.7$~MPa (159 papers improved, 154 worsened)", CAL, "-0.7 MPa macro MAE (159 papers better / 154 worse)"),
    ("($-8.1$ and $-4.0$~MPa)", CAL, "physics_7 on the same base: -12.3 MPa, p 0.007.\n- NETL clean_29: -4.0 MPa macro MAE"),
    ("(5 permutations, matched to the 5 CV seeds) has a $p$-value floor of 0.167", CAL,
     "p_vs_permuted = 0.167, which is the floor for 5 controls"),
    ("$T_{\\mathrm{high}}$ is always 1050~\\textdegree{}C", CAL, "T_high is always 1050 C"),
    # section 5
    ("224~px patches", VIS, "patches 224 px at a fixed physical pixel size"),
    ("physical scale of 0.50~\\umpx{}", CL, "**0.50 is the only shared target:**"),
    ("resampling to 0.50~\\umpx{}", CL, "**0.50 is the only shared target:**"),
    ("more than $1.5\\times$ upsampling", S10, "MAX_UPSCALE = 1.5"),
    ("at least one 224~px patch", VIS, "patches 224 px at a fixed physical pixel size"),
    ("all 311 high-magnification (HR) NETL images", VIS, "   NETL               0.5 10um_high_mag     311            0        0"),
    ("all 526 low-magnification images pass, yielding 2,104 patches", VIS,
     "   NETL               0.5 100um_low_mag     526          526     2104"),
    ("across 22 heats", VIS, "low_mag_all_22: -6.5 MPa macro MAE (14 heats better / 8 worse, 22/22 heats have patches)"),
    ("For the 10 HR heats", CL, "10 heats, 29 rows, 311 images"),
    ("the 8 image PCA", VIS, "+DINOv2 = 8 PCs of heat-pooled patch embeddings"),
    ("all-32 and clean-29 models", VIS, "Primary = all_32, clean_29 (Holm over 2)"),
    ("the 8-component PCA", VIS, "+DINOv2 = 8 PCs of heat-pooled patch embeddings"),
    ("0/2 primary tests are significant after Holm", VIS, "0/2 primary tests significant after Holm"),
    ("Across all 32 heats, adding the image block", VIS, "- all_32: -3.5 MPa macro MAE"),
    ("$-3.5$~MPa (20 heats improved, 12 worsened; 22/32 heats have patches; Wilcoxon $p = 0.062$)", VIS,
     "all_32: -3.5 MPa macro MAE (20 heats better / 12 worse, 22/32 heats have patches), Wilcoxon p 0.062"),
    ("22 low-magnification heats gives a $-6.5$~MPa gain", VIS,
     "low_mag_all_22: -6.5 MPa macro MAE (14 heats better / 8 worse, 22/22 heats"),
    ("5 shuffled-embedding permutations", VIS, "heat embeddings permuted (5 seeds; floor 0.167)"),
    ("also average $-2.9$~MPa", VIS, "shuffled-embedding control mean -2.9 MPa"),
    ("beat all 5 shuffles ($p = 0.167$ floor)", VIS, "heat embeddings permuted (5 seeds; floor 0.167)"),
    ("across the 8 PCA components", VIS, "+DINOv2 = 8 PCs of heat-pooled patch embeddings"),
    ("from 0.58 to 0.33", VIS, "0.33 (image) / 0.43 (heat); v1 B1 stretch had 0.58 / 0.64"),
    ("across 526 images", VIS, "image 526  raw_std     0.334681"),
    ("from 0.64 to 0.43", VIS, "0.33 (image) / 0.43 (heat); v1 B1 stretch had 0.58 / 0.64"),
    ("across 22 heat medians (uncorrected $p = 0.048$)", MIL,
     "contrast_rho   NETL      22  raw_std        0.426 1.000          0.048"),
    ("10 HR heats have \\texttt{NaN} image features", CL, "10 heats, 29 rows, 311 images"),
    ("same 384-d patch embeddings", S11, "EMB_DIM = 384"),
    ("projected to 64 dimensions with an attention dimension of 32, trained alongside a 2-layer tabular MLP "
     "(Multi-Layer Perceptron) of width 32", S11, _MIL_CFG),
    ("Huber loss ($\\delta = 1.0$), AdamW (learning rate $10^{-3}$, weight decay $10^{-2}$), 0.25 dropout on inputs, "
     "hidden layers, and patches, and early stopping with patience 30 up to 300 epochs", S11, _MIL_CFG),
    ("averaged across 3 seeds", MIL, "early stopping on an inner split of training heats, 3 seed(s) averaged"),
    ("normalised entropy is $\\geq 0.998$", CL, "normalised entropy >= 0.998"),
    ("the 22 low-magnification NETL heats", MIL, "           LOHO  NETL     22   221"),
    ("the 4 EPFL LPBF", MIL, "EPFL heats = 4 alloys with 8 specimen bags"),
    ("gives 26 heats in total", MIL, "           LOHO   all     26   232"),
    ("all 8 clean specimen bags", MIL, "EPFL heats = 4 alloys with 8 specimen bags"),
    ("(11 tensile rows)", MIL, "           LOHO  EPFL      4    11"),
    ("Across all 26 heats", MIL, "           LOHO   all     26   232"),
    ("0.50~\\umpx{} is the only scale both laboratories share", CL, "**0.50 is the only shared target:**"),
    ("At 0.50~\\umpx{}, the", CL, "**0.50 is the only shared target:**"),
    ("the 8 EPFL bags", MIL, "EPFL heats = 4 alloys with 8 specimen bags"),
    ("only 43 patches in total", CL, "0.50 um/px 43 total (3 specimens have 1 patch)"),
    ("one bag holding 24", MIL, "   EPFL-316L-Al1.2_AB       1408      2048      0.347      0.347    70.000  SE/Electron Image 1           0.000  0.694           24"),
    # section 6
    ("35.7~MPa on NETL's 29 clean heats", T, "NETL clean_29, leave-one-heat-out** (MAE in MPa; v1 baseline 35.7"),
    ("the best error rises to 239.6~MPa", M15, _M15_TMP),
    ("its 90\\%\nconformal intervals have a median width of 963~MPa", M15, "**Conformal 90%, broad_base**: " + _M15_CONF),
    ("provide only 26 unique heats", MIL, "           LOHO   all     26   232"),
    ("use 5 permutations, their\n  raw $p$-values cannot fall below 0.167", CAL,
     "p_vs_permuted = 0.167, which is the floor for 5 controls"),
    ("within-laboratory accuracy (35.7~MPa)", T, "versus 35.7 MPa for v1's NETL-only"),
    ("cross-paper accuracy (239.6~MPa)", M15, _M15_TMP),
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
    ("All 32 heats", VIS, "setting", {"setting": "all_32"}, _VIS_COLS),
    ("Clean 29 heats", VIS, "setting", {"setting": "clean_29"}, _VIS_COLS),
    ("Low-mag 22 heats", MIL, "setting", {"setting": "low_mag_all_22"}, _MIL_COLS),
    ("Low-mag 19 heats", MIL, "setting", {"setting": "low_mag_clean_19"}, _MIL_COLS),
]


def table_row(label: str) -> str:
    """The single main.tex table row (up to \\\\) that starts with `label` followed by spaces and '&'."""
    rows = re.findall(rf"^\s*({re.escape(label)}\s*&[^\n]*?)\s*\\\\", body(), re.M)
    assert len(rows) == 1, f"expected one table row starting {label!r}, found {rows}"
    return rows[0]


# prose that prints report values rounded to `nd` decimals: every number in the tex excerpt must equal a number on
# the quoted source line rounded to that precision. (tex excerpt, source, source excerpt, nd)
ROUNDED_PROSE: list[tuple[str, str, str, int]] = [
    ("macro MAE is 92.0~MPa for the tabular base, 88.1~MPa with mean pooling, and 97.9~MPa", MIL,
     "           LOHO   all     26   232      91.993      88.127      97.944", 1),
    ("(base 68.6, mean pool 59.8, attention 58.0~MPa)", MIL,
     "           LOHO  NETL     22   221      68.607      59.786      58.009", 1),
    ("(base 220.6, mean pool 244.0, attention 317.6~MPa)", MIL,
     "           LOHO  EPFL      4    11     220.612     243.999     317.589", 1),
    ("239.61 $\\to$ 239.71~MPa", CAL, "(M1.5 model) paper    1482      313   236.913      237.227        239.6056           239.7072", 2),
]


# numbers quoted from the literature, not from our reports: the excerpt must be followed (same sentence) by a citation
# of `bibkey`, and `bibkey` must exist in references.bib. (tex excerpt, bibkey)
EXTERNAL: list[tuple[str, str]] = [
    ("mean absolute errors under 100~MPa", "dunn2020matbench"),
]


# numbers the text derives from report values or fixed settings: (excerpt of main.tex, what
# test_derived_numbers_match_the_reports recomputes)
DERIVED: list[tuple[str, str]] = [
    ("optimism gaps of 100.41 and 129.69~MPa", "row-level gaps"),
    ("811 unique composition--temperature keys (678 literature, 133 NETL)", "CALPHAD keys"),
    ("binds on 75/1,482 literature rows and 223/250 NETL rows", "CALPHAD element cap"),
    ("(55.3\\% of literature rows; 0\\% of NETL)", "T_high source shares"),
    ("(32.7\\% of literature; 0\\% of NETL)", "T_low source shares"),
    ("(2.7\\% of literature; 62.4\\% of NETL)", "T_low source shares"),
    ("(64.6\\% of literature; 37.6\\% of NETL)", "T_low default share = 100 - the others"),
    ("test temperature (62.4\\%) or 600~\\textdegree{}C (37.6\\%)", "T_low source shares (NETL)"),
    ("these sum to 316 paper--family memberships across 313 papers", "family paper counts"),
    ("Tool/maraging is covered 57\\% of the time", "Mondrian tool/maraging coverage"),
    ("seed-to-seed SD of row MAE $\\leq 4.8$~MPa", "max MAE_sd_seeds over the ladder (4.74)"),
    ("($\\eta^2 = 0.95$--$1.00$ against paper)", "eta2 range over elements"),
    ("183.6--246.5~MPa (best \\Rsq{} $= -0.14$) on all 32 NETL heats", "zero-shot transfer range, all_32"),
    ("171.1--224.5~MPa", "zero-shot transfer range, clean_29"),
    ("divide each fold's training papers 80/20", "CAL_FRAC"),
    ("roughly $12\\times$ downsampling and shrink below 224~px", "HR resampling factor"),
    ("Because 20\\% of the 21 training heats are held out for early stopping, the MIL weights are fitted on only 17 "
     "bags per fold", "MIL inner split"),
    ("balanced accuracy of 100\\%", "lab probe 1.000"),
    ("$1.64\\times$ upsampling at 0.25~\\umpx{}", "NETL low-mag 0.41 um/px / 0.25"),
    ("($481/446$)", "frame-height ratio"),
    ("($1/1.078$)", "inverse of the stretch: the report's squash_y_0.928"),
]

# spans blanked out (same length, so offsets still match main.tex) before numbers are scanned
_STRIP = [
    r"(?<!\\)%.*",                                                           # comments
    r"\\(?:cite[pt]?|ref|label|url|includegraphics|bibliography|bibliographystyle|graphicspath)\*?(\[[^\]]*\])*\{[^}]*\}",
    r"\\href\{[^}]*\}",                                                    # the URL; the visible text is scanned
    r"\\begin\{tabular\}\{[^}]*\}",
    r"\\begin\{(?:figure|table)\}\[[^\]]*\]",
    r"\\texttt\{(?:[^{}]|\{[^}]*\})*\}",                                 # identifiers (file names, column names)
    r"\$M(?:_\{?\d+\}?)?C(?:_\{?\d+\}?)?\$",                             # carbide formulas: $M_{23}C_6$, $M_6C$
    r"\$L_2\$|A_0|\\eta\^2|px\$\^2\$",                                   # symbol names and unit exponents
]
NUM = re.compile(r"(?<![A-Za-z0-9.,\\])[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[+-]?\d+)?(?![A-Za-z0-9]|,\d{3})")


def numbers_in(text: str) -> list[str]:
    text = re.sub(r"10\^\{(-?\d+)\}", r"1e\1", text)                    # LaTeX 10^{-3} == code 1e-3
    return [m.group().lstrip("+-").replace(",", "") for m in NUM.finditer(text)]


def body() -> str:
    tex = TEX.read_text(encoding="utf-8")
    return tex[tex.index("\\begin{document}"):tex.index("\\end{document}")]


def scannable(text: str) -> str:
    for pat in _STRIP:
        text = re.sub(pat, lambda m: " " * len(m.group()), text)
    return text


def md_rows(text: str, *first_cols: str) -> list[list[str]]:
    """Cells of the markdown-table rows whose leading cells equal `first_cols`."""
    out = []
    for ln in text.splitlines():
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if ln.startswith("|") and cells[:len(first_cols)] == list(first_cols):
            out.append(cells)
    return out


def fw_coverage(figs) -> dict[str, list[str]]:
    """CALPHAD coverage table by dataset label (the steel_pp label holds a space, so read by regex)."""
    coverage = figs.read("v2_calphad_physics.md").split("## Coverage", 1)[1].split("##", 1)[0]
    header = re.search(r"^\s*dataset\s+(.*)$", coverage, re.M)[1].replace("C/Mn missing", "C/Mn_missing").split()
    rows = {}
    for lab in ("steel_pp broad_base", "NETL"):
        vals = re.search(rf"^\s*{lab}\s+(.*)$", coverage, re.M)[1].split()
        rows[lab] = dict(zip(header, vals))
    return rows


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


def _src(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def test_derived_numbers_match_the_reports(figs):
    n = figs.numbers()
    (hb, lb), (hs, ls) = n["row_gap_broad"], n["row_gap_strict"]
    assert (f"{hb - lb:.2f}", f"{hs - ls:.2f}") == ("100.41", "129.69")

    cov = fw_coverage(figs)
    lit, netl = cov["steel_pp broad_base"], cov["NETL"]
    keys = [int(lit["unique_keys"]), int(netl["unique_keys"])]
    assert keys == [678, 133] and sum(keys) == 811, keys
    assert [lit["rows_at_element_cap"], lit["rows"], netl["rows_at_element_cap"], netl["rows"]] == ["75", "1482", "223", "250"]
    pct = {k: (float(lit[c]), float(netl[c])) for k, c in
           [("hi", "T_high_from_aust_T_pct"), ("temper", "T_low_from_temper_or_age_pct"), ("test", "T_low_from_test_T_pct")]}
    fmt = lambda pair: tuple(f"{v:.1f}" for v in pair)
    assert fmt(pct["hi"]) == ("55.3", "0.0") and fmt(pct["temper"]) == ("32.7", "0.0")
    assert fmt(pct["test"]) == ("2.7", "62.4")
    assert fmt(tuple(100 - a - b for a, b in zip(pct["temper"], pct["test"]))) == ("64.6", "37.6")
    assert "else 600 C" in _src(CAL)

    m15, tab = _src(M15), _src(T)
    fams = ["carbon_low_alloy", "ahss_mn_si", "ferritic_martensitic_cr", "austenitic_stainless", "high_alloy_tool_maraging"]
    papers = [int(md_rows(m15, "broad_base", f)[0][3]) for f in fams]
    assert papers == [171, 86, 19, 34, 6] and sum(papers) == 316 and "(1482 rows, 313 papers)" in tab
    tool = md_rows(m15, "broad_base", "comp_physics_ht_tmp", "mondrian", "high_alloy_tool_maraging")[0]
    assert f"{100 * float(tool[6]):.0f}" == "57", tool

    ladder = [r for m in ("mean_baseline", "comp_only", "comp_physics", "comp_physics_ht") for r in md_rows(tab, m, "1482")]
    sds = [float(r[4]) for r in ladder] + [float(md_rows(m15, "broad_base", "comp_physics_ht_tmp", "1482")[0][5])]
    assert len(sds) == 5 and max(sds) == 4.74 and max(sds) <= 4.8, sds

    miss = tab.split("## 3. Missingness", 1)[1].split("## 4.", 1)[0]
    eta = [float(c[2]) for c in (ln.strip().strip("|").split("|") for ln in miss.splitlines() if ln.startswith("| "))
           if re.fullmatch(r"\s*[A-Z][a-z]?\s*", c[0])]
    assert len(eta) == 17 and (f"{min(eta):.2f}", f"{max(eta):.2f}") == ("0.95", "1.00"), eta

    zero_shot = [ln.strip().strip("|").split("|") for ln in tab.splitlines() if re.match(r"\| (strict|broad)_base\|", ln)]
    for netl_set, want in (("all_32", ("183.6", "246.5")), ("clean_29", ("171.1", "224.5"))):
        # the train_set cell holds a '|' (e.g. broad_base|Cr7-13), so every later column is shifted by one
        rows = [[c.strip() for c in r] for r in zero_shot if r[4].strip() == netl_set and r[5].strip() == "all_T"]
        maes = [float(r[7]) for r in rows]
        assert len(rows) == 4 and (f"{min(maes):.1f}", f"{max(maes):.1f}") == want, rows
        if netl_set == "all_32":
            assert max(float(r[9]) for r in rows) == -0.14

    cal_frac = float(re.search(r"ALPHA, CAL_FRAC = [\d.]+, ([\d.]+)", _src(S06))[1])
    assert (round(100 * (1 - cal_frac)), round(100 * cal_frac)) == (80, 20)

    sources = body().split("\\subsection{Sources}\n\\label{sec:sources}", 1)[1].split("\\subsection{", 1)[0]
    assert "Three heats show signs of mixed test conditions" in sources   # what Section~\ref{sec:sources} points to

    target = float(re.search(r"^TARGET_UM_PER_PX = ([\d.]+)", _src(S10), re.M)[1])
    assert "0.041 µm/px (HR60: 0.055)" in _src(CL) and "551x630" in _src(CL)
    assert round(target / 0.041) == 12
    assert all(630 * upx / target < 224 for upx in (0.041, 0.055))   # the longer body side, after resampling

    frac = float(re.search(r'"inner_val_frac": ([\d.]+)', _src(S11))[1])
    heats = int(re.search(r"low_mag_all_22\s+(\d+)\s+221", _src(MIL))[1])
    train = heats - 1
    assert (round(100 * frac), train, train - int(round(frac * train))) == (20, 21, 17)

    assert re.search(r"lab_probe_bal_acc .*\s1\.000\s", _src(MIL))
    assert "NETL low-mag (~0.41 um/px) needs 1.64x at 0.25" in _src(CL) and f"{0.41 / 0.25:.2f}" == "1.64"
    assert f"{481 / 446:.3f}" == "1.078" and "stretch_y_1.078" in _src(VIS)
    assert f"{1 / 1.078:.3f}" == "0.928" and "squash_y_0.928" in _src(VIS)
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
