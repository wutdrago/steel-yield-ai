"""v2 Milestone 1.5: thermo-mechanical processing (TMP), steel-family specialists + Mondrian conformal, and a
pre-registered, multiple-testing-corrected physics-descriptor test with a negative control.

Run in WSL (after sync):  .venv/bin/python -I src/07_v2_tmp_family_physics.py      (V2_SMOKE=1: 2-seed shakeout)
Outputs: models/v2/m15_*.csv|json, reports/v2_milestone15.md.

Re-uses 06 unchanged (imported, never edited): cohorts, row-level features, GroupKFold(10, shuffle) by source_id,
5 seeds, v1 XGBoost params, the paper-level conformal split and the leakage registry. 07 asserts that it
reproduces 06's `comp_physics_ht` metrics and conformal widths and 03's NETL baselines exactly.

PRE-REGISTRATION (fixed before the first full run, 2026-12-15):
  physics_7 = CE_IIW, Ms_Andrews_C, Cr_eq, Ni_eq (06) + solid_solution_MPa, mx_former_wt, total_alloy_wt.
  Primary family of 8 tests (Holm-Bonferroni): base vs base + physics_7 on
    steel_pp strict_base / broad_base x {base = composition + T, base = composition + T + HT + TMP}
      (paired Wilcoxon on per-paper MAE, 10-fold paper-grouped CV, 5 seeds), and
    NETL all_32 / clean_29 / low_mag all_22 / clean_19 with base = the same 17 elements + T
      (paired Wilcoxon on per-heat MAE, leave-one-heat-out, 5 seeds).
  Negative control: base + 7 random linear combinations of the same 17 composition columns, 10 seeds.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(fname))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


m06 = _load("m06", "06_v2_tabular_benchmark.py")
m03 = m06.load_03()
# modules loaded from a file path are not importable inside joblib's loky workers: ship their functions by value
try:
    from joblib.externals import cloudpickle  # noqa: E402
except ImportError:  # newer joblib/loky use the standalone package
    import cloudpickle  # noqa: E402
for _mod in (m06, m03):
    cloudpickle.register_pickle_by_value(_mod)
leak, LEAK, md_table = m06.leak, m06.LEAK, m06.md_table
ELEMENTS, TEMP, PHYS, HT = m06.ELEMENTS, m06.TEMP, m06.PHYS, m06.HT

ROOT = m06.ROOT
SMOKE = m06.SMOKE
OUT = m06.OUT
REPORT = ROOT / "reports" / ("_v2_m15_smoke.md" if SMOKE else "v2_milestone15.md")
SEEDS = m06.SEEDS
CTRL_SEEDS = list(range(3)) if SMOKE else list(range(10))
N_SPLITS, ALPHA, CAL_FRAC, N_JOBS = m06.N_SPLITS, m06.ALPHA, m06.CAL_FRAC, m06.N_JOBS
ELEV_C = 30.0                  # is_elevated_temp: parsed test T > 30 C (unknown T counts as not elevated)
MIN_STRATUM_PAPERS = 20        # Mondrian: (family, elev) stratum needs >= 20 papers in the cohort, else family
MIN_SPECIALIST_PAPERS = 25     # within-family specialist model only for families with >= 25 papers
MIN_CAL_ROWS = math.ceil(1 / ALPHA) - 1   # fewer calibration rows -> infinite quantile -> escalate one level

TMP_NUM = ["cold_reduction_pct", "finish_rolling_T_C", "coiling_T_C"]
TMP_FLAG = ["is_cold_worked", "is_hot_rolled", "is_forged", "is_as_cast", "is_quenched_tempered", "is_annealed",
            "is_normalized"]
TMP = TMP_NUM + TMP_FLAG
NEW_PHYS = ["solid_solution_MPa", "mx_former_wt", "total_alloy_wt"]
PHYS7 = PHYS + NEW_PHYS
FAMILIES = ["carbon_low_alloy", "ahss_mn_si", "ferritic_martensitic_cr", "austenitic_stainless",
            "high_alloy_tool_maraging"]
FS = {
    "comp_physics_ht": ELEMENTS + [TEMP] + PHYS + HT,                 # 06, reproduced
    "comp_physics_ht_tmp": ELEMENTS + [TEMP] + PHYS + HT + TMP,       # Milestone 1.5 model
    "base_comp": ELEMENTS + [TEMP],                                   # section 3 bases (no physics at all)
    "base_comp+physics_7": ELEMENTS + [TEMP] + PHYS7,
    "base_comp_ht_tmp": ELEMENTS + [TEMP] + HT + TMP,
    "base_comp_ht_tmp+physics_7": ELEMENTS + [TEMP] + HT + TMP + PHYS7,
}
TARGET_OR_SCALE = re.compile(r"yield|uts|value|tensile|source|state|ys$|micron|scale|fov|bar_px|label_px|cohort|family", re.I)

# Pickering/Gladman-style linear solid-solution coefficients, MPa per wt% (fixed a priori, not fitted).
# C and N use the interstitial coefficient on the TOTAL content (an upper bound: most C is in carbides).
# Coefficients for W, Co, V, Nb are not in the classical ferrite table: W = Mo (same group), V/Co/Nb ~ 0
# (V and Nb mostly precipitate as MX; Co weak). Not verified against the primary text in this run.
SS_COEF = {"C": 5544.0, "N": 5544.0, "P": 678.0, "Si": 83.0, "Cu": 39.0, "Mn": 32.0, "Mo": 11.0, "W": 11.0,
           "Ni": 0.0, "Cr": -31.0, "Co": 0.0, "V": 3.0, "Nb": 0.0}
MX_FORMERS = ["V", "Nb", "Ti", "Ta"]

SECTIONS: dict[str, pd.DataFrame] = {}


# ============================================================================ 1. TMP parsing
TV = r"~?\s*(\d{3,4}(?:\.\d+)?)(?:\s*(-|–|to|/)\s*(\d{3,4}(?:\.\d+)?))?\s*(?:°|º|˚)?\s*([ck])\b"
FILL = r"\s*(?:\((?:simulated|nominal|frt|ct)\)\s*|of\b|at\b|from\b|=|:|was\b|~|≈|about\b|approx\.?|simulat\w*|\s)*"
FIN_RE = re.compile(r"(?:\bfrt\b|\bfinish(?:ing)?\b(?!\s*cool)(?:[- ](?:rolling|rolled|pass(?:es)?|stand))?(?:\s+temperature)?)" + FILL + TV, re.I)
FIN_BEFORE = re.compile(TV + r"\s*finish(?:ing)?\b(?!\s*cool)", re.I)            # "906C finish"
COIL_RE = re.compile(r"(?:\bct(?:\b|(?=\d))|\bcoil(?:ed|ing)?\b(?:\s+temperature)?)" + FILL + TV, re.I)
COIL_BEFORE = re.compile(TV + r"\s*(?:\d+(?:\.\d+)?\s*(?:h|min)\s*)?\(?\s*(?:simulated\s+)?coil(?:ing|ed)?\b", re.I)  # "held 550 C 1 h coiling sim"
COLD_RE = re.compile(
    r"cold[- ]?(?:roll|draw|work|swag|forg|stretch|reduc|deform|stamp|form|head|extru)\w*|wire[- ]?draw\w*|cryo-?roll\w*"
    r"|(?<![\w.])\d+(?:\.\d+)?\s*%\s*cr\b|pre-?strain\w*|high[- ]pressure torsion|\bhpt\b"
    r"|(?:rolled|deformed|drawn|strained)\s+at\s+(?:rt\b|room[- ]temperature|ambient|2\d\s*(?:°|º)?\s*c\b)", re.I)
ERASE_RE = re.compile(
    r"austeniti[sz]\w*|solution(?:[- ]?(?:anneal|treat)\w*|i[sz]ed)?\b|solid solution|intercritical\w*|\bia\b|normali[sz]\w*"
    r"|re-?crystalli[sz]\w*|reversion|press[- ]harden\w*|\bharden\w*|hot[- ](?:roll|forg|form|stamp)\w*|continuous annealing"
    r"|\bcal\b|\bcgl\b|galvani[sz]\w*|\bq\s*&\s*p\b|quench\w*|\bwq\b|\boq\b|anneal\w*", re.I)
HOT_RE = re.compile(
    r"hot[- ]?(?:roll\w*|band|strip)|hot and cold[- ]roll\w*|controlled[- ]?roll\w*|\btmcp\b|thermo-?mechanical(?:ly)?[- ]"
    r"(?:controlled[- ])?(?:roll\w*|process\w*)|steckel|\bfrt\b|finish(?:ing)?[- ]roll\w*|rough(?:ing)?[- ](?:roll\w*|pass\w*|mill)"
    r"|reversing mill|plate mill|strip mill", re.I)
GENERIC_ROLL = re.compile(r"\b(?:rolled|rolling)\b", re.I)
FORGE_RE = re.compile(r"(?<!cold )(?<!cold-)\bforg\w*", re.I)
CAST_RE = re.compile(r"\bcast\b|\bcasting\b|\bingot\b|\bbillet\b|\bslab\b", re.I)
AS_CAST_RE = re.compile(r"\bas[- ]cast\b", re.I)
DEFORM_RE = re.compile(r"roll|forg|draw|extru|swag|ecap|\bhpt\b|deform|compress|tmcp|thermo-?mech|strain|stamp|press(?!ure)", re.I)
QUENCH_RE = re.compile(r"quench\w*|\bwq\b|\boq\b|press[- ]harden\w*|die[- ]quench\w*", re.I)
TEMPER_RE = re.compile(r"\btemper(?:ed|ing|s)?\b|self-?temper\w*|auto-?temper\w*", re.I)
QT_TOKEN = re.compile(r"\bq\s*&\s*t\b|\bq\s*\+\s*t\b|quench(?:ed|ing)? and tempered|\bq-t\b", re.I)
ANNEAL_RE = re.compile(r"anneal\w*|spheroidi[sz]\w*|re-?crystalli[sz]\w*", re.I)
NORM_RE = re.compile(r"normali[sz]\w*", re.I)
NEG_RE = re.compile(r"\b(?:no|without|not|none|non)\b[^;+]{0,12}$", re.I)
KEEP_BEFORE = re.compile(r"(?:intermediate|recovery|stress[- ]reliev\w*|low[- ]temperature)\s*$", re.I)
PCT_AFTER = re.compile(r"^[^;+]{0,70}?(?<![\d.])(\d+(?:\.\d+)?)(?:\s*[-–]\s*(\d+(?:\.\d+)?))?\s*%")
STRAIN_AFTER = re.compile(r"^[^;+]{0,70}?(?:\be|ε|true strain|strain)\s*(?:=|of)?\s*(\d+(?:\.\d+)?)(?!\s*%)", re.I)
SOAK_T = re.compile(r"(\d{3,4})\s*(?:°|º|˚)?\s*([ck])\b", re.I)
SOAK_TIME = re.compile(r"^\s*[,/]?\s*(?:held|hold\w*|for|soak\w*|x|×)?\s*(?:for\s*)?~?\d+(?:\.\d+)?\s*(?:h|hr|hrs|hours?|min|mins|minutes?|s|sec|secs|seconds?)\b", re.I)
SOAK_NOT = re.compile(r"(?:cool\w*|quench\w*|coil\w*|finish\w*|frt|rolled|rolling|deform\w*)[^;,]{0,20}$", re.I)
PCT_BEFORE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*%\s*(?:thickness\s+)?(?:reduction\s+)?(?:by\s+)?$")
MM_BEFORE = re.compile(r"(\d+(?:\.\d+)?)\s*mm")
MM_AFTER = re.compile(r"^[^;+]{0,30}?\bto\s*(?:~\s*)?(\d+(?:\.\d+)?)(?:\s*[-–]\s*(\d+(?:\.\d+)?))?\s*mm")
SEG_T = re.compile(r"(\d{3,4})\s*(?:°|º|˚)?\s*([ck])\b", re.I)


def _temp_value(m: re.Match, finishing: bool) -> float:
    a, sep, b, unit = m.group(1), m.group(2), m.group(3), m.group(4).lower()
    if b is None:
        t = float(a)
    elif sep == "/":
        t = (float(a) + float(b)) / 2            # "840/780 C": two variants, state not identified -> midpoint
    elif finishing:
        t = min(float(a), float(b))              # "finishing 851-830 C": the exit (last-stand) temperature
    else:
        t = (float(a) + float(b)) / 2            # "coiling 550-600 C": midpoint
    return t - 273.15 if unit == "k" else t


def _first_temp(texts, rxs, lo, hi, finishing) -> float:
    for txt in texts:                            # designation (state-specific) -> heat treatment -> route
        for m in sorted((m for rx in rxs for m in rx.finditer(txt)), key=lambda m: m.start()):
            t = _temp_value(m, finishing)
            if lo <= t <= hi:
                return t
    return np.nan


def _soak_positions(text: str) -> list[int]:
    """Keyword-less soaks >= 600 C with a hold time ("cold rolled + 700 C 4 h", "heated to 750 C, held 1 h"): they
    recrystallise cold work. Cooling/coiling/rolling temperatures are not soaks."""
    out = []
    for m in SOAK_T.finditer(text):
        t = float(m.group(1)) - (273.15 if m.group(2).lower() == "k" else 0)
        pre = text[max(0, m.start() - 30):m.start()]
        if t >= 600 and SOAK_TIME.match(text[m.end():m.end() + 30]) and not SOAK_NOT.search(pre) \
                and not re.search(r"intermediate|recovery|stress[- ]reliev", pre, re.I):
            out.append(m.start())
    return out


def _negated(text: str, pos: int) -> bool:
    return bool(NEG_RE.search(text[max(0, pos - 25):pos]))


def _erases_cold_work(text: str, m: re.Match) -> bool:
    """An eraser keyword after cold work. Low-T anneals (< 600 C in the same clause), recovery / stress-relief /
    intermediate anneals and negations ("no anneal") keep the cold work."""
    if _negated(text, m.start()) or KEEP_BEFORE.search(text[max(0, m.start() - 25):m.start()]):
        return False
    if m.group(0).lower().startswith(("anneal", "spheroid")):
        clause = re.split(r"[;+]", text[m.end():m.end() + 60])[0]
        t = SEG_T.search(clause)
        if t is not None:
            tc = float(t.group(1)) - (273.15 if t.group(2).lower() == "k" else 0)
            return tc >= 600.0
    return True


def _cold_pct(text: str, m: re.Match) -> float:
    inside = re.match(r"(\d+(?:\.\d+)?)\s*%", m.group(0))
    cands = []
    if inside:
        cands.append(float(inside.group(1)))
    a = PCT_AFTER.match(text[m.end():m.end() + 90])
    if a:
        cands.append(float(a.group(1)) if a.group(2) is None else (float(a.group(1)) + float(a.group(2))) / 2)
    e = STRAIN_AFTER.match(text[m.end():m.end() + 90])
    if e and 0 < float(e.group(1)) < 5:
        cands.append(100 * (1 - math.exp(-float(e.group(1)))))   # true thickness strain -> reduction
    b = PCT_BEFORE.search(text[max(0, m.start() - 30):m.start()])
    if b:
        cands.append(float(b.group(1)))
    before_mm = list(MM_BEFORE.finditer(text[max(0, m.start() - 120):m.start()]))
    after_mm = MM_AFTER.match(text[m.end():m.end() + 60])
    if before_mm and after_mm:
        t0 = float(before_mm[-1].group(1))
        t1 = float(after_mm.group(1)) if after_mm.group(2) is None else (float(after_mm.group(1)) + float(after_mm.group(2))) / 2
        if 0 < t1 < t0:
            cands.append(100 * (t0 - t1) / t0)
    cands = [c for c in cands if 0 < c < 100]
    return cands[0] if cands else np.nan


def parse_tmp(route, ht, desig) -> dict:
    """Processing text of ONE state -> TMP features. Pure function of that state's own strings.
    Chronology = route (history) then heat treatment (final); the designation is used only for the
    state-specific finish / coiling temperatures."""
    route = "" if pd.isna(route) else str(route)
    ht = "" if pd.isna(ht) else str(ht)
    desig = "" if pd.isna(desig) else str(desig)
    chron = f"{route} ; {ht}"
    out = {k: np.nan for k in TMP}
    out["finish_rolling_T_C"] = _first_temp((desig, ht, route), (FIN_RE, FIN_BEFORE), 650, 1200, True)
    out["coiling_T_C"] = _first_temp((desig, ht, route), (COIL_RE, COIL_BEFORE), 0, 800, False)

    # cold work retained in the final state: last cold mention with no recrystallising step after it
    colds = [m for m in COLD_RE.finditer(chron) if not _negated(chron, m.start())]
    erasers = [m.start() for m in ERASE_RE.finditer(chron) if _erases_cold_work(chron, m)] + _soak_positions(chron)
    last_erase = max(erasers, default=-1)
    kept = [c for c in colds if c.start() > last_erase]
    out["cold_in_history"] = float(bool(colds))
    out["is_cold_worked"] = float(bool(kept))
    out["cold_reduction_pct"] = 0.0
    if kept:
        pcts = [p for p in (_cold_pct(chron, c) for c in reversed(kept)) if not np.isnan(p)]
        out["cold_reduction_pct"] = pcts[0] if pcts else np.nan

    hot = [m.start() for m in HOT_RE.finditer(chron)]
    for m in GENERIC_ROLL.finditer(chron):        # plain "rolled to 12 mm": hot unless cold/warm/cryo/skin-pass/at RT
        pre, post = chron[max(0, m.start() - 14):m.start()].lower(), chron[m.end():m.end() + 25].lower()
        if not re.search(r"cold|warm|cryo|skin|temper", pre) and not re.search(r"^\s*at\s*(?:rt|room|ambient|2\d\s*°?\s*c)", post):
            hot.append(m.start())
    out["is_hot_rolled"] = float(bool(hot))
    forges = [m.start() for m in FORGE_RE.finditer(chron)]
    out["is_forged"] = float(bool(forges) and not any(h > max(forges) for h in hot))  # forging = last hot deformation
    has_cast = bool(CAST_RE.search(chron))
    out["is_as_cast"] = float(bool(AS_CAST_RE.search(chron)) or (has_cast and not DEFORM_RE.search(chron)))
    qs = [m.start() for m in QUENCH_RE.finditer(chron) if not _negated(chron, m.start())]
    ts = [m.start() for m in TEMPER_RE.finditer(chron) if not _negated(chron, m.start())]
    out["is_quenched_tempered"] = float(bool(QT_TOKEN.search(chron)) or (bool(qs) and any(t > min(qs) for t in ts)))
    out["is_annealed"] = float(any(not _negated(chron, m.start()) for m in ANNEAL_RE.finditer(chron)))
    out["is_normalized"] = float(any(not _negated(chron, m.start()) for m in NORM_RE.finditer(chron)))
    return out


# ============================================================================ 3. physics_7 (composition only)
def add_new_physics(f: pd.DataFrame, ta: pd.Series, other_sum: pd.Series) -> pd.DataFrame:
    """solid_solution_MPa, mx_former_wt, total_alloy_wt. Same missing rule as 06's descriptors: an unreported
    element counts as 0 inside the formula only when C and Mn are both reported (otherwise NaN)."""
    z = lambda e: f[e].fillna(0.0) if e in f else pd.Series(0.0, index=f.index)
    ok = f["C"].notna() & f["Mn"].notna()
    f["solid_solution_MPa"] = sum(c * z(e) for e, c in SS_COEF.items()).where(ok)
    f["mx_former_wt"] = (z("V") + z("Nb") + z("Ti") + ta.fillna(0.0)).where(ok)
    f["total_alloy_wt"] = (sum(z(e) for e in ELEMENTS) + ta.fillna(0.0) + other_sum.fillna(0.0)).where(ok)
    return f


def other_elements(comp: pd.DataFrame) -> pd.DataFrame:
    """Ta and the sum of all further non-Fe elements printed in composition_norm.other_json, per state."""
    ta, rest = [], []
    for s in comp.other_json:
        d = {} if pd.isna(s) else json.loads(s)
        vals = m06.comp_to_float(pd.Series({k: v for k, v in d.items() if k != "Fe"}, dtype=object)) if d else pd.Series(dtype=float)
        ta.append(vals.get("Ta", np.nan))
        rest.append(vals.drop("Ta", errors="ignore").fillna(0.0).sum())
    return pd.DataFrame({"Ta": ta, "other_sum": rest}, index=comp.state_id)


# ============================================================================ 2. steel family (composition only)
def assign_family(f: pd.DataFrame) -> pd.Series:
    """Deterministic, composition-only steel family for each row.

    Input: one row per material, columns = the 17 ELEMENTS (wt%, NaN = not reported) + Schaeffler `Cr_eq`
    (= Cr + Mo + 1.5 Si + 0.5 Nb) and `Ni_eq` (= Ni + 30 C + 0.5 Mn); both NaN unless C and Mn are reported.
    Output: pd.Series (same index) with one label from FAMILIES for every row. Never sees the target.
    """
    g = lambda c: f[c].fillna(0.0) if c in f else pd.Series(0.0, index=f.index)
    cr, ni, mn, c = g("Cr"), g("Ni"), g("Mn"), g("C")
    has_eq = f["Cr_eq"].notna() & f["Ni_eq"].notna()   # missing Schaeffler values must not become 0 >= 0

    conds = [
        (cr >= 10.5) & ((ni >= 6.0) | (has_eq & (f["Ni_eq"] >= 0.6 * f["Cr_eq"]))),
        ((ni >= 8.0) & (c < 0.1)) | ((c >= 0.3) & ((cr + g("Mo") + g("W") + g("V")) >= 5.0)),
        cr >= 7.0,
        (mn >= 3.0) | ((mn >= 1.5) & ((g("Si") + g("Al")) >= 1.0)),
    ]
    choices = [
        "austenitic_stainless",
        "high_alloy_tool_maraging",
        "ferritic_martensitic_cr",
        "ahss_mn_si",
    ]
    return pd.Series(np.select(conds, choices, default="carbon_low_alloy"), index=f.index)


# ============================================================================ data assembly
def build_extra_features(states: pd.DataFrame, comp: pd.DataFrame) -> pd.DataFrame:
    """One row per state_id: TMP features + the three new physics descriptors + steel family."""
    base = m06.build_state_features(states, comp)
    oth = other_elements(comp).reindex(states.state_id)
    base = add_new_physics(base, pd.Series(oth.Ta.to_numpy(), index=base.index), pd.Series(oth.other_sum.to_numpy(), index=base.index))
    tmp = pd.DataFrame([parse_tmp(r, h, d) for r, h, d in zip(states.processing_route, states.heat_treatment, states.material_designation)],
                       index=base.index)
    fam_in = base[ELEMENTS + ["Cr_eq", "Ni_eq"]].copy()
    fam = assign_family(fam_in)
    leak("family_labels_valid", fam.index.equals(fam_in.index) and set(fam.unique()) <= set(FAMILIES), n=len(fam))
    return pd.concat([base[NEW_PHYS], tmp, fam.rename("steel_family")], axis=1)


def coverage_table(cohorts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for c, d in cohorts.items():
        for col in TMP + ["cold_in_history"]:
            v = d[col]
            r = {"cohort": c, "feature": col, "kind": "number" if col in TMP_NUM else "flag", "pct_non_null": 100 * v.notna().mean()}
            if col in TMP_NUM:
                r["pct_positive_value"] = 100 * (v > 0).mean()
                r["n_papers_with_value"] = d.loc[v > 0, "source_id"].nunique()
                if col == "cold_reduction_pct":
                    cw = d.is_cold_worked == 1
                    r["note"] = f"{100 * v[cw].notna().mean():.0f}% of cold-worked rows have a parsed reduction; 0 = no retained cold work"
            else:
                r["pct_positive_value"] = 100 * (v == 1).mean()
                r["n_papers_with_value"] = d.loc[v == 1, "source_id"].nunique()
            rows.append(r)
    return pd.DataFrame(rows)


# ============================================================================ CV helpers
def folds(g: np.ndarray, seed: int):
    return list(GroupKFold(N_SPLITS, shuffle=True, random_state=seed).split(np.zeros((len(g), 1)), groups=g))


def specialist_cv(X, y, g, fam, eligible, params, seeds=SEEDS) -> np.ndarray:
    """Within-family models on the SAME paper partitions as 06's global CV. For each fold and family F,
    train on (training papers) & F, predict (held-out rows) & F. Rows of ineligible families stay NaN."""
    tasks, meta = [], []
    for si, s in enumerate(seeds):
        for tr, te in folds(g, s):
            leak("paper_disjoint_train_test", set(g[tr]).isdisjoint(g[te]), detail=f"specialist seed {s}")
            for F in eligible:
                trF, teF = tr[fam[tr] == F], te[fam[te] == F]
                if len(teF) == 0:
                    continue
                leak("specialist_trained_on_own_family_training_papers_only",
                     set(fam[trF]) == {F} and set(g[trF]).isdisjoint(g[te]))
                tasks.append(delayed(m06._fit_predict)(X[trF], y[trF], [X[teF]], s, params))
                meta.append((si, teF))
    P = np.full((len(seeds), len(y)), np.nan)
    for (si, te), r in zip(meta, Parallel(n_jobs=N_JOBS)(tasks)):
        P[si, te] = r[0]
    elig_rows = np.isin(fam, eligible)
    leak("specialist_every_eligible_row_predicted_once_per_seed", not np.isnan(P[:, elig_rows]).any(), n=len(seeds))
    return P


def mondrian_labels(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Level-0 stratum (family x elevated T) if it has >= MIN_STRATUM_PAPERS papers in the cohort, else the
    family if that has enough papers, else 'global'. Decided once per cohort from labels + paper counts only."""
    elev = np.where(df[TEMP].to_numpy(float) > ELEV_C, "elev", "rt_or_unknown")
    fam = df.steel_family.to_numpy()
    l0 = np.char.add(np.char.add(fam.astype(str), "|"), elev)
    pap0 = pd.Series(df.source_id.to_numpy()).groupby(l0).nunique()
    papf = pd.Series(df.source_id.to_numpy()).groupby(fam).nunique()
    lab = np.array([a if pap0[a] >= MIN_STRATUM_PAPERS else (f if papf[f] >= MIN_STRATUM_PAPERS else "global")
                    for a, f in zip(l0, fam)])
    log = pd.DataFrame({"stratum_l0": l0, "used": lab}).groupby(["stratum_l0", "used"]).size().rename("rows").reset_index()
    log["papers_l0"] = log.stratum_l0.map(pap0)
    return lab, fam, log


def _q(scores: np.ndarray) -> float:
    n = len(scores)
    if n < MIN_CAL_ROWS:
        return np.inf
    return float(np.quantile(scores, min(1.0, math.ceil((n + 1) * (1 - ALPHA)) / n), method="higher"))


def conformal_both(X, y, g, lab, fam, params, seeds=SEEDS):
    """06's paper-level split conformal (identical RNG -> identical proper/calibration papers), with one fit per
    fold scored two ways: the global quantile and the Mondrian (per-stratum) quantile."""
    tasks, meta = [], []
    for si, s in enumerate(seeds):
        for k, (tr, te) in enumerate(GroupKFold(N_SPLITS, shuffle=True, random_state=s).split(X, y, g)):
            papers = np.array(sorted(set(g[tr])))
            rng = np.random.default_rng(10_000 + 100 * s + k)
            rng.shuffle(papers)
            n_cal = max(1, int(round(CAL_FRAC * len(papers))))
            cal_p, prop_p = set(papers[:n_cal]), set(papers[n_cal:])
            leak("conformal_cal_proper_test_papers_disjoint", cal_p.isdisjoint(prop_p) and cal_p.isdisjoint(g[te]) and prop_p.isdisjoint(g[te]))
            cal, prop = tr[np.isin(g[tr], list(cal_p))], tr[np.isin(g[tr], list(prop_p))]
            tasks.append(delayed(m06._fit_predict)(X[prop], y[prop], [X[cal], X[te]], s, params))
            meta.append((si, cal, te))
    P, QG, QM = (np.full((len(seeds), len(y)), np.nan) for _ in range(3))
    escal = {"to_family": 0, "to_global": 0, "strata_folds": 0}
    for (si, cal, te), (p_cal, p_te) in zip(meta, Parallel(n_jobs=N_JOBS)(tasks)):
        sc = np.abs(y[cal] - p_cal)
        qg = _q(sc)
        P[si, te], QG[si, te] = p_te, qg
        for L in np.unique(lab[te]):
            rows = te[lab[te] == L]
            escal["strata_folds"] += 1
            if L == "global":
                QM[si, rows] = qg
                continue
            q = _q(sc[lab[cal] == L] if "|" in L else sc[fam[cal] == L])   # family-level stratum: the whole family
            if np.isinf(q) and "|" in L:                       # stratum too thin in this fold: its family
                escal["to_family"] += 1
                q = _q(sc[fam[cal] == fam[rows][0]])
            if np.isinf(q):
                escal["to_global"] += 1
                q = qg
            QM[si, rows] = q
    leak("conformal_every_row_has_interval", not (np.isnan(QG).any() or np.isnan(QM).any()), n=len(seeds))
    return P, QG, QM, escal


def conf_summary(y, g, P, Q, mask) -> dict:
    lo, hi = P - Q, P + Q
    cov = (y[mask] >= lo[:, mask]) & (y[mask] <= hi[:, mask])
    codes, _ = pd.factorize(g[mask])
    ppc = np.vstack([np.bincount(codes, weights=c.astype(float)) / np.bincount(codes) for c in cov]).mean(0)
    return {"n_rows": int(mask.sum()), "n_papers": int(len(set(g[mask]))), "coverage": cov.mean(),
            "macro_paper_coverage": ppc.mean(), "median_width_MPa": float(np.mean([np.median(2 * Q[s, mask]) for s in range(len(P))]))}


def holm(p: pd.Series) -> pd.Series:
    order = p.sort_values().index
    m, run, adj = len(p), 0.0, {}
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[k]))
        adj[k] = run
    return pd.Series(adj)[p.index]


def per_paper_mae(y, P, g) -> pd.Series:
    return m06.score(y, P, g)[1]


# ============================================================================ NETL helpers
def netl_frame() -> tuple[pd.DataFrame, list[str]]:
    rows, elements = m03.load_rows()
    rows = rows.reset_index(drop=True)
    f = pd.DataFrame({e: rows[e].to_numpy(float) for e in ELEMENTS})
    f[TEMP] = rows[m03.TEMP].to_numpy(float)
    f = m06.add_physics(f)
    other = [e for e in elements if e not in ELEMENTS + ["Fe", "Ta"]]
    f = add_new_physics(f, pd.Series(rows["Ta"].to_numpy(float)), pd.Series(rows[other].fillna(0.0).sum(axis=1).to_numpy()))
    f["heat"], f["y"], f["scale_cohort"] = rows[m03.GROUP].to_numpy(), rows[m03.TARGET].to_numpy(float), rows["scale_cohort"].to_numpy()
    return f, elements


def netl_loho(X: np.ndarray, y: np.ndarray, heats: np.ndarray, params, seeds=SEEDS) -> np.ndarray:
    """Leave-one-heat-out, seed-averaged prediction (06's netl_loho without joint data)."""
    tasks, meta = [], []
    for s in seeds:
        for h in np.unique(heats):
            te, tr = np.where(heats == h)[0], np.where(heats != h)[0]
            leak("netl_heldout_heat_not_in_training", h not in set(heats[tr]))
            tasks.append(delayed(m06._fit_predict)(X[tr], y[tr], [X[te]], s, params))
            meta.append(te)
    P = np.full((len(seeds), len(y)), np.nan)
    for i, (te, r) in enumerate(zip(meta, Parallel(n_jobs=N_JOBS)(tasks))):
        P[i // len(np.unique(heats)), te] = r[0]
    leak("netl_every_row_predicted_once_per_seed", not np.isnan(P).any(), n=len(seeds))
    return P.mean(0)


def random_combos(df: pd.DataFrame, scale: pd.Series, seed: int, k: int = 7) -> np.ndarray:
    """k random linear combinations of the 17 composition columns (negative control). Weights ~ N(0,1) / column
    scale (scale = target-free std over all rows of that dataset); same missing rule as the physics features."""
    rng = np.random.default_rng(20_261_215 + seed)
    W = rng.standard_normal((len(ELEMENTS), k)) / scale.reindex(ELEMENTS).fillna(np.inf).replace(0, np.inf).to_numpy()[:, None]
    Z = df[ELEMENTS].fillna(0.0).to_numpy(float) @ W
    ok = (df["C"].notna() & df["Mn"].notna()).to_numpy()
    Z[~ok] = np.nan
    return Z


def check_features(name: str, cols: list[str]) -> None:
    leak(f"feature_set_{name}_no_target_or_scale_columns", not any(TARGET_OR_SCALE.search(c) for c in cols), detail=str(cols))
    leak(f"feature_set_{name}_no_netl_scale_columns", not (set(cols) & m03.FORBIDDEN))


# ============================================================================ main
def main() -> int:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    params = {**m03.XGB_PARAMS}
    print(f"seeds {SEEDS}, control seeds {CTRL_SEEDS}, {N_SPLITS}-fold GroupKFold by source_id, params {params}")
    for k, v in FS.items():
        check_features(k, v)

    states = pd.read_csv(m06.PP / "states.csv", low_memory=False)
    comp = pd.read_csv(m06.PP / "composition_norm.csv", low_memory=False)
    meas = pd.read_csv(m06.PP / "measurements.csv", low_memory=False)
    leak("state_to_single_paper", states.groupby("state_id").source_id.nunique().max() == 1)
    y_all, _ = m06.build_ys_table(states, comp, meas)
    extra = build_extra_features(states, comp)
    sub = states.sample(400, random_state=1)
    pd.testing.assert_frame_equal(extra.loc[sub.state_id], build_extra_features(sub, comp), check_exact=False, rtol=1e-12)
    leak("tmp_physics_family_features_rowwise_pure", True, n=len(sub))
    y_all = y_all.merge(extra, left_on="state_id", right_index=True, how="left")
    cohorts = m06.make_cohorts(y_all)

    # ------------------------------------------------------------------ 1. TMP coverage + evaluation
    cov = coverage_table(cohorts)
    cov.to_csv(OUT / "m15_tmp_coverage.csv", index=False)
    print("\n=== TMP PARSING COVERAGE ===\n" + cov.round(1).to_string(index=False))
    b = cohorts["broad_base"].drop_duplicates("state_id")
    txt = b.processing_route.fillna("") + " | " + b.heat_treatment.fillna("") + " | " + b.material_designation.fillna("")
    audit = pd.concat([
        b[txt.str.contains(r"finish|\bfrt\b", case=False) & b.finish_rolling_T_C.isna()].assign(issue="finish mentioned, no finish T"),
        b[txt.str.contains(r"\bcoil|\bct\b", case=False) & b.coiling_T_C.isna()].assign(issue="coiling mentioned, no coiling T"),
        b[(b.is_cold_worked == 1) & b.cold_reduction_pct.isna()].assign(issue="cold worked, no reduction parsed"),
        b[(b.cold_in_history == 1) & (b.is_cold_worked == 0)].assign(issue="cold work erased by later treatment (check)"),
    ])[["issue", "source_id", "state_id", "processing_route", "heat_treatment", "material_designation"] + TMP]
    audit.to_csv(OUT / "m15_tmp_parse_audit.csv", index=False)
    print("TMP audit rows (broad, unique states):", audit.issue.value_counts().to_dict())

    ref = None if SMOKE else pd.read_csv(OUT / "ablation_metrics.csv")
    ref_conf = None if SMOKE else pd.read_csv(OUT / "conformal.csv")
    met, tests, oof, P_glob = [], [], {}, {}
    for cname, df in cohorts.items():
        y, g = df.ys.to_numpy(float), df.source_id.to_numpy()
        for model in ("comp_physics_ht", "comp_physics_ht_tmp"):
            P = m06.grouped_cv(df[FS[model]].to_numpy(float), y, g, params, seeds=SEEDS)
            sc, pp = m06.score(y, P, g)
            met.append({"cohort": cname, "model": model, **sc})
            oof[(cname, model)] = (P, pp)
            print(f"  {cname:11s} {model:22s} MAE {sc['MAE']:7.2f} macro {sc['macro_paper_MAE']:7.2f} RMSE {sc['RMSE']:7.2f} R2 {sc['R2']:.3f}")
        if ref is not None:
            r = ref[(ref.cohort == cname) & (ref.model == "comp_physics_ht") & (ref.subset == "all_rows")].iloc[0]
            mine = met[-2]
            leak(f"m1_comp_physics_ht_reproduced_{cname}", abs(mine["MAE"] - r.MAE) < 1e-6 and abs(mine["macro_paper_MAE"] - r.macro_paper_MAE) < 1e-6,
                 detail=f"{mine['MAE']} vs {r.MAE}")
        pa, pb = oof[(cname, "comp_physics_ht_tmp")][1], oof[(cname, "comp_physics_ht")][1]
        tests.append({"cohort": cname, "comparison": "comp_physics_ht_tmp vs comp_physics_ht", "papers": len(pa),
                      "dMacroMAE": pa.mean() - pb.mean(), "papers_improved": int((pa < pb).sum()),
                      "papers_worse": int((pa > pb).sum()), "wilcoxon_p": m06.safe_wilcoxon(pa, pb)})
        P_glob[cname] = oof[(cname, "comp_physics_ht_tmp")][0]
    met1, tests1 = pd.DataFrame(met), pd.DataFrame(tests)
    tests1["holm_p(2 tests)"] = holm(tests1.wilcoxon_p).to_numpy()
    met1.to_csv(OUT / "m15_tmp_metrics.csv", index=False)
    tests1.to_csv(OUT / "m15_tmp_wilcoxon.csv", index=False)
    print("\n=== TMP: paired per-paper Wilcoxon ===\n" + tests1.round(4).to_string(index=False))

    # ------------------------------------------------------------------ 2. families, specialists, Mondrian
    fam_counts, spec_rows, spec_tests, conf_rows, strata_logs, escal_log = [], [], [], [], [], []
    for cname, df in cohorts.items():
        y, g, fam = df.ys.to_numpy(float), df.source_id.to_numpy(), df.steel_family.to_numpy()
        fc = df.groupby("steel_family").agg(rows=("ys", "size"), papers=("source_id", "nunique"), YS_median=("ys", "median"),
                                            elevated_rows=(TEMP, lambda t: int((t > ELEV_C).sum()))).reindex(FAMILIES).fillna(0)
        fam_counts.append(fc.reset_index().assign(cohort=cname))
        print(f"\n=== {cname}: steel families ===\n" + fc.to_string())
        eligible = [F for F in FAMILIES if fc.loc[F, "papers"] >= MIN_SPECIALIST_PAPERS]
        X = df[FS["comp_physics_ht_tmp"]].to_numpy(float)
        PS = specialist_cv(X, y, g, fam, eligible, params)
        PG = P_glob[cname]
        hybrid = np.where(np.isnan(PS), PG, PS)
        for F in (eligible + ["ALL_ELIGIBLE"]) if eligible else []:
            mask = np.isin(fam, eligible) if F == "ALL_ELIGIBLE" else fam == F
            for model, P in (("global", PG), ("specialist", PS)):
                sc, _ = m06.score(y[mask], P[:, mask], g[mask])
                spec_rows.append({"cohort": cname, "family": F, "model": model, **sc})
            pg, ps = per_paper_mae(y[mask], PG[:, mask], g[mask]), per_paper_mae(y[mask], PS[:, mask], g[mask])
            spec_tests.append({"cohort": cname, "family": F, "papers": len(pg), "dMacroMAE(spec-global)": ps.mean() - pg.mean(),
                               "papers_spec_better": int((ps < pg).sum()), "wilcoxon_p": m06.safe_wilcoxon(ps, pg)})
        sc, _ = m06.score(y, hybrid, g)
        spec_rows.append({"cohort": cname, "family": "ALL_ROWS(hybrid: specialist if eligible else global)", "model": "hybrid", **sc})
        sc, _ = m06.score(y, PG, g)
        spec_rows.append({"cohort": cname, "family": "ALL_ROWS", "model": "global", **sc})

        lab, fam_arr, slog = mondrian_labels(df)
        strata_logs.append(slog.assign(cohort=cname))
        T = df[TEMP].to_numpy(float)
        for model in ("comp_physics_ht", "comp_physics_ht_tmp"):
            P, QG, QM, esc = conformal_both(df[FS[model]].to_numpy(float), y, g, lab, fam_arr, params)
            escal_log.append({"cohort": cname, "model": model, **esc})
            schemes = [("global_split", QG)] + ([("mondrian", QM)] if model == "comp_physics_ht_tmp" else [])
            for scheme, Q in schemes:
                for F in ["ALL"] + FAMILIES:
                    mask = np.ones(len(y), bool) if F == "ALL" else fam == F
                    if mask.sum() == 0:
                        continue
                    conf_rows.append({"cohort": cname, "model": model, "scheme": scheme, "family": F, **conf_summary(y, g, P, Q, mask)})
                for el, emask in (("RT_or_unknown", ~(T > ELEV_C)), ("elevated(>30C)", T > ELEV_C)):
                    if emask.sum() >= 20:
                        conf_rows.append({"cohort": cname, "model": model, "scheme": scheme, "family": f"ALL|{el}", **conf_summary(y, g, P, Q, emask)})
            if model == "comp_physics_ht" and ref_conf is not None:
                r = ref_conf[(ref_conf.cohort == cname) & (ref_conf.subset == "all_rows")].iloc[0]
                mine = [c for c in conf_rows if c["cohort"] == cname and c["model"] == model and c["family"] == "ALL"][0]
                leak(f"m1_conformal_reproduced_{cname}", abs(mine["median_width_MPa"] - r.median_width_MPa) < 1e-6 and abs(mine["coverage"] - r.coverage) < 1e-9,
                     detail=f"{mine['median_width_MPa']} vs {r.median_width_MPa}")
    fam_counts = pd.concat(fam_counts)[["cohort", "steel_family", "rows", "papers", "elevated_rows", "YS_median"]]
    spec, spec_t, conf = pd.DataFrame(spec_rows), pd.DataFrame(spec_tests), pd.DataFrame(conf_rows)
    strata = pd.concat(strata_logs)
    escal = pd.DataFrame(escal_log)
    for d, n in ((fam_counts, "families"), (spec, "specialists"), (spec_t, "specialist_wilcoxon"), (conf, "conformal"),
                 (strata, "mondrian_strata"), (escal, "mondrian_escalations")):
        d.to_csv(OUT / f"m15_{n}.csv", index=False)
    print("\n=== SPECIALISTS ===\n" + spec.round(2).to_string(index=False))
    print("\n=== SPECIALIST WILCOXON ===\n" + spec_t.round(4).to_string(index=False))
    print("\n=== CONFORMAL ===\n" + conf.round(3).to_string(index=False))
    print("\n=== MONDRIAN STRATA ===\n" + strata.to_string(index=False) + "\n" + escal.to_string(index=False))

    # ------------------------------------------------------------------ 3. pre-registered physics_7 test
    pre, ctrl_rows = [], []
    for cname, df in cohorts.items():
        y, g = df.ys.to_numpy(float), df.source_id.to_numpy()
        scale = df[ELEMENTS].std()
        for base in ("base_comp", "base_comp_ht_tmp"):
            Pb = m06.grouped_cv(df[FS[base]].to_numpy(float), y, g, params, seeds=SEEDS)
            Pp = m06.grouped_cv(df[FS[base + "+physics_7"]].to_numpy(float), y, g, params, seeds=SEEDS)
            (sb, pb), (sp, pp) = m06.score(y, Pb, g), m06.score(y, Pp, g)
            cd = []
            for cs in CTRL_SEEDS:
                Xc = np.column_stack([df[FS[base]].to_numpy(float), random_combos(df, scale, cs)])
                Pc = m06.grouped_cv(Xc, y, g, params, seeds=SEEDS)
                scc, pc = m06.score(y, Pc, g)
                cd.append(pc.mean() - pb.mean())
                ctrl_rows.append({"dataset": "steel_pp", "setting": f"{cname}|{base}", "ctrl_seed": cs, "MAE": scc["MAE"],
                                  "macro_MAE": scc["macro_paper_MAE"], "d_vs_base": pc.mean() - pb.mean(), "wilcoxon_p_vs_base": m06.safe_wilcoxon(pc, pb)})
            d = pp.mean() - pb.mean()
            pre.append({"dataset": "steel_pp", "setting": f"{cname}|{base}", "unit": "paper", "n_units": len(pb),
                        "base_MAE": sb["MAE"], "phys7_MAE": sp["MAE"], "base_macro_MAE": sb["macro_paper_MAE"], "phys7_macro_MAE": sp["macro_paper_MAE"],
                        "base_RMSE": sb["RMSE"], "phys7_RMSE": sp["RMSE"], "base_R2": sb["R2"], "phys7_R2": sp["R2"],
                        "d_macro(phys7-base)": d, "units_improved": int((pp < pb).sum()), "wilcoxon_p": m06.safe_wilcoxon(pp, pb),
                        "ctrl_d_mean": float(np.mean(cd)), "ctrl_d_sd": float(np.std(cd, ddof=1)), "ctrl_d_best": float(np.min(cd)),
                        "p_vs_control": (1 + sum(c <= d for c in cd)) / (1 + len(cd))})
            print(f"  steel_pp {cname}|{base}: base {sb['macro_paper_MAE']:.2f} phys7 {sp['macro_paper_MAE']:.2f} ctrl mean d {np.mean(cd):+.2f}")

    nf, elements = netl_frame()
    heats_all = nf.heat.to_numpy()
    sens = np.isin(heats_all, m03.SENSITIVITY_HEATS)
    low = nf.scale_cohort.to_numpy() == "100um_low_mag"
    netl_sets = {"all_32": np.ones(len(nf), bool), "clean_29": ~sens, "low_mag_all_22": low, "low_mag_clean_19": low & ~sens}
    rows03, _ = m03.load_rows()
    # 03's tabular LOHO MAE (all_32 / clean_29 from 06; low-mag values from reports/master_comparison.csv, source 03)
    v1_ref = {"all_32": 62.0752, "clean_29": 35.6644, "low_mag_all_22": 70.81321206140302, "low_mag_clean_19": 31.642416828877213}
    ref_netl = None if SMOKE else pd.read_csv(OUT / "netl_joint_summary.csv")
    netl_base = []
    hits = netl_id_check(states, heats_all)
    for label, keep in netl_sets.items():
        sub = rows03.reset_index(drop=True)[keep].reset_index(drop=True)
        pred, _ = m03.loho_cv(sub, m03.tabular_columns(sub, elements))
        v1 = float(np.abs(sub[m03.TARGET] - pred).mean())
        leak(f"v1_baseline_{label}_reproduced", abs(v1 - v1_ref[label]) < 0.01, detail=f"{v1} vs {v1_ref[label]}")
        d = nf[keep].reset_index(drop=True)
        y, h = d.y.to_numpy(float), d.heat.to_numpy()
        scale = nf[ELEMENTS].std()
        res = {}
        for name, cols in (("base", FS["base_comp"]), ("phys7", FS["base_comp+physics_7"])):
            res[name] = netl_loho(d[cols].to_numpy(float), y, h, params)
        if ref_netl is not None and label in ("all_32", "clean_29"):
            r = ref_netl[(ref_netl.netl_set == label) & (ref_netl.model == "netl_only_comp_only(no physics)")].MAE.iloc[0]
            leak(f"m1_netl_comp_only_reproduced_{label}", abs(np.abs(res["base"] - y).mean() - r) < 1e-6)
        ph = {k: pd.Series(np.abs(v - y)).groupby(h).mean() for k, v in res.items()}
        cd = []
        for cs in CTRL_SEEDS:
            Xc = np.column_stack([d[FS["base_comp"]].to_numpy(float), random_combos(d, scale, cs)])
            pc_pred = netl_loho(Xc, y, h, params)
            pc = pd.Series(np.abs(pc_pred - y)).groupby(h).mean()
            cd.append(pc.mean() - ph["base"].mean())
            ctrl_rows.append({"dataset": "NETL", "setting": label, "ctrl_seed": cs, "MAE": np.abs(pc_pred - y).mean(), "macro_MAE": pc.mean(),
                              "d_vs_base": pc.mean() - ph["base"].mean(), "wilcoxon_p_vs_base": m06.safe_wilcoxon(pc, ph["base"])})
        e = {k: v - y for k, v in res.items()}
        r2 = lambda err: 1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()
        dd = ph["phys7"].mean() - ph["base"].mean()
        pre.append({"dataset": "NETL", "setting": label, "unit": "heat", "n_units": ph["base"].size,
                    "base_MAE": np.abs(e["base"]).mean(), "phys7_MAE": np.abs(e["phys7"]).mean(),
                    "base_macro_MAE": ph["base"].mean(), "phys7_macro_MAE": ph["phys7"].mean(),
                    "base_RMSE": float(np.sqrt((e["base"] ** 2).mean())), "phys7_RMSE": float(np.sqrt((e["phys7"] ** 2).mean())),
                    "base_R2": r2(e["base"]), "phys7_R2": r2(e["phys7"]), "d_macro(phys7-base)": dd,
                    "units_improved": int((ph["phys7"] < ph["base"]).sum()), "wilcoxon_p": m06.safe_wilcoxon(ph["phys7"], ph["base"]),
                    "ctrl_d_mean": float(np.mean(cd)), "ctrl_d_sd": float(np.std(cd, ddof=1)), "ctrl_d_best": float(np.min(cd)),
                    "p_vs_control": (1 + sum(c <= dd for c in cd)) / (1 + len(cd)), "v1_baseline_MAE": v1})
        netl_base.append({"netl_set": label, "v1_MAE": v1})
        print(f"  NETL {label}: v1 {v1:.2f} base {np.abs(e['base']).mean():.2f} phys7 {np.abs(e['phys7']).mean():.2f} ctrl mean d {np.mean(cd):+.2f}")
    pre = pd.DataFrame(pre)
    pre["holm_p(8 pre-registered)"] = holm(pre.wilcoxon_p).to_numpy()
    ctrl = pd.DataFrame(ctrl_rows)
    pre.to_csv(OUT / "m15_physics7_preregistered.csv", index=False)
    ctrl.to_csv(OUT / "m15_physics7_negative_control.csv", index=False)
    print("\n=== PRE-REGISTERED physics_7 ===\n" + pre.round(4).to_string(index=False))
    corr = cohorts["broad_base"][["C", "N"] + NEW_PHYS + PHYS].corr(method="spearman").round(2)
    corr.to_csv(OUT / "m15_physics7_spearman_broad.csv")

    (OUT / "m15_feature_sets.json").write_text(json.dumps({**FS, "tmp": TMP, "physics_7": PHYS7, "ss_coef": SS_COEF}, indent=1))
    (OUT / "m15_leakage_assertions.json").write_text(json.dumps(LEAK, indent=1))
    write_report(cov, met1, tests1, fam_counts, spec, spec_t, conf, strata, escal, pre, ctrl, corr, hits, audit)
    total = sum(v["checks"] for v in LEAK.values())
    print(f"\nALL LEAKAGE ASSERTIONS PASSED: {len(LEAK)} kinds, {total} checks. Total {time.perf_counter() - t0:.0f}s")
    return 0


def netl_id_check(states: pd.DataFrame, heats: np.ndarray) -> dict:
    """06's check: no NETL heat id appears as a whole token in steel_pp designations, classes or titles."""
    def id_regex(a: str) -> re.Pattern:
        toks = re.findall(r"[A-Za-z]+|\d+", a)
        return re.compile(r"(?<![a-z0-9])" + r"[-\s_]?".join(re.escape(t.lower()) for t in toks) + r"(?![a-z0-9])")
    ids = sorted({a.split("-")[0] if a.upper().startswith("HR") else a for a in set(heats)})
    sources = pd.read_csv(m06.PP / "sources.csv")
    pool = [str(s).lower() for s in pd.concat([states.material_designation, states.steel_class]).dropna()] + [t.lower() for t in sources.title]
    hits = {i: sum(bool(id_regex(i).search(p)) for p in pool) for i in ids}
    leak("no_netl_heat_id_in_steel_pp_text", not any(hits.values()), n=len(ids), detail=str({k: v for k, v in hits.items() if v}))
    return hits


# ============================================================================ report
def write_report(cov, met1, tests1, fam_counts, spec, spec_t, conf, strata, escal, pre, ctrl, corr, hits, audit) -> None:
    f2 = lambda v: f"{v:.2f}"
    L = ["# v2 Milestone 1.5: TMP features, steel-family specialists + Mondrian conformal, pre-registered physics test\n",
         f"Generated by `src/07_v2_tmp_family_physics.py` (WSL). Same validation as Milestone 1 (`06`): GroupKFold({N_SPLITS}, shuffle) by "
         f"`source_id`, seeds {SEEDS}, v1's fixed XGBoost parameters; NETL: leave-one-heat-out. 07 imports 06's cohort, fold and conformal "
         "code unchanged and asserts it reproduces 06's numbers exactly. CSVs: `models/v2/m15_*` (WSL).\n"]
    L += headline(met1, tests1, fam_counts, spec, spec_t, conf, pre)
    L += ["## 1. Thermo-mechanical processing (TMP) features\n",
          "Parsed per state from `processing_route` (history) followed by `heat_treatment` (final step), in that order. "
          "`is_cold_worked` means cold work is *retained*: no recrystallising step (austenitise, solution, intercritical, normalise, quench, "
          "anneal >= 600 C, CAL/CGL) after the last cold-deformation mention; recovery, stress-relief, intermediate and < 600 C anneals keep it. "
          "`cold_reduction_pct` = 0 when no cold work is retained, NaN when it is retained but no reduction is printed "
          "(read from `% cold`, `cold rolled 60%`, or thickness `3.2 mm ... cold rolled to 1.2 mm`). `is_forged` = forging was the *last* hot-"
          "deformation step (forged-then-rolled plate is `is_hot_rolled`). `is_as_cast` = `as-cast`, or cast/ingot with no deformation at all. "
          "`finish_rolling_T_C` / `coiling_T_C` are read designation -> heat treatment -> route (the designation is state-specific). "
          "`cold_in_history` is a diagnostic only (not a feature). Uncertain cases: `m15_tmp_parse_audit.csv`.\n",
          md_table(cov.round(1).fillna(""), "{:.1f}"), "",
          "### `comp_physics_ht` (06) vs `comp_physics_ht_tmp`\n",
          md_table(met1.round(2), "{:.2f}"), "",
          md_table(tests1.round(4), "{:.4f}"), "",
          "## 2. Steel families, specialists and Mondrian conformal intervals\n",
          "`steel_family` is assigned by `assign_family()` from composition only (C, Mn, Ni, Cr, Mo, ... and Schaeffler `Cr_eq`/`Ni_eq`); "
          "it never sees YS and is not a model feature.\n",
          md_table(fam_counts.round(0), "{:.0f}"), "",
          f"### Global vs within-family specialist (`comp_physics_ht_tmp`, families with >= {MIN_SPECIALIST_PAPERS} papers)\n",
          "Specialists use the same paper partitions as the global CV: in each fold, a family's model is trained on that family's rows from the "
          "training papers and scores that family's rows of the held-out papers, so both models are scored on identical rows.\n",
          md_table(spec.round(2), "{:.2f}"), "", md_table(spec_t.round(4), "{:.4f}"), "",
          "### Conformal 90% intervals: global split vs Mondrian\n",
          f"Same paper-level proper/calibration split as 06 (identical RNG). Mondrian strata = (steel_family, test T > {ELEV_C:.0f} C); a stratum "
          f"with < {MIN_STRATUM_PAPERS} papers in the cohort uses its family, a family with < {MIN_STRATUM_PAPERS} papers uses the global quantile. "
          f"Within a fold, a stratum with < {MIN_CAL_ROWS} calibration rows (quantile undefined at 90%) escalates one level (counts below). "
          "`comp_physics_ht | global_split` reproduces Milestone 1.\n",
          md_table(conf.round(3), "{:.3f}"), "",
          "Strata actually used:\n", md_table(strata), "", md_table(escal), "",
          "## 3. Pre-registered physics_7 test (Holm-Bonferroni over 8 tests) with negative control\n",
          "physics_7 = `CE_IIW`, `Ms_Andrews_C`, `Cr_eq`, `Ni_eq`, `solid_solution_MPa`, `mx_former_wt`, `total_alloy_wt` (fixed before the run; "
          f"solid-solution coefficients in MPa/wt%: {', '.join(f'{k} {v:g}' for k, v in SS_COEF.items())}). Bases contain no physics descriptor. "
          "steel_pp: Wilcoxon on per-paper MAE; NETL: Wilcoxon on per-heat MAE (base = 17 elements + T, as 06's `netl_only_comp_only`). "
          f"Negative control: base + 7 random linear combinations of the same 17 composition columns, {len(CTRL_SEEDS)} seeds; "
          "`p_vs_control` = (1 + #control runs with an improvement at least as large) / (1 + #runs). The steel_pp control is supplementary.\n",
          md_table(pre.round(4), "{:.4f}"), "",
          "Negative-control runs:\n", md_table(ctrl.round(4), "{:.4f}"), "",
          "Spearman correlation of the descriptors with C and N (broad_base):\n", md_table(corr.reset_index().rename(columns={"index": ""}), "{:.2f}"), "",
          "## 4. Leakage assertions\n",
          md_table(pd.DataFrame([{"assertion": k, "checks": v["checks"], "status": v["status"]} for k, v in LEAK.items()])), "",
          "## 5. Caveats\n",
          "- TMP text is parsed with regular expressions; the audit CSV lists every state where a mention was found but no value parsed, "
          "and every state whose cold work was judged erased.\n"
          "- `steel_family` thresholds are rules, not fitted; rows near a boundary may belong to either family.\n"
          "- Mondrian intervals are conditional on the stratum, not on the paper: rows of one calibration paper are correlated, so per-stratum "
          "coverage is approximate, as in Milestone 1.\n"
          "- `solid_solution_MPa` applies the interstitial coefficient to total C and N, so it is close to a rescaled C + N (see the correlation table); "
          "the W/V/Co/Nb coefficients are assumptions.\n"
          "- The negative-control column scale is the target-free standard deviation over all rows of that dataset.\n"
          f"- NETL id overlap with steel_pp text: {sum(hits.values())} hits.\n"]
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(L), encoding="utf-8")


def headline(met1, tests1, fam_counts, spec, spec_t, conf, pre) -> list[str]:
    out = ["## Headline results (computed from the tables below)\n"]
    m = met1.set_index(["cohort", "model"])
    t = tests1.set_index("cohort")
    for c in ("strict_base", "broad_base"):
        a, b = m.loc[(c, "comp_physics_ht")], m.loc[(c, "comp_physics_ht_tmp")]
        out.append(f"- **TMP, {c}**: macro per-paper MAE {a.macro_paper_MAE:.1f} -> {b.macro_paper_MAE:.1f} MPa "
                   f"(row MAE {a.MAE:.1f} -> {b.MAE:.1f}, RMSE {a.RMSE:.1f} -> {b.RMSE:.1f}, R2 {a.R2:.3f} -> {b.R2:.3f}); "
                   f"{t.loc[c, 'papers_improved']}/{t.loc[c, 'papers']} papers better, Wilcoxon p = {t.loc[c, 'wilcoxon_p']:.4f}.")
    for c in ("strict_base", "broad_base"):
        g = conf[(conf.cohort == c) & (conf.family == "ALL")].set_index(["model", "scheme"])
        m1 = g.loc[("comp_physics_ht", "global_split")]
        gt, mo = g.loc[("comp_physics_ht_tmp", "global_split")], g.loc[("comp_physics_ht_tmp", "mondrian")]
        fam = conf[(conf.cohort == c) & (conf.model == "comp_physics_ht_tmp") & (conf.scheme == "mondrian") & conf.family.isin(FAMILIES)]
        out.append(f"- **Conformal 90%, {c}**: median width {m1.median_width_MPa:.0f} (Milestone 1) -> {gt.median_width_MPa:.0f} (global, +TMP) -> "
                   f"{mo.median_width_MPa:.0f} MPa (Mondrian), coverage {m1.coverage:.3f} / {gt.coverage:.3f} / {mo.coverage:.3f}. Mondrian per family: "
                   + "; ".join(f"{r.family} {r.median_width_MPa:.0f} MPa (cov {r.coverage:.2f}, {r.n_papers} papers)" for r in fam.itertuples()) + ".")
        st = spec_t[spec_t.cohort == c] if len(spec_t) else spec_t
        out.append(f"- **Specialists, {c}**: " + ("; ".join(
            f"{r['family']} {r['dMacroMAE(spec-global)']:+.1f} MPa macro vs global (p = {r['wilcoxon_p']:.3f}, {r['papers_spec_better']}/{r['papers']} papers better)"
            for _, r in st.iterrows()) or "no family has enough papers") + ".")
    sig = pre[pre["holm_p(8 pre-registered)"] < 0.05]
    out.append(f"- **Pre-registered physics_7** (8 tests, Holm): {len(sig)} significant after correction.")
    out += [f"  - {r['dataset']} {r['setting']}: {r['d_macro(phys7-base)']:+.1f} MPa macro (p {r['wilcoxon_p']:.3f}, Holm {r['holm_p(8 pre-registered)']:.3f}; "
            f"random-combination control {r['ctrl_d_mean']:+.1f} +/- {r['ctrl_d_sd']:.1f}, p_vs_control {r['p_vs_control']:.2f})" for _, r in pre.iterrows()]
    return [*out, ""]


if __name__ == "__main__":
    sys.exit(main())
