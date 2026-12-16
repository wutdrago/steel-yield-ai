"""v2 Milestone 1: leakage-controlled multi-source tabular + heat-treatment benchmark.

Data: data/external/steel_pp_v1 (literature-derived yield strength with per-value provenance) and, as
auxiliary training data only, data/external/steelbench (EMK_spec rows).  Run in WSL:
    .venv/bin/python -I src/06_v2_tabular_benchmark.py

Grounding in the real schema (steel_pp_v1/README.md):
  * `specimen_type` == "base" is the base-metal label (the brief said "base_metal"; that value does not exist).
  * `composition_norm.parsed_ok` means >= 2 elements parsed.  Cells are floats, `<x` (upper bound) or `a-b`.
  * `value_mpa` is the YS in MPa (GPa/ksi already converted).  Values < 50 MPa are documented as genuine
    (hot tensile tests, porous fibre felts), so they are audited and kept, with a sensitivity run.
  * `test_temperature_C` is free text (RT / room temperature / ambient / "300 K" / not_stated ...).

Cohorts (YS, measured_this_work, parsed_ok, base):
  strict_base : is_aggregate == False and ht_status == "explicit"
  broad_base  : strict_base + printed means (is_aggregate == True, ht_status explicit) collapsed to one row
                per state_id, only for states with no strict replicate rows (otherwise the mean double counts
                the replicates already in strict_base).  strict_base is therefore a subset of broad_base.
Rows with YS >= UTS (same state and orientation, measured) are physically impossible and dropped, but logged.

Validation: GroupKFold(10, shuffle) grouped by source_id (paper), 5 seeds (different paper partitions per
seed, different XGBoost seeds), fixed v1 XGBoost hyper-parameters.  Every fold asserts train/test papers are
disjoint.  Features are row/state level only (no fitted scalers or imputers), asserted by a row-wise
determinism test.  Aux data (steelbench) is added to training folds only.

Outputs: models/v2/*.csv|json (WSL), reports/v2_tabular_benchmark.md.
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
import xgboost as xgb
from joblib import Parallel, delayed
from scipy.stats import wilcoxon
from sklearn.model_selection import GroupKFold, KFold

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS = ROOT / "data", ROOT / "models"
PP = DATA / "external" / "steel_pp_v1"
SB_CSV = DATA / "external" / "steelbench" / "steelbench_core_open.csv"
SMOKE = bool(os.environ.get("V2_SMOKE"))  # fast end-to-end shakeout (2 seeds); never a result
OUT = MODELS / ("v2_smoke" if SMOKE else "v2")
REPORT = ROOT / "reports" / ("_v2_smoke.md" if SMOKE else "v2_tabular_benchmark.md")

SEEDS = [0, 1] if SMOKE else [0, 1, 2, 3, 4]
N_SPLITS = 10
ALPHA, CAL_FRAC = 0.10, 0.20
N_JOBS = min(16, os.cpu_count() or 1)
TEMP = "test_temperature_C"
ELEMENTS = ["C", "Si", "Mn", "P", "S", "Cr", "Ni", "Mo", "V", "Cu", "Al", "Ti", "Nb", "N", "B", "W", "Co"]
PHYS = ["CE_IIW", "Ms_Andrews_C", "Cr_eq", "Ni_eq"]
HT_NUM = ["aust_T", "aust_t_h", "temper_T", "temper_t_h", "n_temper", "anneal_T", "anneal_t_h", "age_T", "age_t_h",
          "iso_T", "iso_t_h", "hjp_temper", "cold_work_pct"]
HT_FLAG = ["q_any", "q_water", "q_oil", "c_air", "c_furnace", "salt_bath",
           "r_hot_rolled", "r_tmcp", "r_forged", "r_cold_worked", "r_cast"]
HT = HT_NUM + HT_FLAG
BOUND_STATS = {"range_min", "range_max", "min", "max", "minimum", "lower_bound", "min_spec", "min_over_test_range"}
FEATURE_SETS = {
    "comp_only": ELEMENTS + [TEMP],
    "comp_physics": ELEMENTS + [TEMP] + PHYS,
    "comp_physics_ht": ELEMENTS + [TEMP] + PHYS + HT,
}
ALLOWED_FEATURES = set(sum(FEATURE_SETS.values(), [])) | {f"miss_{e}" for e in ELEMENTS}
SECTIONS: dict[str, str] = {}
LEAK: dict[str, dict] = {}


def leak(name: str, cond: bool, n: int = 1, detail: str = "") -> None:
    """Record + enforce a leakage assertion (counts how many times it was checked)."""
    if not cond:  # explicit raise, not `assert`: `python -O` must not strip the check and record a false pass
        raise AssertionError(f"LEAKAGE ASSERTION FAILED: {name} {detail}")
    e = LEAK.setdefault(name, {"checks": 0, "status": "pass"})
    e["checks"] += n


def load_03():
    spec = importlib.util.spec_from_file_location("m03", Path(__file__).with_name("03_train_xgb.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["m03"] = mod
    spec.loader.exec_module(mod)
    return mod


def md_table(df: pd.DataFrame, floatfmt: str = "{:.1f}") -> str:
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if pd.isna(v) else floatfmt.format(v)
        return str(v)
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "|".join("---" for _ in df.columns) + "|"]
    rows += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


# ----------------------------------------------------------------------------- parsing: composition
def comp_to_float(col: pd.Series) -> pd.Series:
    """'<x' -> x/2 (half detection limit, as in v1 03); 'a-b' -> midpoint; blank -> NaN (kept missing)."""
    num = lambda ser: pd.to_numeric(ser.astype(object).where(ser.notna(), np.nan), errors="coerce").astype(float)
    s = col.astype("string").str.strip()
    below = s.str.startswith("<").fillna(False).astype(bool)
    s2 = s.str.lstrip("<")
    rng = s2.str.extract(r"^(\d*\.?\d+)\s*-\s*(\d*\.?\d+)$")
    mid = (num(rng[0]) + num(rng[1])) / 2
    val = num(s2).where(mid.isna(), mid)
    return val.where(~below, val / 2)


def add_physics(df: pd.DataFrame) -> pd.DataFrame:
    """Composition-only descriptors. Other alloying elements absent from a row count as 0 *inside the formula*,
    but only when C and Mn are both reported (otherwise NaN); the element columns themselves stay NaN."""
    z = lambda e: df[e].fillna(0.0)
    ok = df["C"].notna() & df["Mn"].notna()
    df["CE_IIW"] = (df["C"] + z("Mn") / 6 + (z("Cr") + z("Mo") + z("V")) / 5 + (z("Ni") + z("Cu")) / 15).where(ok)
    df["Ms_Andrews_C"] = (539 - 423 * df["C"] - 30.4 * z("Mn") - 17.7 * z("Ni") - 12.1 * z("Cr") - 7.5 * z("Mo")).where(ok)
    df["Cr_eq"] = (z("Cr") + z("Mo") + 1.5 * z("Si") + 0.5 * z("Nb")).where(ok)
    df["Ni_eq"] = (z("Ni") + 30 * df["C"] + 0.5 * z("Mn")).where(ok)
    return df


def family(df: pd.DataFrame) -> pd.Series:
    """Coarse steel family from composition. Diagnostics only (missingness vs family, Cr subset): never a feature."""
    z = lambda e: df[e].fillna(0.0)
    alloy = z("Cr") + z("Ni") + z("Mo") + z("V") + z("Cu") + z("W") + z("Co")
    out = pd.Series("unknown", index=df.index, dtype=object)
    out[(alloy < 1.0) & df["C"].notna()] = "carbon_Mn"
    out[alloy >= 1.0] = "low_alloy"
    out[df["Ni"].fillna(0) >= 5] = "high_Ni"
    out[df["Mn"].fillna(0) >= 8] = "high_Mn"
    out[df["Cr"].fillna(0) >= 10.5] = "high_Cr(>=10.5)"
    return out


# ----------------------------------------------------------------------------- parsing: test temperature
RT_WORDS = {"rt", "room temperature", "room temp", "room-temperature", "ambient"}


def parse_temp(v) -> tuple[float, str]:
    """-> (deg C, status) with status numeric | rt_stated | unknown | unparsed. 'RT (not stated)' is unknown."""
    if pd.isna(v):
        return np.nan, "unknown"
    s = str(v).strip().lower()
    if "not stated" in s or "not_stated" in s or "not_reported" in s or "not reported" in s:
        return np.nan, "unknown"
    if s in RT_WORDS or s.startswith("room temp"):
        return 23.0, "rt_stated"
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*(k|°c|c)?", s)
    if m:
        return float(m.group(1)) - (273.15 if m.group(2) == "k" else 0.0), "numeric"
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*[-–]\s*(-?\d+(?:\.\d+)?)\s*(k|°c|c)?", s)
    if m:
        mid = (float(m.group(1)) + float(m.group(2))) / 2
        return mid - (273.15 if m.group(3) == "k" else 0.0), "numeric"
    return np.nan, "unparsed"


# ----------------------------------------------------------------------------- parsing: heat treatment
NUM = r"\d{2,4}(?:\.\d+)?"
T_RE = re.compile(rf"(?<![\d.])({NUM})(?:\s*(-|–|to|or|/)\s*({NUM}))?(?:\s*(?:±|\+/-|\+-)\s*\d+(?:\.\d+)?)?\s*(?:°|º|˚)?\s*([CK])\b(?!\s*/\s*(?:s|sec|min|h|hr|hrs)\b)")
TIME_AFTER = re.compile(r"^[\s,/;:(\-–]*(?:for|hold(?:ing)?|held|soak(?:ed|ing)?|approx\.?)?\s*~?\s*(\d+(?:\.\d+)?)"
                        r"(?:\s*[-–]\s*(\d+(?:\.\d+)?))?\s*(h|hr|hrs|hours?|min|mins|minutes?|s|secs?|seconds?|d|days?)\b", re.I)
TIME_BEFORE = re.compile(r"(\d+(?:\.\d+)?)\s*(h|hr|hrs|hours?|min|mins|minutes?)\s*(?:at|@)\s*$", re.I)
KW = re.compile(
    r"(?P<aust>austenit\w*|solution(?:[- ]?(?:anneal\w*|treat\w*|iz\w*|is\w*))?|normali[sz]\w*|quench\w*|harden\w*|\bre-?heat\w*|\bQ\b|\bWQ\b|\bOQ\b)"
    r"|(?P<temper>\btemper(?:ed|ing)?\b|\bS?PWHT\b|post[- ]?weld\w*|\bdrawn?\b)"
    r"|(?P<age>\bag(?:e|ed|eing|ing)\b|over-?ag\w*|precipitat\w*)"
    r"|(?P<iso>salt[- ]bath|austemper\w*|isothermal\w*|bainit\w*|\bIBT\b)"
    r"|(?P<anneal>anneal\w*|stress[- ]relie\w*|homogeni\w*|soak\w*|\bheated\b|\bheld\b|\bhold\w*|intercritical|recryst\w*|recover\w*|spheroidi\w*|\bIA\b|\bHT\b)",
    re.I)
COOL_TARGET = re.compile(r"(?:cool\w*|quench\w*)[^;+]{0,30}\bto\s*(?:about\s*|~\s*)?$", re.I)
BOUNDARY = re.compile(r"[;+]|\bthen\b|\bfollowed by\b", re.I)
T_RANGE = {"aust": (700, 1450), "temper": (100, 800), "age": (100, 900), "anneal": (250, 1450), "iso": (150, 800)}
UNIT_H = {"h": 1, "hr": 1, "hrs": 1, "hour": 1, "hours": 1, "min": 1 / 60, "mins": 1 / 60, "minute": 1 / 60, "minutes": 1 / 60,
          "s": 1 / 3600, "sec": 1 / 3600, "secs": 1 / 3600, "second": 1 / 3600, "seconds": 1 / 3600, "d": 24, "day": 24, "days": 24}
FLAG_RE = {
    "q_any": r"quench|\bq\b|\bwq\b|\boq\b", "q_water": r"\bwater\b|\bwq\b|h2o", "q_oil": r"\boil\b|\boq\b",
    "c_air": r"air[- ]?cool|\bac\b|cooled in air|air quench|still air|\bair\b", "c_furnace": r"furnace[- ]?cool|\bfc\b|cooled in (?:the )?furnace",
    "salt_bath": r"salt[- ]?bath",
}
ROUTE_RE = {
    "r_hot_rolled": r"hot[- ]roll|\bhr\b|controlled[- ]roll|\btmcp\b|thermo-?mechanical|\btmp\b",
    "r_tmcp": r"\btmcp\b|thermo-?mechanical|controlled[- ]roll|\btmp\b", "r_forged": r"forg",
    "r_cold_worked": r"cold[- ](?:roll|draw|work|swag|forg|form)|\becap\b|swaging|pre-?strain|\bhpt\b",
    "r_cast": r"\bcast\b|casting|as-cast|ingot",
}
COLD_PCT = [re.compile(r"cold[- ](?:roll\w*|draw\w*|work\w*|swag\w*)[^;+,]{0,40}?(\d+(?:\.\d+)?)\s*%", re.I),
            re.compile(r"(\d+(?:\.\d+)?)\s*%\s*cold", re.I)]


def parse_ht(ht, route) -> dict:
    """Heat-treatment text -> numeric stage features. Time is converted to hours; temperatures to degC.
    Each mention is classed by the closest preceding keyword inside its ;/+ clause (else the next keyword in
    the clause, else the previous clause's class). austenitize/anneal/iso keep the FIRST mention, temper/age
    the LAST (final state); n_temper counts tempering mentions. Cooling/route features are keyword flags."""
    out = {k: np.nan for k in HT}
    if pd.isna(ht) and pd.isna(route):
        return out
    text = "" if pd.isna(ht) else str(ht)
    both = (text + " " + ("" if pd.isna(route) else str(route))).lower()
    bounds = [0] + [m.end() for m in BOUNDARY.finditer(text)] + [len(text)]
    seg_of = lambda pos: max(i for i in range(len(bounds) - 1) if bounds[i] <= pos)
    kws = [(m.start(), m.end(), m.lastgroup) for m in KW.finditer(text)]
    found: dict[str, list[tuple[float, float]]] = {c: [] for c in T_RANGE}
    prev_cls = None
    for m in T_RE.finditer(text):
        a, sep, b, unit = m.group(1), m.group(2), m.group(3), m.group(4)
        t = float(a) if (b is None or sep in ("or", "/")) else (float(a) + float(b)) / 2
        t = t - 273.15 if unit == "K" else t
        if COOL_TARGET.search(text[max(0, m.start() - 40):m.start()]):
            continue  # "furnace cool to 315 C": a cooling target, not a soak temperature
        si = seg_of(m.start())
        lo, hi = bounds[si], bounds[si + 1]
        before = [k for k in kws if lo <= k[0] and k[1] <= m.start()]
        after = [k for k in kws if m.end() <= k[0] < hi]
        cls = before[-1][2] if before else (after[0][2] if after else prev_cls)  # no keyword in clause: continue previous stage
        tm = TIME_AFTER.match(text[m.end():m.end() + 40])
        if cls is None and tm is not None:
            cls = "anneal"  # keyword-less "700 C 4 h": a timed soak, treated as a generic anneal
        prev_cls = cls
        if cls is None or not (T_RANGE[cls][0] <= t <= T_RANGE[cls][1]):
            continue
        tb = TIME_BEFORE.search(text[max(0, m.start() - 20):m.start()])
        hours = np.nan
        for mm, g in ((tm, (1, 2, 3)), (tb, None)):
            if mm is not None and np.isnan(hours):
                if g:
                    v = float(mm.group(1)) if mm.group(2) is None else (float(mm.group(1)) + float(mm.group(2))) / 2
                    hours = v * UNIT_H[mm.group(3).lower()]
                else:
                    hours = float(mm.group(1)) * UNIT_H[mm.group(2).lower()]
        found[cls].append((t, hours))
    for cls, key in (("aust", "aust"), ("anneal", "anneal"), ("iso", "iso")):
        if found[cls]:
            out[f"{key}_T"], out[f"{key}_t_h"] = found[cls][0]
    for cls in ("temper", "age"):
        if found[cls]:
            out[f"{cls}_T"], out[f"{cls}_t_h"] = found[cls][-1]
    out["n_temper"] = float(len(found["temper"]))
    if not np.isnan(out["temper_T"]) and not np.isnan(out["temper_t_h"]) and out["temper_t_h"] > 0:
        out["hjp_temper"] = (out["temper_T"] + 273.15) * (20 + math.log10(out["temper_t_h"]))
    low = text.lower()
    for k, pat in FLAG_RE.items():
        out[k] = float(bool(re.search(pat, low))) if text else np.nan
    for k, pat in ROUTE_RE.items():
        out[k] = float(bool(re.search(pat, both)))
    for pat in COLD_PCT:
        m = pat.search(both)
        if m:
            out["cold_work_pct"] = float(m.group(1))
            break
    return out


def build_state_features(states: pd.DataFrame, comp: pd.DataFrame) -> pd.DataFrame:
    """One row per state_id. Pure function of that state's own text (no cross-row statistics)."""
    c = comp.set_index("state_id").reindex(states["state_id"])
    f = pd.DataFrame({e: comp_to_float(c[e]).to_numpy() for e in ELEMENTS}, index=states["state_id"])
    f = add_physics(f)
    tp = [parse_temp(v) for v in states[TEMP].to_numpy()]
    f[TEMP] = [t[0] for t in tp]
    f["temp_status"] = [t[1] for t in tp]
    ht = pd.DataFrame([parse_ht(h, r) for h, r in zip(states["heat_treatment"], states["processing_route"])], index=f.index)
    f = pd.concat([f, ht[HT]], axis=1)
    f["family"] = family(f)
    return f


# ----------------------------------------------------------------------------- data assembly
def build_ys_table(pp_states, pp_comp, meas) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean YS table (+ features) and the anomaly log. Returns (table, anomalies)."""
    sf = build_state_features(pp_states, pp_comp)
    meas = meas[meas.value_nature == "measured_this_work"]
    uts = meas[(meas.property == "UTS") & meas.value_mpa.notna()][["state_id", "orientation", "value_mpa"]]
    uts_o = uts.groupby(["state_id", "orientation"], dropna=False).value_mpa.max().rename("uts_orient").reset_index()
    uts_s = uts.groupby("state_id").value_mpa.max().rename("uts_state").reset_index()
    y = meas[(meas.property == "YS") & meas.value_mpa.notna()].merge(pp_states, on="state_id", how="inner", suffixes=("", "_st"))
    y = y.merge(pp_comp[["state_id", "parsed_ok"]], on="state_id")
    y = y[(y.specimen_type == "base") & y.parsed_ok.astype(bool)]
    y = y.rename(columns={TEMP: "test_temperature_raw"})  # parsed numeric TEMP comes from build_state_features
    y = y.merge(uts_o, on=["state_id", "orientation"], how="left").merge(uts_s, on="state_id", how="left")
    y["ys"] = y.value_mpa.astype(float)
    y["uts_ref"] = y.uts_orient.fillna(y.uts_state)
    y["impossible"] = y.ys >= y.uts_ref
    y["extreme"] = (y.ys > 2500) | (y.ys < 50)
    y = y.merge(sf.reset_index(), on="state_id", how="left")
    y["is_aggregate"] = y.is_aggregate.astype(bool)
    cols = ["source_id", "state_id", "measurement_id", "material_designation", "ys", "unit", "test_temperature_raw", "uts_ref",
            "value_stat", "is_aggregate", "ht_status", "verbatim_snippet"]
    an = y[y.impossible | y.extreme].copy()
    an["reason"] = np.select([an.impossible & an.extreme, an.impossible], ["ys>=uts and extreme", "ys>=uts"], "extreme (<50 or >2500)")
    an["ys_lt_uts"] = an.ys < an.uts_ref
    an["action"] = np.where(an.impossible, "dropped (physically impossible); kept in 'keep_impossible' sensitivity",
                            "kept in main; dropped in 'no_extreme' sensitivity")
    return y.reset_index(drop=True), an[cols + ["reason", "ys_lt_uts", "action"]].sort_values(["reason", "ys"])


def make_cohorts(y: pd.DataFrame, variant: str = "main") -> dict[str, pd.DataFrame]:
    d = y.copy()
    if variant in ("main", "no_extreme", "point_values_only"):
        d = d[~d.impossible]
    if variant == "no_extreme":
        d = d[~d.extreme]
    if variant == "point_values_only":
        d = d[~d.value_stat.isin(BOUND_STATS)]
    d = d[d.ht_status == "explicit"]
    strict = d[~d.is_aggregate]
    agg = d[d.is_aggregate & ~d.state_id.isin(strict.state_id)]
    first = agg.groupby("state_id", sort=False).first()
    first["ys"] = agg.groupby("state_id", sort=False).ys.mean()
    first = first.reset_index()
    broad = pd.concat([strict, first[strict.columns]], ignore_index=True)
    leak("strict_subset_of_broad", set(strict.measurement_id) <= set(broad.measurement_id))
    leak("broad_agg_rows_unique_per_state", first.state_id.is_unique)
    leak("broad_agg_states_disjoint_from_strict", set(first.state_id).isdisjoint(strict.state_id))
    return {"strict_base": strict.reset_index(drop=True), "broad_base": broad.reset_index(drop=True)}


def build_aux(sb: pd.DataFrame) -> pd.DataFrame:
    """steelbench EMK_spec rows mapped onto the steel_pp feature schema (RT spec values; unknown fields NaN)."""
    s = sb[(sb.source == "EMK_spec") & sb.yield_strength.notna()].copy()
    f = pd.DataFrame(np.nan, index=s.index, columns=ELEMENTS + [TEMP] + PHYS + HT)
    for e in ["C", "Mn", "Cr", "Mo", "Ni", "Si", "V", "Cu", "Al"]:
        f[e] = s[e]
    f[TEMP] = 23.0
    f = add_physics(f)
    f["aust_T"], f["temper_T"] = s.austenitize_T, s.temper_T
    q = s.quench_medium
    f["q_water"], f["q_oil"], f["c_air"] = (q == "water").astype(float), (q == "oil").astype(float), (q == "air").astype(float)
    f["q_any"] = q.isin(["water", "oil"]).astype(float)
    f.loc[q.isna(), ["q_water", "q_oil", "c_air", "q_any"]] = np.nan
    f["ys"] = s.yield_strength
    # Grade-level ids, NOT paper ids: SteelBench rows carry no source paper, so "steelbench:<grade>" being
    # disjoint from steel_pp source_ids cannot rule out that both draw on the same underlying papers.
    f["source_id"] = "steelbench:" + s.grade_id.astype(str)
    return f.reset_index(drop=True)


# ----------------------------------------------------------------------------- model + validation machinery
def _fit_predict(Xtr, ytr, Xtes, seed, params, w=None):
    m = xgb.XGBRegressor(**{**params, "n_jobs": 1}, random_state=seed)
    m.fit(Xtr, ytr, sample_weight=w)
    return [m.predict(X) for X in Xtes]


def paper_overlap(y, g, seed=0) -> float:
    """Share of held-out rows whose paper also appears in the training rows of a plain random row split."""
    shared = n = 0
    for tr, te in KFold(N_SPLITS, shuffle=True, random_state=seed).split(y):
        shared += np.isin(g[te], g[tr]).sum()
        n += len(te)
    return shared / n


def grouped_cv(X, y, g, params, aux=None, seeds=SEEDS, leaky_rows=False) -> np.ndarray:
    """Out-of-fold predictions (n_seeds, n_rows). `aux=(Xa, ya, ga)` is appended to TRAINING folds only.
    `leaky_rows=True` is the deliberately WRONG random row split, used only as a contrast (never a result)."""
    tasks, meta = [], []
    for si, s in enumerate(seeds):
        splits = KFold(N_SPLITS, shuffle=True, random_state=s).split(X) if leaky_rows \
            else GroupKFold(N_SPLITS, shuffle=True, random_state=s).split(X, y, g)
        for tr, te in splits:
            if not leaky_rows:
                leak("paper_disjoint_train_test", set(g[tr]).isdisjoint(g[te]), detail=f"seed {s}")
            Xtr, ytr = X[tr], y[tr]
            if aux is not None:
                Xa, ya, ga = aux
                # grade-level aux ids vs paper ids: only says no aux ID string equals a test source_id
                leak("aux_grade_ids_disjoint_from_test_source_ids", set(ga).isdisjoint(g[te]))
                Xtr, ytr = np.vstack([Xtr, Xa]), np.concatenate([ytr, ya])
            tasks.append(delayed(_fit_predict)(Xtr, ytr, [X[te]], s, params))
            meta.append((si, te))
    P = np.full((len(seeds), len(y)), np.nan)
    for (si, te), res in zip(meta, Parallel(n_jobs=N_JOBS)(tasks)):
        P[si, te] = res[0]
    leak("every_row_predicted_once_per_seed", not np.isnan(P).any(), n=len(seeds))
    return P


def mean_baseline(y, g, seeds=SEEDS) -> np.ndarray:
    P = np.full((len(seeds), len(y)), np.nan)
    for si, s in enumerate(seeds):
        for tr, te in GroupKFold(N_SPLITS, shuffle=True, random_state=s).split(y, y, g):
            P[si, te] = y[tr].mean()
    return P


def score(y, P, g) -> tuple[dict, pd.Series]:
    """Seed-averaged row MAE/RMSE/R2 and macro per-paper MAE; also the per-paper MAE (seed mean)."""
    err = P - y
    ss_tot = ((y - y.mean()) ** 2).sum()
    codes, uniq = pd.factorize(g)
    cnt = np.bincount(codes)
    per_paper = np.vstack([np.bincount(codes, weights=np.abs(e)) / cnt for e in err])
    mae_s = np.abs(err).mean(1)
    out = {"n_rows": len(y), "n_papers": len(uniq), "MAE": mae_s.mean(), "MAE_sd_seeds": mae_s.std(ddof=1) if len(mae_s) > 1 else 0.0,
           "RMSE": np.sqrt((err ** 2).mean(1)).mean(), "R2": (1 - (err ** 2).sum(1) / ss_tot).mean(),
           "macro_paper_MAE": per_paper.mean()}
    return out, pd.Series(per_paper.mean(0), index=uniq)


def safe_wilcoxon(a: pd.Series, b: pd.Series) -> float:
    d = (a - b.reindex(a.index)).to_numpy()
    return float(wilcoxon(d).pvalue) if np.any(d != 0) else float("nan")


def conformal_oof(X, y, g, params, seeds=SEEDS):
    """Split-conformal 90% intervals with PAPER-LEVEL splits: each outer training set is split by paper into
    proper-train (80%) / calibration (20%); the held-out fold never touches either."""
    tasks, meta = [], []
    for si, s in enumerate(seeds):
        for k, (tr, te) in enumerate(GroupKFold(N_SPLITS, shuffle=True, random_state=s).split(X, y, g)):
            papers = np.array(sorted(set(g[tr])))
            rng = np.random.default_rng(10_000 + 100 * s + k)
            rng.shuffle(papers)
            n_cal = max(1, int(round(CAL_FRAC * len(papers))))
            cal_p, prop_p = set(papers[:n_cal]), set(papers[n_cal:])
            leak("conformal_cal_proper_test_papers_disjoint",
                 cal_p.isdisjoint(prop_p) and cal_p.isdisjoint(g[te]) and prop_p.isdisjoint(g[te]))
            cal = tr[np.isin(g[tr], list(cal_p))]
            prop = tr[np.isin(g[tr], list(prop_p))]
            tasks.append(delayed(_fit_predict)(X[prop], y[prop], [X[cal], X[te]], s, params))
            meta.append((si, cal, te))
    P, LO, HI = (np.full((len(seeds), len(y)), np.nan) for _ in range(3))
    for (si, cal, te), (p_cal, p_te) in zip(meta, Parallel(n_jobs=N_JOBS)(tasks)):
        scores = np.abs(y[cal] - p_cal)
        level = min(1.0, math.ceil((len(scores) + 1) * (1 - ALPHA)) / len(scores))
        q = np.quantile(scores, level, method="higher")
        P[si, te], LO[si, te], HI[si, te] = p_te, p_te - q, p_te + q
    return P, LO, HI


# ----------------------------------------------------------------------------- reporting helpers
def missingness_report(cohort: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for e in ELEMENTS:
        m = cohort[e].isna().astype(float)
        row = {"element": e, "missing_rate": m.mean()}
        for key in ("source_id", "family"):
            gm = m.groupby(cohort[key]).transform("mean")
            tot = ((m - m.mean()) ** 2).sum()
            row[f"eta2_vs_{key}"] = 1 - ((m - gm) ** 2).sum() / tot if tot > 0 else np.nan
        pm = m.groupby(cohort["source_id"]).mean()
        row["papers_all_or_none"] = ((pm == 0) | (pm == 1)).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    m03 = load_03()
    params = {**m03.XGB_PARAMS}
    print(f"seeds {SEEDS}, {N_SPLITS}-fold GroupKFold by source_id, params {m03.XGB_PARAMS}, joblib workers {N_JOBS}")

    # ------------------------------------------------------------------ load + audited table
    states = pd.read_csv(PP / "states.csv", low_memory=False)
    comp = pd.read_csv(PP / "composition_norm.csv", low_memory=False)
    meas = pd.read_csv(PP / "measurements.csv", low_memory=False)
    sb = pd.read_csv(SB_CSV, low_memory=False)
    leak("state_to_single_paper", states.groupby("state_id").source_id.nunique().max() == 1)

    y_all, anomalies = build_ys_table(states, comp, meas)
    # row-wise determinism: features of a random subset of states must equal the same rows of the full build
    sub = states.sample(400, random_state=0)
    full_sf = build_state_features(states, comp)
    sub_sf = build_state_features(sub, comp)
    pd.testing.assert_frame_equal(full_sf.loc[sub_sf.index], sub_sf, check_exact=False, rtol=1e-12)
    leak("features_are_rowwise_pure_functions", True, n=len(sub))
    allowed = ALLOWED_FEATURES
    for name, cols in FEATURE_SETS.items():
        leak(f"feature_set_{name}_only_allowed_columns", set(cols) <= allowed)
        leak(f"feature_set_{name}_no_target_or_uts_columns", not any(re.search(r"yield|uts|value|tensile|source|state", c, re.I) for c in cols))
    anomalies.to_csv(OUT / "anomalies.csv", index=False)
    y_all.drop(columns=["verbatim_snippet", "notes", "source_location"], errors="ignore").to_csv(OUT / "ys_table_features.csv", index=False)

    print(f"\nYS base-metal measured parsed_ok rows: {len(y_all)}; papers {y_all.source_id.nunique()}; "
          f"states {y_all.state_id.nunique()}")
    print(f"\n=== ANOMALY AUDIT ({len(anomalies)} rows) ===")
    pd.set_option("display.width", 260, "display.max_colwidth", 70, "display.max_columns", 30)
    print(anomalies[["source_id", "state_id", "ys", "test_temperature_raw", "uts_ref", "ys_lt_uts", "reason", "verbatim_snippet"]].to_string(index=False))
    print(f"\nvalue_mpa units converted from GPa: {(y_all.value_mpa_rule != 'as_printed').sum()} rows")

    # ------------------------------------------------------------------ parse coverage + temp status
    cohorts = make_cohorts(y_all)
    counts = pd.DataFrame([{"cohort": k, "rows": len(v), "states": v.state_id.nunique(), "papers": v.source_id.nunique(),
                            "explicit_T_rows": int(v.temp_status.isin(["numeric", "rt_stated"]).sum()),
                            "rows_with_any_HT_temperature": int(v[["aust_T", "temper_T", "anneal_T", "age_T", "iso_T"]].notna().any(axis=1).sum()),
                            "rows_with_temper_T_and_t": int(v.hjp_temper.notna().sum()), "YS_median": v.ys.median()}
                           for k, v in cohorts.items()])
    counts.to_csv(OUT / "cohort_counts.csv", index=False)
    print("\n=== COHORTS ===\n" + counts.to_string(index=False))
    cov = pd.DataFrame({c: {k: v[c].notna().mean() for k, v in cohorts.items()} for c in ELEMENTS + [TEMP] + PHYS + HT_NUM}).T
    cov.to_csv(OUT / "feature_coverage.csv")
    strict = cohorts["strict_base"]
    print("\ntemp_status (strict):", strict.temp_status.value_counts().to_dict(), "| (broad):", cohorts["broad_base"].temp_status.value_counts().to_dict())
    print("value_stat (strict):", strict.value_stat.value_counts().to_dict())
    nohT = strict[strict[["aust_T", "temper_T", "anneal_T", "age_T", "iso_T"]].isna().all(axis=1)]
    nohT[["source_id", "state_id", "heat_treatment"]].drop_duplicates("state_id").head(40).to_csv(OUT / "ht_unparsed_sample.csv", index=False)
    print(f"strict rows with NO parsed HT temperature: {len(nohT)} / {len(strict)} (sample in ht_unparsed_sample.csv)")

    # ------------------------------------------------------------------ missingness
    miss = missingness_report(cohorts["broad_base"])
    miss.to_csv(OUT / "missingness.csv", index=False)
    print("\n=== MISSINGNESS (broad_base) ===\n" + miss.round(3).to_string(index=False))

    # ------------------------------------------------------------------ ablations
    aux = build_aux(sb)
    leak("aux_is_steelbench_only", aux.source_id.str.startswith("steelbench:").all(), n=len(aux))
    # ID-string disjointness only (grade ids vs paper ids); see build_aux. Underlying paper overlap is unknown.
    # Aux never helped and is not in the winner.
    leak("aux_grade_ids_disjoint_from_steel_pp_source_ids", set(aux.source_id).isdisjoint(set(y_all.source_id)))
    metrics, per_paper_tab, oof_parts = [], {}, []
    for cname, df in cohorts.items():
        y, g = df.ys.to_numpy(float), df.source_id.to_numpy()
        expl = df.temp_status.isin(["numeric", "rt_stated"]).to_numpy()
        experiments = {"mean_baseline": None, "comp_only": FEATURE_SETS["comp_only"], "comp_physics": FEATURE_SETS["comp_physics"],
                       "comp_physics_ht": FEATURE_SETS["comp_physics_ht"], "comp_physics_ht+steelbench_aux": FEATURE_SETS["comp_physics_ht"],
                       "missingness_only(diagnostic)": [f"miss_{e}" for e in ELEMENTS],
                       "LEAKY_random_rows(contrast_only)": FEATURE_SETS["comp_physics_ht"]}
        print(f"  {cname}: a random row split would put {paper_overlap(y, g):.1%} of test rows in a paper already in training")
        for mname, cols in experiments.items():
            t1 = time.perf_counter()
            if mname == "mean_baseline":
                P = mean_baseline(y, g)
            elif mname.startswith("LEAKY"):
                P = grouped_cv(df[cols].to_numpy(float), y, g, params, leaky_rows=True)
            elif mname.startswith("missingness"):
                X = np.column_stack([df[e].isna().to_numpy(float) for e in ELEMENTS])
                P = grouped_cv(X, y, g, params)
            else:
                X = df[cols].to_numpy(float)
                a = None
                if "aux" in mname:
                    a = (aux[cols].to_numpy(float), aux.ys.to_numpy(float), aux.source_id.to_numpy())
                P = grouped_cv(X, y, g, params, aux=a)
            for subset, mask in (("all_rows", np.ones(len(y), bool)), ("explicit_T_only", expl)):
                sc, pp = score(y[mask], P[:, mask], g[mask])
                metrics.append({"cohort": cname, "model": mname, "subset": subset, **sc})
                if subset == "all_rows":
                    per_paper_tab[(cname, mname)] = pp
            oof_parts.append(df[["measurement_id", "source_id", "state_id", "ys"]].assign(cohort=cname, model=mname, pred=P.mean(0)))
            print(f"  {cname:11s} {mname:32s} MAE {metrics[-2]['MAE']:6.1f}  macro {metrics[-2]['macro_paper_MAE']:6.1f}  ({time.perf_counter()-t1:4.0f}s)")
    met = pd.DataFrame(metrics)
    met.to_csv(OUT / "ablation_metrics.csv", index=False)
    pd.concat(oof_parts).to_csv(OUT / "ablation_oof.csv", index=False)
    tests = []
    for cname in cohorts:
        for a, b in (("comp_physics", "comp_only"), ("comp_physics_ht", "comp_physics"), ("comp_physics_ht", "comp_only"),
                     ("comp_physics_ht+steelbench_aux", "comp_physics_ht")):
            pa, pb = per_paper_tab[(cname, a)], per_paper_tab[(cname, b)]
            tests.append({"cohort": cname, "comparison": f"{a} vs {b}", "papers": len(pa), "dMacroMAE": pa.mean() - pb.mean(),
                          "papers_improved": int((pa < pb).sum()), "wilcoxon_p": safe_wilcoxon(pa, pb)})
    tests = pd.DataFrame(tests)
    tests.to_csv(OUT / "ablation_paired_tests.csv", index=False)
    print("\n=== PAIRED TESTS (per-paper MAE) ===\n" + tests.round(4).to_string(index=False))

    # ------------------------------------------------------------------ anomaly sensitivity
    sens = []
    for variant in ("main", "no_extreme", "keep_impossible", "point_values_only"):
        for cname, df in make_cohorts(y_all, variant).items():
            P = grouped_cv(df[FEATURE_SETS["comp_physics_ht"]].to_numpy(float), df.ys.to_numpy(float), df.source_id.to_numpy(), params)
            sc, _ = score(df.ys.to_numpy(float), P, df.source_id.to_numpy())
            sens.append({"variant": variant, "cohort": cname, **sc})
    sens = pd.DataFrame(sens)
    sens.to_csv(OUT / "sensitivity_anomalies.csv", index=False)
    print("\n=== ANOMALY SENSITIVITY (comp_physics_ht) ===\n" + sens.round(2).to_string(index=False))

    # ------------------------------------------------------------------ conformal
    conf = []
    for cname, df in cohorts.items():
        y, g = df.ys.to_numpy(float), df.source_id.to_numpy()
        P, LO, HI = conformal_oof(df[FEATURE_SETS["comp_physics_ht"]].to_numpy(float), y, g, params)
        leak("conformal_every_row_has_interval", not (np.isnan(LO).any() or np.isnan(HI).any()), n=len(SEEDS))
        expl = df.temp_status.isin(["numeric", "rt_stated"]).to_numpy()
        rt = (df[TEMP].to_numpy(float) <= 30)
        for subset, mask in (("all_rows", np.ones(len(y), bool)), ("explicit_T_only", expl), ("RT_rows(<=30C)", rt),
                             ("elevated_T_rows(>30C)", (df[TEMP].to_numpy(float) > 30))):
            if mask.sum() < 20:
                continue
            cov = ((y[mask] >= LO[:, mask]) & (y[mask] <= HI[:, mask]))
            codes, _ = pd.factorize(g[mask])
            per_paper_cov = np.vstack([np.bincount(codes, weights=c.astype(float)) / np.bincount(codes) for c in cov]).mean(0)
            conf.append({"cohort": cname, "subset": subset, "n_rows": int(mask.sum()), "target": 1 - ALPHA, "coverage": cov.mean(),
                         "coverage_sd_seeds": cov.mean(1).std(ddof=1), "macro_paper_coverage": per_paper_cov.mean(),
                         "median_width_MPa": float(np.mean([np.median((HI - LO)[s, mask]) for s in range(len(SEEDS))])),
                         "MAE": np.abs(P - y)[:, mask].mean()})
    conf = pd.DataFrame(conf)
    conf.to_csv(OUT / "conformal.csv", index=False)
    print("\n=== CONFORMAL 90% ===\n" + conf.round(3).to_string(index=False))

    # ------------------------------------------------------------------ NETL transfer
    rows, elements = m03.load_rows()
    rows = rows.reset_index(drop=True)
    heats = rows[m03.GROUP].to_numpy()
    sens_heats = m03.SENSITIVITY_HEATS
    netl = pd.DataFrame({e: rows[e].to_numpy(float) for e in ELEMENTS})
    netl[TEMP] = rows[m03.TEMP].to_numpy(float)
    netl = add_physics(netl)
    for c in HT:
        netl[c] = np.nan
    yn = rows[m03.TARGET].to_numpy(float)
    # leakage: no NETL heat id may appear as a whole token in steel_pp text (dash/space-insensitive, word-bounded:
    # an alphanumeric-stripped substring match falsely hit "TAF" inside "hea(t af)fected")
    def id_regex(a: str) -> re.Pattern:
        toks = re.findall(r"[A-Za-z]+|\d+", a)
        return re.compile(r"(?<![a-z0-9])" + r"[-\s_]?".join(re.escape(t.lower()) for t in toks) + r"(?![a-z0-9])")
    ids = sorted({a.split("-")[0] if a.upper().startswith("HR") else a for a in set(heats)})
    sources = pd.read_csv(PP / "sources.csv")
    pool = [str(s).lower() for s in pd.concat([states.material_designation, states.steel_class]).dropna()] + [t.lower() for t in sources.title]
    hits = {i: sum(bool(id_regex(i).search(p)) for p in pool) for i in ids}
    print(f"NETL heat ids checked ({len(ids)}): {ids}")
    leak("no_netl_heat_id_in_steel_pp_text", not any(hits.values()), n=len(ids), detail=str({k: v for k, v in hits.items() if v}))
    t92 = states[(states.specimen_type == "base") & (states.steel_class.astype(str) + " " + states.material_designation.astype(str)).str.contains(
        r"(?<![\d.])(?:[TP]9[12]|9\s?%?\s?Cr)(?![\w])", regex=True, case=False, na=False)]
    print(f"\nNETL id overlap hits: {sum(hits.values())}; related 9Cr/T92/P92 states in steel_pp (any specimen): {len(t92)} from {t92.source_id.nunique()} papers")

    # v1 baselines recomputed with 03's own code path
    base = {}
    for label, keep in (("all_32", np.ones(len(rows), bool)), ("clean_29", ~np.isin(heats, sens_heats))):
        sub = rows[keep].reset_index(drop=True)
        cols = m03.tabular_columns(sub, elements)
        pred, _ = m03.loho_cv(sub, cols)
        base[label] = pd.DataFrame({"heat": sub[m03.GROUP], "y": sub[m03.TARGET], "pred": pred, "T": sub[m03.TEMP]})
        mm = m03.metrics(base[label].y, base[label].pred)
        print(f"v1 NETL-only baseline {label}: MAE {mm['MAE_MPa']:.3f} RMSE {mm['RMSE_MPa']:.2f} R2 {mm['R2']:.3f}")
    leak("v1_baseline_all32_reproduced_62.075", abs(np.abs(base["all_32"].y - base["all_32"].pred).mean() - 62.0752) < 0.01)
    leak("v1_baseline_clean29_reproduced_35.664", abs(np.abs(base["clean_29"].y - base["clean_29"].pred).mean() - 35.6644) < 0.01)

    fs = FEATURE_SETS["comp_physics"]
    pp_sets = {}
    for cname, df in cohorts.items():
        cr = df["Cr"].to_numpy(float)
        pp_sets[f"{cname}|all_base"] = df
        pp_sets[f"{cname}|Cr7-13"] = df[(cr >= 7) & (cr <= 13)]
    zs_rows, zs_pred = [], {}
    for key, df in pp_sets.items():
        out = Parallel(n_jobs=N_JOBS)(delayed(_fit_predict)(df[fs].to_numpy(float), df.ys.to_numpy(float), [netl[fs].to_numpy(float)], s, params) for s in SEEDS)
        zs_pred[key] = np.vstack([r[0] for r in out]).mean(0)
        for label, keep in (("all_32", np.ones(len(rows), bool)), ("clean_29", ~np.isin(heats, sens_heats))):
            for tsub, tmask in (("all_T", np.ones(len(rows), bool)), ("RT_only(<=30C)", rows[m03.TEMP].to_numpy(float) <= 30)):
                msk = keep & tmask
                err = zs_pred[key][msk] - yn[msk]
                ph = pd.Series(np.abs(err)).groupby(heats[msk]).mean()
                zs_rows.append({"train_set": key, "n_train_rows": len(df), "n_train_papers": df.source_id.nunique(), "netl_set": label, "temps": tsub,
                                "n_rows": int(msk.sum()), "MAE": np.abs(err).mean(), "RMSE": float(np.sqrt((err ** 2).mean())),
                                "R2": 1 - (err ** 2).sum() / ((yn[msk] - yn[msk].mean()) ** 2).sum(), "macro_heat_MAE": ph.mean()})
    zs = pd.DataFrame(zs_rows)
    zs.to_csv(OUT / "netl_zero_shot.csv", index=False)
    print("\n=== NETL ZERO-SHOT (features: comp_physics) ===\n" + zs.round(2).to_string(index=False))

    def netl_loho(keep, pp=None, w_netl=1.0, cols=fs):
        """Leave-one-heat-out over the NETL rows in `keep`; `pp` (DataFrame) is added to every training fold."""
        idx = np.where(keep)[0]
        Xn, yv, gv = netl[cols].to_numpy(float)[idx], yn[idx], heats[idx]
        Xp = pp[cols].to_numpy(float) if pp is not None else np.empty((0, len(cols)))
        yp = pp.ys.to_numpy(float) if pp is not None else np.empty(0)
        tasks, meta = [], []
        for si, s in enumerate(SEEDS):
            for h in np.unique(gv):
                te, tr = np.where(gv == h)[0], np.where(gv != h)[0]
                leak("netl_heldout_heat_not_in_training", h not in set(gv[tr]))
                if pp is not None:
                    leak("netl_joint_pp_rows_never_in_test", len(te) == (gv == h).sum() and set(gv[te]) == {h})
                Xtr, ytr = np.vstack([Xp, Xn[tr]]), np.concatenate([yp, yv[tr]])
                w = np.concatenate([np.ones(len(yp)), np.full(len(tr), w_netl)])
                tasks.append(delayed(_fit_predict)(Xtr, ytr, [Xn[te]], s, params, w))
                meta.append((si, te))
        P = np.full((len(SEEDS), len(idx)), np.nan)
        for (si, te), r in zip(meta, Parallel(n_jobs=N_JOBS)(tasks)):
            P[si, te] = r[0]
        leak("netl_every_row_predicted_once_per_seed", not np.isnan(P).any(), n=len(SEEDS))
        return pd.DataFrame({"heat": gv, "y": yv, "pred": P.mean(0), "T": rows[m03.TEMP].to_numpy(float)[idx]})

    # NETL-only controls: v1's own feature selection differs from ours (it keeps Fe/O/... columns, no physics), so a
    # "comp_only" control (same 17 elements + T, no physics) separates the effect of the physics descriptors
    variants = {"netl_only_comp_only(no physics)": (None, 1.0, FEATURE_SETS["comp_only"]),
                "netl_only_same_features": (None, 1.0, fs)}
    for pk in ("broad_base|all_base", "broad_base|Cr7-13"):
        for w in (1.0, 5.0):
            variants[f"joint[{pk}]_wNETL={w:g}"] = (pp_sets[pk], w, fs)
    res = {}
    for label, keep in (("all_32", np.ones(len(rows), bool)), ("clean_29", ~np.isin(heats, sens_heats))):
        for vname, (pp, w, cols) in variants.items():
            res[(label, vname)] = netl_loho(keep, pp, w, cols)
        res[(label, "v1_baseline(03 features, NETL-only)")] = base[label]
    summ, ph_tab, wil = [], [], []
    for (label, vname), d in res.items():
        err = d.pred - d.y
        ph = err.abs().groupby(d.heat).mean()
        summ.append({"netl_set": label, "model": vname, "n_heats": ph.size, "MAE": err.abs().mean(), "RMSE": float(np.sqrt((err ** 2).mean())),
                     "R2": 1 - (err ** 2).sum() / ((d.y - d.y.mean()) ** 2).sum(), "macro_heat_MAE": ph.mean()})
        ph_tab.append(ph.rename(f"{label}|{vname}"))
    for label in ("all_32", "clean_29"):
        ref = {k[1]: v for k, v in res.items() if k[0] == label}
        b1 = ref["v1_baseline(03 features, NETL-only)"]
        b1h = (b1.pred - b1.y).abs().groupby(b1.heat).mean()
        b2 = ref["netl_only_same_features"]
        b2h = (b2.pred - b2.y).abs().groupby(b2.heat).mean()
        for vname in variants:
            d = ref[vname]
            jh = (d.pred - d.y).abs().groupby(d.heat).mean()
            comps = [("v1_baseline", b1h)]
            if vname.startswith("joint"):
                comps.append(("netl_only_same_features", b2h))
            for bname, bh in comps:
                diff = jh - bh.reindex(jh.index)
                wil.append({"netl_set": label, "model": vname, "vs": bname, "heats": len(jh), "heats_improved": int((diff < 0).sum()),
                            "median_dMAE_per_heat": diff.median(), "mean_dMAE": diff.mean(), "wilcoxon_p": safe_wilcoxon(jh, bh)})
    summ, wil = pd.DataFrame(summ), pd.DataFrame(wil)
    pd.concat(ph_tab, axis=1).to_csv(OUT / "netl_per_heat_mae.csv")
    summ.to_csv(OUT / "netl_joint_summary.csv", index=False)
    wil.to_csv(OUT / "netl_joint_wilcoxon.csv", index=False)
    print("\n=== NETL LOHO: baselines vs joint ===\n" + summ.round(2).to_string(index=False))
    print("\n=== per-heat Wilcoxon ===\n" + wil.round(3).to_string(index=False))

    # ------------------------------------------------------------------ persist + report
    (OUT / "feature_sets.json").write_text(json.dumps({**FEATURE_SETS, "ht_extra": HT}, indent=1))
    (OUT / "leakage_assertions.json").write_text(json.dumps(LEAK, indent=1))
    write_report(counts, anomalies, miss, met, tests, sens, conf, zs, summ, wil, cohorts, t92, hits)
    total = sum(v["checks"] for v in LEAK.values())
    print(f"\nALL LEAKAGE ASSERTIONS PASSED: {len(LEAK)} kinds, {total} checks. Total {time.perf_counter()-t0:.0f}s")
    return 0


def headline(met, tests, conf, zs, summ, wil) -> list[str]:
    """Key results, every number read from the result tables (nothing typed by hand)."""
    a = met[met.subset == "all_rows"].set_index(["cohort", "model"])
    t = tests.set_index(["cohort", "comparison"])
    out = ["## Headline results (computed from the tables below)\n"]
    for c in ("strict_base", "broad_base"):
        r = lambda m, col: a.loc[(c, m), col]
        d = lambda cmp, col: t.loc[(c, cmp), col]
        cf = conf[(conf.cohort == c) & (conf.subset == "all_rows")].iloc[0]
        out += [f"- **{c}** ({r('comp_only', 'n_rows'):.0f} rows, {r('comp_only', 'n_papers'):.0f} papers), macro per-paper MAE in MPa: "
                f"predict-mean {r('mean_baseline', 'macro_paper_MAE'):.0f} -> composition + T {r('comp_only', 'macro_paper_MAE'):.0f} -> "
                f"+ physics {r('comp_physics', 'macro_paper_MAE'):.0f} -> + heat treatment {r('comp_physics_ht', 'macro_paper_MAE'):.0f} "
                f"(row MAE {r('comp_physics_ht', 'MAE'):.0f}, R2 {r('comp_physics_ht', 'R2'):.2f}).",
                f"  - Heat-treatment features vs composition-only: {d('comp_physics_ht vs comp_only', 'dMacroMAE'):+.1f} MPa "
                f"(Wilcoxon p = {d('comp_physics_ht vs comp_only', 'wilcoxon_p'):.4f}); physics descriptors alone {d('comp_physics vs comp_only', 'dMacroMAE'):+.1f} MPa "
                f"(p = {d('comp_physics vs comp_only', 'wilcoxon_p'):.3f}).",
                f"  - steelbench aux in training folds: {d('comp_physics_ht+steelbench_aux vs comp_physics_ht', 'dMacroMAE'):+.1f} MPa "
                f"(p = {d('comp_physics_ht+steelbench_aux vs comp_physics_ht', 'wilcoxon_p'):.2f}).",
                f"  - Missingness-only diagnostic MAE {r('missingness_only(diagnostic)', 'MAE'):.0f} vs predict-mean {r('mean_baseline', 'MAE'):.0f}: "
                "missing-element patterns do not carry a cross-paper shortcut.",
                f"  - Leaky random row split (contrast only, not a result): MAE {r('LEAKY_random_rows(contrast_only)', 'MAE'):.0f} vs {r('comp_physics_ht', 'MAE'):.0f} with paper grouping.",
                f"  - Conformal 90%: coverage {cf.coverage:.3f} (macro per-paper {cf.macro_paper_coverage:.3f}), median interval width {cf.median_width_MPa:.0f} MPa."]
    for label in ("all_32", "clean_29"):
        z = zs[(zs.netl_set == label) & (zs.temps == "all_T")]
        s = summ[summ.netl_set == label].set_index("model")
        v1 = s.loc["v1_baseline(03 features, NETL-only)", "MAE"]
        out.append(f"- **NETL {label}, zero-shot** (trained on steel_pp only, predicting NETL blind): MAE {z.MAE.min():.0f}-{z.MAE.max():.0f} MPa over the four steel_pp training sets "
                   f"(best R2 {z.R2.max():.2f}), versus {v1:.1f} MPa for v1's NETL-only leave-one-heat-out baseline.")
        out.append(f"- **NETL {label}, leave-one-heat-out** (MAE in MPa; v1 baseline {v1:.1f}; Wilcoxon on per-heat MAE vs that baseline):")
        for r_ in wil[(wil.netl_set == label) & (wil.vs == "v1_baseline")].itertuples():
            out.append(f"  - {r_.model}: MAE {s.loc[r_.model, 'MAE']:.1f}; {r_.heats_improved}/{r_.heats} heats improved, "
                       f"mean per-heat dMAE {r_.mean_dMAE:+.1f}, p = {r_.wilcoxon_p:.3f}")
    return [*out, ""]


def write_report(counts, anomalies, miss, met, tests, sens, conf, zs, summ, wil, cohorts, t92, hits) -> None:
    L = ["# v2 Milestone 1: leakage-controlled tabular + heat-treatment benchmark (steel_pp_v1)\n",
         "Generated by `src/06_v2_tabular_benchmark.py` (WSL). Validation: GroupKFold(10, shuffle) grouped by `source_id` (paper), "
         f"seeds {SEEDS} (different paper partitions per seed), v1's fixed XGBoost hyper-parameters. "
         "Row MAE is pooled over rows; macro per-paper MAE gives each paper equal weight. Details and CSVs: `models/v2/` (WSL).\n",
         *headline(met, tests, conf, zs, summ, wil),
         "## 1. Cohorts (YS, `measured_this_work`, `parsed_ok`, base metal)\n",
         "`specimen_type == \"base\"` is the real label (the brief's `base_metal` does not exist). `strict_base`: non-aggregate + `ht_status == explicit`. "
         "`broad_base`: strict + printed means collapsed to one row per state, only for states without strict replicates (so means never double count). "
         "11 rows with YS >= UTS (same state+orientation) are dropped as physically impossible and logged in `anomalies.csv`.\n",
         md_table(counts.drop(columns=["YS_median"])), "",
         "## 2. Anomaly audit\n",
         f"{len(anomalies)} rows flagged: {int(anomalies.reason.str.contains('uts').sum())} with YS >= UTS (dropped; e.g. W2900202178 lists 732 as YS against a UTS of 385, "
         f"likely swapped columns) and {int((anomalies.reason == 'extreme (<50 or >2500)').sum())} extreme but physically consistent (kept in the main run). "
         "The four YS < 50 MPa rows (W3208460407, DOI 10.3390/met11111721) are Gleeble hot-tensile tests on as-cast Nb-microalloyed billets (750-1300 C), "
         "but their parsed states carry no test temperature, so a model cannot learn them. The two > 2500 MPa rows (W3209899711, DOI 10.3390/met11111684) are the ends of a "
         "printed range for aged high-carbon cold-drawn cord wire (YS < UTS 2680), genuinely ultra-high-strength. The sensitivity table shows the effect of removing them.\n",
         md_table(anomalies[["source_id", "ys", "test_temperature_raw", "uts_ref", "ys_lt_uts", "reason"]].assign(
             ys=lambda d: d.ys.round(1), uts_ref=lambda d: d.uts_ref.round(1)), "{:.1f}"), "",
         "## 3. Missingness (broad_base)\n",
         "Composition stays NaN (XGBoost native missing handling; no imputer, no zero fill). `eta2` = share of the missing-indicator variance explained by "
         "paper / coarse composition family; `papers_all_or_none` = share of papers where the element is entirely reported or entirely absent.\n",
         md_table(miss.round(3), "{:.3f}"), "",
         "## 4. Ablations (out-of-fold, all rows)\n"]
    for c in ("strict_base", "broad_base"):
        d = met[(met.cohort == c) & (met.subset == "all_rows")][["model", "n_rows", "n_papers", "MAE", "MAE_sd_seeds", "RMSE", "R2", "macro_paper_MAE"]]
        e = met[(met.cohort == c) & (met.subset == "explicit_T_only")][["model", "n_rows", "MAE", "macro_paper_MAE"]].rename(
            columns={"n_rows": "n_expl", "MAE": "MAE_explicitT", "macro_paper_MAE": "macro_explicitT"})
        L += [f"### {c}\n", md_table(d.merge(e, on="model"), "{:.2f}"), ""]
    L += ["Paired per-paper tests (Wilcoxon on per-paper MAE):\n", md_table(tests.round(4), "{:.4f}"), "",
          "### Anomaly sensitivity (`comp_physics_ht`)\n", md_table(sens.round(2), "{:.2f}"), "",
          "## 5. Split-conformal 90% intervals (paper-level calibration, `comp_physics_ht`)\n", md_table(conf.round(3), "{:.3f}"), "",
          "## 6. Transfer to DOE NETL 9% Cr steels\n",
          "Zero-shot: trained on steel_pp (features `comp_physics`: composition + test T + physics; NETL heat treatment is not structured, so HT features are not used), "
          "predicting NETL blind. `clean_29` = without CPJ-4/5/6.\n", md_table(zs.round(2), "{:.2f}"), "",
          "Leave-one-heat-out on NETL. `v1_baseline` = 03's tabular model (reproduced exactly: 62.08 / 35.66). `netl_only_comp_only(no physics)` and `netl_only_same_features` separate the effect of v1's feature selection from the physics descriptors, and give the like-for-like baseline for the joint models.\n",
          md_table(summ.round(2), "{:.2f}"), "", "Per-heat Wilcoxon (joint vs baselines):\n", md_table(wil.round(3), "{:.3f}"), "",
          "## 7. Leakage assertions\n", md_table(pd.DataFrame([{"assertion": k, "checks": v["checks"], "status": v["status"]} for k, v in LEAK.items()])), "",
          "## 8. Caveats\n",
          "- steel_pp values are literature-extracted (CC BY 4.0): heat-treatment text is parsed with regexes (coverage in `feature_coverage.csv`, unparsed sample in `ht_unparsed_sample.csv`).\n"
          f"- NETL id overlap with steel_pp text: {sum(hits.values())} hits. Related 9Cr/T92/P92 states exist ({len(t92)} states, {t92.source_id.nunique()} papers): same grade family, independent measurements.\n"
          "- steelbench aux ids are grade-level (`steelbench:<grade_id>`), not paper ids: `aux_grade_ids_disjoint_from_steel_pp_source_ids` "
          "and `aux_grade_ids_disjoint_from_test_source_ids` only check ID-string disjointness; whether SteelBench and steel_pp "
          "draw on the same underlying papers is unknown (not tested). "
          "SteelBench aux did not improve performance and is not used in the winning model (`comp_physics_ht`).\n"
          "- steelbench `EMK_spec` values are specification values at room temperature (test T set to 23 C); test T of unspecified rows is NaN.\n"
          "- Conformal intervals are marginal over papers, not conditional on temperature or strength; see the RT / elevated rows.\n"
          "- Exploratory: the `netl_only_comp_only` control (and the physics-descriptor gain on NETL it isolates) was added after seeing the first joint results; "
          "it was not pre-specified, so its p-values are uncorrected for multiple comparisons.\n"
          "- Differences of a few MPa between ablations are inside the seed-to-seed spread of the row MAE (`MAE_sd_seeds`); the paired per-paper tests use identical "
          "partitions for every model and are the right yardstick.\n"]
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
