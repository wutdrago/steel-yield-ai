"""Phase 1, Track A: CALPHAD equilibrium phase-fraction features (pycalphad + MatCalc mc_fe v2.059 TDB), tested on
the leakage-free v2 benchmarks.

Run in WSL (pycalphad lives only in the WSL venv):
  .venv/bin/python -I src/09_calphad_physics.py smoke   # 3 reference alloys, prints raw + bucketed phases
  .venv/bin/python -I src/09_calphad_physics.py cache   # fill the equilibrium cache for steel_pp broad_base + NETL
  .venv/bin/python -I src/09_calphad_physics.py bench   # cache (if needed) + benchmark -> reports/v2_calphad_physics.md
  (V2_SMOKE=1: 06/07's 2-seed shakeout; never a result.)

Inputs: data/external/calphad/steel_database_fix.tdb (gitignored, ODbL; never committed), 06/07 unchanged.
Cache:  data/external/calphad/calphad_features_cache.parquet: RAW phase fractions per (composition, T_high, T_low),
        so changing bucket_phase_fractions() never triggers a recompute.

Equilibrium set-up (fixed before the first benchmark run, 2026-12-15):
  * TDB patched in memory only: 4 BCC_DISL parameters carry a reference token with a space ("REF:TEST KOZE10"),
    which pycalphad 0.12's grammar rejects. The patch count is asserted.
  * Excluded phases: model-only BCC_DISL (dislocation segregation), H_BCC (hydrogen trapping), ALN (MatCalc's
    kinetic twin of ALN_EQU); GRAPHITE and DIAMOND_A4 are suspended as usual for steels (Fe3C is metastable vs
    graphite, but graphitisation does not happen in normal heat treatments).
  * Elements: C and N whenever reported > 0, plus every other element > 0.02 wt%, at most 10 alloying elements
    (ranked by wt%, name as tie-break); Fe = 100 - sum (balance). Only the 17 v2 ELEMENTS are used, for NETL too.
    Rows without reported C or Mn get NaN features (same missing rule as 06/07 physics descriptors).
  * T_high = austenitising / solution T (06's aust_T) else 1050 C; T_low = tempering T, else ageing T, else the test
    temperature if > 300 C, else 600 C. All from the row's own text (row-level, target-free).
  * MatCalc has no MX/M2X phase: NbC/VN/TiC are a 2nd composition set of FCC_A1 and Cr2N/Mo2C of HCP_A3. Vertices
    with x(C+N) > 0.25 are relabelled FCC_A1#MX / HCP_A3#M2X before bucketing (austenite x(C) < 0.1, MX ~0.5).
  * Phase fractions are pycalphad NP (mole fraction of atoms), equilibrium (no kinetics): T_low values are
    driving-force descriptors (e.g. 316L shows sigma at 600 C), not the as-tempered microstructure.
  * Non-convergence / timeout / solver error -> NaN features and calphad_ok = False. Never zeros.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CALPHAD_DIR = ROOT / "data" / "external" / "calphad"
TDB_PATH = Path(os.environ.get("CALPHAD_TDB", CALPHAD_DIR / "steel_database_fix.tdb"))
CACHE_PATH = CALPHAD_DIR / "calphad_features_cache.parquet"
REPORT = ROOT / "reports" / ("_v2_calphad_smoke.md" if os.environ.get("V2_SMOKE") else "v2_calphad_physics.md")

# -------------------------------------------------------------------- equilibrium set-up (see module docstring)
TDB_PATCHES = [(re.compile(r"REF:TEST KOZE10", re.I), "REF:TEST_KOZE10", 4)]   # (pattern, replacement, expected count)
EXCLUDED_PHASES = frozenset({"BCC_DISL", "H_BCC", "ALN", "GRAPHITE", "DIAMOND_A4"})
V2_ELEMENTS = ["C", "Si", "Mn", "P", "S", "Cr", "Ni", "Mo", "V", "Cu", "Al", "Ti", "Nb", "N", "B", "W", "Co"]  # == 06.ELEMENTS (asserted)
ALWAYS_KEEP = ("C", "N")
MIN_WT_PCT = 0.02
MAX_ALLOYING = 10
REQUIRED_REPORTED = ("C", "Mn")
WT_DECIMALS = 3                  # cache key: wt% rounded to 0.001
T_HIGH_DEFAULT_C, T_LOW_DEFAULT_C, ELEVATED_TEST_C = 1050.0, 600.0, 300.0
MX_SPLIT_XCN = 0.25
SPLIT_PHASES = {"FCC_A1": "FCC_A1#MX", "HCP_A3": "HCP_A3#M2X"}
NP_SUM_TOL = 1e-4
TIMEOUT_S = float(os.environ.get("CALPHAD_TIMEOUT_S", 180))
N_WORKERS = int(os.environ.get("CALPHAD_WORKERS", min(16, os.cpu_count() or 1)))
CACHE_FLUSH_EVERY = 50

PLAN_T_COLS = ["aust_T", "temper_T", "age_T", "test_temperature_C"]   # 06's parsed HT (degC) + test T
BUCKETS = ["bcc_frac", "fcc_frac", "carbide_frac", "laves_frac", "other_precip_frac"]
CALPHAD = [f"cph_{b}_{t}" for t in ("hi", "lo") for b in BUCKETS]      # model features (10)


def c_to_k(t_c: float) -> float:
    return float(t_c) + 273.15


# ============================================================================ pure helpers (no pycalphad)
def patch_tdb_text(text: str) -> str:
    for rx, rep, expected in TDB_PATCHES:
        text, n = rx.subn(rep, text)
        if n != expected:
            raise ValueError(f"TDB patch {rx.pattern!r}: expected {expected} substitutions, made {n} (different TDB file?)")
    return text


def select_elements(comp: dict[str, float], tdb_elements: set[str] | None = None) -> dict[str, float] | None:
    """wt% composition (element symbols, NaN = not reported) -> {ELEMENT_UPPER: wt%} of the alloying elements to
    model, or None if a REQUIRED_REPORTED element is missing or the Fe balance would be <= 0."""
    clean = {e: float(w) for e, w in comp.items() if w is not None and not (isinstance(w, float) and math.isnan(w))}
    if any(e not in clean for e in REQUIRED_REPORTED):
        return None
    ok = lambda e: tdb_elements is None or e.upper() in tdb_elements
    forced = [e for e in ALWAYS_KEEP if clean.get(e, 0.0) > 0 and ok(e)]
    rest = sorted((e for e, w in clean.items() if e not in forced and e.upper() != "FE" and w > MIN_WT_PCT and ok(e)),
                  key=lambda e: (-clean[e], e))
    keep = forced + rest[: MAX_ALLOYING - len(forced)]
    sel = {e.upper(): round(clean[e], WT_DECIMALS) for e in keep}
    sel = {e: w for e, w in sel.items() if w > 0}
    if 100.0 - sum(sel.values()) <= 0:
        return None
    return dict(sorted(sel.items()))


def choose_temperatures(aust_T=np.nan, temper_T=np.nan, age_T=np.nan, test_T=np.nan) -> tuple[float, float, str, str]:
    """Temperatures in degC from the row's own parsed text -> (T_high_K, T_low_K, source_high, source_low)."""
    fin = lambda x: x is not None and np.isfinite(x)
    th, sh = (aust_T, "aust_T") if fin(aust_T) else (T_HIGH_DEFAULT_C, "default_1050C")
    if fin(temper_T):
        tl, sl = temper_T, "temper_T"
    elif fin(age_T):
        tl, sl = age_T, "age_T"
    elif fin(test_T) and test_T > ELEVATED_TEST_C:
        tl, sl = test_T, "test_T"
    else:
        tl, sl = T_LOW_DEFAULT_C, "default_600C"
    return round(c_to_k(th), 2), round(c_to_k(tl), 2), sh, sl


def cache_key(sel: dict[str, float], t_high_k: float, t_low_k: float) -> str:
    comp = ",".join(f"{e}={w:.{WT_DECIMALS}f}" for e, w in sorted(sel.items()))
    return f"{comp}|TH={t_high_k:.2f}|TL={t_low_k:.2f}"


def config_hash(tdb_bytes: bytes) -> str:
    """Identifies everything that changes the cached RAW phase fractions (not the bucketing)."""
    h = hashlib.sha256(tdb_bytes)
    h.update(json.dumps({"patches": [(r.pattern, s) for r, s, _ in TDB_PATCHES], "excluded": sorted(EXCLUDED_PHASES),
                         "split": MX_SPLIT_XCN, "split_phases": SPLIT_PHASES}, sort_keys=True).encode())
    return h.hexdigest()[:16]


def label_vertex(phase: str, x_interstitial: float) -> str:
    """Rename the carbonitride composition sets of FCC_A1 / HCP_A3 (see module docstring)."""
    if phase in SPLIT_PHASES and x_interstitial > MX_SPLIT_XCN:
        return SPLIT_PHASES[phase]
    return phase


def bucket_phase_fractions(phase_fracs: dict[str, float]) -> dict[str, float]:
    """Raw equilibrium phase fractions -> the 5 metallurgical buckets in BUCKETS.

    Input: {phase name: NP} for ONE temperature, e.g. {"BCC_A2": 0.958, "M23C6": 0.021, "LAVES_PHASE": 0.014,
    "ZET": 0.006, "FCC_A1#MX": 0.0005}. Names are pycalphad/MatCalc phase names, with the carbonitride composition
    sets already relabelled FCC_A1#MX (NbC, VN, TiC ...) and HCP_A3#M2X (Cr2N, Mo2C). A converged result sums to 1.
    Output: a dict with exactly the keys in BUCKETS, float values (mole fraction of atoms).
    """
    out = {k: 0.0 for k in BUCKETS}
    carbides = {"CEMENTITE", "M23C6", "M7C3", "M6C", "M3C2", "WC", "K_CARB", "FCC_A1#MX", "HCP_A3#M2X"}
    for raw_name, frac in phase_fracs.items():
        name = raw_name.strip().upper()
        base = name.split("#", 1)[0]
        if base == "LIQUID":
            continue                                   # liquid is not a solid-state feature: left out of every bucket
        elif name in carbides or base in carbides:     # before the FCC_A1 check, so FCC_A1#MX is a carbide
            out["carbide_frac"] += float(frac)
        elif base == "BCC_A2":
            out["bcc_frac"] += float(frac)
        elif base == "FCC_A1":
            out["fcc_frac"] += float(frac)
        elif base.startswith("LAVES"):
            out["laves_frac"] += float(frac)
        else:                                          # sigma, Z-phase, chi, mu, B2, nitrides, borides, ...
            out["other_precip_frac"] += float(frac)
    return out


def features_from_raw(raw_hi: dict | None, raw_lo: dict | None) -> dict[str, float]:
    out = {}
    for tag, raw in (("hi", raw_hi), ("lo", raw_lo)):
        b = bucket_phase_fractions(raw) if raw is not None else {k: np.nan for k in BUCKETS}
        out.update({f"cph_{k}_{tag}": float(b[k]) for k in BUCKETS})
    return out


# ============================================================================ pycalphad (lazy imports)
_DB = None


def load_database(path: Path = TDB_PATH):
    from pycalphad import Database
    warnings.filterwarnings("ignore", message="The type definition character")   # MatCalc '%' marker, harmless
    text = path.read_bytes().decode("latin-1")
    return Database.from_string(patch_tdb_text(text), fmt="tdb")


def _raw_from_eq(eq, temps_k: list[float]) -> dict[float, tuple[str, dict | None]]:
    """Per requested temperature: (status, {phase: summed NP}) with composition sets relabelled."""
    comps = [str(c) for c in eq.component.values]
    inter = [comps.index(c) for c in ("C", "N") if c in comps]
    tv = np.asarray(eq.T.values, float)
    nv = eq.sizes["vertex"]
    ph = np.asarray(eq.Phase.values).reshape(len(tv), nv)
    npf = np.asarray(eq.NP.values, float).reshape(len(tv), nv)
    X = np.asarray(eq.X.values, float).reshape(len(tv), nv, len(comps))
    gm = np.asarray(eq.GM.values, float).reshape(len(tv))
    out = {}
    for t in temps_k:
        i = int(np.argmin(np.abs(tv - t)))
        live = [(str(p), f, X[i, j, inter].sum() if inter else 0.0) for j, (p, f) in enumerate(zip(ph[i], npf[i])) if str(p) != ""]
        fr = np.array([f for _, f, _ in live], float)
        if (not np.isfinite(gm[i]) or not live or not np.isfinite(fr).all() or (fr < -1e-6).any()
                or abs(fr.sum() - 1.0) > NP_SUM_TOL):
            out[t] = ("nonconverged", None)
            continue
        d: dict[str, float] = {}
        for p, f, xi in live:
            name = label_vertex(p, xi)
            d[name] = d.get(name, 0.0) + float(max(f, 0.0))
        out[t] = ("ok", d)
    return out


def equilibrium_row(db, sel: dict[str, float], t_high_k: float, t_low_k: float) -> dict:
    """One composition at T_high and T_low in ONE equilibrium() call (models compile once)."""
    from pycalphad import equilibrium, variables as v
    comps = ["FE", "VA"] + sorted(sel)
    phases = sorted(set(db.phases) - EXCLUDED_PHASES)
    cond = v.get_mole_fractions({v.W(e): w / 100.0 for e, w in sel.items()}, "FE", db)
    temps = sorted({t_high_k, t_low_k})
    cond.update({v.T: temps, v.P: 101325, v.N: 1})
    eq = equilibrium(db, comps, phases, cond)
    r = _raw_from_eq(eq, temps)
    (sh, rh), (sl, rl) = r[t_high_k], r[t_low_k]
    return {"status_hi": sh, "status_lo": sl, "raw_hi": rh, "raw_lo": rl}


def _child(conn, sel, th, tl) -> None:
    try:
        try:
            from threadpoolctl import threadpool_limits
            threadpool_limits(1)
        except ImportError:
            pass
        conn.send(("ok", equilibrium_row(_DB, sel, th, tl)))
    except BaseException as e:  # noqa: BLE001 - every failure becomes an 'error' row, never a crash of the pool
        conn.send(("error", repr(e)[:300]))
    finally:
        conn.close()


def run_equilibria(jobs: list[tuple[str, dict, float, float]], n_workers: int = N_WORKERS, timeout_s: float = TIMEOUT_S,
                   on_result=None) -> list[dict]:
    """jobs = [(key, sel, T_high_K, T_low_K)]. One forked process per job (the parent's parsed Database is shared
    copy-on-write), at most n_workers at a time; a job past timeout_s is killed -> status 'timeout'."""
    global _DB
    if _DB is None:
        _DB = load_database()
    ctx = mp.get_context("fork")
    pending, running, results = list(jobs), [], []
    while pending or running:
        while pending and len(running) < n_workers:
            key, sel, th, tl = pending.pop(0)
            rx, tx = ctx.Pipe(duplex=False)
            p = ctx.Process(target=_child, args=(tx, sel, th, tl), daemon=True)
            p.start()
            tx.close()
            running.append((p, rx, key, sel, th, tl, time.perf_counter()))
        still = []
        for p, rx, key, sel, th, tl, t0 in running:
            rec = None
            el = time.perf_counter() - t0
            if rx.poll():
                try:
                    kind, payload = rx.recv()
                except EOFError:
                    kind, payload = "error", "worker exited without a result"
                p.join()
                rec = ({"status_hi": "error", "status_lo": "error", "raw_hi": None, "raw_lo": None, "detail": payload}
                       if kind == "error" else {**payload, "detail": ""})
            elif el > timeout_s:
                p.kill()
                p.join()
                rec = {"status_hi": "timeout", "status_lo": "timeout", "raw_hi": None, "raw_lo": None, "detail": f">{timeout_s:.0f}s"}
            elif not p.is_alive():
                p.join()
                rec = {"status_hi": "error", "status_lo": "error", "raw_hi": None, "raw_lo": None, "detail": f"exit code {p.exitcode}"}
            if rec is None:
                still.append((p, rx, key, sel, th, tl, t0))
                continue
            rx.close()
            rec = {"key": key, "elements_json": json.dumps(sel, sort_keys=True), "T_high_K": th, "T_low_K": tl, "seconds": round(el, 2), **rec}
            results.append(rec)
            if on_result is not None:
                on_result(rec)
        running = still
        time.sleep(0.02)
    return results


# ============================================================================ cache
CACHE_COLS = ["key", "config", "elements_json", "T_high_K", "T_low_K", "status_hi", "status_lo", "raw_hi_json",
              "raw_lo_json", "seconds", "detail"]


def read_cache(config: str) -> pd.DataFrame:
    if not CACHE_PATH.exists():
        return pd.DataFrame(columns=CACHE_COLS)
    c = pd.read_parquet(CACHE_PATH)
    return c[c.config == config].drop_duplicates("key", keep="last").reset_index(drop=True)


def write_cache(new: list[dict], config: str) -> None:
    """Append rows (atomic replace); rows of other configs are kept, so switching TDB/settings never deletes work."""
    if not new:
        return
    rows = pd.DataFrame([{"key": r["key"], "config": config, "elements_json": r["elements_json"], "T_high_K": r["T_high_K"],
                          "T_low_K": r["T_low_K"], "status_hi": r["status_hi"], "status_lo": r["status_lo"],
                          "raw_hi_json": json.dumps(r["raw_hi"], sort_keys=True) if r["raw_hi"] is not None else None,
                          "raw_lo_json": json.dumps(r["raw_lo"], sort_keys=True) if r["raw_lo"] is not None else None,
                          "seconds": r["seconds"], "detail": r["detail"]} for r in new])
    old = pd.read_parquet(CACHE_PATH) if CACHE_PATH.exists() else pd.DataFrame(columns=CACHE_COLS)
    allc = pd.concat([old, rows], ignore_index=True).drop_duplicates(["config", "key"], keep="last")
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_PATH.with_suffix(".tmp.parquet")
    allc.to_parquet(tmp, index=False)
    os.replace(tmp, CACHE_PATH)


def plan_rows(df: pd.DataFrame, tdb_elements: set[str]) -> pd.DataFrame:
    """Per input row (target-free columns only): selected elements, T_high/T_low and the cache key."""
    cols = [c for c in V2_ELEMENTS + PLAN_T_COLS if c in df.columns]
    out = []
    for d in df[cols].to_dict("records"):
        sel = select_elements({e: d.get(e, np.nan) for e in V2_ELEMENTS}, tdb_elements)
        th, tl, sh, sl = choose_temperatures(d.get("aust_T", np.nan), d.get("temper_T", np.nan), d.get("age_T", np.nan),
                                             d.get("test_temperature_C", np.nan))
        out.append({"sel": sel, "T_high_K": th, "T_low_K": tl, "src_high": sh, "src_low": sl,
                    "key": cache_key(sel, th, tl) if sel is not None else None})
    return pd.DataFrame(out, index=df.index)


def ensure_cache(plan: pd.DataFrame, config: str, retry_failed: bool = False) -> pd.DataFrame:
    cache = read_cache(config)
    done = set(cache.key) if not retry_failed else set(cache.key[(cache.status_hi == "ok") & (cache.status_lo == "ok")])
    todo = plan.dropna(subset=["key"]).drop_duplicates("key")
    todo = todo[~todo.key.isin(done)]
    if len(todo):
        print(f"CALPHAD: {len(todo)} new equilibria ({plan.key.nunique()} unique keys, {len(done)} cached), "
              f"{N_WORKERS} workers, timeout {TIMEOUT_S:.0f}s")
        buf, t0, n = [], time.perf_counter(), [0]

        def flush(rec):
            buf.append(rec)
            n[0] += 1
            if len(buf) >= CACHE_FLUSH_EVERY:
                write_cache(buf, config)
                buf.clear()
                rate = n[0] / (time.perf_counter() - t0)
                print(f"  {n[0]}/{len(todo)}  {rate:.2f}/s  eta {(len(todo) - n[0]) / max(rate, 1e-9) / 60:.1f} min", flush=True)

        run_equilibria([(k, s, th, tl) for k, s, th, tl in todo[["key", "sel", "T_high_K", "T_low_K"]].itertuples(index=False)],
                       on_result=flush)
        write_cache(buf, config)
    return read_cache(config)


def attach_features(plan: pd.DataFrame, cache: pd.DataFrame) -> pd.DataFrame:
    """plan rows -> CALPHAD feature columns + calphad_ok (bookkeeping, never a model feature)."""
    by_key = cache.set_index("key")
    rows = []
    for key in plan.key:
        if key is None or key not in by_key.index:
            rows.append({**{c: np.nan for c in CALPHAD}, "calphad_ok": False, "calphad_status": "no_composition" if key is None else "missing"})
            continue
        c = by_key.loc[key]
        raw_hi = json.loads(c.raw_hi_json) if c.status_hi == "ok" else None
        raw_lo = json.loads(c.raw_lo_json) if c.status_lo == "ok" else None
        rows.append({**features_from_raw(raw_hi, raw_lo), "calphad_ok": raw_hi is not None and raw_lo is not None,
                     "calphad_status": f"{c.status_hi}/{c.status_lo}"})
    return pd.DataFrame(rows, index=plan.index)


# ============================================================================ smoke (3 reference alloys)
SMOKE_ALLOYS = {  # name: (wt% composition, aust_T, temper_T, test_T) in degC
    "316L (EPFL Table 1 powder)": ({"C": 0.01, "Cr": 17.60, "Mn": 1.40, "Mo": 2.43, "Ni": 12.88, "Si": 0.51, "N": 0.08},
                                   np.nan, np.nan, 23.0),
    "P92STD (NETL, RT test)": ({"C": 0.10, "Cr": 9.12, "Mn": 0.45, "Si": 0.10, "Ni": 0.46, "Co": 0.01, "Mo": 0.46, "W": 1.85,
                                "Nb": 0.08, "Al": 0.01, "P": 0.001, "Cu": 0.003, "Ti": 0.001, "V": 0.20, "N": 0.042, "S": 0.0044},
                               np.nan, np.nan, 23.9),
    "carbon steel 1020 (Q&T 880/550 C)": ({"C": 0.20, "Mn": 0.80, "Si": 0.25}, 880.0, 550.0, 23.0),
}


def smoke() -> int:
    global _DB
    _DB = load_database()
    tdb_el = {str(e) for e in _DB.elements}
    for name, (comp, aust, temper, test_t) in SMOKE_ALLOYS.items():
        sel = select_elements(comp, tdb_el)
        th, tl, sh, sl = choose_temperatures(aust, temper, np.nan, test_t)
        t0 = time.perf_counter()
        r = run_equilibria([(cache_key(sel, th, tl), sel, th, tl)], n_workers=1)[0]
        print(f"\n== {name}  [{time.perf_counter() - t0:.1f}s]  elements {sorted(sel)}  T_high {th - 273.15:.0f} C ({sh})  "
              f"T_low {tl - 273.15:.0f} C ({sl})")
        for tag in ("hi", "lo"):
            raw = r[f"raw_{tag}"]
            print(f"   {tag}: {r[f'status_{tag}']}  " + (", ".join(f"{k}={v:.4f}" for k, v in sorted(raw.items(), key=lambda kv: -kv[1])) if raw else r["detail"]))
            if raw:
                try:
                    print("       buckets: " + ", ".join(f"{k}={v:.4f}" for k, v in bucket_phase_fractions(raw).items()))
                except NotImplementedError:
                    print("       buckets: (bucket_phase_fractions not implemented yet)")
    return 0


# ============================================================================ benchmark
def _mods():
    import importlib.util
    spec = importlib.util.spec_from_file_location("m07", Path(__file__).with_name("07_v2_tmp_family_physics.py"))
    m07 = importlib.util.module_from_spec(spec)
    sys.modules["m07"] = m07
    spec.loader.exec_module(m07)
    try:
        import cloudpickle
    except ImportError:
        from joblib.externals import cloudpickle
    cloudpickle.register_pickle_by_value(m07)
    return m07, m07.m06, m07.m03


def build_inputs(m07, m06):
    """steel_pp broad_base rows (07's pipeline, unchanged) and NETL rows (07's netl_frame), each with CALPHAD plan."""
    states = pd.read_csv(m06.PP / "states.csv", low_memory=False)
    comp = pd.read_csv(m06.PP / "composition_norm.csv", low_memory=False)
    meas = pd.read_csv(m06.PP / "measurements.csv", low_memory=False)
    y_all, _ = m06.build_ys_table(states, comp, meas)
    y_all = y_all.merge(m07.build_extra_features(states, comp), left_on="state_id", right_index=True, how="left")
    broad = m06.make_cohorts(y_all)["broad_base"].reset_index(drop=True)
    nf, _ = m07.netl_frame()
    return states, broad, nf


def run_bench(retry_failed: bool = False, cache_only: bool = False) -> int:
    m07, m06, m03 = _mods()
    leak = m06.leak
    leak("v2_elements_match_06", V2_ELEMENTS == list(m06.ELEMENTS))
    global _DB
    _DB = load_database()
    config = config_hash(TDB_PATH.read_bytes())
    tdb_el = {str(e) for e in _DB.elements}
    states, broad, nf = build_inputs(m07, m06)
    plan_b, plan_n = plan_rows(broad, tdb_el), plan_rows(nf, tdb_el)
    t0 = time.perf_counter()
    cache = ensure_cache(pd.concat([plan_b, plan_n], ignore_index=True), config, retry_failed)
    print(f"cache ready: {len(cache)} rows for config {config} ({time.perf_counter() - t0:.0f}s)")
    if cache_only:
        return 0

    # ------------------------------------------------------------------ features + leakage checks
    fb, fn = attach_features(plan_b, cache), attach_features(plan_n, cache)
    broad, nf = pd.concat([broad, fb], axis=1), pd.concat([nf, fn], axis=1)
    sub = broad.sample(min(300, len(broad)), random_state=1)
    pd.testing.assert_frame_equal(attach_features(plan_rows(sub, tdb_el), cache), fb.loc[sub.index])
    leak("calphad_features_rowwise_pure", True, n=len(sub))
    leak("calphad_inputs_target_free", not (set(V2_ELEMENTS + PLAN_T_COLS) & {"ys", "y", "uts_ref"}))
    for name in ("base_comp_ht_tmp", "base_comp"):
        m07.check_features(f"{name}+calphad", m07.FS[name] + CALPHAD)
    for d, lab in ((broad, "broad_base"), (nf, "NETL")):
        ok = d.loc[d.calphad_ok, CALPHAD]
        leak(f"calphad_{lab}_ok_rows_finite", bool(np.isfinite(ok.to_numpy()).all()), n=len(ok))
        st = d.calphad_status.str.split("/", expand=True).reindex(columns=[0, 1])
        for i, tag in enumerate(("hi", "lo")):
            failed = st[i].ne("ok")
            cols = [f"cph_{b}_{tag}" for b in BUCKETS]
            leak(f"calphad_{lab}_failed_{tag}_is_nan_not_zero", bool(d.loc[failed, cols].isna().all().all()), n=int(failed.sum()))

    coverage = coverage_table({"steel_pp broad_base": (broad, plan_b), "NETL": (nf, plan_n)}, cache)
    print("\n=== CALPHAD COVERAGE ===\n" + coverage.to_string(index=False))

    params = {**m03.XGB_PARAMS}
    seeds, OUT = m06.SEEDS, m06.OUT
    OUT.mkdir(parents=True, exist_ok=True)
    ref = None if m06.SMOKE else pd.read_csv(OUT / "m15_physics7_preregistered.csv").set_index("setting")
    rows, ctrl_rows = [], []

    def compare(dataset, setting, unit, y, g, Xb, Xc, cv):
        """cv(X, y, groups) -> (n_seeds_or_1, n_rows) out-of-fold predictions. Control: CALPHAD rows permuted."""
        Pb, Pc = cv(Xb, y, g), cv(np.column_stack([Xb, Xc]), y, g)
        (sb, pb), (sc, pc) = m06.score(y, Pb, g), m06.score(y, Pc, g)
        cd = []
        for cs in CTRL_SEEDS:
            perm = np.random.default_rng(20_261_216 + cs).permutation(len(y))
            Pr = cv(np.column_stack([Xb, Xc[perm]]), y, g)
            sr, pr = m06.score(y, Pr, g)
            cd.append(pr.mean() - pb.mean())
            ctrl_rows.append({"dataset": dataset, "setting": setting, "ctrl_seed": cs, "MAE": sr["MAE"], "macro_MAE": sr["macro_paper_MAE"],
                              "d_vs_base": cd[-1]})
        d = pc.mean() - pb.mean()
        rows.append({"dataset": dataset, "setting": setting, "unit": unit, "n_rows": len(y), "n_units": len(pb),
                     "base_MAE": sb["MAE"], "calphad_MAE": sc["MAE"], "base_macro_MAE": pb.mean(), "calphad_macro_MAE": pc.mean(),
                     "base_RMSE": sb["RMSE"], "calphad_RMSE": sc["RMSE"], "base_R2": sb["R2"], "calphad_R2": sc["R2"],
                     "d_macro(calphad-base)": d, "units_improved": int((pc < pb).sum()), "units_worse": int((pc > pb).sum()),
                     "wilcoxon_p": m06.safe_wilcoxon(pc, pb), "ctrl_d_mean": float(np.mean(cd)), "ctrl_d_best": float(np.min(cd)),
                     "p_vs_permuted": (1 + sum(c <= d for c in cd)) / (1 + len(cd))})
        print(f"  {dataset} {setting}: base {sb['MAE']:.2f} (macro {pb.mean():.2f})  +CALPHAD {sc['MAE']:.2f} (macro {pc.mean():.2f})  "
              f"p {rows[-1]['wilcoxon_p']:.4f}  permuted-ctrl mean d {np.mean(cd):+.2f}")
        return sb, pb

    print("\n=== PRIMARY TESTS ===")
    y, g = broad.ys.to_numpy(float), broad.source_id.to_numpy()
    steel_cv = lambda X, y, g: m06.grouped_cv(X, y, g, params, seeds=seeds)
    Xcal = broad[CALPHAD].to_numpy(float)
    sb, pb = compare("steel_pp", "broad_base|base_comp_ht_tmp", "paper", y, g, broad[m07.FS["base_comp_ht_tmp"]].to_numpy(float),
                     Xcal, steel_cv)
    if ref is not None:
        r = ref.loc["broad_base|base_comp_ht_tmp"]
        leak("m15_broad_base_comp_ht_tmp_reproduced", abs(sb["MAE"] - r.base_MAE) < 1e-6 and abs(pb.mean() - r.base_macro_MAE) < 1e-6,
             detail=f"{sb['MAE']} vs {r.base_MAE}")
    sens = np.isin(nf.heat.to_numpy(), m03.SENSITIVITY_HEATS)
    # 07 scores NETL on the seed-averaged prediction: keep that (1, n_rows) shape for m06.score
    netl_cv = lambda X, y, h: m07.netl_loho(X, y, h, params, seeds=seeds)[None, :]
    for label, keep in (("all_32", np.ones(len(nf), bool)), ("clean_29", ~sens)):
        d = nf[keep].reset_index(drop=True)
        yn, h = d.y.to_numpy(float), d.heat.to_numpy()
        sbn, _ = compare("NETL", label, "heat", yn, h, d[m07.FS["base_comp"]].to_numpy(float), d[CALPHAD].to_numpy(float), netl_cv)
        if ref is not None:
            leak(f"m15_netl_{label}_base_reproduced", abs(sbn["MAE"] - ref.loc[label].base_MAE) < 1e-6,
                 detail=f"{sbn['MAE']} vs {ref.loc[label].base_MAE}")
    prim = pd.DataFrame(rows)
    prim["holm_p(3 primary)"] = m07.holm(prim.wilcoxon_p).to_numpy()

    print("\n=== SECONDARY (descriptive, not in the Holm family) ===")
    rows.clear()
    compare("steel_pp", "broad_base|comp_physics_ht_tmp (M1.5 model)", "paper", y, g,
            broad[m07.FS["comp_physics_ht_tmp"]].to_numpy(float), Xcal, steel_cv)
    sec = pd.DataFrame(rows)

    audit = phase_bucket_audit(cache[cache.key.isin(set(plan_b.key.dropna()) | set(plan_n.key.dropna()))])
    if ref is not None:   # M1.5's pre-registered physics_7 result on the same base, for context
        prim["m15_physics7_d_macro"] = prim.setting.map(ref["d_macro(phys7-base)"])
        prim["m15_physics7_p"] = prim.setting.map(ref["wilcoxon_p"])
    fam = (broad.loc[broad.calphad_ok].drop_duplicates("state_id").groupby("steel_family")[CALPHAD].median().round(3)
           .assign(n_states=broad.loc[broad.calphad_ok].drop_duplicates("state_id").groupby("steel_family").size()))
    ctrl = pd.DataFrame(ctrl_rows)
    for df_, n in ((prim, "primary"), (sec, "secondary"), (ctrl, "permuted_control"), (coverage, "coverage"), (fam, "family_medians"),
                   (audit, "phase_bucket_audit")):
        df_.to_csv(OUT / f"calphad_{n}.csv", index=n == "family_medians")
    (OUT / "calphad_leakage_assertions.json").write_text(json.dumps(m06.LEAK, indent=1, default=str))
    print("\n" + prim.round(4).to_string(index=False))
    write_report(prim, sec, ctrl, coverage, fam, audit, config, seeds)
    print(f"\nwrote {REPORT.relative_to(ROOT)}  ({time.perf_counter() - t0:.0f}s)")
    return 0


CTRL_SEEDS = list(range(2)) if os.environ.get("V2_SMOKE") else list(range(5))


def coverage_table(sets: dict, cache: pd.DataFrame) -> pd.DataFrame:
    secs = cache.set_index("key").seconds
    out = []
    for lab, (d, plan) in sets.items():
        n_el = plan.sel.map(lambda s: len(s) if s else 0)
        out.append({"dataset": lab, "rows": len(d), "unique_keys": plan.key.nunique(), "pct_calphad_ok": 100 * d.calphad_ok.mean(),
                    "no_composition(C/Mn missing)": int(plan.key.isna().sum()),
                    "nonconverged": int(d.calphad_status.str.contains("nonconverged").sum()),
                    "timeout": int(d.calphad_status.str.contains("timeout").sum()), "error": int(d.calphad_status.str.contains("error").sum()),
                    "rows_at_element_cap": int((n_el == MAX_ALLOYING).sum()),
                    "T_high_from_aust_T_pct": 100 * (plan.src_high == "aust_T").mean(),
                    "T_low_from_temper_or_age_pct": 100 * plan.src_low.isin(["temper_T", "age_T"]).mean(),
                    "T_low_from_test_T_pct": 100 * (plan.src_low == "test_T").mean(),
                    "T_low_below_TDB_range(<673K)": int((plan.T_low_K < 673).sum()),
                    "median_s_per_key": float(secs.reindex(plan.key.dropna().unique()).median())})
    return pd.DataFrame(out).round(2)


def phase_bucket_audit(cache: pd.DataFrame) -> pd.DataFrame:
    """Every raw phase seen in the cache -> its bucket (via bucket_phase_fractions) and how many keys contain it."""
    rows = {}
    for tag in ("hi", "lo"):
        for s in cache[f"raw_{tag}_json"].dropna():
            for p in json.loads(s):
                b = bucket_phase_fractions({p: 1.0})
                bucket = next((k for k, v in b.items() if v > 0), "(dropped)")
                r = rows.setdefault(p, {"phase": p, "bucket": bucket, "keys_hi": 0, "keys_lo": 0})
                r[f"keys_{tag}"] += 1
    return pd.DataFrame(rows.values()).sort_values(["bucket", "keys_lo"], ascending=[True, False]).reset_index(drop=True)


def headline(prim: pd.DataFrame, coverage: pd.DataFrame) -> list[str]:
    n_sig = int((prim["holm_p(3 primary)"] < 0.05).sum())
    out = [f"**Verdict: {n_sig}/3 pre-specified tests significant after Holm.** "
           + ("CALPHAD phase fractions do not measurably improve either benchmark." if n_sig == 0 else "See the table.")]
    for r in prim.to_dict("records"):
        ctx = (f"; M1.5 physics_7 on the same base: {r['m15_physics7_d_macro']:+.1f} MPa, p {r['m15_physics7_p']:.3f}"
               if "m15_physics7_d_macro" in r else "")
        out.append(f"- {r['dataset']} {r['setting']}: {r['d_macro(calphad-base)']:+.1f} MPa macro MAE ({r['units_improved']} "
                   f"{r['unit']}s better / {r['units_worse']} worse), Wilcoxon p {r['wilcoxon_p']:.3f}, "
                   f"Holm {r['holm_p(3 primary)']:.3f}{ctx}.")
    floor = 1 / (1 + len(CTRL_SEEDS))
    netl_test = coverage.loc[coverage.dataset == "NETL", "T_low_from_test_T_pct"]
    out += [f"- Permuted-CALPHAD control: the real features beat every permutation where p_vs_permuted = {floor:.3f}, "
            f"which is the floor for {len(CTRL_SEEDS)} controls (a weak bar: permuted heat-level features also make trees overfit).",
            f"- NETL has no heat-treatment text: T_high is always 1050 C and T_low is the test temperature for "
            f"{float(netl_test.iloc[0]) if len(netl_test) else float('nan'):.0f}% of rows, so the NETL CALPHAD block is a fixed "
            "nonlinear function of composition and test T, both already model inputs."]
    return out


def write_report(prim, sec, ctrl, coverage, fam, audit, config, seeds) -> None:
    md = lambda d: d.to_markdown(index=False, floatfmt=".4g") if hasattr(d, "to_markdown") else d.to_string(index=False)
    try:
        md(prim.head(1))
    except ImportError:   # tabulate not installed
        md = lambda d: "```\n" + d.to_string(index=False) + "\n```"
    lines = [
        "# v2 Phase 1 Track A: CALPHAD equilibrium phase features\n",
        f"MatCalc mc_fe v2.059 TDB (ODbL) via pycalphad; config `{config}`; seeds {seeds}. "
        "steel_pp broad_base: 10-fold GroupKFold by `source_id` (06/07 folds), paired Wilcoxon on per-paper MAE. "
        "NETL: leave-one-heat-out, paired Wilcoxon on per-heat MAE. 09 imports 06/07 unchanged and asserts it reproduces "
        "07's base models exactly.\n",
        *headline(prim, coverage), "",
        "## Primary tests (Holm over 3)\n",
        "Base: steel_pp = composition + T + HT + TMP (07 `base_comp_ht_tmp`); NETL = 17 elements + T (07 `base_comp`). "
        "+CALPHAD = 10 bucketed phase fractions at T_high and T_low. `p_vs_permuted`: CALPHAD rows permuted "
        f"({len(CTRL_SEEDS)} seeds), (1 + #controls at least as good) / (1 + n).\n",
        md(prim.round(4)), "\n## Secondary (descriptive)\n", md(sec.round(4)),
        "\n## Coverage\n", md(coverage),
        "\n## Median CALPHAD features per steel family (broad_base, unique states, converged)\n",
        md(fam.reset_index()),
        "\n## Phase -> bucket audit (keys in this run containing the phase)\n",
        "Produced by `bucket_phase_fractions`; unknown names fall into other_precip_frac, LIQUID is dropped.\n",
        md(audit),
        "\n## Set-up and caveats\n",
        "- Elements: C and N whenever reported, other elements > 0.02 wt%, at most 10 alloying elements; Fe balance. "
        "Rows without C or Mn get NaN features. NETL uses the same 17 elements as steel_pp.\n",
        "- T_high = austenitising/solution T else 1050 C; T_low = tempering, else ageing, else test T > 300 C, else 600 C.\n",
        f"- Excluded phases: {', '.join(sorted(EXCLUDED_PHASES))}. MX / M2X are FCC_A1 / HCP_A3 composition sets with "
        f"x(C+N) > {MX_SPLIT_XCN}.\n",
        "- Equilibrium fractions (mole fraction of atoms) ignore kinetics: T_low features describe driving forces "
        "(sigma/Laves in stainless steels at 600 C), not the measured microstructure.\n",
        "- Failed equilibria are NaN (XGBoost missing), never 0.\n",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "bench"
    if cmd == "smoke":
        return smoke()
    if cmd == "cache":
        return run_bench(retry_failed="--retry-failed" in argv, cache_only=True)
    if cmd == "bench":
        return run_bench(retry_failed="--retry-failed" in argv)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
