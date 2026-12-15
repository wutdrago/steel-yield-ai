"""Tests for src/09_calphad_physics.py. Synthetic compositions only.

Pure helpers + bucket_phase_fractions run anywhere (python -m pytest tests -q). The equilibrium smoke tests need
pycalphad (WSL venv) and the MatCalc TDB (data/external/calphad/ or $CALPHAD_TDB); they skip otherwise.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
_spec = importlib.util.spec_from_file_location("calphad09", SRC / "09_calphad_physics.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

P92 = {"C": 0.10, "Cr": 9.12, "Mn": 0.45, "Si": 0.10, "Ni": 0.46, "Co": 0.01, "Mo": 0.46, "W": 1.85, "Nb": 0.08,
       "Al": 0.01, "P": 0.001, "Cu": 0.003, "Ti": 0.001, "V": 0.20, "N": 0.042, "S": 0.0044}


# ----------------------------------------------------------------------------- element selection
def test_select_keeps_interstitials_and_microalloying_for_p92():
    sel = M.select_elements(P92)
    assert set(sel) == {"C", "N", "CR", "W", "MO", "NI", "MN", "V", "SI", "NB"}
    assert sel["NB"] == 0.08 and sel["N"] == 0.042
    assert not {"AL", "CO", "CU", "P", "S", "TI"} & set(sel)          # <= 0.02 wt% dropped


def test_select_forces_c_and_n_below_threshold_and_caps_at_ten():
    comp = {"C": 0.005, "N": 0.01, "Mn": 1.0}
    comp.update({e: 0.5 + i / 10 for i, e in enumerate(["Cr", "Ni", "Mo", "W", "V", "Nb", "Si", "Cu", "Co", "Al"])})
    sel = M.select_elements(comp)
    assert len(sel) == M.MAX_ALLOYING
    assert sel["C"] == 0.005 and sel["N"] == 0.01
    # 11 substitutional candidates for 8 free slots: the three lowest wt% go (Cr 0.5, Ni 0.6, Mo 0.7)
    assert not {"CR", "NI", "MO"} & set(sel)


def test_select_tie_break_is_deterministic():
    a = M.select_elements({"C": 0.1, "Mn": 0.5, **{e: 1.0 for e in ["Cr", "Ni", "Mo", "W", "V", "Nb", "Si", "Cu", "Co"]}})
    b = M.select_elements(dict(reversed(list({"C": 0.1, "Mn": 0.5, **{e: 1.0 for e in
                                                ["Cr", "Ni", "Mo", "W", "V", "Nb", "Si", "Cu", "Co"]}}.items()))))
    assert a == b and len(a) == 10 and "MN" not in a       # Mn 0.5 loses to nine 1.0 wt% elements


@pytest.mark.parametrize("comp", [{"Mn": 1.0, "Cr": 9.0}, {"C": float("nan"), "Mn": 1.0}, {"C": 0.1, "Mn": None}])
def test_select_missing_c_or_mn_gives_none(comp):
    assert M.select_elements(comp) is None


def test_select_reported_zero_is_not_missing_and_fe_balance_checked():
    assert M.select_elements({"C": 0.0, "Mn": 1.0}) == {"MN": 1.0}
    assert M.select_elements({"C": 0.1, "Mn": 60.0, "Ni": 45.0}) is None   # Fe balance < 0


def test_select_respects_tdb_elements():
    sel = M.select_elements({"C": 0.1, "Mn": 1.0, "Cr": 5.0}, tdb_elements={"FE", "C", "MN", "VA"})
    assert sel == {"C": 0.1, "MN": 1.0}


# ----------------------------------------------------------------------------- temperatures, keys, labels
def test_choose_temperatures_priorities():
    assert M.choose_temperatures() == (1323.15, 873.15, "default_1050C", "default_600C")
    assert M.choose_temperatures(aust_T=900, temper_T=650, age_T=500, test_T=550)[:4] == (1173.15, 923.15, "aust_T", "temper_T")
    assert M.choose_temperatures(age_T=500, test_T=550)[1:4:2] == (773.15, "age_T")
    assert M.choose_temperatures(test_T=550)[1:4:2] == (823.15, "test_T")
    assert M.choose_temperatures(test_T=300)[3] == "default_600C"          # only > 300 C counts as elevated


def test_cache_key_order_independent_and_rounded():
    a = M.cache_key({"C": 0.1, "CR": 9.0}, 1323.15, 873.15)
    b = M.cache_key({"CR": 9.0004, "C": 0.1}, 1323.15, 873.15)
    assert a == b == "C=0.100,CR=9.000|TH=1323.15|TL=873.15"


def test_label_vertex_splits_carbonitride_composition_sets():
    assert M.label_vertex("FCC_A1", 0.01) == "FCC_A1"
    assert M.label_vertex("FCC_A1", 0.48) == "FCC_A1#MX"
    assert M.label_vertex("HCP_A3", 0.33) == "HCP_A3#M2X"
    assert M.label_vertex("M23C6", 0.21) == "M23C6"


def test_tdb_patch_count_is_enforced():
    good = "PARAMETER G(X,*;0) 1 0; 2 N REF:TEST KOZE10 !\n" * 4
    assert "REF:TEST_KOZE10" in M.patch_tdb_text(good)
    with pytest.raises(ValueError):
        M.patch_tdb_text(good * 2)


def test_config_hash_tracks_tdb_bytes():
    assert M.config_hash(b"a") != M.config_hash(b"b")
    assert M.config_hash(b"a") == M.config_hash(b"a")


def test_failed_equilibrium_gives_nan_not_zero():
    f = M.features_from_raw(None, None)
    assert set(f) == set(M.CALPHAD) and all(math.isnan(v) for v in f.values())


def test_cache_roundtrip(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    monkeypatch.setattr(M, "CACHE_PATH", tmp_path / "cache.parquet")
    rec = {"key": "k1", "elements_json": "{}", "T_high_K": 1323.15, "T_low_K": 873.15, "status_hi": "ok", "status_lo": "timeout",
           "raw_hi": {"FCC_A1": 1.0}, "raw_lo": None, "seconds": 1.0, "detail": ""}
    M.write_cache([rec], "cfgA")
    M.write_cache([{**rec, "key": "k2"}], "cfgB")
    a = M.read_cache("cfgA")
    assert list(a.key) == ["k1"] and a.raw_lo_json.isna().all() and a.raw_hi_json.iloc[0] == '{"FCC_A1": 1.0}'
    assert list(M.read_cache("cfgB").key) == ["k2"]          # other configs kept, not overwritten


# ----------------------------------------------------------------------------- bucket_phase_fractions
P92_600C = {"BCC_A2": 0.9584, "M23C6": 0.0213, "ZET": 0.0056, "LAVES_PHASE": 0.0143, "FCC_A1#MX": 0.0004}
SS316_600C = {"FCC_A1": 0.8262, "SIGMA": 0.1033, "LAVES_PHASE": 0.0614, "HCP_A3#M2X": 0.0091}


def test_bucket_output_schema():
    b = M.bucket_phase_fractions(P92_600C)
    assert list(b) == M.BUCKETS
    assert all(isinstance(v, float) and v >= 0 for v in b.values())


@pytest.mark.parametrize("phase,bucket", [("BCC_A2", "bcc_frac"), ("FCC_A1", "fcc_frac"), ("CEMENTITE", "carbide_frac"),
                                          ("M23C6", "carbide_frac"), ("M7C3", "carbide_frac"), ("M6C", "carbide_frac"),
                                          ("WC", "carbide_frac"), ("K_CARB", "carbide_frac"),
                                          ("LAVES_PHASE", "laves_frac")])
def test_bucket_unambiguous_phases(phase, bucket):
    matrix = "FCC_A1" if phase == "BCC_A2" else "BCC_A2"
    b = M.bucket_phase_fractions({phase: 0.3, matrix: 0.7})
    assert b[bucket] == pytest.approx(0.3)


def test_bucket_mx_is_a_precipitate_not_austenite():
    b = M.bucket_phase_fractions({"FCC_A1": 0.9978, "FCC_A1#MX": 0.0022})
    assert b["fcc_frac"] == pytest.approx(0.9978)
    assert b["carbide_frac"] + b["other_precip_frac"] == pytest.approx(0.0022)


@pytest.mark.parametrize("raw", [P92_600C, SS316_600C, {"BCC_A2": 0.99, "CEMENTITE": 0.01}])
def test_bucket_conserves_solid_phase_fraction(raw):
    assert sum(M.bucket_phase_fractions(raw).values()) == pytest.approx(sum(raw.values()), abs=1e-12)


def test_bucket_does_not_mutate_input():
    raw = dict(SS316_600C)
    M.bucket_phase_fractions(raw)
    assert raw == SS316_600C


# ----------------------------------------------------------------------------- pycalphad smoke (WSL only)
@pytest.fixture(scope="module")
def db():
    pytest.importorskip("pycalphad")
    if not M.TDB_PATH.exists():
        pytest.skip(f"TDB not found: {M.TDB_PATH}")
    M._DB = M.load_database()
    return M._DB


def test_tdb_loads_with_expected_phases(db):
    assert {"BCC_A2", "FCC_A1", "CEMENTITE", "M23C6", "LAVES_PHASE", "HCP_A3"} <= set(db.phases)
    assert "GP_MAT" not in db.phases


def test_fe_cr_c_equilibrium_smoke(db):
    """Fe-9Cr-0.1C: austenite at 1050 C; ferrite + M23C6 at 600 C (classic 9Cr tempered-martensite equilibrium)."""
    r = M.equilibrium_row(db, {"C": 0.1, "CR": 9.0}, 1323.15, 873.15)
    assert r["status_hi"] == r["status_lo"] == "ok"
    hi, lo = r["raw_hi"], r["raw_lo"]
    assert sum(hi.values()) == pytest.approx(1.0, abs=1e-4) and sum(lo.values()) == pytest.approx(1.0, abs=1e-4)
    assert hi.get("FCC_A1", 0) > 0.9
    assert lo.get("BCC_A2", 0) > 0.9 and 0.005 < lo.get("M23C6", 0) < 0.05
    assert "GRAPHITE" not in lo                     # suspended


def test_worker_pool_ok_and_timeout(db):
    job = (M.cache_key({"C": 0.1, "CR": 9.0}, 1323.15, 873.15), {"C": 0.1, "CR": 9.0}, 1323.15, 873.15)
    ok = M.run_equilibria([job], n_workers=1, timeout_s=120)[0]
    assert ok["status_hi"] == "ok" and ok["key"] == job[0]
    slow = M.run_equilibria([job], n_workers=1, timeout_s=0.05)[0]
    assert slow["status_hi"] == slow["status_lo"] == "timeout" and slow["raw_hi"] is None
