"""Tests for src/calibration.py and src/08_multilab_ingest.py; need no private data (synthetic TIFFs and bundles).
The NETL golden test runs only if the NETL download is present (data/ or $NETL_DATA).

  python -m pytest tests -q
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image, TiffImagePlugin

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
import calibration as C  # noqa: E402

_spec = importlib.util.spec_from_file_location("multilab08", SRC / "08_multilab_ingest.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

ASCII, UNDEFINED = 2, 7
FEI_HEADER = ("[User]\r\nDate=12/15/2026\r\n[Scan]\r\nPixelWidth=4.13e-009\r\nPixelHeight=4.13e-009\r\n"
              "[Image]\r\nResolutionX=64\r\nResolutionY=40\r\n")


def noise(h=48, w=64, seed=0) -> Image.Image:
    return Image.fromarray(np.random.default_rng(seed).integers(20, 230, (h, w), dtype=np.uint8))


def write_tiff(path: Path, tags: dict[int, tuple[object, int]] | None = None, **save_kw) -> Path:
    ifd = TiffImagePlugin.ImageFileDirectory_v2()
    for tag, (value, typ) in (tags or {}).items():
        ifd[tag] = value
        ifd.tagtype[tag] = typ
    noise().save(path, tiffinfo=ifd, **save_kw)
    return path


# ---------------------------------------------------------------- calibration: TIFF metadata
def test_fei_tag_34682(tmp_path):
    res = C.calibrate(write_tiff(tmp_path / "fei.tif", {C.FEI_TAG: (FEI_HEADER, ASCII)}))
    assert res["status"] == "ok" and res["source"] == "tiff:fei_34682"
    assert res["microns_per_px"] == pytest.approx(4.13e-3)          # 4.13 nm in metres -> µm
    assert res["crop_box"] == (0, 40, 0, 64)                        # FEI data bar below ResolutionY excluded


def test_fei_without_pixelwidth_fails_loudly(tmp_path):
    res = C.calibrate(write_tiff(tmp_path / "fei_bad.tif", {C.FEI_TAG: ("[User]\r\nDate=1\r\n", ASCII)}))
    assert res["status"] == "unknown_calibration" and res["microns_per_px"] is None
    assert res["source"] == "tiff:fei_34682"                        # a present vendor tag is not silently skipped


@pytest.mark.parametrize("value, typ, expected", [
    ("AP_IMAGE_PIXEL_SIZE\r\nImage Pixel Size = 22.33 nm\r\n", ASCII, 0.02233),
    (b"\x00AP_IMAGE_PIXEL_SIZE\r\nImage Pixel Size = 1.5 \xb5m\r\n", UNDEFINED, 1.5),   # latin-1 µ as Zeiss writes it
    ("AP_WD\r\nWD = 8.5 mm\r\nAP_PIXEL_SIZE\r\nPixel Size = 500 pm\r\n", ASCII, 5e-4),
])
def test_zeiss_tag_34118(tmp_path, value, typ, expected):
    res = C.calibrate(write_tiff(tmp_path / "zeiss.tif", {C.ZEISS_TAG: (value, typ)}))
    assert res["status"] == "ok" and res["source"] == "tiff:zeiss_34118"
    assert res["microns_per_px"] == pytest.approx(expected)


@pytest.mark.parametrize("unit, px_per_unit, expected", [
    ("micron", 20.0, 0.05),
    ("\\u00B5m", 20.0, 0.05),      # ImageJ escapes µ like this in the description
    ("nm", 0.05, 0.02),
])
def test_imagej_micron_metadata(tmp_path, unit, px_per_unit, expected):
    path = write_tiff(tmp_path / "ij.tif", description=f"ImageJ=1.54f\nunit={unit}\n",
                      resolution=px_per_unit, resolution_unit=1)
    res = C.calibrate(path)
    assert res["status"] == "ok" and res["source"] == "tiff:imagej"
    assert res["microns_per_px"] == pytest.approx(expected)
    assert res["crop_box"] == (0, 48, 0, 64)


def test_imagej_unit_pixel_is_uncalibrated(tmp_path):
    path = write_tiff(tmp_path / "ij_px.tif", description="ImageJ=1.54f\nunit=pixel\n", resolution=1.0, resolution_unit=1)
    assert C.calibrate(path)["status"] == "unknown_calibration"


def test_plain_tiff_centimetre_resolution_is_trusted(tmp_path):
    path = write_tiff(tmp_path / "cm.tif", resolution=100_000.0, resolution_unit=3)   # 100000 px/cm
    res = C.calibrate(path)
    assert (res["status"], res["source"]) == ("ok", "tiff:resolution")
    assert res["microns_per_px"] == pytest.approx(0.1)


@pytest.mark.parametrize("save_kw", [
    {"dpi": (300, 300)},                                                  # print DPI -> 84.7 µm/px, plausible but fake
    {"resolution": 72.0, "resolution_unit": 2},
    {"resolution": 100_000.0, "resolution_unit": 1},                      # no unit
    {"x_resolution": 100_000.0, "y_resolution": 50_000.0, "resolution_unit": 3},   # non-square pixels
    {},                                                                   # no resolution tags at all
])
def test_plain_tiff_untrusted_resolution_fails_loudly(tmp_path, save_kw):
    res = C.calibrate(write_tiff(tmp_path / "plain.tif", **save_kw))
    assert res["status"] == "unknown_calibration" and res["microns_per_px"] is None
    assert "no TIFF calibration metadata" in res["detail"]


@pytest.mark.parametrize("xres, yres, unit, expected", [
    (100_000.0, 100_000.0, 3, 0.1),
    (100_000.0, 100_500.0, 3, pytest.approx(0.1)),       # 0.5 % apart: within ANISOTROPY_TOL
    (300.0, 300.0, 2, None), (100_000.0, 100_000.0, 1, None), (100_000.0, None, 3, None), (0.0, 0.0, 3, None),
])
def test_generic_tiff_policy(xres, yres, unit, expected):
    assert C.generic_tiff_um_per_px(xres, yres, unit) == expected


# ---------------------------------------------------------------- calibration: override and loud failure
def test_plain_png_without_scale_bar_fails_loudly(tmp_path):
    path = tmp_path / "plain.png"
    noise().save(path)
    res = C.calibrate(path)
    assert res["status"] == "unknown_calibration"
    assert res["microns_per_px"] is None and res["source"] == "none"
    assert "no override" in res["detail"] and "scale bar" in res["detail"]


def test_override_beats_metadata(tmp_path):
    res = C.calibrate(write_tiff(tmp_path / "fei.tif", {C.FEI_TAG: (FEI_HEADER, ASCII)}), microns_per_px=0.5)
    assert (res["status"], res["source"], res["microns_per_px"]) == ("ok", "override", 0.5)


@pytest.mark.parametrize("bad", [0, -0.1, math.nan, math.inf, "abc", 1e6])
def test_invalid_override_fails_loudly(tmp_path, bad):
    path = tmp_path / "plain.png"
    noise().save(path)
    res = C.calibrate(path, microns_per_px=bad)
    assert res["status"] == "unknown_calibration" and res["source"] == "override" and res["microns_per_px"] is None


NETL = Path(os.environ.get("NETL_DATA", SRC.parent / "data"))


@pytest.mark.skipif(not (NETL / "metadata.csv").is_file() or not (NETL / "raw_images").is_dir(),
                    reason="NETL download not present (set NETL_DATA)")
def test_netl_footer_matches_01_preprocess():
    meta = pd.read_csv(NETL / "metadata.csv")
    sample = meta[(meta.status == "ok") & (meta.scale_source == "label")].groupby("folder").head(1)
    compared = 0
    for r in sample.itertuples():
        res = C.calibrate(NETL / r.raw_path.replace("data/", "", 1))
        assert (res["status"], res["source"]) == ("ok", "netl_footer"), r.image_id
        assert res["microns_per_px"] == r.microns_per_px, r.image_id
        assert res["crop_box"] == (r.crop_top, r.crop_bottom, r.crop_left, r.crop_right), r.image_id
        compared += 1
    assert compared > 0, "metadata filter selected no images: nothing was compared"


# ---------------------------------------------------------------- validator
SPECIMENS = """lab_id,heat_id,specimen_id,composition_basis,C,Cr,Mo,Nb,Fe
LABX,H1,S1,measured,0.12,9.5,1.0,<0.01,89.3
LABX,H2,S2,nominal,0.10,9.0,0.9,0.05,89.9
"""
MECHANICAL = """lab_id,heat_id,specimen_id,test_temperature_C,yield_strength_MPa,uts_MPa
LABX,H1,S1,24,800,950
LABX,H1,S1,600,350,
LABX,H2,S2,24,760,900
"""
MICROGRAPHS = """lab_id,heat_id,specimen_id,image_path,microns_per_px
LABX,H1,S1,images/fei.tif,
LABX,H2,S2,images/plain.png,0.05
"""


def make_bundle(root: Path, **replace: tuple[str, str]) -> Path:
    """Valid bundle; replace={table: (old, new)} injects one defect."""
    (root / "images").mkdir(parents=True)
    write_tiff(root / "images" / "fei.tif", {C.FEI_TAG: (FEI_HEADER, ASCII)})
    noise().save(root / "images" / "plain.png")
    for name, text in (("specimens", SPECIMENS), ("mechanical_tests", MECHANICAL), ("micrographs", MICROGRAPHS)):
        if name in replace:
            old, new = replace[name]
            assert old in text
            text = text.replace(old, new)
        (root / f"{name}.csv").write_text(text, encoding="utf-8")
    return root


def run_validate(path: Path, capsys) -> tuple[int, str]:
    code = M.main(["validate", str(path)])
    return code, capsys.readouterr().out


def test_valid_bundle(tmp_path, capsys):
    code, out = run_validate(make_bundle(tmp_path / "ok"), capsys)
    assert code == 0, out
    assert "RESULT: VALID" in out and "1 tiff:fei_34682" in out and "1 microns_per_px column" in out


def test_elongation_above_100_is_only_a_warning(tmp_path, capsys):
    # NETL HR60-T1 at 650 C really has 129.4 % elongation (RA 85.9 %): hot ductility, not a typo
    b = make_bundle(tmp_path / "b", mechanical_tests=("yield_strength_MPa,uts_MPa\nLABX,H1,S1,24,800,950",
                                                      "yield_strength_MPa,uts_MPa,elongation_pct\nLABX,H1,S1,24,800,950,129.4"))
    code, out = run_validate(b, capsys)
    assert code == 0 and "elongation > 100 %" in out, out


def test_ys_ge_uts_is_an_error(tmp_path, capsys):
    code, out = run_validate(make_bundle(tmp_path / "b", mechanical_tests=("24,800,950", "24,950,950")), capsys)
    assert code == 1 and "yield strength >= UTS" in out and "mechanical_tests.csv:2" in out


def test_missing_heat_id_value_is_an_error(tmp_path, capsys):
    code, out = run_validate(make_bundle(tmp_path / "b", specimens=("LABX,H1,S1,", "LABX,,S1,")), capsys)
    assert code == 1 and "missing key" in out and "blank heat_id" in out


def test_missing_heat_id_column_is_an_error(tmp_path, capsys):
    text = MICROGRAPHS.replace("lab_id,heat_id,", "lab_id,").replace("LABX,H1,", "LABX,").replace("LABX,H2,", "LABX,")
    code, out = run_validate(make_bundle(tmp_path / "b", micrographs=(MICROGRAPHS, text)), capsys)
    assert code == 1 and "missing column 'heat_id'" in out


def test_empty_directory_exit_2(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    code, out = run_validate(tmp_path / "empty", capsys)
    assert code == 2 and "specimens.csv missing" in out


def test_header_only_table_exit_2(tmp_path, capsys):
    b = make_bundle(tmp_path / "b")
    (b / "micrographs.csv").write_text(MICROGRAPHS.splitlines()[0] + "\n", encoding="utf-8")
    code, out = run_validate(b, capsys)
    assert code == 2 and "micrographs.csv has no data rows" in out


@pytest.mark.parametrize("table, old, new, message", [
    ("specimens", "0.12,9.5", "0.12,120", "composition out of 0-100 wt%"),
    ("specimens", "0.12,9.5", "0.12,abc", "composition not a number"),
    ("specimens", ",89.9", ",99.9", "composition sum > 100 wt%"),
    ("mechanical_tests", "24,760,900", "24,-5,900", "yield strength <= 0"),
    ("mechanical_tests", "LABX,H2,S2,24", "LABX,H2,S9,24", "unknown specimen"),
    ("mechanical_tests", "LABX,H2,S2,24", "LABX,H1,S2,24", "heat_id disagrees with specimens.csv"),
    ("mechanical_tests", "yield_strength_MPa,uts_MPa\nLABX,H1,S1,24,800,950",
     "yield_strength_MPa,uts_MPa,reduction_area_pct\nLABX,H1,S1,24,800,950,101", "reduction_area_pct not in 0-100"),
    ("micrographs", "plain.png,0.05", "plain.png,", "unknown_calibration"),       # blank scale, nothing to read
    ("micrographs", "plain.png,0.05", "plain.png,0", "microns_per_px not > 0"),
    ("micrographs", "images/fei.tif", "images/missing.tif", "image file not found"),
])
def test_validator_errors(tmp_path, capsys, table, old, new, message):
    code, out = run_validate(make_bundle(tmp_path / "b", **{table: (old, new)}), capsys)
    assert code == 1 and message in out, out


# ---------------------------------------------------------------- export-epfl (synthetic curves, maps and zips)
E_SYN, EPS0_SYN, SIG_Y, H_SYN = 150e3, 5e-4, 500.0, 2e3     # MPa, seating strain, MPa, MPa (linear hardening)


def bilinear_curve(n=20000, eps_max=0.10, neck=0.02):
    """Force (N) / extension (mm) of an elastic-linear-hardening bar with extensometer seating, then a falling neck.
    Exact 0.2 % offset yield = SIG_Y + H * 0.002 E / (E - H)."""
    eps = np.linspace(0, eps_max, n)
    sig = np.where(eps < EPS0_SYN, 0.0, E_SYN * (eps - EPS0_SYN))
    eps_y = EPS0_SYN + SIG_Y / E_SYN
    sig = np.where(eps > eps_y, SIG_Y + H_SYN * (eps - eps_y), sig)
    tail = eps > eps_max - neck
    sig[tail] -= 20e3 * (eps[tail] - (eps_max - neck))          # necking: stress falls after the maximum
    return sig * M.EPFL_A0_MM2, eps * M.EPFL_L0_MM


def test_tensile_from_curve_recovers_offset_yield():
    fit = M.tensile_from_curve(*bilinear_curve())
    expected = SIG_Y + H_SYN * 0.002 * E_SYN / (E_SYN - H_SYN)
    assert fit["ys_MPa"] == pytest.approx(expected, abs=0.5)
    assert fit["E_fit_GPa"] == pytest.approx(E_SYN / 1e3, rel=1e-3)
    assert fit["elastic_r2"] > 0.9999
    assert fit["elongation_pct"] == pytest.approx(100 * (0.10 - EPS0_SYN), abs=0.01)   # seating removed
    assert fit["uts_MPa"] < SIG_Y + H_SYN * 0.10


def test_tensile_from_curve_without_elastic_points_is_nan():
    fit = M.tensile_from_curve([0.0, 100.0, 2000.0, 1500.0], [0.0, 0.01, 0.02, 0.03])
    assert math.isnan(fit["ys_MPa"]) and fit["n_elastic"] < 10


@pytest.mark.parametrize("al, expected", [      # Table 1 blend rows of the paper
    (1.0, {"Cr": 17.42, "Mn": 1.39, "Mo": 2.41, "Ni": 12.75, "Si": 0.50}),
    (2.0, {"Cr": 17.25, "Mn": 1.37, "Mo": 2.38, "Ni": 12.62, "Si": 0.50}),
])
def test_epfl_composition_reproduces_table1_blends(al, expected):
    comp = M.epfl_composition(al)
    for el, v in expected.items():
        assert comp[el] == pytest.approx(v, abs=0.006), el
    assert comp["Al"] == al and sum(comp.values()) == pytest.approx(100, abs=1e-6)
    assert "Al" not in M.epfl_composition(0.0)


GOOD_FIT = {"ys_MPa": 600.0, "uts_MPa": 900.0, "E_fit_GPa": 150.0, "elastic_r2": 0.999, "n_elastic": 400,
            "elongation_pct": 30.0, "n_points": 5000}


def test_curve_quality_keeps_a_good_curve():
    assert M.curve_quality_issue(dict(GOOD_FIT)) is None


@pytest.mark.parametrize("change", [
    {"ys_MPa": math.nan},                     # no crossing of the offset line
    {"elastic_r2": 0.2135},                   # 1_5hp22_800: the elastic segment is unusable
])
def test_curve_quality_rejects_broken_fits(change):
    reason = M.curve_quality_issue(GOOD_FIT | change)
    assert isinstance(reason, str) and reason


def fake_epfl_inputs():
    fits = {c: dict(GOOD_FIT) for cond in M.EPFL_CLEAN.values() for c in cond["curves"]}
    headers = {cond["map"]: {"specimen_label": cond["label"], "x_step_um": 0.3, "y_step_um": 0.3, "x_cells": 400,
                             "y_cells": 300, "magnification": 500.0, "phases": ["Iron fcc", "Iron bcc (old)"]}
               for cond in M.EPFL_CLEAN.values()}
    return fits, headers


def write_epfl_bundle(root: Path, fits, headers) -> Path:
    spec, mech, micro, _ = M.epfl_tables(fits, headers)
    root.mkdir(parents=True)
    for name, df in (("specimens", spec), ("mechanical_tests", mech), ("micrographs", micro)):
        df.to_csv(root / f"{name}.csv", index=False)
    for p in micro["image_path"]:                          # stand-in map files (validate only checks they exist)
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).write_bytes(b"\x89HDF\r\n\x1a\n")
    return root


def test_epfl_tables_are_the_8_clean_conditions_and_validate(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(M, "curve_quality_issue", lambda fit: None)
    fits, headers = fake_epfl_inputs()
    spec, mech, micro, excluded = M.epfl_tables(fits, headers)
    assert len(spec) == len(micro) == 8 and len(mech) == 13 and not excluded
    assert set(mech["test_id"]).isdisjoint({""}) and mech["test_id"].is_unique
    assert (mech["ys_definition"] == M.EPFL_YS_DEFINITION).all() and mech["ys_definition"].str.contains("computed").all()
    assert set(mech["loading_direction"].str[0]) == {"V", "H"}
    assert not any(c in micro.columns for c in ("scale_cohort", "fov_um"))       # no magnification leak columns
    code, out = run_validate(write_epfl_bundle(tmp_path / "epfl", fits, headers), capsys)
    assert code == 0, out


def test_epfl_tables_drop_curves_failing_quality(monkeypatch):
    monkeypatch.setattr(M, "curve_quality_issue", lambda fit: "bad" if fit["elastic_r2"] < 0.9 else None)
    fits, headers = fake_epfl_inputs()
    fits["1_5hp22_800"]["elastic_r2"] = 0.2135
    _, mech, _, excluded = M.epfl_tables(fits, headers)
    assert len(mech) == 12 and len(excluded) == 1 and excluded[0].startswith("1_5hp22_800")


def test_epfl_tables_refuse_a_map_with_the_wrong_internal_label(monkeypatch):
    monkeypatch.setattr(M, "curve_quality_issue", lambda fit: None)
    fits, headers = fake_epfl_inputs()
    headers["fig2/1_2p Site 1 Map Data 1.h5oina"]["specimen_label"] = "550deg_3h"
    with pytest.raises(ValueError, match="Specimen Label"):
        M.epfl_tables(fits, headers)


def test_epfl_tables_refuse_a_missing_curve(monkeypatch):
    monkeypatch.setattr(M, "curve_quality_issue", lambda fit: None)
    fits, headers = fake_epfl_inputs()
    del fits["316L_5"]
    with pytest.raises(ValueError, match="316L_5"):
        M.epfl_tables(fits, headers)


def test_read_epfl_curves_from_xlsx(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "long_machined_april"
    f, x = bilinear_curve(n=500)
    for j, name in enumerate(["A_AB ", "B_600"]):
        c = 4 * j + 1
        for k, (q, u) in enumerate([("Time", "sec"), ("Force", "N"), ("Stroke", "mm"), ("Ext.1", "mm")]):
            ws.cell(1, c + k, name if k == 0 else None)
            ws.cell(2, c + k, q)
            ws.cell(3, c + k, u)
        for i, (fi, xi) in enumerate(zip(f, x)):
            ws.cell(4 + i, c, i * 0.1); ws.cell(4 + i, c + 1, float(fi))
            ws.cell(4 + i, c + 2, 7.0 * float(xi) + 1.0); ws.cell(4 + i, c + 3, float(xi))  # Stroke != Ext.1
    wb.save(tmp_path / "t.xlsx")
    curves = M.read_epfl_curves(tmp_path / "t.xlsx")
    assert list(curves) == ["A_AB", "B_600"]                   # names stripped
    np.testing.assert_allclose(curves["A_AB"][0], f)
    np.testing.assert_allclose(curves["A_AB"][1], x)             # extensometer (Ext.1), not crosshead Stroke
    assert not np.allclose(curves["A_AB"][1], 7.0 * x + 1.0)


def test_read_h5oina_header(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "m.h5oina", "w") as f:
        h = f.create_group("1/EBSD/Header")
        h["Specimen Label"] = np.array([b"1_5p_AB25"])
        for k, v in (("X Step", 0.3), ("Y Step", 0.3), ("Magnification", 500.0)):
            h[k] = np.array([v], dtype="f4")
        h["X Cells"], h["Y Cells"] = np.array([400], "i4"), np.array([300], "i4")
        for i, name in ((1, b"Iron fcc"), (2, b"Iron bcc (old)")):
            h[f"Phases/{i}/Phase Name"] = np.array([name])
    hd = M.read_h5oina_header(tmp_path / "m.h5oina")
    assert hd["specimen_label"] == "1_5p_AB25" and hd["x_cells"] == 400 and hd["y_cells"] == 300
    assert hd["x_step_um"] == pytest.approx(0.3) and hd["phases"] == ["Iron fcc", "Iron bcc (old)"]


def make_zip(path: Path, members: dict[str, bytes], symlink: str | None = None) -> Path:
    import zipfile
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
        if symlink:
            info = zipfile.ZipInfo(symlink)
            info.external_attr = (0o120777 << 16)
            z.writestr(info, "/etc/passwd")
    return path


def test_safe_extract_keeps_only_requested_extensions(tmp_path):
    z = make_zip(tmp_path / "ok.zip", {"ebsd/fig2/a.h5oina": b"h5", "ebsd/fig2/a.raw": b"big", "ebsd/b.rpl": b"r"})
    assert M.safe_extract(z, tmp_path / "out", {".h5oina", ".rpl"}) == 2
    assert (tmp_path / "out/ebsd/fig2/a.h5oina").read_bytes() == b"h5"
    assert not (tmp_path / "out/ebsd/fig2/a.raw").exists()


@pytest.mark.parametrize("members, symlink", [
    ({"../escape.xlsx": b"x"}, None),
    ({"a/../../escape.xlsx": b"x"}, None),
    ({}, "link.xlsx"),
])
def test_safe_extract_refuses_unsafe_members(tmp_path, members, symlink):
    z = make_zip(tmp_path / "bad.zip", members, symlink)
    with pytest.raises(ValueError):
        M.safe_extract(z, tmp_path / "out", {".xlsx"})
    assert not (tmp_path / "escape.xlsx").exists()
