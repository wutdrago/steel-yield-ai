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
    for r in sample.itertuples():
        res = C.calibrate(NETL / r.raw_path.replace("data/", "", 1))
        assert (res["status"], res["source"]) == ("ok", "netl_footer"), r.image_id
        assert res["microns_per_px"] == r.microns_per_px, r.image_id
        assert res["crop_box"] == (r.crop_top, r.crop_bottom, r.crop_left, r.crop_right), r.image_id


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
