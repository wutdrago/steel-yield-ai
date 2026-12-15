"""Regression tests for src/calibration.py FEI parsing (audit 2026-12-15). Synthetic headers only."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import calibration as C  # noqa: E402

SHAPE = (48, 64)


def fei(width: str, height: str | None) -> str:
    h = f"PixelHeight={height}\r\n" if height is not None else ""
    return f"[Scan]\r\nPixelWidth={width}\r\n{h}"


def test_fei_zero_pixel_height_fails():
    res = C.fei_um_per_px(fei("4e-9", "0"), SHAPE)
    assert res["status"] == "unknown_calibration" and res["microns_per_px"] is None


@pytest.mark.parametrize("width,height", [("0", None), ("-4e-9", None), ("0", "0"), ("4e-9", "-4e-9")])
def test_fei_non_positive_pixel_size_fails(width, height):
    assert C.fei_um_per_px(fei(width, height), SHAPE)["status"] == "unknown_calibration"


def test_fei_valid_square_pixels_still_ok():
    res = C.fei_um_per_px(fei("4e-9", "4e-9"), SHAPE)
    assert res["status"] == "ok" and res["microns_per_px"] == pytest.approx(0.004)
