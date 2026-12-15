"""Regression tests for src/qc_folder.py overlay writing (audit 2026-12-15). Synthetic images only."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import qc_folder as Q  # noqa: E402


def fake_analyze(gray, name, upx, cohort, keep_overlay=False):
    return {"qc": {"status": "ok"}, "overlay": np.full((8, 8, 3), 128, np.uint8)}


def make_inputs(folder: Path) -> None:
    img = np.full((16, 16), 100, np.uint8)
    for ext in ("tif", "png"):
        assert cv2.imwrite(str(folder / f"sample.{ext}"), img)


def test_same_stem_different_extension_gives_distinct_overlays(tmp_path, monkeypatch):
    monkeypatch.setattr(Q.P, "analyze_micrograph", fake_analyze)
    src, out = tmp_path / "in", tmp_path / "ov"
    src.mkdir()
    make_inputs(src)
    df = Q.qc_folder(src, None, None, out)
    assert sorted(p.name for p in out.iterdir()) == ["sample_png.jpg", "sample_tif.jpg"]
    assert (df["status"] == "ok").all()


def test_failed_overlay_write_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setattr(Q.P, "analyze_micrograph", fake_analyze)
    monkeypatch.setattr(Q.cv2, "imwrite", lambda *a, **k: False)
    src = tmp_path / "in"
    src.mkdir()
    img = np.full((16, 16), 100, np.uint8)
    cv2.imencode(".png", img)[1].tofile(str(src / "a.png"))
    df = Q.qc_folder(src, None, None, tmp_path / "ov")
    assert df["status"].str.startswith("overlay write failed").all() and Q.exit_code(df) == 1


def test_overlay_name_flattens_subfolders():
    assert Q.overlay_name("sub/dir/x.TIF") == "sub__dir__x_tif.jpg"
