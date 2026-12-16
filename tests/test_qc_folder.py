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


# ---------------------------------------------------------------- audit 905d370 finding 5: flattened-name collisions
def _write(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((16, 16), value, np.uint8))


def _value_overlay(gray, name, upx, cohort, keep_overlay=False):
    """Overlay = the input's own gray value, so each output file can be traced back to its input."""
    return {"qc": {"status": "ok"}, "overlay": np.full((8, 8, 3), int(gray[0, 0]), np.uint8)}


def _run_main(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["qc_folder.py", *map(str, argv)])
    return Q.main()


def test_nested_and_flat_names_that_flatten_alike_both_survive(tmp_path, monkeypatch):
    """'a/sample.tif' and 'a__sample.tif' both flatten to 'a__sample_tif.jpg'; via the CLI entry point both
    overlays must exist, each holding its own input's content, and the CSV must say which file is which."""
    import pandas as pd
    monkeypatch.setattr(Q.P, "analyze_micrograph", _value_overlay)
    src, ov, csv = tmp_path / "in", tmp_path / "ov", tmp_path / "qc.csv"
    _write(src / "a" / "sample.tif", 40)
    _write(src / "a__sample.tif", 200)
    _write(src / "a__sample.png", 120)            # same stem, other extension: still its own readable name
    assert _run_main(monkeypatch, [src, "--out", csv, "--overlays", ov]) == 0
    df = pd.read_csv(csv).set_index("file")
    assert sorted(df.index) == ["a/sample.tif", "a__sample.png", "a__sample.tif"]
    files = df.overlay_file.to_dict()
    assert len(set(files.values())) == 3 and sorted(p.name for p in ov.iterdir()) == sorted(files.values())
    assert files["a__sample.png"] == "a__sample_png.jpg"
    for rel, want in {"a/sample.tif": 40, "a__sample.tif": 200, "a__sample.png": 120}.items():
        got = cv2.imread(str(ov / files[rel]), cv2.IMREAD_GRAYSCALE)
        assert abs(int(np.median(got)) - want) <= 2, (rel, files[rel])   # JPEG round trip


def test_overlay_names_case_insensitive_and_order_independent():
    rels = ["x.TIF", "x.tif", "sub/y.png", "sub__y.png", "z.bmp"]
    names = Q.overlay_names(rels)
    assert len({n.casefold() for n in names.values()}) == len(rels)
    assert names["z.bmp"] == "z_bmp.jpg"                           # no collision -> documented readable name
    assert Q.overlay_names(rels[::-1]) == names                    # name depends on the path, not on the order
    assert Q.overlay_names(["sub/y.png", "other.png"])["sub/y.png"] == "sub__y_png.jpg"


def test_failed_write_still_recorded_via_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(Q.P, "analyze_micrograph", _value_overlay)
    monkeypatch.setattr(Q.cv2, "imwrite", lambda *a, **k: False)
    src = tmp_path / "in"
    src.mkdir()
    cv2.imencode(".png", np.full((16, 16), 100, np.uint8))[1].tofile(str(src / "a.png"))
    assert _run_main(monkeypatch, [src, "--out", tmp_path / "qc.csv", "--overlays", tmp_path / "ov"]) == 1
