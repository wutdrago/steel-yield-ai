"""Tests for src/10_physical_scale_vision.py. Synthetic images only.

Grid, cache, calibration and guardrail tests run anywhere (python -m pytest tests -q). The DINOv2 smoke test needs
CUDA torch + transformers + the cached facebook/dinov2-small weights (WSL venv) and skips otherwise.
"""
from __future__ import annotations

import importlib.util
import math
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SRC = Path(__file__).resolve().parents[1] / "src"
_spec = importlib.util.spec_from_file_location("vision10", SRC / "10_physical_scale_vision.py")
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)
P = V.PATCH_PX


def _overlap(a, b, p=P) -> bool:
    return abs(a[0] - b[0]) < p and abs(a[1] - b[1]) < p


# ----------------------------------------------------------------------------- compute_physical_grid
def test_grid_exact_downscale():
    size, coords = V.compute_physical_grid(1000, 800, 0.25, target_um_per_px=0.5)
    assert size == (500, 400)                                # s = 0.25 / 0.5 = 0.5
    assert len(coords) == 2 * 1


def test_grid_identity_tiles_exactly():
    size, coords = V.compute_physical_grid(448, 672, 0.5, target_um_per_px=0.5)
    assert size == (448, 672) and len(coords) == 2 * 3
    assert {(y, x) for y, x in coords} == {(y, x) for y in (0, 224) for x in (0, 224, 448)}   # no room to shift


def test_grid_netl_low_mag_and_hr():
    size, coords = V.compute_physical_grid(551, 630, 0.411523)           # NETL 100um_low_mag clean image
    assert size == (453, 519) and len(coords) == 4
    assert V.compute_physical_grid(551, 630, 0.041152) == ((0, 0), [])  # HR: ~45 px after 12x shrink -> skipped


def test_grid_upscale_allowed_up_to_limit():
    size, coords = V.compute_physical_grid(300, 300, 0.75, target_um_per_px=0.5, max_upscale=1.5)
    assert size == (450, 450) and len(coords) == 4


@pytest.mark.parametrize("um_per_px", [0.76, 0.8, 1.0, 5.0])
def test_grid_refuses_upscaling_past_limit(um_per_px):
    assert V.compute_physical_grid(2000, 2000, um_per_px, target_um_per_px=0.5, max_upscale=1.5) == ((0, 0), [])


@pytest.mark.parametrize("h,w,um", [(500, 500, 0.05), (2000, 300, 0.25), (223, 4000, 0.5)])
def test_grid_refuses_images_smaller_than_one_patch(h, w, um):
    assert V.compute_physical_grid(h, w, um, target_um_per_px=0.5) == ((0, 0), [])


@pytest.mark.parametrize("um", [0.0, -0.1, float("nan"), float("inf")])
def test_grid_refuses_invalid_calibration(um):
    assert V.compute_physical_grid(551, 630, um) == ((0, 0), [])


@pytest.mark.parametrize("h,w,um,t", [(551, 630, 0.411523, 0.5), (1500, 2100, 0.1, 0.25), (484, 645, 0.06, 0.05),
                                      (900, 1300, 0.4, 0.5)])
def test_grid_patches_inside_non_overlapping_and_full(h, w, um, t):
    (nh, nw), coords = V.compute_physical_grid(h, w, um, target_um_per_px=t)
    assert len(coords) == (nh // P) * (nw // P) > 0
    assert all(0 <= y and y + P <= nh and 0 <= x and x + P <= nw for y, x in coords)
    assert not any(_overlap(a, b) for i, a in enumerate(coords) for b in coords[i + 1:])
    assert all(isinstance(v, int) for c in coords for v in c)


def test_grid_feeds_resample_and_extract():
    img = np.random.default_rng(0).integers(0, 255, (551, 630), dtype=np.uint8)
    size, coords = V.compute_physical_grid(*img.shape, 0.411523)
    r = V.resample(img, size)
    assert r.shape == size
    assert V.extract_patches(r, coords).shape == (len(coords), P, P)


# ----------------------------------------------------------------------------- SHA-256 cache
def _write_png(path: Path, arr: np.ndarray) -> None:
    Image.fromarray(arr).save(path)


@pytest.fixture
def fake_embedder(monkeypatch):
    """No GPU: fixed grid + deterministic embedding so the cache logic is tested on its own."""
    calls = []
    monkeypatch.setattr(V, "compute_physical_grid", lambda h, w, um, t=0.5, p=P, m=1.5: ((P, P), [(0, 0)]))
    monkeypatch.setattr(V, "resample", lambda img, size: np.resize(img, size))

    def emb(patches):
        calls.append(len(patches))
        return np.full((len(patches), 384), float(patches.mean()), np.float32)
    monkeypatch.setattr(V, "embed_patches", emb)
    return calls


def test_cache_invalidated_when_pixels_change_under_same_filename(tmp_path, fake_embedder):
    f = tmp_path / "micrograph7.png"
    a = np.random.default_rng(1).integers(0, 255, (300, 300), dtype=np.uint8)
    _write_png(f, a)
    r1 = V.image_embeddings(V.read_gray(f), 0.5, cache_dir=tmp_path / "cache")
    r2 = V.image_embeddings(V.read_gray(f), 0.5, cache_dir=tmp_path / "cache")
    assert (r1["cached"], r2["cached"]) == (False, True) and r1["key"] == r2["key"] and fake_embedder == [1]
    b = a.copy()
    b[10, 10] ^= 0xFF                                        # one pixel, same filename
    _write_png(f, b)
    r3 = V.image_embeddings(V.read_gray(f), 0.5, cache_dir=tmp_path / "cache")
    assert r3["cached"] is False and r3["key"] != r1["key"] and fake_embedder == [1, 1]


def test_cache_key_ignores_filename_but_not_config(tmp_path):
    a = np.random.default_rng(2).integers(0, 255, (64, 64), dtype=np.uint8)
    _write_png(tmp_path / "a.png", a)
    _write_png(tmp_path / "renamed.png", a)
    sa, sb = V.pixel_sha256(V.read_gray(tmp_path / "a.png")), V.pixel_sha256(V.read_gray(tmp_path / "renamed.png"))
    assert sa == sb
    base = V.cache_key(sa, V.patcher_config(0.41))
    assert base == V.cache_key(sb, V.patcher_config(0.41))
    assert base != V.cache_key(sa, V.patcher_config(0.41, target_um_per_px=0.25))
    assert base != V.cache_key(sa, V.patcher_config(0.42))
    assert not {k for k in V.patcher_config(0.41) if re.search(r"path|file|name", k)}   # no filename can enter a key


def test_pixel_hash_sees_shape_and_dtype():
    a = np.zeros((4, 6), np.uint8)
    assert V.pixel_sha256(a) != V.pixel_sha256(a.reshape(6, 4))
    assert V.pixel_sha256(a) != V.pixel_sha256(a.astype(np.uint16))


# ----------------------------------------------------------------------------- guardrails
@pytest.mark.parametrize("bad", ["microns_per_px", "magnification", "scale_cohort", "fov_w_um", "bar_px", "um_per_px", "mag"])
def test_check_features_rejects_scale_columns(bad):
    with pytest.raises(AssertionError):
        V.check_features(["C", "Cr", bad])


def test_check_features_accepts_model_columns():
    V.check_features(["C", "Mn", "test_temperature_C", "dino_pc0", "dino_pc7"])


def test_fold_transform_uses_training_rows_only():
    rng = np.random.default_rng(3)
    tr, te = rng.normal(0, 1, (40, 5)), rng.normal(50, 1, (10, 5))
    ft = V.FoldTransform().fit(tr)
    np.testing.assert_allclose(ft.mean_, tr.mean(0))
    assert ft.transform(te).mean() > 20                         # test rows are NOT re-centred on themselves
    nan_row = np.full((1, 5), np.nan)
    assert np.isnan(V.FoldTransform(n_pcs=3).fit(tr).transform(nan_row)).all()
    assert V.FoldTransform(n_pcs=8).fit(tr[:4]).transform(tr).shape == (40, 3)   # k <= n_train - 1


# ----------------------------------------------------------------------------- UHCSDB calibration + staging
def test_uhcs_calibration_and_magnification_cross_check():
    v, s = V.uhcs_um_per_px(10.0, "um", 103, "1964X")
    assert s == "ok" and v == pytest.approx(10 / 103)
    assert V.uhcs_um_per_px(5000.0, "nm", 129, "4910x")[1] == "ok"         # 0.0388 um/px x 4910 = 190.3 (authors' row 1)
    assert V.uhcs_um_per_px(10.0, "um", 103, "98X")[1] == "scale_magnification_mismatch"
    assert V.uhcs_um_per_px(10.0, "um", 103, None)[1] == "ok"               # no magnification -> bar alone
    assert V.uhcs_um_per_px(float("nan"), "um", 103, "1964X")[1] == "no_scale_bar"
    assert V.uhcs_um_per_px(10.0, None, 103, "1964X")[1] == "no_scale_bar"
    assert V.uhcs_um_per_px(1.0, "mm", 1, None)[1] == "implausible_scale"
    assert math.isnan(V.uhcs_um_per_px(10.0, "um", 0, None)[0])


def test_uhcs_data_bar_crop(tmp_path):
    a = np.zeros((484, 645), np.uint8)
    a[-V.UHCS_BAR_PX:] = 255
    _write_png(tmp_path / "m.png", a)
    c = V.read_gray(tmp_path / "m.png", V.UHCS_BAR_PX)
    assert c.shape == (446, 645) and c.max() == 0


@pytest.mark.parametrize("shape", [(481, 645), (446, 645), (484, 644), (968, 1290)])
def test_read_uhcs_refuses_any_non_original_frame(tmp_path, shape):
    _write_png(tmp_path / "m.png", np.zeros(shape, np.uint8))     # Kaggle 481 x 645, pre-cropped, or resized copies
    assert V.read_uhcs(tmp_path / "m.png") is None


def test_read_uhcs_accepts_original_and_drops_bar(tmp_path):
    a = np.zeros(V.UHCS_DOC_SHAPE, np.uint8)
    a[-V.UHCS_BAR_PX:] = 255
    _write_png(tmp_path / "m.png", a)
    c = V.read_uhcs(tmp_path / "m.png")
    assert c.shape == (446, 645) and c.max() == 0


def _disc_field(seed: int = 0, n: int = 60, r: int = 6, size: int = 400) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = np.full((size, size), 60, np.uint8)
    yy, xx = np.mgrid[:size, :size]
    for y, x in rng.integers(r + 2, size - r - 2, (n, 2)):
        a[(yy - y) ** 2 + (xx - x) ** 2 <= r * r] = 220
    return a


def test_particle_isotropy_detects_a_resampled_copy():
    import cv2
    a = _disc_field()
    assert abs(V.particle_log_aspects(a).mean()) < 0.01                      # round carbides, square pixels
    squashed = cv2.resize(a, (400, round(400 * 0.928)), interpolation=cv2.INTER_AREA)
    assert V.particle_log_aspects(squashed).mean() < -V.UHCS_ISOTROPY_TOL    # the Kaggle copy's signature


def test_image_cluster_bootstrap_pools_particles_and_resamples_images():
    per = [np.full(90, -0.1), np.full(10, 0.1), np.array([])]            # one big image dominates the pooled mean
    b = V.image_cluster_bootstrap(per, n_boot=2000, seed=1)
    assert b["pooled_mean"] == pytest.approx(-0.08)                         # (90 * -0.1 + 10 * 0.1) / 100
    assert b["images"] == 3 and b["images_without_particles"] == 1
    assert b["ci95"][0] <= -0.08 <= b["ci95"][1] and b["se"] > 0             # image-to-image spread, not particle count
    assert V.image_cluster_bootstrap(per, n_boot=2000, seed=1) == b          # seeded -> reproducible
    assert V.image_cluster_bootstrap([np.full(50, 0.2)] * 4)["se"] == 0      # identical images -> no uncertainty
    assert math.isnan(V.image_cluster_bootstrap([np.array([])])["pooled_mean"])


def test_stage_uhcs_is_zip_slip_safe(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "UHCS_IMG_DIR", tmp_path / "micrographs")
    z = tmp_path / "m.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("micrographs/micrograph1.tif", b"x")
        f.writestr("../../evil/micrograph2.png", b"y")
        f.writestr("micrographs/readme.txt", b"z")
    V.stage_uhcs(z)
    assert sorted(p.name for p in (tmp_path / "micrographs").iterdir()) == ["micrograph1.tif", "micrograph2.png"]
    assert not (tmp_path.parent / "evil").exists()


def test_stretch_range():
    s = V.stretch(np.arange(1000, dtype=np.uint16).reshape(25, 40))
    assert s.dtype == np.float32 and s.min() == 0 and s.max() == 1


# ----------------------------------------------------------------------------- DINOv2 on GPU (WSL only)
def test_dinov2_embeds_patches():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    try:
        V.load_model()
    except OSError as e:
        pytest.skip(f"DINOv2 weights not cached: {e}")
    x = np.random.default_rng(4).random((5, P, P)).astype(np.float32)
    e1, e2 = V.embed_patches(x), V.embed_patches(x)
    assert e1.shape == (5, 384) and np.isfinite(e1).all()
    np.testing.assert_allclose(e1, e2, atol=1e-3)
