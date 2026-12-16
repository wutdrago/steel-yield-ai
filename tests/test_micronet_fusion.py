"""Tests for src/04_train_fusion.py (audit 905d370 finding 7): training-fold-only histogram references and the
content-keyed embedding cache. Synthetic images + a fake embedder only: no MicroNet, no GPU, no NETL data."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("xgboost")
pytest.importorskip("sklearn.decomposition")
pytest.importorskip("skimage.restoration")

SRC = Path(__file__).resolve().parents[1] / "src"
_spec = importlib.util.spec_from_file_location("fusion04_test", SRC / "04_train_fusion.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)


def _gray(level: int, spread: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(level, spread, (24, 24)), 0, 255).astype(np.uint8)


def _fixture(tmp_path: Path, monkeypatch, levels: dict[str, list[int]]):
    """Write images for heats -> brightness levels under tmp_path; return (imgs, info) as run_b1 builds them."""
    monkeypatch.setattr(F, "ROOT", tmp_path)
    rows = []
    for heat, lv in levels.items():
        for j, level in enumerate(lv):
            rel = f"clean/{heat}/{j}.png"
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(tmp_path / rel), _gray(level, 12, 100 * ord(heat[0]) + j))
            rows.append({"image_id": f"{heat}/{j}", "heat_id": heat, "clean_path": rel})
    imgs = pd.DataFrame(rows)
    return imgs, F.image_info(imgs)


# ----------------------------------------------------------------------------- fold isolation
def test_reference_never_comes_from_the_held_out_heat(tmp_path, monkeypatch):
    # heat B sits at the cohort median, so a cohort-wide choice (the pre-audit behaviour) picks a B image
    imgs, info = _fixture(tmp_path, monkeypatch, {"A": [60, 70], "B": [118, 120, 122], "C": [170, 180]})
    cdfs = np.stack(info.cdf.to_numpy())
    assert imgs.heat_id[F.choose_reference(cdfs)] == "B"           # what the old global selection did
    refs = F.fold_references(cdfs, imgs.heat_id.to_numpy(), ["A", "B", "C"])
    for held, r in refs.items():
        assert imgs.heat_id[r] != held, (held, imgs.image_id[r])


def test_held_out_pixels_do_not_change_that_folds_reference(tmp_path, monkeypatch):
    base = {"A": [60, 70], "B": [118, 120, 122], "C": [170, 180], "D": [100, 140]}
    imgs, info = _fixture(tmp_path / "one", monkeypatch, base)
    r1 = F.plan_references("reordered", imgs, info, {"v": list(base)})["v"]
    changed = {**base, "B": [5, 250, 30]}                         # only the held-out heat's images change
    imgs2, info2 = _fixture(tmp_path / "two", monkeypatch, changed)
    r2 = F.plan_references("reordered", imgs2, info2, {"v": list(base)})["v"]
    assert imgs.image_id[r1["B"]] == imgs2.image_id[r2["B"]]
    assert info.sha[r1["B"]] == info2.sha[r2["B"]]                 # the very same reference pixels


def test_view_restricts_reference_candidates(tmp_path, monkeypatch):
    imgs, info = _fixture(tmp_path, monkeypatch, {"A": [60, 70], "B": [118, 120], "C": [170, 180], "X": [119, 121]})
    refs = F.plan_references("histmatch", imgs, info, {"clean": ["A", "B", "C"]})["clean"]
    assert all(imgs.heat_id[r] in {"A", "B", "C"} for r in refs.values())     # heats outside the view never used


def test_stretch_mode_needs_no_reference(tmp_path, monkeypatch):
    imgs, info = _fixture(tmp_path, monkeypatch, {"A": [60], "B": [120]})
    assert F.plan_references("stretch", imgs, info, {"v": ["A", "B"]}) == {"v": {"A": None, "B": None}}


# ----------------------------------------------------------------------------- content-keyed cache
class FakeEmbedder:
    """Deterministic stand-in for MicroNet: features = (mean, std) of the preprocessed image (+ reference mean)."""

    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, paths, mode, ref):
        self.calls.append(list(paths))
        out = []
        for p in paths:
            x = cv2.imread(str(F.ROOT / p), cv2.IMREAD_GRAYSCALE).astype(np.float32)
            out.append([x.mean(), x.std(), 0.0 if ref is None else float(np.mean(ref))])
        return np.array(out, np.float32)


def test_cache_reuses_unchanged_images_and_recomputes_changed_pixels(tmp_path, monkeypatch):
    imgs, info = _fixture(tmp_path, monkeypatch, {"A": [60, 70], "B": [120, 130]})
    cache, fake = tmp_path / "cache", FakeEmbedder()
    e1 = F.embeddings_for_reference(imgs, info, "reordered", 0, "model-1", fake, cache)
    assert len(fake.calls) == 1 and len(fake.calls[0]) == 4
    e2 = F.embeddings_for_reference(imgs, info, "reordered", 0, "model-1", fake, cache)
    assert len(fake.calls) == 1 and np.array_equal(e1, e2)                    # pure cache hit
    assert cv2.imwrite(str(tmp_path / imgs.clean_path[3]), _gray(200, 5, 9))   # same file name, new pixels
    info2 = F.image_info(imgs)
    e3 = F.embeddings_for_reference(imgs, info2, "reordered", 0, "model-1", fake, cache)
    assert fake.calls[-1] == [imgs.clean_path[3]]                               # only the changed image
    assert np.array_equal(e3[:3], e1[:3]) and e3[3, 0] == pytest.approx(F.image_info(imgs).raw_mean[3], abs=0.5)


@pytest.mark.parametrize("change", ["model", "reference", "mode"])
def test_cache_is_bound_to_model_reference_and_preprocessing(tmp_path, monkeypatch, change):
    imgs, info = _fixture(tmp_path, monkeypatch, {"A": [60, 70], "B": [120, 130]})
    cache, fake = tmp_path / "cache", FakeEmbedder()
    F.embeddings_for_reference(imgs, info, "reordered", 0, "model-1", fake, cache)
    args = {"model": ("reordered", 0, "model-2"), "reference": ("reordered", 2, "model-1"),
            "mode": ("histmatch", 0, "model-1")}[change]
    F.embeddings_for_reference(imgs, info, args[0], args[1], args[2], fake, cache)
    assert len(fake.calls) == 2 and len(fake.calls[1]) == 4                   # nothing reused


def test_heat_mapping_comes_from_current_metadata_not_the_cache(tmp_path, monkeypatch):
    imgs, info = _fixture(tmp_path, monkeypatch, {"A": [60, 70], "B": [120, 130]})
    cache, fake = tmp_path / "cache", FakeEmbedder()
    emb = F.embeddings_for_reference(imgs, info, "stretch", None, "m", fake, cache)
    moved = imgs.assign(heat_id=["A", "B", "B", "B"])                          # image A/1 reassigned to heat B
    emb2 = F.embeddings_for_reference(moved, F.image_info(moved), "stretch", None, "m", fake, cache)
    assert len(fake.calls) == 1 and np.array_equal(emb, emb2)                 # vectors reused ...
    e_old, _ = F.heat_tables(emb, imgs.heat_id)
    e_new, c_new = F.heat_tables(emb2, moved.heat_id, info.raw_mean, info.raw_std)
    assert e_new.loc["A"].tolist() == emb[0].tolist()                          # ... but grouped by the NEW heats
    assert e_new.loc["B"].tolist() == np.median(emb[1:], axis=0).tolist()
    assert e_old.loc["A"].tolist() != e_new.loc["A"].tolist()
    assert c_new.loc["A", "img_raw_mean"] == pytest.approx(info.raw_mean[0])


def test_loho_uses_each_folds_own_table():
    """A dict extra must give every held-out heat its own (fold-reference) embedding table."""
    rng = np.random.default_rng(0)
    heats = [f"H{i}" for i in range(6)]
    df = pd.DataFrame({F.GROUP: np.repeat(heats, 2), F.TARGET: rng.normal(500, 50, 12), F.TEMP: np.tile([25.0, 600.0], 6)})
    tab = pd.DataFrame(rng.normal(size=(6, 5)), index=heats)
    same = F.loho(df, [F.TEMP], ("pca", tab))
    as_dict = F.loho(df, [F.TEMP], ("pca", {h: tab for h in heats}))
    np.testing.assert_allclose(same, as_dict)
    other = {h: (tab if h != "H0" else tab * -3.0 + 7.0) for h in heats}
    diff = F.loho(df, [F.TEMP], ("pca", other))
    held0 = df[F.GROUP].to_numpy() == "H0"
    np.testing.assert_allclose(diff[~held0], same[~held0])                     # other folds untouched
