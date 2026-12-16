"""Tests for src/11_multilab_attention_mil.py. Synthetic tensors only; no data, no GPU, no DINOv2.

Runs anywhere torch imports (python -m pytest tests -q): the Windows .venv has CPU torch, WSL has CUDA torch.
The GatedAttentionPool contract tests fail until GatedAttentionPool.forward is implemented (TODO(human)).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

SRC = Path(__file__).resolve().parents[1] / "src"
_spec = importlib.util.spec_from_file_location("mil11", SRC / "11_multilab_attention_mil.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

D = 16
ATOL = 1e-6


def _pool(seed=0, d=D):
    torch.manual_seed(seed)
    return M.GatedAttentionPool(d, attn_dim=8).eval()


def _bags(sizes, seed=0, d=D):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((n, d)).astype(np.float32) for n in sizes]


# ----------------------------------------------------------------------------- GatedAttentionPool contract
def test_weights_nonnegative_and_sum_to_one():
    X, mask = M.pad_bags(_bags([5, 9, 3]))
    with torch.no_grad():
        z, a = _pool()(X, mask)
    assert z.shape == (3, D) and a.shape == (3, 9)
    assert torch.all(a >= 0)
    torch.testing.assert_close(a.sum(1), torch.ones(3), atol=ATOL, rtol=0)


def test_no_mask_means_all_real():
    X = torch.randn(2, 6, D)
    with torch.no_grad():
        z1, a1 = _pool()(X)
        z2, a2 = _pool()(X, torch.ones(2, 6, dtype=torch.bool))
    torch.testing.assert_close(z1, z2)
    torch.testing.assert_close(a1, a2)


def test_padding_gets_exactly_zero_weight_and_does_not_change_the_bag():
    bags = _bags([4, 11])                 # bag 0 is padded with 7 zero rows
    X, mask = M.pad_bags(bags)
    X[0, 4:] = 1e3                        # padded content must be irrelevant, whatever it holds
    pool = _pool()
    with torch.no_grad():
        z, a = pool(X, mask)
        z_alone, a_alone = pool(torch.from_numpy(bags[0])[None])
    assert torch.all(a[0, 4:] == 0.0)     # strictly 0.0, not merely small
    torch.testing.assert_close(a[0, :4], a_alone[0], atol=ATOL, rtol=0)
    torch.testing.assert_close(z[0], z_alone[0], atol=ATOL, rtol=1e-5)


def test_single_patch_bag():
    h = torch.randn(1, 1, D)
    with torch.no_grad():
        z, a = _pool()(h, torch.ones(1, 1, dtype=torch.bool))
    assert a.shape == (1, 1) and a.item() == pytest.approx(1.0, abs=ATOL)
    torch.testing.assert_close(z, h[:, 0], atol=ATOL, rtol=0)
    assert torch.isfinite(z).all()


def test_single_real_patch_in_padded_bag():
    X, mask = M.pad_bags(_bags([1, 6]))
    with torch.no_grad():
        z, a = _pool()(X, mask)
    assert a[0, 0].item() == pytest.approx(1.0, abs=ATOL) and torch.all(a[0, 1:] == 0.0)
    torch.testing.assert_close(z[0], X[0, 0], atol=ATOL, rtol=0)


def test_permutation_invariance():
    h = torch.randn(1, 12, D)
    perm = torch.randperm(12, generator=torch.Generator().manual_seed(3))
    pool = _pool()
    with torch.no_grad():
        z, a = pool(h)
        zp, ap = pool(h[:, perm])
    torch.testing.assert_close(zp, z, atol=ATOL, rtol=1e-5)        # same pooled vector (float-summation tolerance)
    torch.testing.assert_close(ap, a[:, perm], atol=ATOL, rtol=0)  # weights travel with their patches


def test_permutation_invariance_with_padding():
    X, mask = M.pad_bags(_bags([5, 8]))
    perm = torch.randperm(8, generator=torch.Generator().manual_seed(7))   # moves padding into the middle of bag 0
    pool = _pool()
    with torch.no_grad():
        z, _ = pool(X, mask)
        zp, ap = pool(X[:, perm], mask[:, perm])
    torch.testing.assert_close(zp, z, atol=ATOL, rtol=1e-5)
    assert torch.all(ap[~mask[:, perm]] == 0.0)


def test_gradients_finite_with_padding():
    X, mask = M.pad_bags(_bags([2, 7]))
    X.requires_grad_(True)
    pool = M.GatedAttentionPool(D, attn_dim=8)
    z, _ = pool(X, mask)
    z.sum().backward()
    assert torch.isfinite(X.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in pool.parameters())


# ----------------------------------------------------------------------------- scaffold (independent of the TODO)
def test_pad_bags_shapes_and_mask():
    X, mask = M.pad_bags(_bags([3, 1, 5]))
    assert X.shape == (3, 5, D) and mask.dtype == torch.bool
    assert mask.sum(1).tolist() == [3, 1, 5]
    assert torch.all(X[~mask] == 0)


def test_pad_bags_refuses_empty_bag():
    with pytest.raises(ValueError, match="empty bag"):
        M.pad_bags([np.zeros((0, D), np.float32), np.ones((2, D), np.float32)])


def test_drop_patches_keeps_at_least_one_real_patch():
    _, mask = M.pad_bags(_bags([1, 4, 30]))
    gen = torch.Generator().manual_seed(0)
    for _ in range(50):
        keep = M.drop_patches(mask, 0.95, gen)
        assert torch.all(keep.sum(1) >= 1)
        assert not torch.any(keep & ~mask)          # never "keeps" padding


def test_attention_stats():
    u = M.attention_stats(np.full(8, 1 / 8))
    assert u["eff_patches"] == pytest.approx(8) and u["norm_entropy"] == pytest.approx(1.0)
    one = M.attention_stats(np.array([1.0, 0.0, 0.0]))
    assert one["eff_patches"] == pytest.approx(1.0) and one["norm_entropy"] == pytest.approx(0.0)


def test_prep_tab_uses_training_stats_and_flags_missing():
    tr = np.array([[1.0, np.nan], [3.0, 2.0]])
    mu, sd = np.nanmean(tr, 0), np.nanstd(tr, 0)
    nan_cols = np.where(np.isnan(tr).any(0))[0]
    out = M.prep_tab(np.array([[5.0, np.nan]]), mu, sd, nan_cols)
    assert out.shape == (1, 3)
    assert out[0, 0] == pytest.approx((5 - 2) / 1) and out[0, 1] == 0.0 and out[0, 2] == 1.0


def test_epfl_grid_counts_match_inspection():
    """Regression of the 2026-12-15 inspection: SE image (H, W, um/px) -> patches at 0.50 / 0.25 / 0.10 um/px."""
    cases = {(704, 1024, 0.2780): (2, 15, 0), (704, 1024, 0.1985): (1, 6, 0), (704, 1024, 0.3968): (6, 0, 0),
             (704, 1024, 0.1852): (1, 6, 0), (1408, 2048, 0.1737): (6, 24, 0), (1408, 2048, 0.3470): (24, 96, 0),
             (1408, 2048, 0.1390): (2, 15, 96)}
    for (h, w, mpp), want in cases.items():
        got = M.grid_counts(h, w, mpp)
        assert tuple(got[f"patches@{t}"] for t in M.INSPECT_TARGETS) == want, (h, w, mpp)


def test_mil_never_sees_scale_columns():
    with pytest.raises(AssertionError):
        M.V10.check_features(["C", "test_temperature_C", "microns_per_px"])


def test_fit_mil_end_to_end_tiny():
    """Synthetic smoke of the training loop: fits, attention sums to 1, predictions finite. Needs forward()."""
    rng = np.random.default_rng(0)
    bags, ys = [], []
    for i in range(12):
        n_sig = rng.integers(1, 4)
        b = rng.standard_normal((10, D)).astype(np.float32) * 0.1
        b[:n_sig, 0] += 3.0                         # signal patches: feature 0 high
        bags.append(b)
        ys.append(100.0 * n_sig)
    heat = np.array([f"h{i}" for i in range(12)])
    tab = np.zeros((12, 2))
    cfg = {**M.MIL_CFG, "max_epochs": 150, "input_dropout": 0.0, "patch_dropout": 0.0}
    fm = M.fit_mil(bags, heat, tab, np.array(ys), np.arange(12), seed=0, cfg=cfg, device="cpu")
    att = fm.attention(bags)
    assert all(a.shape == (10,) and abs(a.sum() - 1) < 1e-5 for a in att)
    pred = fm.predict(bags, tab, np.arange(12))
    assert np.isfinite(pred).all()
