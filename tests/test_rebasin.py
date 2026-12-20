"""Exact symmetry-invariance, REPAIR, and task-merging tests for rebasin-lab."""

from __future__ import annotations

import numpy as np
import torch

from rebasin_lab.models import MiniTransformer, ReLUMLP
from rebasin_lab.symmetry import (
    apply_mlp_permutations,
    apply_repair,
    apply_transformer_permutations,
    interpolate_mlp,
    merge_task_vectors,
    mlp_weight_matching,
    transformer_weight_matching,
)


def test_mlp_permutation_exact_function_invariance() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = ReLUMLP(in_dim=16, width=24, depth=3, num_classes=5).eval()
    x = torch.randn(32, 16)
    perms = [rng.permutation(24) for _ in range(3)]
    m_p = apply_mlp_permutations(m, perms).eval()
    with torch.no_grad():
        assert torch.allclose(m(x), m_p(x), atol=1e-5)
    # Weight matching recovers exact identity permutation when applied to permuted twin!
    rec = mlp_weight_matching(m, m_p, max_iter=20, seed=0)
    m_rec = apply_mlp_permutations(m_p, rec)
    with torch.no_grad():
        mid = interpolate_mlp(m, m_rec, 0.5)
        assert torch.allclose(m(x), mid(x), atol=1e-4)


def test_transformer_head_and_ffn_permutation_exact_invariance() -> None:
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    m = MiniTransformer(vocab_size=12, seq_len=8, d_model=32, n_heads=4, d_ff=64, n_layers=2, num_classes=4).eval()
    toks = torch.randint(0, 12, (16, 8))
    hp = [rng.permutation(4) for _ in range(2)]
    fp = [rng.permutation(64) for _ in range(2)]
    m_p = apply_transformer_permutations(m, hp, fp).eval()
    with torch.no_grad():
        assert torch.allclose(m(toks), m_p(toks), atol=1e-5)
    hp_r, fp_r = transformer_weight_matching(m, m_p)
    m_rec = apply_transformer_permutations(m_p, hp_r, fp_r).eval()
    with torch.no_grad():
        assert torch.allclose(m(toks), m_rec(toks), atol=1e-5)


def test_repair_restores_preactivation_variance() -> None:
    torch.manual_seed(2)
    ma = ReLUMLP(12, 32, 3, 4).eval()
    mb = ReLUMLP(12, 32, 3, 4).eval()
    x = torch.randn(128, 12)
    mid = interpolate_mlp(ma, mb, 0.5)
    _, before, after = apply_repair(mid, ma, mb, x, alpha=0.5)
    # Naive midpoint shrinks variance severely; REPAIR restores ratio close to 1.0!
    assert before[-1] < 0.7
    assert all(abs(r - 1.0) < 0.15 for r in after)


def test_merge_methods_run_and_preserve_shape() -> None:
    torch.manual_seed(3)
    base = ReLUMLP(8, 16, 2, 3)
    m1 = ReLUMLP(8, 16, 2, 3)
    m2 = ReLUMLP(8, 16, 2, 3)
    x = torch.randn(10, 8)
    for meth in ("naive_avg", "task_arithmetic", "ties", "dare"):
        mm = merge_task_vectors(base, [m1, m2], meth, scale=0.5, density=0.5)
        assert mm(x).shape == (10, 3)
