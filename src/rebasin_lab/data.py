"""Self-contained procedural vision-glyph and algorithmic sequence datasets (zero downloads)."""

from __future__ import annotations

import numpy as np
import torch


def _render_glyph(cls: int, size: int, dx: int, dy: int, scale: float, thickness: float) -> np.ndarray:
    """Render one of 10 distinct 2D geometric glyphs on a (size, size) grid with shift/scale jitter."""
    c = np.linspace(-1.0, 1.0, size)
    gx, gy = np.meshgrid(c, c, indexing="xy")
    x = (gx - dx * 0.14) / scale
    y = (gy - dy * 0.14) / scale
    t = thickness

    if cls == 0:  # Circle ring
        d = np.abs(np.hypot(x, y) - 0.58)
    elif cls == 1:  # Plus cross
        d = np.minimum(np.maximum(np.abs(x), np.abs(y) - 0.72), np.maximum(np.abs(y), np.abs(x) - 0.72))
        d = np.where((np.abs(x) <= 0.72) & (np.abs(y) <= 0.72), np.minimum(np.abs(x), np.abs(y)), np.hypot(np.maximum(np.abs(x) - 0.72, 0), np.maximum(np.abs(y) - 0.72, 0)))
    elif cls == 2:  # X diagonal cross
        u = (x + y) / np.sqrt(2.0)
        v = (x - y) / np.sqrt(2.0)
        d = np.minimum(np.abs(u), np.abs(v))
        d = np.where(np.maximum(np.abs(x), np.abs(y)) <= 0.72, d, 1.0)
    elif cls == 3:  # Hollow square frame
        box = np.maximum(np.abs(x), np.abs(y))
        d = np.abs(box - 0.56)
    elif cls == 4:  # Horizontal double bars
        d = np.minimum(np.abs(y - 0.36), np.abs(y + 0.36))
        d = np.where(np.abs(x) <= 0.70, d, 1.0)
    elif cls == 5:  # Vertical double bars
        d = np.minimum(np.abs(x - 0.36), np.abs(x + 0.36))
        d = np.where(np.abs(y) <= 0.70, d, 1.0)
    elif cls == 6:  # Diamond outline
        d = np.abs(np.abs(x) + np.abs(y) - 0.72) / np.sqrt(2.0)
    elif cls == 7:  # L-shape
        d1 = np.where((y >= -0.65) & (y <= 0.65), np.abs(x + 0.42), 1.0)
        d2 = np.where((x >= -0.45) & (x <= 0.65), np.abs(y + 0.52), 1.0)
        d = np.minimum(d1, d2)
    elif cls == 8:  # T-shape
        d1 = np.where(np.abs(x) <= 0.68, np.abs(y - 0.48), 1.0)
        d2 = np.where((y >= -0.68) & (y <= 0.48), np.abs(x), 1.0)
        d = np.minimum(d1, d2)
    else:  # Centered dot + outer corner dots
        d0 = np.hypot(x, y) - 0.20
        d1 = np.hypot(np.abs(x) - 0.55, np.abs(y) - 0.55)
        d = np.minimum(np.maximum(d0, 0.0), d1)
    img = np.exp(-((d / t) ** 2))
    return img.astype(np.float32)


def make_glyph_dataset(
    n_train: int = 4000,
    n_test: int = 1000,
    size: int = 12,
    noise_std: float = 0.28,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate flattened 10-class noisy geometric glyph dataset (144 dims -> 10 classes)."""
    rng = np.random.default_rng(seed)

    def _build(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        xs = np.zeros((n, size * size), dtype=np.float32)
        ys = np.zeros(n, dtype=np.int64)
        for i in range(n):
            c = i % 10
            dx = int(rng.integers(-1, 2))
            dy = int(rng.integers(-1, 2))
            sc = float(rng.uniform(0.78, 1.22))
            th = float(rng.uniform(0.14, 0.25))
            img = _render_glyph(c, size, dx, dy, sc, th)
            # Random intensity gain + additive noise.
            img = img * float(rng.uniform(0.75, 1.25)) + rng.normal(0.0, noise_std, size=img.shape)
            xs[i] = img.ravel()
            ys[i] = c
        perm = rng.permutation(n)
        return torch.from_numpy(xs[perm]), torch.from_numpy(ys[perm])

    x_tr, y_tr = _build(n_train)
    x_te, y_te = _build(n_test)
    # Standardize using train stats only.
    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, keepdim=True).clamp_min(1e-4)
    return (x_tr - mu) / sd, y_tr, (x_te - mu) / sd, y_te


def make_sequence_task(
    n_train: int = 3600,
    n_test: int = 900,
    vocab_size: int = 16,
    seq_len: int = 12,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Algorithmic sequence classification task for MiniTransformer (6 classes).

    Combines positional token comparisons and modular token-sum parity to force genuine
    multi-head attention routing (not bag-of-tokens shortcuts).
    """
    rng = np.random.default_rng(seed)

    def _build(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        toks = rng.integers(0, vocab_size, size=(n, seq_len), dtype=np.int64)
        # Class depends on relative order of first/last tokens + parity of middle slice sum.
        diff_fl = (toks[:, -1] > toks[:, 0]).astype(np.int64)  # 0 or 1
        mid_mod = (toks[:, 2:6].sum(axis=1) % 3).astype(np.int64)  # 0, 1, 2
        y = diff_fl * 3 + mid_mod  # 6 balanced classes
        return torch.from_numpy(toks), torch.from_numpy(y)

    return _build(n_train) + _build(n_test)
