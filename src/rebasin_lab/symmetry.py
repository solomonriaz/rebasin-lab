"""Exact permutation matching (Git Re-Basin), REPAIR variance correction, Transformer head/FFN
alignment, and model-merging algorithms (Linear Soup, Task Arithmetic, TIES, DARE).
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from rebasin_lab.models import MiniTransformer, ReLUMLP

# ---------------------------------------------------------------------------
# MLP Exact Permutation Application & Matching (Weight + Activation)
# ---------------------------------------------------------------------------


@torch.no_grad()
def apply_mlp_permutations(model: ReLUMLP, perms: list[np.ndarray]) -> ReLUMLP:
    """Apply hidden-layer permutations [P_0, ..., P_{L-1}] to model B (function-preserving!).

    For each hidden layer l:
        W_l <- P_l W_l,   b_l <- P_l b_l,   W_{l+1} <- W_{l+1} P_l^T
    """
    out = copy.deepcopy(model)
    for layer_i, p in enumerate(perms):
        idx = torch.as_tensor(p, dtype=torch.long, device=out.layers[layer_i].weight.device)
        out.layers[layer_i].weight.copy_(out.layers[layer_i].weight.index_select(0, idx))
        if out.layers[layer_i].bias is not None:
            out.layers[layer_i].bias.copy_(out.layers[layer_i].bias.index_select(0, idx))
        out.layers[layer_i + 1].weight.copy_(out.layers[layer_i + 1].weight.index_select(1, idx))
    return out


@torch.no_grad()
def mlp_weight_matching(
    model_a: ReLUMLP,
    model_b: ReLUMLP,
    max_iter: int = 30,
    seed: int = 0,
    record_trace: bool = False,
) -> list[np.ndarray] | tuple[list[np.ndarray], list[list[np.ndarray]]]:
    """Git Re-Basin coordinate-descent Weight Matching (Ainsworth et al. 2023) via Hungarian LSA."""
    rng = np.random.default_rng(seed)
    depth = model_a.depth
    width = model_a.width
    perms = [np.arange(width, dtype=np.int64) for _ in range(depth)]
    trace = [[p.copy() for p in perms]] if record_trace else None

    wa = [ly.weight.detach().cpu().numpy().astype(np.float64) for ly in model_a.layers]
    ba = [ly.bias.detach().cpu().numpy().astype(np.float64) for ly in model_a.layers]
    wb = [ly.weight.detach().cpu().numpy().astype(np.float64) for ly in model_b.layers]
    bb = [ly.bias.detach().cpu().numpy().astype(np.float64) for ly in model_b.layers]

    for _it in range(max_iter):
        changed = False
        order = rng.permutation(depth)
        for li in order:
            # Objective contribution of P_li:
            #   <W_a[l], P_l W_b[l] P_{l-1}^T> + <b_a[l], P_l b_b[l]> + <W_a[l+1], P_{l+1} W_b[l+1] P_l^T>
            w_b_in = wb[li][:, perms[li - 1]] if li > 0 else wb[li]
            sim = wa[li] @ w_b_in.T + np.outer(ba[li], bb[li])
            w_b_out = wb[li + 1][perms[li + 1], :] if li + 1 < depth else wb[li + 1]
            sim += wa[li + 1].T @ w_b_out
            _, col_ind = linear_sum_assignment(-sim)
            if not np.array_equal(col_ind, perms[li]):
                perms[li] = col_ind.astype(np.int64)
                changed = True
        if record_trace and trace is not None:
            trace.append([p.copy() for p in perms])
        if not changed:
            break

    if record_trace and trace is not None:
        return perms, trace
    return perms


@torch.no_grad()
def mlp_activation_matching(
    model_a: ReLUMLP,
    model_b: ReLUMLP,
    x_calib: torch.Tensor,
) -> list[np.ndarray]:
    """Cross-correlation Hungarian Activation Matching on unlabeled calibration data."""
    model_a.eval()
    model_b.eval()
    _, _, posts_a = model_a.forward_with_acts(x_calib)
    _, _, posts_b = model_b.forward_with_acts(x_calib)
    perms = []
    for ha, hb in zip(posts_a, posts_b, strict=True):
        a = ha.detach().cpu().numpy().astype(np.float64)
        b = hb.detach().cpu().numpy().astype(np.float64)
        # Pearson correlation matrix (robust to scale differences between seeds).
        ac = a - a.mean(axis=0, keepdims=True)
        bc = b - b.mean(axis=0, keepdims=True)
        an = ac / np.maximum(np.linalg.norm(ac, axis=0, keepdims=True), 1e-8)
        bn = bc / np.maximum(np.linalg.norm(bc, axis=0, keepdims=True), 1e-8)
        corr = an.T @ bn
        _, col_ind = linear_sum_assignment(-corr)
        perms.append(col_ind.astype(np.int64))
    return perms


@torch.no_grad()
def interpolate_mlp(model_a: ReLUMLP, model_b: ReLUMLP, alpha: float) -> ReLUMLP:
    out = copy.deepcopy(model_a)
    out.reset_repairs()
    for pa, pb, po in zip(model_a.parameters(), model_b.parameters(), out.parameters(), strict=True):
        po.copy_((1.0 - alpha) * pa + alpha * pb)
    return out


@torch.no_grad()
def apply_repair(
    merged: ReLUMLP,
    model_a: ReLUMLP,
    model_b: ReLUMLP,
    x_calib: torch.Tensor,
    alpha: float = 0.5,
) -> tuple[ReLUMLP, list[float], list[float]]:
    """REPAIR (Jordan et al. 2023): renormalize merged pre-activations to match interpolated stats.

    Returns (repaired_model, pre_variance_ratio_before, pre_variance_ratio_after).
    """
    model_a.eval()
    model_b.eval()
    rep = copy.deepcopy(merged)
    rep.reset_repairs()

    _, pre_a, _ = model_a.forward_with_acts(x_calib)
    _, pre_b, _ = model_b.forward_with_acts(x_calib)
    _, pre_m_raw, _ = rep.forward_with_acts(x_calib)

    ratios_before = []
    ratios_after = []
    # Fit layer-by-layer sequentially so downstream layers receive corrected inputs.
    h = x_calib
    for i in range(rep.depth):
        ma = pre_a[i].mean(dim=0)
        sa = pre_a[i].std(dim=0)
        mb = pre_b[i].mean(dim=0)
        sb = pre_b[i].std(dim=0)
        m_tgt = (1.0 - alpha) * ma + alpha * mb
        s_tgt = (1.0 - alpha) * sa + alpha * sb

        raw_pre = rep.layers[i](h)
        m_src = raw_pre.mean(dim=0)
        s_src = raw_pre.std(dim=0)

        ratio_b = float((pre_m_raw[i].var(dim=0).mean() / ((0.5 * (sa**2 + sb**2)).mean().clamp_min(1e-8))).item())
        ratios_before.append(ratio_b)
        rep.repairs[i].set_stats(m_src, s_src, m_tgt, s_tgt)
        fixed_pre = rep.repairs[i](raw_pre)
        ratio_a = float((fixed_pre.var(dim=0).mean() / ((0.5 * (sa**2 + sb**2)).mean().clamp_min(1e-8))).item())
        ratios_after.append(ratio_a)
        h = torch.relu(fixed_pre)

    return rep, ratios_before, ratios_after


# ---------------------------------------------------------------------------
# MiniTransformer Exact Attention-Head + FFN-Neuron Permutation Surgery
# ---------------------------------------------------------------------------


@torch.no_grad()
def apply_transformer_permutations(
    model: MiniTransformer,
    head_perms: list[np.ndarray],
    ffn_perms: list[np.ndarray],
) -> MiniTransformer:
    """Apply exact function-preserving head and FFN-neuron permutations to every Transformer block."""
    out = copy.deepcopy(model)
    for blk, hp, fp in zip(out.blocks, head_perms, ffn_perms, strict=True):
        h_dim = blk.head_dim
        n_h = blk.n_heads
        # Expand head permutation to full d_model indices.
        idx_h = torch.as_tensor(
            np.concatenate([np.arange(h * h_dim, (h + 1) * h_dim) for h in hp]),
            dtype=torch.long,
            device=blk.wq.weight.device,
        )
        assert idx_h.numel() == n_h * h_dim
        blk.wq.weight.copy_(blk.wq.weight.index_select(0, idx_h))
        blk.wk.weight.copy_(blk.wk.weight.index_select(0, idx_h))
        blk.wv.weight.copy_(blk.wv.weight.index_select(0, idx_h))
        blk.wo.weight.copy_(blk.wo.weight.index_select(1, idx_h))

        idx_f = torch.as_tensor(fp, dtype=torch.long, device=blk.fc1.weight.device)
        blk.fc1.weight.copy_(blk.fc1.weight.index_select(0, idx_f))
        blk.fc1.bias.copy_(blk.fc1.bias.index_select(0, idx_f))
        blk.fc2.weight.copy_(blk.fc2.weight.index_select(1, idx_f))
    return out


@torch.no_grad()
def transformer_weight_matching(
    model_a: MiniTransformer,
    model_b: MiniTransformer,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Exact Hungarian matching over attention heads (Q/K/V/O blocks) and FFN neurons per layer."""
    head_perms: list[np.ndarray] = []
    ffn_perms: list[np.ndarray] = []
    for ba, bb in zip(model_a.blocks, model_b.blocks, strict=True):
        n_h = ba.n_heads
        hd = ba.head_dim
        # Build (n_h, n_h) similarity summing dot products across Q, K, V rows and O cols!
        sim_h = np.zeros((n_h, n_h), dtype=np.float64)
        q_a = ba.wq.weight.detach().cpu().numpy().reshape(n_h, hd, -1)
        k_a = ba.wk.weight.detach().cpu().numpy().reshape(n_h, hd, -1)
        v_a = ba.wv.weight.detach().cpu().numpy().reshape(n_h, hd, -1)
        o_a = ba.wo.weight.detach().cpu().numpy().reshape(-1, n_h, hd).transpose(1, 0, 2)
        q_b = bb.wq.weight.detach().cpu().numpy().reshape(n_h, hd, -1)
        k_b = bb.wk.weight.detach().cpu().numpy().reshape(n_h, hd, -1)
        v_b = bb.wv.weight.detach().cpu().numpy().reshape(n_h, hd, -1)
        o_b = bb.wo.weight.detach().cpu().numpy().reshape(-1, n_h, hd).transpose(1, 0, 2)
        for i in range(n_h):
            for j in range(n_h):
                sim_h[i, j] = (
                    np.sum(q_a[i] * q_b[j])
                    + np.sum(k_a[i] * k_b[j])
                    + np.sum(v_a[i] * v_b[j])
                    + np.sum(o_a[i] * o_b[j])
                )
        _, hp = linear_sum_assignment(-sim_h)
        head_perms.append(hp.astype(np.int64))

        # FFN hidden neuron Hungarian matching (fc1 rows + bias + fc2 cols).
        w1a = ba.fc1.weight.detach().cpu().numpy().astype(np.float64)
        b1a = ba.fc1.bias.detach().cpu().numpy().astype(np.float64)
        w2a = ba.fc2.weight.detach().cpu().numpy().astype(np.float64)
        w1b = bb.fc1.weight.detach().cpu().numpy().astype(np.float64)
        b1b = bb.fc1.bias.detach().cpu().numpy().astype(np.float64)
        w2b = bb.fc2.weight.detach().cpu().numpy().astype(np.float64)
        sim_f = w1a @ w1b.T + np.outer(b1a, b1b) + w2a.T @ w2b
        _, fp = linear_sum_assignment(-sim_f)
        ffn_perms.append(fp.astype(np.int64))

    return head_perms, ffn_perms


@torch.no_grad()
def interpolate_transformer(
    model_a: MiniTransformer, model_b: MiniTransformer, alpha: float
) -> MiniTransformer:
    out = copy.deepcopy(model_a)
    for pa, pb, po in zip(model_a.parameters(), model_b.parameters(), out.parameters(), strict=True):
        po.copy_((1.0 - alpha) * pa + alpha * pb)
    return out


# ---------------------------------------------------------------------------
# Multi-Task Model Merging (Task Arithmetic, TIES-Merging, DARE)
# ---------------------------------------------------------------------------


@torch.no_grad()
def merge_task_vectors(
    base: ReLUMLP,
    models: list[ReLUMLP],
    method: str,
    scale: float = 1.0,
    density: float = 0.4,
    seed: int = 0,
) -> ReLUMLP:
    """Merge fine-tuned models sharing a base init using Task Arithmetic, TIES, DARE, or linear avg."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    out = copy.deepcopy(base)
    out.reset_repairs()
    base_params = list(base.parameters())
    out_params = list(out.parameters())
    model_params = [list(m.parameters()) for m in models]

    for p_i, p_out in enumerate(out_params):
        p0 = base_params[p_i].detach().cpu()
        deltas = [mp[p_i].detach().cpu() - p0 for mp in model_params]
        if method == "naive_avg":
            merged_d = sum(deltas) / len(deltas)
        elif method == "task_arithmetic":
            merged_d = scale * sum(deltas)
        elif method == "ties":
            # 1. Trim bottom (1-density) magnitude entries per task vector.
            trimmed = []
            for d in deltas:
                flat = d.abs().ravel()
                k = max(1, int(round(density * flat.numel())))
                thresh = torch.kthvalue(flat, flat.numel() - k + 1).values
                trimmed.append(torch.where(d.abs() >= thresh, d, torch.zeros_like(d)))
            stack = torch.stack(trimmed, dim=0)
            # 2. Elect dominant sign by total magnitude.
            elected = torch.sign(stack.sum(dim=0))
            # 3. Disjoint mean over agreeing task vectors.
            agree = (torch.sign(stack) == elected.unsqueeze(0)) & (stack != 0)
            denom = agree.float().sum(dim=0).clamp_min(1.0)
            merged_d = scale * ((stack * agree.float()).sum(dim=0) / denom)
        elif method == "dare":
            # Drop (1-density) entries randomly and rescale by 1/density before averaging.
            dropped = []
            for d in deltas:
                mask = (torch.rand(d.shape, generator=rng) < density).float()
                dropped.append(d * mask / max(density, 1e-4))
            merged_d = scale * (sum(dropped) / len(dropped))
        else:
            raise ValueError(f"Unknown merge method: {method!r}")
        p_out.copy_((p0 + merged_d).to(p_out.device))
    return out


@torch.no_grad()
def task_vector_cosine(base: ReLUMLP, model_a: ReLUMLP, model_b: ReLUMLP) -> float:
    va = torch.cat([(pa - p0).ravel() for pa, p0 in zip(model_a.parameters(), base.parameters(), strict=True)])
    vb = torch.cat([(pb - p0).ravel() for pb, p0 in zip(model_b.parameters(), base.parameters(), strict=True)])
    return float(torch.dot(va, vb) / (va.norm() * vb.norm()).clamp_min(1e-8))
