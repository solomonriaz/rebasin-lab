"""Reproducible benchmark suite for rebasin-lab: barriers, width scaling, REPAIR variance collapse,
2D loss-landscape slices, Transformer head/FFN alignment, and multi-task model merging.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from rebasin_lab.data import make_glyph_dataset, make_sequence_task
from rebasin_lab.models import MiniTransformer, ReLUMLP
from rebasin_lab.symmetry import (
    apply_mlp_permutations,
    apply_repair,
    apply_transformer_permutations,
    interpolate_mlp,
    interpolate_transformer,
    merge_task_vectors,
    mlp_activation_matching,
    mlp_weight_matching,
    task_vector_cosine,
    transformer_weight_matching,
)


def _train_mlp(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    width: int = 128,
    depth: int = 3,
    epochs: int = 45,
    lr: float = 3e-3,
    seed: int = 0,
    init_model: ReLUMLP | None = None,
) -> ReLUMLP:
    torch.manual_seed(seed)
    model = copy.deepcopy(init_model) if init_model is not None else ReLUMLP(x_tr.shape[1], width, depth, 10)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = x_tr.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, 128):
            idx = perm[s : s + 128]
            loss = F.cross_entropy(model(x_tr[idx]), y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def _train_transformer(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    epochs: int = 32,
    seed: int = 0,
) -> MiniTransformer:
    torch.manual_seed(seed)
    model = MiniTransformer(vocab_size=16, seq_len=12, d_model=64, n_heads=4, d_ff=128, n_layers=2, num_classes=6)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = x_tr.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, 128):
            idx = perm[s : s + 128]
            loss = F.cross_entropy(model(x_tr[idx]), y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def _eval_model(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    logits = model(x)
    loss = float(F.cross_entropy(logits, y).item())
    acc = float((logits.argmax(dim=-1) == y).float().mean().item())
    return loss, acc


def _interp_curve(
    m_a: ReLUMLP, m_b: ReLUMLP, x_te: torch.Tensor, y_te: torch.Tensor, alphas: np.ndarray,
    repair_calib: torch.Tensor | None = None,
) -> dict[str, Any]:
    losses, accs = [], []
    for a in alphas:
        m = interpolate_mlp(m_a, m_b, float(a))
        if repair_calib is not None and 0.0 < a < 1.0:
            m, _, _ = apply_repair(m, m_a, m_b, repair_calib, alpha=float(a))
        lo, ac = _eval_model(m, x_te, y_te)
        losses.append(lo)
        accs.append(ac)
    end_loss = 0.5 * (losses[0] + losses[-1])
    barrier = float(max(losses) - end_loss)
    mid_acc = float(accs[len(accs) // 2])
    return {"alphas": alphas.tolist(), "losses": losses, "accs": accs, "loss_barrier": barrier, "mid_acc": mid_acc}


def _compute_2d_slice(
    m_a: ReLUMLP, m_b_raw: ReLUMLP, m_b_aln: ReLUMLP, x_te: torch.Tensor, y_te: torch.Tensor, grid_res: int = 17
) -> dict[str, Any]:
    """2D loss-landscape plane passing through theta_A (0,0), theta_B_raw (1,0), and theta_B_aligned."""
    va = torch.cat([p.detach().ravel() for p in m_a.parameters()])
    vb_r = torch.cat([p.detach().ravel() for p in m_b_raw.parameters()])
    vb_a = torch.cat([p.detach().ravel() for p in m_b_aln.parameters()])
    u = vb_r - va
    u_norm = float(u.norm().item())
    e1 = u / max(u_norm, 1e-8)
    v = vb_a - va
    v_orth = v - torch.dot(v, e1) * e1
    v_norm = float(v_orth.norm().item())
    e2 = v_orth / max(v_norm, 1e-8)

    proj_a_x = float(torch.dot(vb_a - va, e1).item() / max(u_norm, 1e-8))
    proj_a_y = float(torch.dot(vb_a - va, e2).item() / max(u_norm, 1e-8))

    xs = np.linspace(-0.25, 1.25, grid_res)
    ys = np.linspace(-0.25, max(1.15, proj_a_y + 0.25), grid_res)
    z = np.zeros((len(ys), len(xs)), dtype=np.float32)

    m_tmp = copy.deepcopy(m_a)
    m_tmp.reset_repairs()
    shapes = [p.shape for p in m_tmp.parameters()]
    sizes = [p.numel() for p in m_tmp.parameters()]

    with torch.no_grad():
        for yi, cy in enumerate(ys):
            for xi, cx in enumerate(xs):
                vec = va + (cx * u_norm) * e1 + (cy * u_norm) * e2
                offset = 0
                for p, sh, sz in zip(m_tmp.parameters(), shapes, sizes, strict=True):
                    p.copy_(vec[offset : offset + sz].view(sh))
                    offset += sz
                lo, _ = _eval_model(m_tmp, x_te, y_te)
                z[yi, xi] = min(lo, 4.0)

    return {
        "xs": xs.tolist(),
        "ys": ys.tolist(),
        "loss_grid": z.tolist(),
        "pt_a": [0.0, 0.0],
        "pt_b_raw": [1.0, 0.0],
        "pt_b_aligned": [proj_a_x, proj_a_y],
    }


def run_full_benchmark(out_json: str | Path = "results/benchmark.json", seed: int = 42) -> dict[str, Any]:
    t0 = time.perf_counter()
    x_tr, y_tr, x_te, y_te = make_glyph_dataset(n_train=4000, n_test=1000, seed=seed)
    x_cal = x_tr[:512]
    alphas = np.linspace(0.0, 1.0, 11)

    print("[rebasin] 1/5 training reference MLP pair (width=128, depth=3) & measuring barriers...")
    m_a = _train_mlp(x_tr, y_tr, width=128, depth=3, epochs=45, seed=seed)
    m_b = _train_mlp(x_tr, y_tr, width=128, depth=3, epochs=45, seed=seed + 100)
    la, aa = _eval_model(m_a, x_te, y_te)
    lb, ab = _eval_model(m_b, x_te, y_te)
    print(f"  endpoints: A acc={aa:.3f} (loss {la:.3f}), B acc={ab:.3f} (loss {lb:.3f})")

    p_wm, wm_trace = mlp_weight_matching(m_a, m_b, max_iter=30, seed=seed, record_trace=True)
    m_b_wm = apply_mlp_permutations(m_b, p_wm)
    p_am = mlp_activation_matching(m_a, m_b, x_cal)
    m_b_am = apply_mlp_permutations(m_b, p_am)

    barriers = {
        "naive": _interp_curve(m_a, m_b, x_te, y_te, alphas),
        "weight_matching": _interp_curve(m_a, m_b_wm, x_te, y_te, alphas),
        "activation_matching": _interp_curve(m_a, m_b_am, x_te, y_te, alphas),
        "weight_matching_repair": _interp_curve(m_a, m_b_wm, x_te, y_te, alphas, repair_calib=x_cal),
        "activation_matching_repair": _interp_curve(m_a, m_b_am, x_te, y_te, alphas, repair_calib=x_cal),
    }
    for k, d in barriers.items():
        print(f"  {k:28s}: barrier={d['loss_barrier']:.3f} | mid_acc={d['mid_acc']:.3f}")

    # Variance collapse diagnostic at alpha=0.5 before & after REPAIR.
    mid_wm = interpolate_mlp(m_a, m_b_wm, 0.5)
    _, var_before, var_after = apply_repair(mid_wm, m_a, m_b_wm, x_cal, alpha=0.5)
    mid_naive = interpolate_mlp(m_a, m_b, 0.5)
    _, var_naive, _ = apply_repair(mid_naive, m_a, m_b, x_cal, alpha=0.5)

    # Record barrier trace across coordinate-descent iterations for GIF!
    wm_iter_curves = []
    for step_perms in wm_trace:
        ms = apply_mlp_permutations(m_b, step_perms)
        wm_iter_curves.append(_interp_curve(m_a, ms, x_te, y_te, np.linspace(0, 1, 11)))

    print("[rebasin] 2/5 computing 2D loss-landscape slice...")
    landscape = _compute_2d_slice(m_a, m_b, m_b_wm, x_te[:500], y_te[:500], grid_res=17)

    print("[rebasin] 3/5 running width scaling (32..256) & calibration-size sweep (8..512)...")
    width_scaling = []
    for w in (32, 64, 128, 256):
        wa = _train_mlp(x_tr, y_tr, width=w, depth=3, epochs=40, seed=seed)
        wb = _train_mlp(x_tr, y_tr, width=w, depth=3, epochs=40, seed=seed + 100)
        pwm = mlp_weight_matching(wa, wb, max_iter=25, seed=seed)
        pam = mlp_activation_matching(wa, wb, x_cal)
        wb_wm = apply_mlp_permutations(wb, pwm)
        wb_am = apply_mlp_permutations(wb, pam)
        c_n = _interp_curve(wa, wb, x_te, y_te, np.array([0.0, 0.5, 1.0]))
        c_w = _interp_curve(wa, wb_wm, x_te, y_te, np.array([0.0, 0.5, 1.0]))
        c_wr = _interp_curve(wa, wb_wm, x_te, y_te, np.array([0.0, 0.5, 1.0]), repair_calib=x_cal)
        c_ar = _interp_curve(wa, wb_am, x_te, y_te, np.array([0.0, 0.5, 1.0]), repair_calib=x_cal)
        width_scaling.append(
            {
                "width": w,
                "naive_barrier": c_n["loss_barrier"],
                "wm_barrier": c_w["loss_barrier"],
                "wm_repair_barrier": c_wr["loss_barrier"],
                "am_repair_barrier": c_ar["loss_barrier"],
                "naive_mid_acc": c_n["mid_acc"],
                "wm_repair_mid_acc": c_wr["mid_acc"],
                "am_repair_mid_acc": c_ar["mid_acc"],
            }
        )
        print(f"  width={w:3d}: naive={c_n['loss_barrier']:.3f} | WM={c_w['loss_barrier']:.3f} | WM+REPAIR={c_wr['loss_barrier']:.3f} | AM+REPAIR={c_ar['loss_barrier']:.3f}")

    calib_sweep = []
    for n_cal in (8, 32, 128, 512):
        p_c = mlp_activation_matching(m_a, m_b, x_tr[:n_cal])
        m_c = apply_mlp_permutations(m_b, p_c)
        cv = _interp_curve(m_a, m_c, x_te, y_te, np.array([0.0, 0.5, 1.0]), repair_calib=x_tr[:n_cal])
        calib_sweep.append({"n_calib": n_cal, "barrier": cv["loss_barrier"], "mid_acc": cv["mid_acc"]})

    print("[rebasin] 4/5 testing Pre-LN Transformer attention-head + FFN permutation alignment...")
    tx_tr, ty_tr, tx_te, ty_te = make_sequence_task(seed=seed)
    tr_a = _train_transformer(tx_tr, ty_tr, epochs=32, seed=seed)
    tr_b = _train_transformer(tx_tr, ty_tr, epochs=32, seed=seed + 100)
    hp, fp = transformer_weight_matching(tr_a, tr_b)
    tr_b_aln = apply_transformer_permutations(tr_b, hp, fp)
    tr_naive_l, tr_naive_a = [], []
    tr_aln_l, tr_aln_a = [], []
    for a in alphas:
        ln, an = _eval_model(interpolate_transformer(tr_a, tr_b, float(a)), tx_te, ty_te)
        la_t, aa_t = _eval_model(interpolate_transformer(tr_a, tr_b_aln, float(a)), tx_te, ty_te)
        tr_naive_l.append(ln)
        tr_naive_a.append(an)
        tr_aln_l.append(la_t)
        tr_aln_a.append(aa_t)
    tr_out = {
        "alphas": alphas.tolist(),
        "naive_losses": tr_naive_l,
        "naive_accs": tr_naive_a,
        "aligned_losses": tr_aln_l,
        "aligned_accs": tr_aln_a,
        "naive_barrier": float(max(tr_naive_l) - 0.5 * (tr_naive_l[0] + tr_naive_l[-1])),
        "aligned_barrier": float(max(tr_aln_l) - 0.5 * (tr_aln_l[0] + tr_aln_l[-1])),
        "naive_mid_acc": float(tr_naive_a[len(tr_naive_a) // 2]),
        "aligned_mid_acc": float(tr_aln_a[len(tr_aln_a) // 2]),
    }
    print(f"  Transformer: naive_barrier={tr_out['naive_barrier']:.3f} (mid {tr_out['naive_mid_acc']:.3f}) | head+FFN aligned={tr_out['aligned_barrier']:.3f} (mid {tr_out['aligned_mid_acc']:.3f})")

    print("[rebasin] 5/5 benchmarking conflicting non-IID multi-task merging (classes 0..4 vs 5..9)...")
    # Pretrain shared base briefly on all classes, then specialize Task A (0..4) & Task B (5..9)!
    base = _train_mlp(x_tr[:600], y_tr[:600], width=128, depth=3, epochs=8, lr=2e-3, seed=seed)
    mask_a_tr = y_tr < 5
    mask_b_tr = y_tr >= 5
    mask_a_te = y_te < 5
    mask_b_te = y_te >= 5
    ft_a = _train_mlp(x_tr[mask_a_tr], y_tr[mask_a_tr], epochs=28, lr=2e-3, seed=seed + 1, init_model=base)
    ft_b = _train_mlp(x_tr[mask_b_tr], y_tr[mask_b_tr], epochs=28, lr=2e-3, seed=seed + 2, init_model=base)
    tv_cos = task_vector_cosine(base, ft_a, ft_b)
    print(f"  task-vector cosine(tau_A, tau_B) = {tv_cos:.3f}")

    # Also test independently initialized specialists merged via Re-Basin + REPAIR!
    ind_a = _train_mlp(x_tr[mask_a_tr], y_tr[mask_a_tr], width=128, depth=3, epochs=30, seed=seed + 11)
    ind_b = _train_mlp(x_tr[mask_b_tr], y_tr[mask_b_tr], width=128, depth=3, epochs=30, seed=seed + 22)
    p_ind = mlp_activation_matching(ind_a, ind_b, x_cal)
    ind_b_al = apply_mlp_permutations(ind_b, p_ind)
    ind_naive = interpolate_mlp(ind_a, ind_b, 0.5)
    ind_reb = interpolate_mlp(ind_a, ind_b_al, 0.5)
    ind_reb_rep, _, _ = apply_repair(ind_reb, ind_a, ind_b_al, x_cal, alpha=0.5)

    merge_results: dict[str, Any] = {"task_vector_cosine": tv_cos, "methods": {}}
    configs = [
        ("ft_a_only", ft_a),
        ("ft_b_only", ft_b),
        ("naive_avg", merge_task_vectors(base, [ft_a, ft_b], "naive_avg")),
        ("task_arithmetic", merge_task_vectors(base, [ft_a, ft_b], "task_arithmetic", scale=0.65)),
        ("ties_0.4", merge_task_vectors(base, [ft_a, ft_b], "ties", scale=0.75, density=0.4)),
        ("dare_0.5", merge_task_vectors(base, [ft_a, ft_b], "dare", scale=1.0, density=0.5, seed=seed)),
        ("indep_naive_avg", ind_naive),
        ("indep_rebasin", ind_reb),
        ("indep_rebasin_repair", ind_reb_rep),
    ]
    for name, mdl in configs:
        _, acc_all = _eval_model(mdl, x_te, y_te)
        _, acc_a = _eval_model(mdl, x_te[mask_a_te], y_te[mask_a_te])
        _, acc_b = _eval_model(mdl, x_te[mask_b_te], y_te[mask_b_te])
        merge_results["methods"][name] = {"acc_all": acc_all, "acc_task_a": acc_a, "acc_task_b": acc_b}
        print(f"  {name:22s}: all={acc_all:.3f} | A={acc_a:.3f} | B={acc_b:.3f}")

    report = {
        "meta": {"seed": seed, "elapsed_seconds": time.perf_counter() - t0},
        "endpoints": {"a_loss": la, "a_acc": aa, "b_loss": lb, "b_acc": ab},
        "barriers": barriers,
        "wm_iter_curves": wm_iter_curves,
        "variance_collapse": {
            "naive": var_naive,
            "wm_before_repair": var_before,
            "wm_after_repair": var_after,
        },
        "landscape_2d": landscape,
        "width_scaling": width_scaling,
        "calib_sweep": calib_sweep,
        "transformer": tr_out,
        "task_merging": merge_results,
    }
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[rebasin] saved benchmark -> {out_p} ({report['meta']['elapsed_seconds']:.1f}s)")
    return report
