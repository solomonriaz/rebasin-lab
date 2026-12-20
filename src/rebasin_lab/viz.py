"""Dark-slate publication figures and animated barrier-flattening GIF for rebasin-lab."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

BG = "#0d1117"
PANEL = "#161b22"
GRID_C = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#58a6ff"
TEAL = "#3fb950"
AMBER = "#f0883e"
CORAL = "#f778ba"
PURPLE = "#bc8cff"
GOLD = "#d29922"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG,
            "axes.facecolor": PANEL,
            "axes.edgecolor": GRID_C,
            "axes.labelcolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": TEXT,
            "grid.color": GRID_C,
            "grid.alpha": 0.45,
            "legend.facecolor": PANEL,
            "legend.edgecolor": GRID_C,
            "font.size": 10,
            "savefig.facecolor": BG,
            "savefig.dpi": 160,
        }
    )


def plot_barriers_and_scaling(report: dict[str, Any], out_path: str | Path) -> None:
    """3-panel: MLP barriers, width scaling law, and Transformer head+FFN alignment."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7))

    # Panel 1: 1D Linear interpolation loss curves
    b = report["barriers"]
    styles = [
        ("naive", "Naive Average", CORAL, "s", "--"),
        ("weight_matching", "Weight Matching", AMBER, "^", "-"),
        ("activation_matching", "Activation Matching", PURPLE, "v", "-"),
        ("weight_matching_repair", "WM + REPAIR", CYAN, "o", "-"),
        ("activation_matching_repair", "AM + REPAIR", TEAL, "D", "-"),
    ]
    for key, lbl, col, mk, ls in styles:
        d = b[key]
        axes[0].plot(d["alphas"], d["losses"], label=f"{lbl} (B={d['loss_barrier']:.2f})", color=col, marker=mk, ls=ls, lw=2.1, markersize=5)
    axes[0].set_title("MLP Loss Barrier (width=128, depth=3)", fontweight="bold")
    axes[0].set_xlabel("Interpolation alpha (Model A -> Model B)")
    axes[0].set_ylabel("Test Cross-Entropy Loss")
    axes[0].legend(fontsize=7.3, loc="upper center")
    axes[0].grid(True, alpha=0.35)

    # Panel 2: Width scaling law
    ws = report["width_scaling"]
    xs = [r["width"] for r in ws]
    axes[1].plot(xs, [r["naive_barrier"] for r in ws], "s--", color=CORAL, lw=2.1, markersize=6, label="Naive")
    axes[1].plot(xs, [r["wm_barrier"] for r in ws], "^-", color=AMBER, lw=2.1, markersize=6, label="Weight Match")
    axes[1].plot(xs, [r["wm_repair_barrier"] for r in ws], "o-", color=CYAN, lw=2.1, markersize=6, label="WM + REPAIR")
    axes[1].plot(xs, [r["am_repair_barrier"] for r in ws], "D-", color=TEAL, lw=2.1, markersize=6, label="AM + REPAIR")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([str(w) for w in xs])
    axes[1].minorticks_off()
    axes[1].set_title("Width Scaling Law of Loss Barriers", fontweight="bold")
    axes[1].set_xlabel("MLP Hidden Width")
    axes[1].set_ylabel("Loss Barrier (max - endpoint mean)")
    axes[1].legend(fontsize=7.8)
    axes[1].grid(True, alpha=0.35)

    # Panel 3: Transformer attention-head + FFN alignment
    tr = report["transformer"]
    axes[2].plot(tr["alphas"], tr["naive_losses"], "s--", color=CORAL, lw=2.2, markersize=5, label=f"Unaligned (B={tr['naive_barrier']:.2f})")
    axes[2].plot(tr["alphas"], tr["aligned_losses"], "D-", color=TEAL, lw=2.2, markersize=5, label=f"Head+FFN Re-Basin (B={tr['aligned_barrier']:.2f})")
    axes[2].set_title("Pre-LN Transformer (4 Heads, 2 Layers)", fontweight="bold")
    axes[2].set_xlabel("Interpolation alpha (Seed A -> Seed B)")
    axes[2].set_ylabel("Test Cross-Entropy Loss")
    axes[2].legend(fontsize=8.0)
    axes[2].grid(True, alpha=0.35)

    fig.suptitle(
        "rebasin-lab: Permutation Symmetries & Linear Mode Connectivity (MLPs & Transformers)",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_variance_and_landscape(report: dict[str, Any], out_path: str | Path) -> None:
    """2-panel: Layerwise activation variance collapse + 2D loss-landscape contour slice."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9))

    # Left: Variance collapse per layer at alpha=0.5
    vc = report["variance_collapse"]
    layers = np.arange(1, len(vc["naive"]) + 1)
    w = 0.26
    axes[0].bar(layers - w, vc["naive"], w, color=CORAL, label="Naive Average")
    axes[0].bar(layers, vc["wm_before_repair"], w, color=AMBER, label="Re-Basin (no REPAIR)")
    axes[0].bar(layers + w, vc["wm_after_repair"], w, color=TEAL, label="Re-Basin + REPAIR")
    axes[0].axhline(1.0, color=TEXT, ls="--", lw=1.2, alpha=0.7, label="Endpoint mean variance = 1.0")
    axes[0].set_xticks(layers)
    axes[0].set_xticklabels([f"Layer {i}" for i in layers])
    axes[0].set_ylim(0.0, 1.28)
    axes[0].set_ylabel("Pre-Activation Variance Ratio (vs. Endpoints)")
    axes[0].set_title("Variance Collapse Inside Merged Networks", fontweight="bold")
    axes[0].legend(fontsize=7.8, loc="upper left", ncol=2)
    axes[0].grid(True, axis="y", alpha=0.35)

    # Right: 2D Loss-Landscape Slice
    ls = report["landscape_2d"]
    xs = np.array(ls["xs"])
    ys = np.array(ls["ys"])
    z = np.array(ls["loss_grid"])
    cf = axes[1].contourf(xs, ys, z, levels=22, cmap="magma")
    axes[1].contour(xs, ys, z, levels=12, colors=["#ffffff"], alpha=0.18, linewidths=0.7)
    pa = ls["pt_a"]
    pbr = ls["pt_b_raw"]
    pba = ls["pt_b_aligned"]
    axes[1].plot([pa[0], pbr[0]], [pa[1], pbr[1]], "--", color=CORAL, lw=2.2, label="Naive path (ridge)")
    axes[1].plot([pa[0], pba[0]], [pa[1], pba[1]], "-", color=TEAL, lw=2.2, label="Re-Basin path (valley)")
    axes[1].scatter([pa[0], pbr[0], pba[0]], [pa[1], pbr[1], pba[1]], s=110, c=[CYAN, CORAL, TEAL], edgecolors=TEXT, linewidths=1.5, zorder=5)
    axes[1].text(pa[0], pa[1] - 0.12, "theta_A", ha="center", fontsize=8.5, fontweight="bold", color=CYAN)
    axes[1].text(pbr[0], pbr[1] - 0.12, "theta_B (raw)", ha="center", fontsize=8.5, fontweight="bold", color=CORAL)
    axes[1].text(pba[0], pba[1] + 0.08, "P(theta_B)", ha="center", fontsize=8.5, fontweight="bold", color=TEAL)
    axes[1].set_title("2D Loss-Landscape Slice (Cross-Entropy)", fontweight="bold")
    axes[1].set_xlabel("Direction e1 (theta_A -> theta_B)")
    axes[1].set_ylabel("Orthogonal direction e2")
    axes[1].legend(fontsize=7.8, loc="upper left")
    cbar = fig.colorbar(cf, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Test Loss")

    fig.suptitle(
        "Mechanism of Barrier Reduction: Fixing Deep Variance Collapse & Bypassing the Saddle Ridge",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_task_merging(report: dict[str, Any], out_path: str | Path) -> None:
    """2-panel: Multi-task Pareto scatter (Task A vs B) + calibration-set size sweep."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7))

    ms = report["task_merging"]["methods"]
    cos = report["task_merging"]["task_vector_cosine"]
    palette = {
        "ft_a_only": (MUTED, "FT Task A only", "x"),
        "ft_b_only": (MUTED, "FT Task B only", "+"),
        "naive_avg": (CYAN, "Naive Avg (shared init)", "o"),
        "task_arithmetic": (GOLD, "Task Arithmetic", "s"),
        "ties_0.4": (PURPLE, "TIES-Merging (d=0.4)", "D"),
        "dare_0.5": (AMBER, "DARE (d=0.5)", "^"),
        "indep_naive_avg": (CORAL, "Indep. Naive Avg", "v"),
        "indep_rebasin": ("#79c0ff", "Indep. Re-Basin", "P"),
        "indep_rebasin_repair": (TEAL, "Indep. Re-Basin+REPAIR", "*"),
    }
    for k, (col, lbl, mk) in palette.items():
        d = ms[k]
        axes[0].scatter(d["acc_task_a"], d["acc_task_b"], s=135 if mk == "*" else 95, color=col, marker=mk, label=f"{lbl} ({d['acc_all']:.2f})", zorder=4)
    axes[0].set_xlim(-0.04, 1.05)
    axes[0].set_ylim(-0.04, 1.05)
    axes[0].set_xlabel("Task A Accuracy (Classes 0-4)")
    axes[0].set_ylabel("Task B Accuracy (Classes 5-9)")
    axes[0].set_title(f"Disjoint Task Merging (task-vec cos = {cos:.2f})", fontweight="bold")
    axes[0].legend(fontsize=7.2, loc="lower left")
    axes[0].grid(True, alpha=0.35)

    cs = report["calib_sweep"]
    xs = [r["n_calib"] for r in cs]
    axes[1].plot(xs, [r["barrier"] for r in cs], "D-", color=TEAL, lw=2.3, markersize=6, label="Loss Barrier (lower better)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([str(v) for v in xs])
    axes[1].minorticks_off()
    axes[1].set_xlabel("Unlabeled Calibration Set Size n")
    axes[1].set_ylabel("AM + REPAIR Loss Barrier")
    axes[1].set_title("Calibration Efficiency (Activation Matching)", fontweight="bold")
    axes[1].grid(True, alpha=0.35)
    ax2 = axes[1].twinx()
    ax2.plot(xs, [r["mid_acc"] for r in cs], "o--", color=CYAN, lw=2.0, markersize=6, label="Midpoint Acc (higher better)")
    ax2.set_ylabel("Midpoint Accuracy", color=CYAN)
    ax2.tick_params(axis="y", colors=CYAN)
    l1, lb1 = axes[1].get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    axes[1].legend(l1 + l2, lb1 + lb2, fontsize=7.8, loc="center right")

    fig.suptitle(
        "Model Merging Under Task Conflict & Unlabeled Calibration Scaling",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_rebasin_gif(report: dict[str, Any], out_path: str | Path) -> None:
    """Animate coordinate-descent Hungarian Weight Matching flattening the loss barrier."""
    _apply_style()
    curves = report["wm_iter_curves"]
    if not curves:
        return
    y_max = max(max(c["losses"]) for c in curves) * 1.08
    y_min = min(min(c["losses"]) for c in curves) * 0.85

    frames = []
    for i, c in enumerate(curves):
        fig, ax = plt.subplots(figsize=(6.8, 3.9))
        # Ghost initial unaligned curve for contrast
        ax.plot(curves[0]["alphas"], curves[0]["losses"], "--", color=CORAL, alpha=0.55, lw=1.8, label=f"Unaligned (B={curves[0]['loss_barrier']:.2f})")
        ax.plot(c["alphas"], c["losses"], "o-", color=TEAL, lw=2.6, markersize=6, label=f"Iter {i} (B={c['loss_barrier']:.2f})")
        ax.fill_between(c["alphas"], c["losses"], curves[0]["losses"], color=TEAL, alpha=0.12)
        ax.set_ylim(max(0.0, y_min), y_max)
        ax.set_xlabel("Interpolation alpha (theta_A -> P(theta_B))")
        ax.set_ylabel("Test Cross-Entropy Loss")
        ax.set_title(f"rebasin-lab | Coordinate-Descent Hungarian Alignment — Iter {i}/{len(curves) - 1}", fontweight="bold", fontsize=10.5)
        ax.legend(fontsize=8.8, loc="upper center")
        ax.grid(True, alpha=0.35)
        plt.tight_layout()
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba).convert("RGB"))
        plt.close(fig)

    frames.extend([frames[-1]] * 6)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=480, loop=0, optimize=True)


def generate_all_assets(report_json: str | Path = "results/benchmark.json", assets_dir: str | Path = "assets") -> None:
    out = Path(assets_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads(Path(report_json).read_text())
    plot_barriers_and_scaling(report, out / "loss_barriers.png")
    plot_variance_and_landscape(report, out / "variance_and_landscape.png")
    plot_task_merging(report, out / "task_merging.png")
    plot_rebasin_gif(report, out / "rebasin_demo.gif")
    print(f"[viz] saved all rebasin-lab assets -> {out}")
