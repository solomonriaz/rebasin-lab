# rebasin-lab

**Merges two trained neural networks into one by lining up their neurons first.**

Two networks can learn the same task with their neurons in a different order, so averaging their weights gives nonsense. Averaged directly, the two networks here drop to 39.6% accuracy. After matching the neurons and correcting the signal strength, the merged network reaches 93.9%, about the same as each one alone. The same trick fails on the small transformer tested here, and the results show that too.

Under the hood: Git Re-Basin, REPAIR, and comparisons with Task Arithmetic, TIES and DARE.

![CI](https://github.com/solomonriaz/rebasin-lab/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)

<p align="center">
  <img src="assets/rebasin_demo.gif" alt="Coordinate-descent Hungarian weight matching flattening the MLP linear-interpolation loss barrier" width="660">
</p>

---

## Key Findings

1. **Linear mode connectivity achieved (`43×` lower loss barrier, `+54.3` pts midpoint accuracy).** Two independently initialized 3-layer ReLU MLPs (`A = 94.1%`, `B = 93.3%`) hit a **`1.371` loss barrier** (`39.6%` midpoint accuracy) under naive averaging. Hungarian Weight/Activation Matching drops the barrier to **`0.032`**, and **`AM + REPAIR` recovers `93.9%` midpoint accuracy**: matching the endpoints with zero retraining.
2. **Deep variance collapse explained & fixed.** Naive weight averaging collapses pre-activation variance exponentially with depth: **`0.481 → 0.117 → 0.043`** (23× attenuation by Layer 3). Re-Basin alone still loses 28% variance (`0.824 → 0.783 → 0.717`); adding **REPAIR** restores **`0.993 → 0.985 → 0.982`**.
3. **Just `32` unlabeled calibration examples suffice.** On `AM + REPAIR`, going from `n = 8 → 32` unlabeled samples collapses the barrier from **`0.754 → 0.050`** (`mid_acc: 75.7% → 91.7%`; `n = 512`: `0.032 / 93.9%`).
4. **Width scaling (`W = 32 → 256`).** Aligned barriers shrink toward zero as width grows: at `W = 64` Weight Matching cuts the barrier **`340×` (`2.043 → 0.006`)**, and at `W = 256` to **`0.004`**.
5. **Honest Transformer negative result.** Even though our attention-head + FFN permutation operator is verified **exact to `1e-5`**, naive per-block weight matching *without* aligning the residual-stream basis or within-head $GL(d_h)$ QK/VO gauge fails to flatten a 4-head, 2-layer Pre-LN Transformer (`naive = 0.285 / 21.9%` vs. `aligned = 0.383 / 24.3%`).
6. **Disjoint non-IID multi-task merging (`task-vector cos = 0.060`).** Merging Task A (classes 0–4) and Task B (classes 5–9) from a **shared base**, `naive_avg` reaches `77.5%` (`A=61.6%, B=93.4%`) while `TIES (d=0.4)` yields the most balanced split (`86.0% / 63.2%`, `74.6%`). Merging **independently initialized** specialists (no shared base!), `indep_rebasin_repair` lifts accuracy **`+26.6 pts`** over naive averaging (`33.5% → 60.1%`).

---

## Visual Results

### Loss Barriers, Width Scaling, & Pre-LN Transformer Alignment
<p align="center">
  <img src="assets/loss_barriers.png" alt="MLP loss barriers, width scaling law, and Pre-LN Transformer interpolation" width="100%">
</p>

### Deep Variance Collapse & 2D Loss-Landscape Slice
Left: pre-activation variance ratio across layers at $\alpha = 0.5$. Right: 2D cross-entropy plane spanning $\theta_A$, raw $\theta_B$ (crossing the saddle ridge), and permuted $P(\theta_B)$ (gliding through the low-loss valley).

<p align="center">
  <img src="assets/variance_and_landscape.png" alt="Layerwise variance collapse and 2D loss-landscape slice" width="98%">
</p>

### Conflicting Multi-Task Model Merging & Calibration Efficiency
<p align="center">
  <img src="assets/task_merging.png" alt="Multi-task Pareto scatter and unlabeled calibration size sweep" width="98%">
</p>

---

## Verified Benchmark Summary ([`results/benchmark.json`](results/benchmark.json))

### MLP Linear Interpolation (`width = 128`, `depth = 3`, `A = 94.1%`, `B = 93.3%`)

| Method | Loss Barrier ↓ | Midpoint Acc ↑ | Layer-3 Variance Ratio |
| --- | ---: | ---: | ---: |
| `naive` | 1.371 | 0.396 | 0.043 |
| `weight_matching` | **0.032** | 0.926 | 0.717 |
| `activation_matching` | **0.032** | 0.928 | — |
| `weight_matching + REPAIR` | **0.032** | 0.932 | **0.982** |
| **`activation_matching + REPAIR`** | **0.032** | **0.939** | — |

### Multi-Task Merging (`Task A`: classes 0–4, `Task B`: classes 5–9, `cos(τ_A, τ_B) = 0.060`)

| Method | Init Regime | All (0–9) ↑ | Task A ↑ | Task B ↑ |
| --- | --- | ---: | ---: | ---: |
| `ft_a_only` | Shared base | 0.483 | 0.966 | 0.000 |
| `ft_b_only` | Shared base | 0.497 | 0.000 | 0.994 |
| **`naive_avg`** | Shared base | **0.775** | 0.616 | 0.934 |
| `task_arithmetic` (`λ=0.65`) | Shared base | 0.750 | 0.582 | 0.918 |
| `ties` (`d=0.4, λ=0.75`) | Shared base | 0.746 | **0.860** | 0.632 |
| `dare` (`d=0.5`) | Shared base | 0.726 | 0.518 | 0.934 |
| `indep_naive_avg` | Independent | 0.335 | 0.116 | 0.554 |
| `indep_rebasin` | Independent | 0.503 | 0.352 | 0.654 |
| **`indep_rebasin_repair`** | Independent | **0.601** | **0.508** | **0.694** |

## Limitations

- **Naive Transformer head+FFN matching misses residual-stream & $GL(d_h)$ gauge symmetries.** Closing the Transformer barrier requires jointly handling residual stream alignment, LayerNorm scale coupling, and within-head QK/VO orthogonal/invertible transforms.
- **Tuned hyperparameters not exhaustively swept.** `Task Arithmetic`, `TIES`, and `DARE` are evaluated at single representative settings (`λ`, `density`); fuller Pareto sweeps could shift rankings slightly on the shared-base split.
- **Compact self-contained tasks.** Benchmarks run on procedural 10-class noisy geometric glyphs and algorithmic token sequences (~55s total on CPU) rather than ImageNet / pretrained LLMs.

## Quickstart

```bash
git clone https://github.com/solomonriaz/rebasin-lab.git
cd rebasin-lab
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

pytest -v
ruff check src tests
rebasin-lab benchmark --out-json results/benchmark.json
rebasin-lab plot --report-json results/benchmark.json --assets-dir assets
```

## References

- S. K. Ainsworth, J. Hayase, and S. Srinivasa, *"Git Re-Basin: Merging Models modulo Permutation Symmetries"*, ICLR 2023.
- K. Jordan et al., *"REPAIR: REnormalizing Permuted Activations for Interpolation Repair"*, ICLR 2023.
- G. Ilharco et al., *"Editing Models with Task Arithmetic"*, ICLR 2023.
- P. Yadav et al., *"TIES-Merging: Resolving Interference When Merging Models"*, NeurIPS 2023.
- L. Yu et al., *"Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch"*, ICML 2024 (DARE).

## License

MIT. See [LICENSE](LICENSE).
