# MARL-CD: Cooperative Multi-Agent Reinforcement Learning for Causal Discovery

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)

Official PyTorch implementation of **MARL-CD: Cooperative Multi-Agent Reinforcement Learning for Causal Discovery** (Yuan Le, School of Mathematics and Statistics, Fuzhou University).

> **Abstract (summary):** MARL-CD formulates score-based causal discovery directly on the strict DAG manifold $\mathbb{D}_d$ as a cooperative variable-level Markov game. Assigning one parameter-shared agent per variable node to execute complete $1$-step structural operators (`Add`, `Delete`, `Reverse`, `No-Op`), MARL-CD guarantees **100% acyclicity at every transition** via *Two-Phase Conflict-Resolved DAG Coordination*, provides fine-grained node-level credit assignment through exact (`BIC_different_var`) and counterfactual marginal (`BIC2`) score decomposition with mixed local–global potential shaping, and trains a permutation-equivariant shared-graph CTDE architecture (`StaticDataEncoder` + `BidirectionalDynamicGCN`) with `MAPPO`, Boltzmann elite warm-starts, score-driven topological macro-relocation (`OrdElite`), and GMM-rectified policy distillation.

---

## Repository Structure

```text
.
├── marlcd/                        # Core MARL-CD PyTorch package
│   ├── __init__.py                # Public API: MARLCD, MARLCDConfig, count_accuracy
│   ├── config.py                  # Unified hyperparameter configuration (MARLCDConfig)
│   ├── scoring.py                 # Cached LR/QR/GPR regression backends & node-decomposed BIC/BIC2
│   ├── env.py                     # Vectorized multi-agent DAG-manifold environment & Two-Phase Coordination
│   ├── networks.py                # StaticDataEncoder + BidirectionalDynamicGCN + Shared Actor + Centralized Critic
│   ├── elite_buffer.py            # EliteDAGArchive, OrdElite topological relocation, GMM RectifiedExperienceBuffer
│   ├── mappo.py                   # MAPPO trainer, GAE with TimeLimit bootstrapping, unified pruning
│   ├── utils.py                   # Observational priors, reachability masking, LR/QR/GPR pruning, metrics
│   └── run_marlcd.py              # Single-run CLI entry point
├── datasets/
│   └── sachs/                     # Real-world Sachs protein signaling dataset (m=853, d=11, 17 edges)
├── RL-BIC/                        # Aligned PyTorch RL-BIC baseline & ICLR 2020 synthetic data generators
├── CORL/                          # Apache-2.0 gCastle CORL baseline (used for aligned CORL-2 comparisons)
├── experiments/                   # Reproduction, ablation, cross-paradigm & plotting scripts
│   ├── run_iclr2020_suite.py      # 9 benchmarks x 50 seeds (MARL-CD, RL-BIC/RL-BIC2, core ablations)
│   ├── run_corl_on_iclr2020.py    # Strictly aligned CORL-2 baseline runner
│   ├── run_gcastle_baselines.py   # Non-RL baselines (PC, PC-stable, GES, DirectLiNGAM, NOTEARS, GOLEM, DAG-GNN, NOTEARS-MLP, GraN-DAG)
│   ├── pilot_marlcd_30node.py     # 30-node budget scaling & matched-budget OrdElite isolation
│   ├── run_exp3_gp_250up.py       # 10-node 40-edge GP 250-update MARL-CD runner
│   ├── run_extra_ablations.py     # 12-node BiGCN, beta sensitivity, and Elite/GMM decomposition ablations
│   ├── run_fm_baselines.py        # 2026 causal foundation models (TabCausal & CDFM) cross-paradigm evaluation
│   ├── run_alias_pilot.py         # ALIAS (TMLR 2025) matched-budget & 320k diagnostic evaluation
│   ├── run_search_controls.py     # Matched-budget Non-RL / Frozen-Policy controls (Appendix F)
│   ├── analyze_iclr2020_results.py
│   ├── build_master_summary.py
│   ├── build_runtime_summary.py
│   └── plot_paper_figures.py
├── results/                       # Pre-aggregated CSV/Markdown benchmark tables reported in the paper
├── requirements.txt               # Core dependencies for MARL-CD & RL-BIC/CORL
├── requirements-baselines.txt     # Optional dependencies for non-RL / ALIAS / FM baselines
└── LICENSE
```

---

## Installation

We recommend Python 3.10+ and PyTorch 2.0+ (tested with Python 3.13, PyTorch 2.11+cu128 on an NVIDIA RTX 3060 12 GB GPU).

```bash
# 1. Core MARL-CD package (sufficient for MARL-CD, RL-BIC, CORL-2, and all ablations)
pip install -r requirements.txt

# 2. (Optional) Non-RL, ALIAS, and Foundation Model baselines
pip install -r requirements-baselines.txt
```

> **Note for Appendix B & C external baselines:**
> - `experiments/run_alias_pilot.py` expects the official `ALIAS` repository cloned at `./ALIAS/`.
> - `experiments/run_fm_baselines.py` expects `TabCausal` cloned at `./TabCausal/` (with `tabcausal-base.pt`) and downloads `DMIRLAB/CDFM` from Hugging Face.

---

## Quick Start

### Command-Line Run

```bash
# 12-node equal-variance linear-Gaussian SEM (BIC2 / LR)
python marlcd/run_marlcd.py --d 12 --noise_type gaussian --score_type BIC --num_updates 120 --episode_steps 18

# 12-node unequal-variance linear-Gaussian SEM (BIC_different_var / LR)
python marlcd/run_marlcd.py --d 12 --noise_type gaussian --unequal_var --score_type BIC_different_var --num_updates 120 --episode_steps 18
```

### Python API

```python
import numpy as np
from marlcd import MARLCD, MARLCDConfig, count_accuracy

# X: observational data matrix of shape (m, d)
cfg = MARLCDConfig(
    score_type="BIC",           # "BIC" (equal-var BIC2) or "BIC_different_var" (unequal-var BIC)
    reg_type="LR",              # "LR", "QR", or "GPR"
    num_updates=120,
    num_envs=16,
    episode_steps=18,
    use_ordering_elite=False,   # Set True (with episode_steps=60, num_updates=250) for d >= 30
    device_type="auto",
    seed=42,
)
model = MARLCD(cfg)
est_dag = model.learn(X)        # Binary DAG adjacency matrix: est_dag[j, i] == 1 iff j -> i
```

---

## Reproducing Paper Results

All experiments use deterministic paired seeds `0..49` and atomic per-seed JSON checkpointing (automatically resuming interrupted runs).

### 1. Core 9 Benchmarks & RL-BIC Baselines (Tables 1, 2, 4, 5, 6 & Appendix A)
```bash
# 12-node linear (4 settings), 30-node linear (2 settings), 10-node QR, 10-node 40-edge GP, Sachs, and core ablations
python experiments/run_iclr2020_suite.py --exp exp1_12_eq_gauss --num_seeds 50 --workers 4
python experiments/run_iclr2020_suite.py --exp exp1_12_eq_lingam --num_seeds 50 --workers 4
python experiments/run_iclr2020_suite.py --exp exp1_12_uneq_gauss --num_seeds 50 --workers 4
python experiments/run_iclr2020_suite.py --exp exp1_12_uneq_lingam --num_seeds 50 --workers 4
python experiments/run_iclr2020_suite.py --exp exp1_30_gauss --num_seeds 50 --workers 4
python experiments/run_iclr2020_suite.py --exp exp1_30_lingam --num_seeds 50 --workers 4
python experiments/run_iclr2020_suite.py --exp exp2_quad --num_seeds 50 --workers 4
python experiments/run_iclr2020_suite.py --exp exp3_gp --num_seeds 50 --workers 4
python experiments/run_iclr2020_suite.py --exp exp4_sachs --num_seeds 50 --workers 4

# 250-update MARL-CD on 10-node 40-edge GP (Table 4 & Table 5)
python experiments/run_exp3_gp_250up.py
```

### 2. 30-Node Extended Budget & `OrdElite` Isolation (Tables 2 & 3)
```bash
# 50-seed MARL-CD (T60, U250 + OrdElite) on 30-node Gaussian & LiNGAM
python experiments/pilot_marlcd_30node.py --exp exp1_30_gauss --variants T60_U250_OrdElite --seeds $(seq 0 49) --workers 4
python experiments/pilot_marlcd_30node.py --exp exp1_30_lingam --variants T60_U250_OrdElite --seeds $(seq 0 49) --workers 4

# 15-seed matched-budget OrdElite isolation (T60, U250 without OrdElite)
python experiments/pilot_marlcd_30node.py --exp exp1_30_gauss --variants T60_U250 --seeds $(seq 0 14) --summary-seeds $(seq 0 14) --workers 4
```

### 3. Aligned `CORL-2` Baseline (Tables 1–6 & Appendix A)
```bash
# Default runs all 7 10–12 node and real benchmarks; add 30-node benchmarks explicitly via --exps
python experiments/run_corl_on_iclr2020.py --workers 4
python experiments/run_corl_on_iclr2020.py --exps exp1_30_gauss exp1_30_lingam --workers 4
```
> **Implementation Note on gCastle CORL:** In Huawei gCastle's official `CORL/corl.py` (lines 385–424) and `CORL/_reward.py` (lines 214–221), the string literals `'episodic'` and `'dense'` are swapped relative to the docstring and Wang et al. (IJCAI 2021): `reward_mode='episodic'` executes the per-step TD dense-reward algorithm (**Paper CORL-2**), while `reward_mode='dense'` executes the terminal global-BIC algorithm (**Paper CORL-1**). `experiments/run_corl_on_iclr2020.py` explicitly maps `"CORL-2" -> "episodic"` to run the true Paper CORL-2 formulation.

### 4. Non-RL Baselines & `PC-stable` Verification (Tables 1–6 & Appendix E)
```bash
# PC, GES, DirectLiNGAM, NOTEARS, GOLEM-EV/NV, DAG-GNN, NOTEARS-MLP, GraN-DAG
python experiments/run_gcastle_baselines.py --workers 6

# Order-independent PC-stable verification across all 9 benchmarks (Appendix E)
python experiments/run_gcastle_baselines.py --methods PC-stable --device cpu --workers 8
```

### 5. Complete 10-Variant 12-Node Ablation & Sensitivity Study (Table 7)
```bash
# 5 core variants (Full, w/o DAG Coord, w/o Local Score, w/o 1-Step Reversal, w/o Elite & GMM)
python experiments/run_iclr2020_suite.py --exp ablation_12 --num_seeds 50 --workers 4

# 5 fine-grained architecture, memory & beta-sensitivity variants (wo_BiGCN, wo_Elite_only, wo_GMM_only, beta=0.0, beta=0.7)
python experiments/run_extra_ablations.py --device gpu --workers 4
```

### 6. Cross-Paradigm Baselines & Non-RL Search Controls (Appendices B, C & F)
```bash
# 2026 Foundation Models (TabCausal & CDFM)
python experiments/run_fm_baselines.py --num_seeds 50

# ALIAS (TMLR 2025) matched-budget & 320k evaluation
python experiments/run_alias_pilot.py --seed_range 0 50 --workers 4

# Matched-budget Non-RL / No-PPO search controls (Random DAG Walk, Frozen Policy, Greedy HC)
python experiments/run_search_controls.py --workers 8
```

---

## Summary of Pre-Aggregated Results

All paper summary tables (with sample standard deviations `ddof=1` and two-sided paired Wilcoxon signed-rank tests) are included under [`results/`](results/):

- [`results/MASTER_SUMMARY_ALL9.md`](results/MASTER_SUMMARY_ALL9.md) — 50-seed multi-paradigm summary across all 9 benchmarks
- [`results/ablation_12_full_summary.md`](results/ablation_12_full_summary.md) — 10-variant 12-node ablation, `BiGCN` architecture check, and $\beta \in \{0.0, 0.35, 0.70, 1.0\}$ U-curve
- [`results/ordelite_30node_15seed_ablation.md`](results/ordelite_30node_15seed_ablation.md) — 30-node matched-budget `OrdElite` isolation study
- [`results/PC_STABLE_COMPARISON.md`](results/PC_STABLE_COMPARISON.md) — 9-benchmark `PC-stable` sensitivity verification
- [`results/search_controls_12node_50seed_summary.md`](results/search_controls_12node_50seed_summary.md) — 50-seed matched-budget `Random_DAG_Walk`, `Frozen_Policy_NoPPO`, and `Greedy_HC_Matched` controls (Appendix F)
- [`results/rlbic_12node_20seed_full_budget_audit.md`](results/rlbic_12node_20seed_full_budget_audit.md) — 20-seed full 20k-epoch `RL-BIC2` convergence audit
- [`results/fm_master_summary.md`](results/fm_master_summary.md) — 2026 Foundation Models (`TabCausal`, `CDFM`) comparison
- [`results/alias_7bench_50seed_summary.md`](results/alias_7bench_50seed_summary.md) — `ALIAS` (TMLR 2025) matched-budget & 320k diagnostic comparison
- [`results/runtime_summary.md`](results/runtime_summary.md) — Wall-clock runtime across 16 methods and 9 benchmarks

---

## Citation

If you find this code or paper useful in your research, please consider citing:

```bibtex
@article{le2026marlcd,
  title   = {MARL-CD: Cooperative Multi-Agent Reinforcement Learning for Causal Discovery},
  author  = {Le, Yuan},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026}
}
```

---

## License & Acknowledgments

- All original **MARL-CD** code (`marlcd/`, `experiments/`, `RL-BIC/` re-implementation) is released under the [MIT License](LICENSE).
- The `CORL/` directory retains the original Apache-2.0 license headers from Huawei Noah's Ark Lab (`gCastle`).
- Synthetic data generation protocols and Sachs benchmark follow Zhu et al. (ICLR 2020, RL-BIC) and Sachs et al. (Science 2005).
