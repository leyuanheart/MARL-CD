# coding=utf-8
"""
Fair small-scale pilot comparison of ALIAS (TMLR 2025) vs MARL-CD / CORL-2 / RL-BIC
on the exact same benchmark datasets, seeds, regression backends (LR / QR / GPR),
BIC / BIC2 formulas, and post-processing pruning.

Key design for strict fairness:
1. Uses official ALIAS Vec2DAG parameterization (ALIAS/alias/DAGEnv.py),
   action space Box(-10, 10, d*(d+1)//2), Discrete(1) obs, and SB3 PPO
   with official default hyper-parameters (n_envs=64, n_steps=1, n_epochs=1,
   normalize_advantage=True, lr=3e-4, device='cpu').
2. Uses MARL-CD's exact NodeDecomposedBICScorer (LR/QR/GPR + exact BIC/BIC2)
   scaled to ALIAS's exact reward magnitude (-raw_bic + log(d) for EV/BIC2,
   -raw_bic / d for NV/BIC).
3. Snapshots BOTH ALIAS's official deterministic policy output (`det`) AND
   best-scored DAG seen so far (`best`) at:
     - exact MARL-CD matched evaluation budget,
     - intermediate budgets (e.g., CORL-2 matched budget),
     - ALIAS paper full default (20,000 steps * 64 = 1,280,000 DAG evals).
4. Saves atomic per-seed JSONs and generates compact CSV/Markdown summary
   comparing against existing MARL-CD, CORL-2, and RL-BIC runs on the exact same seeds.
"""

import argparse
import csv
import json
import os
import pickle
import sys
import time
import warnings
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.preprocessing import StandardScaler
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = REPO_ROOT / "experiments"
ALIAS_DIR = REPO_ROOT / "ALIAS"
RLBIC_DIR = REPO_ROOT / "RL-BIC"
for p in (str(REPO_ROOT), str(EXP_DIR), str(ALIAS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
if str(RLBIC_DIR) not in sys.path:
    sys.path.append(str(RLBIC_DIR))

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=SyntaxWarning)

from alias.DAGEnv import DAGEnv
from marlcd.scoring import NodeDecomposedBICScorer
from marlcd.utils import (
    count_accuracy,
    prune_dag_by_greedy_gpr,
    prune_dag_by_linear_coef,
    prune_dag_by_quadratic_coef,
)
from run_iclr2020_suite import _load_dataset_for_seed, get_experiment_spec


# ---------------- Benchmark Registry for Pilot ----------------

PILOT_BENCHMARKS = {
    "exp1_12_eq_gauss_BIC2": {
        "exp_name": "exp1_12_eq_gauss",
        "score_type": "BIC",
        "reg_type": "LR",
        "normalize": False,
        "marl_budget_steps": 540,   # 540 * 64 = 34,560 (exact MARL-CD 120*16*18)
        "checkpoints": [540, 2000, 5000, 10000, 20000],
        "max_steps": 20000,
        "compare": [
            ("MARL-CD", REPO_ROOT / "experiments/iclr2020_50seed_results/exp1_12_eq_gauss/runs", "MARL-CD_BIC2"),
            ("CORL-2", REPO_ROOT / "experiments/corl_vs_iclr2020/exp1_12_eq_gauss/runs", "CORL-2_BIC2"),
            ("RL-BIC2", REPO_ROOT / "experiments/iclr2020_50seed_results/exp1_12_eq_gauss/runs", "RL-BIC2"),
        ],
    },
    "exp1_12_uneq_gauss_BIC2": {
        "exp_name": "exp1_12_uneq_gauss",
        "score_type": "BIC",
        "reg_type": "LR",
        "normalize": False,
        "marl_budget_steps": 540,
        "checkpoints": [540, 2000, 5000, 10000, 20000],
        "max_steps": 20000,
        "compare": [
            ("MARL-CD", REPO_ROOT / "experiments/iclr2020_50seed_results/exp1_12_uneq_gauss/runs", "MARL-CD_BIC2"),
            ("CORL-2", REPO_ROOT / "experiments/corl_vs_iclr2020/exp1_12_uneq_gauss/runs", "CORL-2_BIC2"),
            ("RL-BIC2", REPO_ROOT / "experiments/iclr2020_50seed_results/exp1_12_uneq_gauss/runs", "RL-BIC2"),
        ],
    },
    "exp1_12_uneq_gauss_BIC": {
        "exp_name": "exp1_12_uneq_gauss",
        "score_type": "BIC_different_var",
        "reg_type": "LR",
        "normalize": False,
        "marl_budget_steps": 540,
        "checkpoints": [540, 2000, 5000, 10000, 20000],
        "max_steps": 20000,
        "compare": [
            ("MARL-CD", REPO_ROOT / "experiments/iclr2020_50seed_results/exp1_12_uneq_gauss/runs", "MARL-CD_BIC"),
            ("CORL-2", REPO_ROOT / "experiments/corl_vs_iclr2020/exp1_12_uneq_gauss/runs", "CORL-2_BIC"),
            ("RL-BIC", REPO_ROOT / "experiments/iclr2020_50seed_results/exp1_12_uneq_gauss/runs", "RL-BIC"),
        ],
    },
    "exp1_12_uneq_lingam_BIC2": {
        "exp_name": "exp1_12_uneq_lingam",
        "score_type": "BIC",
        "reg_type": "LR",
        "normalize": False,
        "marl_budget_steps": 540,
        "checkpoints": [540, 2000, 5000, 10000, 20000],
        "max_steps": 20000,
        "compare": [
            ("MARL-CD", REPO_ROOT / "experiments/iclr2020_50seed_results/exp1_12_uneq_lingam/runs", "MARL-CD_BIC2"),
            ("CORL-2", REPO_ROOT / "experiments/corl_vs_iclr2020/exp1_12_uneq_lingam/runs", "CORL-2_BIC2"),
            ("RL-BIC2", REPO_ROOT / "experiments/iclr2020_50seed_results/exp1_12_uneq_lingam/runs", "RL-BIC2"),
        ],
    },
    "exp2_quad_BIC2": {
        "exp_name": "exp2_quad",
        "score_type": "BIC",
        "reg_type": "QR",
        "normalize": False,
        "marl_budget_steps": 480,   # 480 * 64 = 30,720 (exact MARL-CD 120*16*16)
        "checkpoints": [480, 2000, 5000, 10000, 20000],
        "max_steps": 20000,
        "compare": [
            ("MARL-CD", REPO_ROOT / "experiments/iclr2020_50seed_results/exp2_quad/runs", "MARL-CD_QR"),
            ("CORL-2", REPO_ROOT / "experiments/corl_vs_iclr2020/exp2_quad/runs", "CORL-2_QR"),
            ("RL-BIC2", REPO_ROOT / "experiments/iclr2020_50seed_results/exp2_quad/runs", "RL-BIC2_QR"),
        ],
    },
    "exp4_sachs_BIC2": {
        "exp_name": "exp4_sachs",
        "score_type": "BIC",
        "reg_type": "GPR",
        "normalize": True,
        "marl_budget_steps": 270,   # 270 * 64 = 17,280 (exact MARL-CD 90*12*16)
        "checkpoints": [270, 1000, 2000, 5000, 20000],
        "max_steps": 20000,
        "compare": [
            ("MARL-CD", REPO_ROOT / "experiments/iclr2020_50seed_results/exp4_sachs/runs", "MARL-CD_Sachs_BIC2"),
            ("CORL-2", REPO_ROOT / "experiments/corl_vs_iclr2020/exp4_sachs/runs", "CORL-2_Sachs_BIC2"),
            ("RL-BIC2", REPO_ROOT / "experiments/iclr2020_50seed_results/exp4_sachs/runs", "RL-BIC2_Sachs"),
        ],
    },
    "exp1_30_gauss_BIC2": {
        "exp_name": "exp1_30_gauss",
        "score_type": "BIC",
        "reg_type": "LR",
        "normalize": False,
        "marl_budget_steps": 3750,  # 3750 * 64 = 240,000 (MARL-CD OrdElite 250*16*60)
        "checkpoints": [1350, 3750, 5000, 10000, 20000],
        "max_steps": 20000,
        "compare": [
            ("MARL-CD(OrdElite)", REPO_ROOT / "experiments/marlcd_30node_pilot/exp1_30_gauss/runs", "MARL-CD_T60_U250_OrdElite"),
            ("MARL-CD(base)", REPO_ROOT / "experiments/iclr2020_50seed_results/exp1_30_gauss/runs", "MARL-CD_BIC2"),
            ("CORL-2", REPO_ROOT / "experiments/corl_vs_iclr2020/exp1_30_gauss/runs", "CORL-2_BIC2"),
            ("RL-BIC2", REPO_ROOT / "experiments/iclr2020_50seed_results/exp1_30_gauss/runs", "RL-BIC2"),
        ],
    },
}


# ---------------- Unified Vectorized ALIAS Environment ----------------

class UnifiedALIASVecEnv(VecEnv):
    """
    Fast vectorized single-process VecEnv mathematically identical to official
    ALIAS/alias/VecDAGEnv.py + DAGEnv.py, backed by MARL-CD's NodeDecomposedBICScorer.
    """

    def __init__(self, scorer: NodeDecomposedBICScorer, n_envs: int = 64):
        self.scorer = scorer
        self.d = scorer.d
        self.m = scorer.m
        self.bic_penalty = scorer.bic_penalty
        self.score_type = scorer.score_type
        self.base_env = DAGEnv(nodes=self.d, dag_scorer=None)
        self.tril_r, self.tril_c = np.tril_indices(self.d, -1)
        self.bit_weights = (1 << np.arange(self.d, dtype=np.int64))
        self.log_d = float(np.log(self.d))
        self.total_dag_evals = 0
        self.best_raw_bic = float("inf")
        self.best_dag = None

        super().__init__(
            num_envs=n_envs,
            observation_space=self.base_env.observation_space,
            action_space=self.base_env.action_space,
        )
        self.buf_dones = np.ones((self.num_envs,), dtype=bool)
        self.buf_rews = np.zeros((self.num_envs,), dtype=np.float32)
        self.buf_obs = np.zeros((self.num_envs,), dtype=np.int64)
        self._pending_actions = None

    def vec2dag_single(self, z: np.ndarray) -> np.ndarray:
        return self.base_env.vec2dag(z)

    def vec2dag_batch(self, actions: np.ndarray) -> np.ndarray:
        B = actions.shape[0]
        d = self.d
        p = actions[:, :d]
        E = np.zeros((B, d, d), dtype=actions.dtype)
        E[:, self.tril_r, self.tril_c] = actions[:, d:]
        undir = (E + np.swapaxes(E, 1, 2)) > 0
        orient = p[:, :, None] < p[:, None, :]
        return (undir & orient).astype(np.int32)

    def reset(self):
        self._reset_seeds()
        return np.zeros((self.num_envs,), dtype=np.int64)

    def step_async(self, actions: np.ndarray):
        self._pending_actions = actions

    def step_wait(self):
        dags = self.vec2dag_batch(self._pending_actions)  # (B, d, d), dags[b, j, i] = 1 iff j -> i
        B, d = dags.shape[0], self.d
        col_masks = np.matmul(dags.transpose(0, 2, 1), self.bit_weights)  # (B, d) int64
        in_degs = dags.sum(axis=1, dtype=np.float64)                      # (B, d)

        d_rss = self.scorer.d_RSS
        rss_mat = np.empty((B, d), dtype=np.float64)
        masks_list = col_masks.tolist()
        for b in range(B):
            row_masks = masks_list[b]
            for i in range(d):
                cm = row_masks[i]
                val = d_rss.get((i, cm))
                if val is None:
                    parents = np.flatnonzero(dags[b, :, i])
                    val = self.scorer._get_or_compute_rss(i, cm, parents)
                rss_mat[b, i] = val

        if self.score_type == "BIC":
            raw_bics = np.log(rss_mat.sum(axis=1) / self.m + 1e-8) + in_degs.sum(axis=1) * (self.bic_penalty / d)
            rews = -raw_bics + self.log_d
        else:
            raw_bics = (np.log(rss_mat / self.m + 1e-8) + in_degs * self.bic_penalty).sum(axis=1)
            rews = -raw_bics / d

        min_idx = int(np.argmin(raw_bics))
        if raw_bics[min_idx] < self.best_raw_bic:
            self.best_raw_bic = float(raw_bics[min_idx])
            self.best_dag = dags[min_idx].copy()

        self.total_dag_evals += B
        self.buf_rews[:] = rews.astype(np.float32)
        infos = [{"TimeLimit.truncated": False} for _ in range(B)]
        return (
            self.buf_obs.copy(),
            self.buf_rews.copy(),
            self.buf_dones.copy(),
            infos,
        )

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self.base_env, attr_name) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        setattr(self.base_env, attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        fn = getattr(self.base_env, method_name)
        return [fn(*method_args, **method_kwargs) for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]


def prune_dag(adj: np.ndarray, X_work: np.ndarray, reg_type: str, device: torch.device) -> np.ndarray:
    adj_i = (adj > 0.5).astype(np.int32)
    if reg_type == "LR":
        return prune_dag_by_linear_coef(adj_i, X_work, threshold=0.3)
    if reg_type == "QR":
        return prune_dag_by_quadratic_coef(adj_i, X_work, threshold=0.3)
    if reg_type == "GPR":
        return prune_dag_by_greedy_gpr(adj_i, X_work, device=device)
    raise ValueError(f"Unsupported reg_type: {reg_type}")


def eval_dag_metrics(raw_dag: np.ndarray, true_dag: np.ndarray, X_work: np.ndarray, reg_type: str, device: torch.device) -> dict:
    raw_i = (raw_dag > 0.5).astype(np.int32)
    pruned = prune_dag(raw_i, X_work, reg_type=reg_type, device=device)
    return {
        "raw": count_accuracy(true_dag, raw_i),
        "pruned": count_accuracy(true_dag, pruned),
        "correct_edges": int(np.sum((pruned > 0) & (true_dag > 0))),
    }


class CheckpointEvalCallback(BaseCallback):
    """Records both deterministic policy DAG (`det`) and best-seen DAG (`best`) at step checkpoints."""

    def __init__(self, vec_env: UnifiedALIASVecEnv, true_dag: np.ndarray, X_work: np.ndarray,
                 reg_type: str, device: torch.device, checkpoint_steps: list, t_start: float):
        super().__init__(verbose=0)
        self.vec_env = vec_env
        self.true_dag = true_dag
        self.X_work = X_work
        self.reg_type = reg_type
        self.device = device
        self.checkpoint_set = set(int(s) for s in checkpoint_steps)
        self.t_start = t_start
        self.n_calls_steps = 0
        self.snapshots = {}

    def _on_step(self) -> bool:
        self.n_calls_steps += 1
        if self.n_calls_steps in self.checkpoint_set:
            obs = np.zeros((1,), dtype=np.int64)
            action, _ = self.model.predict(obs, deterministic=True)
            det_dag = self.vec_env.vec2dag_single(action[0])
            best_dag = self.vec_env.best_dag
            if best_dag is None:
                best_dag = det_dag

            t_now = time.time() - self.t_start
            det_m = eval_dag_metrics(det_dag, self.true_dag, self.X_work, self.reg_type, self.device)
            best_m = eval_dag_metrics(best_dag, self.true_dag, self.X_work, self.reg_type, self.device)

            self.snapshots[str(self.n_calls_steps)] = {
                "steps_per_env": self.n_calls_steps,
                "total_evals": int(self.vec_env.total_dag_evals),
                "unique_graphs": int(self.vec_env.total_dag_evals),
                "rss_cache": int(len(self.vec_env.scorer.d_RSS)),
                "best_raw_bic": float(self.vec_env.best_raw_bic),
                "elapsed_sec": round(float(t_now), 2),
                "det": det_m,
                "best": best_m,
            }
        return True


def _ensure_sachs_rss_cache(cache_path: Path) -> Path:
    """Precompute exact GPR d_RSS for all 2^11 parent sets on fixed Sachs data once on GPU."""
    if cache_path.exists():
        return cache_path
    spec = get_experiment_spec("exp4_sachs", mode="matched_budget")
    sachs_dir = str(REPO_ROOT / "experiments" / "sachs_data")
    X_raw, _ = _load_dataset_for_seed(spec["dataset"], 0, sachs_dir)
    X_work = StandardScaler().fit_transform(np.asarray(X_raw, dtype=np.float64))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    scorer = NodeDecomposedBICScorer(X=X_work, score_type="BIC", reg_type="GPR", device=device)
    d = scorer.d
    for mask in range(1, 1 << d):
        parents = np.array([j for j in range(d) if (mask >> j) & 1], dtype=np.int64)
        if len(parents) == d:
            continue
        # Populates all non-parent targets j not in parents in one Cholesky solve
        scorer._populate_gpr_for_parent_set(parents, mask)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(cache_path) + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(scorer.d_RSS, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, cache_path)
    print(f"Precomputed Sachs GPR RSS cache ({len(scorer.d_RSS)} entries) in {time.time() - t0:.1f}s -> {cache_path}", flush=True)
    return cache_path


def run_single_task(task: dict) -> dict:
    out_path = Path(task["out_path"])
    if out_path.exists() and not task.get("overwrite", False):
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    bench_key = task["bench_key"]
    cfg = PILOT_BENCHMARKS[bench_key]
    seed = int(task["seed"])
    n_envs = int(task["n_envs"])
    max_steps = int(task["max_steps"])
    checkpoints = sorted(set([s for s in cfg["checkpoints"] if s <= max_steps] + [max_steps]))

    spec = get_experiment_spec(cfg["exp_name"], mode="matched_budget")
    sachs_dir = str(REPO_ROOT / "experiments" / "sachs_data")
    X_raw, true_dag = _load_dataset_for_seed(spec["dataset"], seed, sachs_dir)

    X_f64 = np.asarray(X_raw, dtype=np.float64)
    X_work = StandardScaler().fit_transform(X_f64) if cfg["normalize"] else X_f64.copy()

    pre_cache_path = task.get("precomputed_rss_path")
    if pre_cache_path and Path(pre_cache_path).exists():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if (cfg["reg_type"] == "GPR" and torch.cuda.is_available()) else "cpu")

    t_start = time.time()
    scorer = NodeDecomposedBICScorer(
        X=X_work,
        score_type=cfg["score_type"],
        reg_type=cfg["reg_type"],
        device=device,
    )
    if pre_cache_path and Path(pre_cache_path).exists():
        with open(pre_cache_path, "rb") as f:
            scorer.d_RSS.update(pickle.load(f))
    vec_env = UnifiedALIASVecEnv(scorer=scorer, n_envs=n_envs)

    # Official ALIAS PPO hyper-parameters (ALIAS/configs/ALIAS_default.yml)
    model = PPO(
        "MlpPolicy",
        vec_env,
        n_steps=1,
        n_epochs=1,
        normalize_advantage=True,
        device="cpu",
        verbose=0,
        seed=seed,
    )
    cb = CheckpointEvalCallback(
        vec_env=vec_env,
        true_dag=true_dag,
        X_work=X_work,
        reg_type=cfg["reg_type"],
        device=device,
        checkpoint_steps=checkpoints,
        t_start=t_start,
    )
    model.learn(total_timesteps=max_steps * n_envs, callback=cb, progress_bar=False)
    total_elapsed = time.time() - t_start

    final_snap = cb.snapshots[str(max_steps)]
    marl_step = str(cfg["marl_budget_steps"])
    matched_snap = cb.snapshots.get(marl_step, final_snap)

    record = {
        "status": "ok",
        "bench_key": bench_key,
        "exp_name": cfg["exp_name"],
        "score_type": cfg["score_type"],
        "reg_type": cfg["reg_type"],
        "seed": seed,
        "d": int(true_dag.shape[0]),
        "true_edges": int(np.sum(true_dag > 0)),
        "n_envs": n_envs,
        "max_steps": max_steps,
        "marl_budget_steps": cfg["marl_budget_steps"],
        "total_elapsed_sec": round(float(total_elapsed), 2),
        "matched": matched_snap,
        "final": final_snap,
        "snapshots": cb.snapshots,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = str(out_path) + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, out_path)
    return record


# ---------------- Summary Aggregation ----------------

def _paired_wilcoxon(marl_by_seed: dict, other_by_seed: dict):
    common = sorted(set(marl_by_seed.keys()) & set(other_by_seed.keys()))
    if not common:
        return "-", "-"
    a = np.array([marl_by_seed[s] for s in common], dtype=np.float64)
    b = np.array([other_by_seed[s] for s in common], dtype=np.float64)
    w = int(np.sum(a < b))
    t = int(np.sum(a == b))
    l = int(np.sum(a > b))
    wtl = f"{w}/{t}/{l}"
    diff = a - b
    if np.all(diff == 0):
        return wtl, "1.000"
    try:
        _, pval = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
        p_str = f"{pval:.2e}" if pval < 1e-3 else f"{pval:.4f}"
    except Exception:
        p_str = "-"
    return wtl, p_str


def _load_existing_baseline(runs_dir: Path, tag: str, seeds: list) -> dict:
    shds, raw_shds, fdrs, tprs, times, uniqs, rsss = [], [], [], [], [], [], []
    by_seed = {}
    for s in seeds:
        p = runs_dir / f"{tag}_seed{s:03d}.json"
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            rec = json.load(f)
        pr = rec["pruned"]
        rw = rec.get("raw", pr)
        shd = float(pr["shd"])
        shds.append(shd)
        raw_shds.append(float(rw["shd"]))
        fdrs.append(float(pr["fdr"]))
        tprs.append(float(pr["tpr"]))
        times.append(float(rec.get("elapsed_sec", 0.0)))
        uniqs.append(int(rec.get("unique_graphs", rec.get("unique_orders", 0))))
        rsss.append(int(rec.get("rss_cache", 0)))
        by_seed[s] = shd
    if not shds:
        return None
    arr = np.asarray(shds, dtype=np.float64)
    return {
        "n": len(shds),
        "shd_mean": float(np.mean(arr)),
        "shd_std": float(np.std(arr)),
        "shd_med": float(np.median(arr)),
        "n_zero": int(np.sum(arr == 0)),
        "raw_shd_mean": float(np.mean(raw_shds)),
        "fdr_mean": float(np.mean(fdrs)),
        "tpr_mean": float(np.mean(tprs)),
        "time_mean": float(np.mean(times)),
        "uniq_mean": float(np.mean(uniqs)),
        "rss_mean": float(np.mean(rsss)),
        "by_seed": by_seed,
    }


def _agg_alias_records(records: list, step_key: str, mode: str) -> dict:
    shds, raw_shds, fdrs, tprs, times, evals, uniqs, rsss = [], [], [], [], [], [], [], []
    by_seed = {}
    for rec in records:
        snap = rec["snapshots"].get(step_key)
        if snap is None:
            continue
        pr = snap[mode]["pruned"]
        rw = snap[mode]["raw"]
        shd = float(pr["shd"])
        shds.append(shd)
        raw_shds.append(float(rw["shd"]))
        fdrs.append(float(pr["fdr"]))
        tprs.append(float(pr["tpr"]))
        times.append(float(snap["elapsed_sec"]))
        evals.append(int(snap["total_evals"]))
        uniqs.append(int(snap["unique_graphs"]))
        rsss.append(int(snap["rss_cache"]))
        by_seed[int(rec["seed"])] = shd
    if not shds:
        return None
    arr = np.asarray(shds, dtype=np.float64)
    return {
        "n": len(shds),
        "shd_mean": float(np.mean(arr)),
        "shd_std": float(np.std(arr)),
        "shd_med": float(np.median(arr)),
        "n_zero": int(np.sum(arr == 0)),
        "raw_shd_mean": float(np.mean(raw_shds)),
        "fdr_mean": float(np.mean(fdrs)),
        "tpr_mean": float(np.mean(tprs)),
        "time_mean": float(np.mean(times)),
        "evals": int(np.mean(evals)),
        "uniq_mean": float(np.mean(uniqs)),
        "rss_mean": float(np.mean(rsss)),
        "by_seed": by_seed,
    }


def write_summary(out_dir: Path, bench_keys: list, seeds: list):
    rows = []
    seed_desc = f"{seeds[0]}..{seeds[-1]}" if len(seeds) > 5 else str(seeds)
    md_lines = [
        "# ALIAS (TMLR 2025) vs. MARL-CD / CORL-2 / RL-BIC Comparison",
        "",
        f"- Common seeds: `{seed_desc}` (n={len(seeds)})",
        "- Identical datasets, `NodeDecomposedBICScorer` (LR/QR/GPR), BIC/BIC2 definitions, and post-processing pruning.",
        "- ALIAS uses official PPO defaults (`n_envs=64, n_steps=1, n_epochs=1, normalize_advantage=True, lr=3e-4`).",
        "- `W/T/L` and two-sided paired Wilcoxon `p` compare flagship `MARL-CD` (first row) against each method on pruned SHD.",
        "",
    ]

    for bk in bench_keys:
        cfg = PILOT_BENCHMARKS[bk]
        runs_dir = out_dir / bk / "runs"
        records = []
        for s in seeds:
            p = runs_dir / f"ALIAS_seed{s:03d}.json"
            if p.exists():
                with open(p, "r", encoding="utf-8") as f:
                    records.append(json.load(f))
        if not records:
            continue

        md_lines.append(f"## {bk} (`{cfg['reg_type']}`, `{cfg['score_type']}`, n={len(records)})")
        md_lines.append("")
        md_lines.append("| Method | Budget | SHD (mean±std) | Med / =0 | Raw SHD | FDR | TPR | Time (s) | W/T/L (MARL vs.) | Wilcoxon p |")
        md_lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |")

        marl_ref = None
        # Existing baselines
        for idx_b, (label, b_dir, tag) in enumerate(cfg["compare"]):
            st = _load_existing_baseline(b_dir, tag, seeds)
            if st is None:
                continue
            if idx_b == 0:
                marl_ref = st["by_seed"]
                wtl, p_str = "---", "---"
            else:
                wtl, p_str = _paired_wilcoxon(marl_ref, st["by_seed"]) if marl_ref else ("-", "-")
            md_lines.append(
                f"| {label} | {st['uniq_mean']:.0f} | {st['shd_mean']:.2f} ± {st['shd_std']:.2f} | "
                f"{st['shd_med']:.1f} / {st['n_zero']}/{st['n']} | {st['raw_shd_mean']:.1f} | "
                f"{st['fdr_mean']:.3f} | {st['tpr_mean']:.3f} | {st['time_mean']:.1f} | {wtl} | {p_str} |"
            )
            rows.append({
                "benchmark": bk, "method": label, "n": st["n"], "evals": int(round(st["uniq_mean"])),
                "shd_mean": round(st["shd_mean"], 4), "shd_std": round(st["shd_std"], 4),
                "shd_med": round(st["shd_med"], 2), "n_zero": st["n_zero"],
                "raw_shd_mean": round(st["raw_shd_mean"], 2),
                "fdr_mean": round(st["fdr_mean"], 4), "tpr_mean": round(st["tpr_mean"], 4),
                "rss_cache": round(st["rss_mean"], 1), "time_sec": round(st["time_mean"], 2),
                "wtl_marl_vs": wtl, "wilcoxon_p": p_str,
            })

        # Common ALIAS checkpoints present in ALL loaded records
        common_steps = set(records[0]["snapshots"].keys())
        for rec in records[1:]:
            common_steps &= set(rec["snapshots"].keys())

        marl_s = str(cfg["marl_budget_steps"])
        show_steps = []
        for st_k in [marl_s, "1350", "2000", "5000", "20000"]:
            if st_k in common_steps and st_k not in show_steps:
                show_steps.append(st_k)
        # Keep chronological order
        show_steps = sorted(show_steps, key=int)

        for st_k in show_steps:
            tag_prefix = "ALIAS (matched)" if st_k == marl_s else (
                "ALIAS (full 20k)" if st_k == "20000" else f"ALIAS ({st_k}st)"
            )
            for mode in ("det", "best"):
                if st_k not in (marl_s, show_steps[-1]) and mode == "best":
                    continue
                st = _agg_alias_records(records, st_k, mode)
                if st is None:
                    continue
                wtl, p_str = _paired_wilcoxon(marl_ref, st["by_seed"]) if marl_ref else ("-", "-")
                lbl = f"{tag_prefix} [{mode}]"
                md_lines.append(
                    f"| {lbl} | {st['evals']:,} | {st['shd_mean']:.2f} ± {st['shd_std']:.2f} | "
                    f"{st['shd_med']:.1f} / {st['n_zero']}/{st['n']} | {st['raw_shd_mean']:.1f} | "
                    f"{st['fdr_mean']:.3f} | {st['tpr_mean']:.3f} | {st['time_mean']:.1f} | {wtl} | {p_str} |"
                )
                rows.append({
                    "benchmark": bk, "method": lbl, "n": st["n"], "evals": st["evals"],
                    "shd_mean": round(st["shd_mean"], 4), "shd_std": round(st["shd_std"], 4),
                    "shd_med": round(st["shd_med"], 2), "n_zero": st["n_zero"],
                    "raw_shd_mean": round(st["raw_shd_mean"], 2),
                    "fdr_mean": round(st["fdr_mean"], 4), "tpr_mean": round(st["tpr_mean"], 4),
                    "rss_cache": round(st["rss_mean"], 1), "time_sec": round(st["time_mean"], 2),
                    "wtl_marl_vs": wtl, "wilcoxon_p": p_str,
                })

        md_lines.append("")

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "SUMMARY.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    if rows:
        with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", nargs="+", default=list(PILOT_BENCHMARKS.keys()))
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--seed_range", nargs=2, type=int, default=None, metavar=("START", "END"))
    parser.add_argument("--n_envs", type=int, default=64)
    parser.add_argument("--max_steps", type=int, default=None, help="Override max steps_per_env")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "experiments" / "alias_pilot"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.seed_range is not None:
        seeds = list(range(args.seed_range[0], args.seed_range[1]))
    elif args.seeds is not None:
        seeds = args.seeds
    else:
        seeds = [0, 1, 2, 3, 4]

    out_dir = Path(args.out_dir)

    # Precompute shared Sachs GPR RSS cache if exp4_sachs_BIC2 is requested
    sachs_cache_path = None
    if "exp4_sachs_BIC2" in args.benchmarks:
        sachs_cache_path = str(_ensure_sachs_rss_cache(out_dir / "_sachs_gpr_rss_cache.pkl"))

    tasks = []
    for bk in args.benchmarks:
        if bk not in PILOT_BENCHMARKS:
            raise ValueError(f"Unknown benchmark: {bk}. Choices: {list(PILOT_BENCHMARKS.keys())}")
        cfg = PILOT_BENCHMARKS[bk]
        ms = args.max_steps if args.max_steps is not None else cfg["max_steps"]
        for s in seeds:
            tasks.append({
                "bench_key": bk,
                "seed": s,
                "n_envs": args.n_envs,
                "max_steps": ms,
                "out_path": str(out_dir / bk / "runs" / f"ALIAS_seed{s:03d}.json"),
                "overwrite": args.overwrite,
                "precomputed_rss_path": sachs_cache_path if bk == "exp4_sachs_BIC2" else None,
            })

    t0 = time.time()
    pending = [t for t in tasks if args.overwrite or not Path(t["out_path"]).exists()]
    print(
        f"ALIAS 50-seed runner: {len(pending)} pending / {len(tasks)} total tasks "
        f"across {len(args.benchmarks)} benchmarks (workers={args.workers})...",
        flush=True,
    )
    if pending:
        if args.workers <= 1:
            for idx, t in enumerate(pending, 1):
                rec = run_single_task(t)
                if idx % 10 == 0 or idx == len(pending):
                    print(
                        f"[{idx}/{len(pending)}] {rec['bench_key']} seed={rec['seed']} "
                        f"matched_det={rec['matched']['det']['pruned']['shd']} "
                        f"final_det={rec['final']['det']['pruned']['shd']} ({rec['total_elapsed_sec']}s)",
                        flush=True,
                    )
        else:
            # Sachs uses precomputed CPU cache, so all tasks with precomputed cache or non-GPR run in CPU pool
            cpu_tasks = [
                t for t in pending
                if PILOT_BENCHMARKS[t["bench_key"]]["reg_type"] != "GPR" or t.get("precomputed_rss_path")
            ]
            gpu_tasks = [t for t in pending if t not in cpu_tasks]

            done = 0
            if cpu_tasks:
                with ProcessPoolExecutor(max_workers=args.workers) as ex:
                    futs = {ex.submit(run_single_task, t): t for t in cpu_tasks}
                    for fut in as_completed(futs):
                        done += 1
                        rec = fut.result()
                        if done % 15 == 0 or done == len(pending):
                            print(
                                f"[{done}/{len(pending)}] {rec['bench_key']} seed={rec['seed']} "
                                f"matched_det={rec['matched']['det']['pruned']['shd']} "
                                f"final_det={rec['final']['det']['pruned']['shd']} ({rec['total_elapsed_sec']}s)",
                                flush=True,
                            )
            for t in gpu_tasks:
                done += 1
                rec = run_single_task(t)
                print(
                    f"[{done}/{len(pending)}] {rec['bench_key']} seed={rec['seed']} "
                    f"matched_det={rec['matched']['det']['pruned']['shd']} "
                    f"final_det={rec['final']['det']['pruned']['shd']} ({rec['total_elapsed_sec']}s)",
                    flush=True,
                )

    write_summary(out_dir, args.benchmarks, seeds)
    print(f"Done in {time.time() - t0:.1f}s. Summary saved to {out_dir / 'SUMMARY.md'}", flush=True)


if __name__ == "__main__":
    main()
