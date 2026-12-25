# coding=utf-8
"""
Matched-budget Non-RL & No-PPO Search Controls on 12-node ICLR 2020 Benchmarks
(exp1_12_eq_gauss under BIC2 and exp1_12_uneq_gauss under BIC_different_var, seeds 0..49).

Isolates the true contribution of MAPPO policy learning vs. the DAG-manifold action space,
Two-Phase DAG Coordination, best-so-far tracking, and elite warm-starts under 100% identical:
  - observational data X and seeds (0..49),
  - NodeDecomposedBICScorer (exact LR Gram BIC / BIC2),
  - 1-step structural operators (Add, Delete, Reverse, No-Op),
  - evaluation budget (~34,675 unique DAGs / 120*16*18 = 34,560 transitions),
  - post-processing pruning (|w| > 0.3).

Control baselines:
  1. Random_DAG_Walk     : Uniform random valid-masked multi-agent actions + Two-Phase DAG Coord
                           (same U=120, E=16, T=18 rollout structure, empty-graph resets, best-so-far).
  2. Frozen_Policy_NoPPO : Full MARL-CD network + observational priors + Two-Phase DAG Coord +
                           Boltzmann Elite Warm-Start (rho_max=0.45), but ZERO PPO/GMM gradient updates.
  3. Greedy_HC_Matched   : Multi-restart steepest-descent Greedy Hill-Climbing over Add/Delete/Reverse
                           on strict DAGs using the exact same scorer until reaching MARL-CD's matched
                           unique DAG evaluation budget (34,675 unique graphs).

Outputs under experiments/search_controls/:
  - <bench>/runs/<method>_seed<NNN>.json
  - SUMMARY.md & SUMMARY.csv (paired against existing MARL-CD 50-seed runs, ddof=1, two-sided Wilcoxon)
"""

import argparse
import csv
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = REPO_ROOT / "experiments"
RLBIC_DIR = REPO_ROOT / "RL-BIC"
for p in (str(REPO_ROOT), str(EXP_DIR), str(RLBIC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=SyntaxWarning)

from marlcd.config import MARLCDConfig
from marlcd.elite_buffer import EliteDAGArchive
from marlcd.env import VectorizedCausalEnv
from marlcd.networks import MARLCDPolicyValueNet
from marlcd.scoring import NodeDecomposedBICScorer
from marlcd.utils import (
    compute_batch_reachability,
    compute_batch_valid_action_mask,
    compute_observational_priors,
    count_accuracy,
    prune_dag_by_greedy_gpr,
    prune_dag_by_linear_coef,
    set_seed,
)
from run_iclr2020_suite import _load_dataset_for_seed, get_experiment_spec

BENCHMARKS = {
    "exp1_12_eq_gauss_BIC2": {
        "exp_name": "exp1_12_eq_gauss",
        "score_type": "BIC",
        "reg_type": "LR",
        "normalize": False,
        "marl_dir": REPO_ROOT / "experiments/iclr2020_50seed_results/exp1_12_eq_gauss/runs",
        "marl_tag": "MARL-CD_BIC2",
        "budget_unique": 34675,
    },
    "exp1_12_uneq_gauss_BIC": {
        "exp_name": "exp1_12_uneq_gauss",
        "score_type": "BIC_different_var",
        "reg_type": "LR",
        "normalize": False,
        "marl_dir": REPO_ROOT / "experiments/iclr2020_50seed_results/exp1_12_uneq_gauss/runs",
        "marl_tag": "MARL-CD_BIC",
        "budget_unique": 34960,
    },
    "exp1_30_gauss_BIC2": {
        "exp_name": "exp1_30_gauss",
        "score_type": "BIC",
        "reg_type": "LR",
        "normalize": False,
        "marl_dir": REPO_ROOT / "experiments/marlcd_30node_pilot/exp1_30_gauss/runs",
        "marl_tag": "MARL-CD_T60_U250_OrdElite",
        "budget_unique": 240789,
    },
    "exp3_gp_BIC2": {
        "exp_name": "exp3_gp",
        "score_type": "BIC",
        "reg_type": "GPR",
        "normalize": True,
        "marl_dir": REPO_ROOT / "experiments/iclr2020_exp3_gp_250up/runs",
        "marl_tag": "MARL-CD_GPR_BIC2",
        "budget_unique": 112798,
    },
    "exp4_sachs_BIC2": {
        "exp_name": "exp4_sachs",
        "score_type": "BIC",
        "reg_type": "GPR",
        "normalize": True,
        "marl_dir": REPO_ROOT / "experiments/iclr2020_50seed_results/exp4_sachs/runs",
        "marl_tag": "MARL-CD_Sachs_BIC2",
        "budget_unique": 17494,
    },
}

METHODS = ["Random_DAG_Walk", "Frozen_Policy_NoPPO", "Greedy_HC_Matched"]


def run_random_dag_walk(X: np.ndarray, score_type: str, algo_seed: int):
    rng = np.random.RandomState(algo_seed)
    cfg = MARLCDConfig(
        score_type=score_type,
        reg_type="LR",
        num_updates=120,
        num_envs=16,
        episode_steps=18,
        enforce_dag=True,
        use_reversal=True,
        elite_init_prob_max=0.0,
        seed=algo_seed,
        device_type="cpu",
    )
    scorer = NodeDecomposedBICScorer(X=X, score_type=score_type, reg_type="LR", device=torch.device("cpu"))
    archive = EliteDAGArchive(max_size=cfg.elite_archive_size, temperature=cfg.elite_sample_temp)
    env = VectorizedCausalEnv(scorer=scorer, elite_archive=archive, config=cfg, rng=rng)
    B, d, T, U = cfg.num_envs, X.shape[1], cfg.episode_steps, cfg.num_updates

    for _ in range(U):
        obs = env.reset(elite_init_prob=0.0)
        for _t in range(T):
            mask = obs["action_mask"]  # [B, d, d]
            actions = np.empty((B, d), dtype=np.int64)
            for b in range(B):
                for i in range(d):
                    valid = np.flatnonzero(mask[b, i])
                    actions[b, i] = int(valid[rng.randint(0, len(valid))])
            obs, _, _, _ = env.step(actions, action_log_probs=None)

    raw_dag = scorer.best_dag.copy()
    pruned_dag = prune_dag_by_linear_coef(raw_dag, X, threshold=0.3)
    return raw_dag, pruned_dag, len(scorer.d_graph), float(scorer.best_dag_score)


def run_frozen_policy_noppo(X: np.ndarray, score_type: str, algo_seed: int):
    set_seed(algo_seed)
    rng = np.random.RandomState(algo_seed)
    device = torch.device("cpu")
    cfg = MARLCDConfig(
        score_type=score_type,
        reg_type="LR",
        num_updates=120,
        num_envs=16,
        episode_steps=18,
        enforce_dag=True,
        use_reversal=True,
        elite_init_prob_max=0.45,
        seed=algo_seed,
        device_type="cpu",
    )
    m, d = X.shape
    X_std_view = StandardScaler().fit_transform(X).astype(np.float32)
    priors = compute_observational_priors(X)
    node_stats_t = torch.from_numpy(priors["node_stats"]).to(device)
    pair_stats_t = torch.from_numpy(priors["pair_stats"]).to(device)

    scorer = NodeDecomposedBICScorer(X=X, score_type=score_type, reg_type="LR", device=device)
    archive = EliteDAGArchive(max_size=cfg.elite_archive_size, temperature=cfg.elite_sample_temp)
    env = VectorizedCausalEnv(scorer=scorer, elite_archive=archive, config=cfg, rng=rng)
    net = MARLCDPolicyValueNet(
        d=d,
        node_stat_dim=priors["node_stats"].shape[1],
        pair_stat_dim=priors["pair_stats"].shape[2],
        config=cfg,
    ).to(device)
    net.eval()

    with torch.no_grad():
        for update_idx in range(1, cfg.num_updates + 1):
            idx = rng.randint(0, m, size=cfg.data_sample_dim)
            x_view_t = torch.from_numpy(X_std_view[idx].T.astype(np.float32)).to(device)
            z_data = net.encode_static_data(x_view_t, node_stats_t)

            progress = (update_idx - 1) / max(cfg.num_updates - 1, 1)
            elite_prob = cfg.elite_init_prob_max * progress if len(archive) > 0 else 0.0
            obs = env.reset(elite_init_prob=elite_prob)

            for _t in range(cfg.episode_steps):
                sf_t = torch.full((cfg.num_envs,), float(obs["step_frac"]), dtype=torch.float32, device=device)
                actions_t, logp_t, _, _ = net.forward_act(
                    x_view=x_view_t,
                    node_stats=node_stats_t,
                    pair_stats=pair_stats_t,
                    adj=torch.from_numpy(obs["adj"]).to(device),
                    local_scores=torch.from_numpy(obs["local_scores"]).to(device),
                    h_nodes=torch.from_numpy(obs["h_nodes"]).to(device),
                    reach=torch.from_numpy(obs["reach"]).to(device),
                    step_frac=sf_t,
                    lambda1_norm=0.0,
                    lambda2_log=0.0,
                    action_mask=torch.from_numpy(obs["action_mask"]).to(device),
                    z_data=z_data,
                )
                obs, _, _, _ = env.step(actions_t.numpy(), action_log_probs=logp_t.numpy())

    raw_dag = scorer.best_dag.copy()
    pruned_dag = prune_dag_by_linear_coef(raw_dag, X, threshold=0.3)
    return raw_dag, pruned_dag, len(scorer.d_graph), float(scorer.best_dag_score)


def _prune_by_reg(raw_dag: np.ndarray, X_work: np.ndarray, reg_type: str, device: torch.device) -> np.ndarray:
    if reg_type == "LR":
        return prune_dag_by_linear_coef(raw_dag, X_work, threshold=0.3)
    if reg_type == "GPR":
        return prune_dag_by_greedy_gpr(raw_dag, X_work, device=device)
    raise ValueError(f"Unsupported reg_type: {reg_type}")


def run_greedy_hc_matched(
    X: np.ndarray,
    score_type: str,
    algo_seed: int,
    budget_unique: int,
    reg_type: str = "LR",
    normalize: bool = False,
    device_str: str = "cpu",
):
    rng = np.random.RandomState(algo_seed)
    X_work = StandardScaler().fit_transform(X.astype(np.float64)) if normalize else X.astype(np.float64)
    d = X_work.shape[1]
    device = torch.device("cuda" if (device_str in ("gpu", "cuda") and torch.cuda.is_available()) else "cpu")
    scorer = NodeDecomposedBICScorer(X=X_work, score_type=score_type, reg_type=reg_type, device=device)

    bit_w = [1 << j for j in range(d)]
    d_rss = scorer.d_RSS
    d_graph = scorer.d_graph
    m = scorer.m
    bic_pen = scorer.bic_penalty
    sl = scorer.sl
    scale = scorer._scale_factor

    def _eval_graph_fast(adj: np.ndarray, col_masks: list, rss_vec: list, in_degs: list) -> float:
        key = tuple(col_masks)
        cached = d_graph.get(key)
        if cached is not None:
            return cached["score"]
        if score_type == "BIC_different_var":
            raw_bic = sum(np.log(rss_vec[k] / m + 1e-8) + in_degs[k] * bic_pen for k in range(d))
        else:
            rss_sum = sum(rss_vec)
            raw_bic = float(np.log(rss_sum / m + 1e-8) + sum(in_degs) * (bic_pen / d))
        g_score = float((raw_bic - sl) * scale)
        d_graph[key] = {"score": g_score, "raw_bic": raw_bic}
        if g_score < scorer.best_dag_score:
            scorer.best_dag_score = g_score
            scorer.best_dag_raw_bic = raw_bic
            scorer.best_dag = adj.copy()
        return g_score

    def _get_rss_for_col(adj_col_mask: int, target_i: int) -> float:
        val = d_rss.get((target_i, adj_col_mask))
        if val is not None:
            return val
        parents = np.array([p for p in range(d) if (adj_col_mask >> p) & 1], dtype=np.int64)
        return scorer._get_or_compute_rss(target_i, adj_col_mask, parents)

    def _init_state(adj: np.ndarray):
        col_masks = []
        rss_vec = []
        in_degs = []
        for i in range(d):
            cm = 0
            cnt = 0
            col = adj[:, i]
            for j in range(d):
                if col[j]:
                    cm |= bit_w[j]
                    cnt += 1
            col_masks.append(cm)
            in_degs.append(cnt)
            rss_vec.append(_get_rss_for_col(cm, i))
        sc = _eval_graph_fast(adj, col_masks, rss_vec, in_degs)
        return col_masks, rss_vec, in_degs, sc

    # Evaluate empty graph first
    curr_adj = np.zeros((d, d), dtype=np.int32)
    curr_masks, curr_rss, curr_degs, curr_score = _init_state(curr_adj)
    restart_idx = 0

    while len(d_graph) < budget_unique:
        if restart_idx > 0:
            perm = rng.permutation(d)
            p_edge = rng.uniform(0.05, 0.7)
            curr_adj = np.zeros((d, d), dtype=np.int32)
            for idx_u in range(d):
                for idx_v in range(idx_u + 1, d):
                    if rng.rand() < p_edge:
                        curr_adj[perm[idx_u], perm[idx_v]] = 1
            curr_masks, curr_rss, curr_degs, curr_score = _init_state(curr_adj)
        restart_idx += 1

        while len(d_graph) < budget_unique:
            reach = compute_batch_reachability(curr_adj[None, ...])
            mask = compute_batch_valid_action_mask(curr_adj[None, ...], reach, use_reversal=True)[0]
            best_sc = curr_score
            best_move = None  # (kind, i, j, new_mi, new_mj, new_ri, new_rj, new_di, new_dj)

            for i in range(d):
                m_i = curr_masks[i]
                d_i = curr_degs[i]
                row_mask = mask[i]
                for j in range(d):
                    if i == j or not row_mask[j]:
                        continue
                    if curr_adj[j, i] == 1:
                        # Delete j -> i (only column i changes)
                        new_mi = m_i & ~bit_w[j]
                        new_di = d_i - 1
                        new_ri = _get_rss_for_col(new_mi, i)
                        key = list(curr_masks)
                        key[i] = new_mi
                        key_t = tuple(key)
                        cached = d_graph.get(key_t)
                        if cached is not None:
                            sc = cached["score"]
                        else:
                            if score_type == "BIC_different_var":
                                raw_bic = (
                                    sum(np.log(curr_rss[k] / m + 1e-8) + curr_degs[k] * bic_pen for k in range(d))
                                    - (np.log(curr_rss[i] / m + 1e-8) + d_i * bic_pen)
                                    + (np.log(new_ri / m + 1e-8) + new_di * bic_pen)
                                )
                            else:
                                rss_sum = sum(curr_rss) - curr_rss[i] + new_ri
                                raw_bic = float(np.log(rss_sum / m + 1e-8) + (sum(curr_degs) - 1) * (bic_pen / d))
                            sc = float((raw_bic - sl) * scale)
                            d_graph[key_t] = {"score": sc, "raw_bic": raw_bic}
                            if sc < scorer.best_dag_score:
                                scorer.best_dag_score = sc
                                scorer.best_dag_raw_bic = raw_bic
                                nb = curr_adj.copy()
                                nb[j, i] = 0
                                scorer.best_dag = nb
                        if sc < best_sc - 1e-10:
                            best_sc = sc
                            best_move = ("del", i, j, new_mi, None, new_ri, None, new_di, None)
                    elif curr_adj[i, j] == 1:
                        # Reverse i -> j => j -> i (columns i and j change)
                        new_mi = m_i | bit_w[j]
                        new_mj = curr_masks[j] & ~bit_w[i]
                        new_di = d_i + 1
                        new_dj = curr_degs[j] - 1
                        new_ri = _get_rss_for_col(new_mi, i)
                        new_rj = _get_rss_for_col(new_mj, j)
                        key = list(curr_masks)
                        key[i] = new_mi
                        key[j] = new_mj
                        key_t = tuple(key)
                        cached = d_graph.get(key_t)
                        if cached is not None:
                            sc = cached["score"]
                        else:
                            if score_type == "BIC_different_var":
                                raw_bic = (
                                    sum(np.log(curr_rss[k] / m + 1e-8) + curr_degs[k] * bic_pen for k in range(d))
                                    - (np.log(curr_rss[i] / m + 1e-8) + d_i * bic_pen)
                                    - (np.log(curr_rss[j] / m + 1e-8) + curr_degs[j] * bic_pen)
                                    + (np.log(new_ri / m + 1e-8) + new_di * bic_pen)
                                    + (np.log(new_rj / m + 1e-8) + new_dj * bic_pen)
                                )
                            else:
                                rss_sum = sum(curr_rss) - curr_rss[i] - curr_rss[j] + new_ri + new_rj
                                raw_bic = float(np.log(rss_sum / m + 1e-8) + sum(curr_degs) * (bic_pen / d))
                            sc = float((raw_bic - sl) * scale)
                            d_graph[key_t] = {"score": sc, "raw_bic": raw_bic}
                            if sc < scorer.best_dag_score:
                                scorer.best_dag_score = sc
                                scorer.best_dag_raw_bic = raw_bic
                                nb = curr_adj.copy()
                                nb[i, j] = 0
                                nb[j, i] = 1
                                scorer.best_dag = nb
                        if sc < best_sc - 1e-10:
                            best_sc = sc
                            best_move = ("rev", i, j, new_mi, new_mj, new_ri, new_rj, new_di, new_dj)
                    else:
                        # Add j -> i (only column i changes)
                        new_mi = m_i | bit_w[j]
                        new_di = d_i + 1
                        new_ri = _get_rss_for_col(new_mi, i)
                        key = list(curr_masks)
                        key[i] = new_mi
                        key_t = tuple(key)
                        cached = d_graph.get(key_t)
                        if cached is not None:
                            sc = cached["score"]
                        else:
                            if score_type == "BIC_different_var":
                                raw_bic = (
                                    sum(np.log(curr_rss[k] / m + 1e-8) + curr_degs[k] * bic_pen for k in range(d))
                                    - (np.log(curr_rss[i] / m + 1e-8) + d_i * bic_pen)
                                    + (np.log(new_ri / m + 1e-8) + new_di * bic_pen)
                                )
                            else:
                                rss_sum = sum(curr_rss) - curr_rss[i] + new_ri
                                raw_bic = float(np.log(rss_sum / m + 1e-8) + (sum(curr_degs) + 1) * (bic_pen / d))
                            sc = float((raw_bic - sl) * scale)
                            d_graph[key_t] = {"score": sc, "raw_bic": raw_bic}
                            if sc < scorer.best_dag_score:
                                scorer.best_dag_score = sc
                                scorer.best_dag_raw_bic = raw_bic
                                nb = curr_adj.copy()
                                nb[j, i] = 1
                                scorer.best_dag = nb
                        if sc < best_sc - 1e-10:
                            best_sc = sc
                            best_move = ("add", i, j, new_mi, None, new_ri, None, new_di, None)

            if best_move is not None:
                kind, i, j, new_mi, new_mj, new_ri, new_rj, new_di, new_dj = best_move
                if kind == "del":
                    curr_adj[j, i] = 0
                elif kind == "rev":
                    curr_adj[i, j] = 0
                    curr_adj[j, i] = 1
                    curr_masks[j] = new_mj
                    curr_rss[j] = new_rj
                    curr_degs[j] = new_dj
                else:
                    curr_adj[j, i] = 1
                curr_masks[i] = new_mi
                curr_rss[i] = new_ri
                curr_degs[i] = new_di
                curr_score = best_sc
            else:
                break

    raw_dag = scorer.best_dag.copy()
    pruned_dag = _prune_by_reg(raw_dag, X_work, reg_type, device)
    return raw_dag, pruned_dag, len(d_graph), len(d_rss), float(scorer.best_dag_score)


def run_single_task(task: dict) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    out_path = Path(task["out_path"])
    if out_path.exists() and not task.get("overwrite", False):
        return json.loads(out_path.read_text(encoding="utf-8"))

    bcfg = BENCHMARKS[task["bench"]]
    spec = get_experiment_spec(bcfg["exp_name"], mode="matched_budget")
    seed = int(task["seed"])
    method = task["method"]
    X, B_true = _load_dataset_for_seed(spec["dataset"], seed, str(REPO_ROOT / "datasets" / "sachs"))
    algo_seed = 1000 + seed

    t0 = time.time()
    n_rss = 0
    if method == "Random_DAG_Walk":
        raw_dag, pruned_dag, n_uniq, best_sc = run_random_dag_walk(X, bcfg["score_type"], algo_seed)
    elif method == "Frozen_Policy_NoPPO":
        raw_dag, pruned_dag, n_uniq, best_sc = run_frozen_policy_noppo(X, bcfg["score_type"], algo_seed)
    elif method == "Greedy_HC_Matched":
        raw_dag, pruned_dag, n_uniq, n_rss, best_sc = run_greedy_hc_matched(
            X,
            bcfg["score_type"],
            algo_seed,
            budget_unique=bcfg["budget_unique"],
            reg_type=bcfg.get("reg_type", "LR"),
            normalize=bcfg.get("normalize", False),
            device_str=task.get("device", "cpu"),
        )
    else:
        raise ValueError(f"Unknown method: {method}")
    elapsed = time.time() - t0

    acc_pruned = count_accuracy(B_true, pruned_dag)
    acc_raw = count_accuracy(B_true, raw_dag)
    record = {
        "status": "ok",
        "bench": task["bench"],
        "method": method,
        "seed": seed,
        "d": int(B_true.shape[0]),
        "true_edges": int(np.sum(B_true > 0)),
        "pruned": {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in acc_pruned.items()},
        "raw": {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in acc_raw.items()},
        "unique_graphs": int(n_uniq),
        "rss_cache": int(n_rss),
        "best_score": float(best_sc),
        "elapsed_sec": float(elapsed),
    }
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)
    return record


def summarize(out_dir: Path, seeds: list):
    md = ["# Matched-Budget Non-RL & No-PPO Search Controls (12-Node, 50 Seeds, ddof=1)", ""]
    csv_rows = []

    for bname, bcfg in BENCHMARKS.items():
        md.append(f"## {bname}")
        md.append("")
        md.append("| Method | N | SHD (mean ± std) | Med | SHD=0 | FDR | TPR | Best Score | Unique Evals | RSS Cache | Time (s) | MARL W/T/L | Wilcoxon p |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        marl_map = {}
        for s in seeds:
            fp = bcfg["marl_dir"] / f"{bcfg['marl_tag']}_seed{s:03d}.json"
            if fp.exists():
                marl_map[s] = json.loads(fp.read_text(encoding="utf-8"))

        all_maps = {"MARL-CD (Full MAPPO)": marl_map}
        rdir = out_dir / bname / "runs"
        for m in METHODS:
            mp = {}
            for s in seeds:
                fp = rdir / f"{m}_seed{s:03d}.json"
                if fp.exists():
                    mp[s] = json.loads(fp.read_text(encoding="utf-8"))
            all_maps[m] = mp

        for mname, rmap in all_maps.items():
            if not rmap:
                continue
            used = [rmap[s] for s in seeds if s in rmap]
            shd = np.array([r["pruned"]["shd"] for r in used], float)
            fdr = np.array([r["pruned"]["fdr"] for r in used], float)
            tpr = np.array([r["pruned"]["tpr"] for r in used], float)
            sc = np.array([r["best_score"] for r in used], float)
            ev = np.array([r["unique_graphs"] for r in used], float)
            rc = np.array([r.get("rss_cache", 0) for r in used], float)
            tm = np.array([r["elapsed_sec"] for r in used], float)
            dd = 1 if len(shd) > 1 else 0
            z = int((shd == 0).sum())

            wtl, pstr = "—", "—"
            if mname != "MARL-CD (Full MAPPO)":
                common = [s for s in seeds if s in marl_map and s in rmap]
                a = np.array([marl_map[s]["pruned"]["shd"] for s in common], float)
                b = np.array([rmap[s]["pruned"]["shd"] for s in common], float)
                w, t, l = int((a < b).sum()), int((a == b).sum()), int((a > b).sum())
                wtl = f"{w}/{t}/{l}"
                if np.all(a == b):
                    pstr = "1.000"
                else:
                    pstr = f"{float(wilcoxon(a, b, alternative='two-sided').pvalue):.3e}"

            row = {
                "Benchmark": bname,
                "Method": mname,
                "N": len(used),
                "SHD_mean": round(float(shd.mean()), 2),
                "SHD_std": round(float(shd.std(ddof=dd)), 2),
                "SHD_med": round(float(np.median(shd)), 1),
                "SHD_zero": z,
                "FDR_mean": round(float(fdr.mean()), 3),
                "FDR_std": round(float(fdr.std(ddof=dd)), 3),
                "TPR_mean": round(float(tpr.mean()), 3),
                "TPR_std": round(float(tpr.std(ddof=dd)), 3),
                "Best_Score": round(float(sc.mean()), 4),
                "Unique_Evals": int(round(float(ev.mean()))),
                "RSS_Cache": int(round(float(rc.mean()))) if float(rc.mean()) > 0 else 0,
                "Time_s": round(float(tm.mean()), 1),
                "WTL_vs_MARL": wtl,
                "Wilcoxon_p": pstr,
            }
            csv_rows.append(row)
            rc_str = str(row["RSS_Cache"]) if row["RSS_Cache"] > 0 else "—"
            md.append(
                f"| {mname} | {row['N']} | {row['SHD_mean']:.2f} ± {row['SHD_std']:.2f} | "
                f"{row['SHD_med']:.1f} | {z}/{row['N']} | {row['FDR_mean']:.3f} ± {row['FDR_std']:.3f} | "
                f"{row['TPR_mean']:.3f} ± {row['TPR_std']:.3f} | {row['Best_Score']:.4f} | "
                f"{row['Unique_Evals']} | {rc_str} | {row['Time_s']:.1f} | {wtl} | {pstr} |"
            )
        md.append("")

    if csv_rows:
        with open(out_dir / "SUMMARY.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            w.writerows(csv_rows)
        (out_dir / "SUMMARY.md").write_text("\n".join(md), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Run 50-seed Non-RL & No-PPO search controls")
    parser.add_argument("--benchmarks", nargs="+", default=list(BENCHMARKS.keys()), choices=list(BENCHMARKS.keys()))
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(50)))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "gpu", "cuda"])
    parser.add_argument("--out-dir", type=str, default="experiments/search_controls")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else (REPO_ROOT / args.out_dir)
    tasks = []
    for b in args.benchmarks:
        rdir = out_dir / b / "runs"
        rdir.mkdir(parents=True, exist_ok=True)
        for m in args.methods:
            for s in args.seeds:
                tasks.append({
                    "bench": b,
                    "method": m,
                    "seed": s,
                    "device": args.device,
                    "out_path": str(rdir / f"{m}_seed{s:03d}.json"),
                    "overwrite": args.overwrite,
                })

    pending = [t for t in tasks if args.overwrite or not Path(t["out_path"]).exists()]
    print(f"Control tasks: total={len(tasks)}, cached={len(tasks)-len(pending)}, to_run={len(pending)} | workers={args.workers}", flush=True)
    t0 = time.time()
    if pending:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_single_task, t): t for t in pending}
            done = 0
            for fut in as_completed(futs):
                done += 1
                r = fut.result()
                if done % 25 == 0 or done == len(pending):
                    p = r["pruned"]
                    print(
                        f"[{done}/{len(pending)}] {r['bench']} {r['method']} seed={r['seed']} | "
                        f"SHD={p['shd']} evals={r['unique_graphs']} | {r['elapsed_sec']:.1f}s",
                        flush=True,
                    )
    summarize(out_dir, args.seeds)
    print(f"All controls finished in {(time.time()-t0)/60:.1f} min. Saved to {out_dir / 'SUMMARY.md'}", flush=True)


if __name__ == "__main__":
    main()
