# coding=utf-8
"""
Run CORL (IJCAI 2021, CORL-1 and CORL-2) on the exact same ICLR 2020 non-linear
and unequal-variance benchmarks used by MARL-CD and RL-BIC:
  - exp1_12_uneq_gauss : 12-node Unequal-Var Linear-Gaussian (LR, BIC & BIC_different_var)
  - exp2_quad          : 10-node Quadratic LiNGAM (QR, BIC)
  - exp3_gp            : 10-node 40-edge Nonlinear GP (GPR, BIC & BIC_different_var)
  - exp4_sachs         : 11-node 17-edge Sachs Real Data (GPR, BIC & BIC_different_var)

Uses MARL-CD's NodeDecomposedBICScorer (exact LR/QR/GPR RSS backend) and exact
same post-processing pruning so that RL-BIC, MARL-CD, and CORL are compared under
100% identical data, seeds, regression models, BIC formulas, and pruning.

Outputs per experiment under experiments/corl_vs_iclr2020/<exp_name>/:
  - runs/<tag>_seed<NNN>.json
  - summary.csv
  - summary.md  (paired side-by-side comparison vs existing MARL-CD and RL-BIC runs)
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
CORL_DIR = REPO_ROOT / "CORL"
EXP_DIR = REPO_ROOT / "experiments"
RLBIC_DIR = REPO_ROOT / "RL-BIC"
# Ensure CORL comes BEFORE RL-BIC so CORL/data_loader.py is not shadowed by RL-BIC/data_loader/
for p in (str(REPO_ROOT), str(EXP_DIR), str(CORL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
if str(RLBIC_DIR) not in sys.path:
    sys.path.append(str(RLBIC_DIR))

warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from _actor import Actor
from _critic import DenseCritic, EpisodicCritic
from corl import set_seed
from graph_analysis import get_graph_from_order
import score_function as Score_Func

from marlcd.scoring import NodeDecomposedBICScorer
from marlcd.utils import (
    count_accuracy,
    prune_dag_by_greedy_gpr,
    prune_dag_by_linear_coef,
    prune_dag_by_quadratic_coef,
)
from run_iclr2020_suite import _load_dataset_for_seed, get_experiment_spec

# Note: Official Huawei gCastle's CORL swaps the string names 'episodic'/'dense' relative to
# its own docstring and Wang et al. (IJCAI 2021): in CORL/corl.py:385-424 & CORL/_reward.py:214-221,
# reward_mode='episodic' computes per-step TD returns/losses (Paper CORL-2), whereas
# reward_mode='dense' computes terminal global-BIC REINFORCE/baseline loss (Paper CORL-1).
VARIANT_TO_MODE = {
    "CORL-1": "dense",     # gCastle 'dense' = Paper CORL-1 (terminal episodic BIC reward)
    "CORL-2": "episodic",  # gCastle 'episodic' = Paper CORL-2 (per-step dense TD reward)
}

EXISTING_RESULTS_DIR = {
    "exp1_12_eq_gauss": REPO_ROOT / "experiments" / "iclr2020_50seed_results" / "exp1_12_eq_gauss" / "runs",
    "exp1_12_eq_lingam": REPO_ROOT / "experiments" / "iclr2020_50seed_results" / "exp1_12_eq_lingam" / "runs",
    "exp1_12_uneq_gauss": REPO_ROOT / "experiments" / "iclr2020_50seed_results" / "exp1_12_uneq_gauss" / "runs",
    "exp1_12_uneq_lingam": REPO_ROOT / "experiments" / "iclr2020_50seed_results" / "exp1_12_uneq_lingam" / "runs",
    "exp1_30_gauss": REPO_ROOT / "experiments" / "iclr2020_50seed_results" / "exp1_30_gauss" / "runs",
    "exp1_30_lingam": REPO_ROOT / "experiments" / "iclr2020_50seed_results" / "exp1_30_lingam" / "runs",
    "exp2_quad": REPO_ROOT / "experiments" / "iclr2020_50seed_results" / "exp2_quad" / "runs",
    "exp3_gp": REPO_ROOT / "experiments" / "iclr2020_exp3_gp_250up" / "runs",
    "exp4_sachs": REPO_ROOT / "experiments" / "iclr2020_50seed_results" / "exp4_sachs" / "runs",
}


class UnifiedCORLReward:
    """
    CORL ordering reward wrapper backed by MARL-CD's exact NodeDecomposedBICScorer,
    supporting LR, QR, and GPR with BIC (equal-var / BIC2) and BIC_different_var (BIC).
    """

    def __init__(
        self,
        X_work: np.ndarray,
        reward_mode: str = "episodic",
        score_type: str = "BIC",
        reg_type: str = "LR",
        device: torch.device = None,
    ):
        self.reward_type = reward_mode
        self.score_type = score_type
        self.reg_type = reg_type
        self.n_samples, self.seq_length = X_work.shape
        self.scorer = NodeDecomposedBICScorer(
            X=X_work,
            score_type=score_type,
            reg_type=reg_type,
            device=device,
        )
        self.d = {}  # order_tuple -> (bic, reward_list)

    def calculate_reward_single_order(self, order_tuple: tuple):
        cached = self.d.get(order_tuple)
        if cached is not None:
            return cached[0], cached[1]

        d = self.seq_length
        rss_by_pos = np.empty(d, dtype=np.float64)
        parent_mask = 0
        parent_list = []

        # In CORL convention, order[k] has parent set {order[k+1], ..., order[d-1]}
        for pos in range(d - 1, -1, -1):
            node_i = order_tuple[pos]
            if parent_mask == 0:
                rss_i = float(self.scorer.rss_empty[node_i])
            else:
                rss_i = self.scorer._get_or_compute_rss(
                    node_i, parent_mask, np.array(sorted(parent_list), dtype=np.int64)
                )
            rss_by_pos[pos] = rss_i
            parent_mask |= (1 << node_i)
            parent_list.append(node_i)

        if self.score_type == "BIC":
            bic = float(np.log(np.sum(rss_by_pos) / self.n_samples + 1e-8))
            reward_list = rss_by_pos / self.n_samples
        elif self.score_type == "BIC_different_var":
            log_mse = np.log(rss_by_pos / self.n_samples + 1e-8)
            bic = float(np.sum(log_mse))
            # For decomposable unequal-variance BIC, per-step cost is log(RSS_i / n)
            reward_list = log_mse
        else:
            raise ValueError(f"Unsupported score_type: {self.score_type}")

        self.d[order_tuple] = (bic, reward_list)
        return bic, reward_list

    def cal_rewards_from_actions(self, actions_np: np.ndarray, gamma: float = 0.98):
        batch_size, seq_len = actions_np.shape
        reward_list = np.empty((batch_size, seq_len), dtype=np.float64)
        normal_batch_reward = np.empty(batch_size, dtype=np.float64)
        max_reward_batch = -float("inf")

        for b in range(batch_size):
            order_tuple = tuple(int(x) for x in actions_np[b])
            bic, r_arr = self.calculate_reward_single_order(order_tuple)
            reward_list[b] = -r_arr
            neg_bic = -bic
            normal_batch_reward[b] = neg_bic
            if neg_bic > max_reward_batch:
                max_reward_batch = neg_bic

        if self.reward_type == "episodic":
            G = np.zeros(batch_size, dtype=np.float64)
            td_target = np.empty((seq_len, batch_size), dtype=np.float64)
            for t in range(seq_len):
                r = reward_list[:, seq_len - 1 - t]
                G = r + gamma * G
                td_target[t] = G
        elif self.reward_type == "dense":
            td_target = None
        else:
            raise ValueError(f"Unsupported reward_type: {self.reward_type}")

        return reward_list, normal_batch_reward, max_reward_batch, td_target

    def get_best_order(self):
        best_order, (best_bic, _) = min(self.d.items(), key=lambda kv: kv[1][0])
        return best_bic, best_order


def prune_super_dag(adj_parent_child: np.ndarray, X_work: np.ndarray, reg_type: str, device: torch.device):
    if reg_type == "LR":
        return prune_dag_by_linear_coef(adj_parent_child, X_work, threshold=0.3)
    elif reg_type == "QR":
        return prune_dag_by_quadratic_coef(adj_parent_child, X_work, threshold=0.3)
    elif reg_type == "GPR":
        return prune_dag_by_greedy_gpr(adj_parent_child, X_work, device=device)
    raise ValueError(f"Unsupported reg_type: {reg_type}")


def run_corl_unified(
    X_raw: np.ndarray,
    true_dag: np.ndarray,
    reward_mode: str,
    score_type: str,
    reg_type: str,
    normalize: bool,
    iteration: int = 2000,
    lambda_iter_num: int = 500,
    batch_size: int = 64,
    input_dim: int = 64,
    embed_dim: int = 64,
    actor_lr: float = 1e-4,
    critic_lr: float = 1e-3,
    alpha: float = 0.99,
    init_baseline: float = -1.0,
    random_seed: int = 0,
    device_type: str = "gpu",
):
    set_seed(random_seed)
    if torch.cuda.is_available() and device_type == "gpu":
        torch.cuda.manual_seed(random_seed)
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    X_f64 = np.asarray(X_raw, dtype=np.float64)
    if normalize:
        X_work = StandardScaler().fit_transform(X_f64)
    else:
        X_work = X_f64.copy()

    n_samples, seq_length = X_work.shape
    X_net = StandardScaler().fit_transform(X_work).astype(np.float32) if normalize else X_work.astype(np.float32)
    dataset_t = torch.tensor(X_net, dtype=torch.float32, device=device)

    actor = Actor(
        input_dim=input_dim,
        embed_dim=embed_dim,
        encoder_blocks=3,
        encoder_heads=8,
        encoder_name="transformer",
        decoder_name="lstm",
        device=device,
    )
    if reward_mode == "episodic":
        critic = EpisodicCritic(input_dim=embed_dim, device=device)
        avg_baseline = None
    else:
        critic = DenseCritic(input_dim=embed_dim, output_dim=embed_dim, device=device)
        avg_baseline = torch.tensor(init_baseline, dtype=torch.float32, requires_grad=False)

    reward_calc = UnifiedCORLReward(
        X_work=X_work,
        reward_mode=reward_mode,
        score_type=score_type,
        reg_type=reg_type,
        device=device,
    )

    optimizer = torch.optim.Adam([
        {"params": actor.encoder.parameters(), "lr": actor_lr},
        {"params": actor.decoder.parameters(), "lr": actor_lr},
        {"params": critic.parameters(), "lr": critic_lr},
    ])

    eye_d = np.eye(seq_length, dtype=np.float32)
    history = []
    t_start = time.time()

    for it in range(1, iteration + 1):
        idx = torch.randint(0, n_samples, (batch_size, input_dim), device=device)
        input_batch = dataset_t[idx].permute(0, 2, 1).contiguous()

        encoder_output = actor.encode(input=input_batch)
        actions, mask_scores, s_list, h_list, c_list = actor.decode(input=encoder_output)
        actions_np = actions.detach().cpu().numpy()

        one_hots = eye_d[actions_np]
        action_mask_s = np.zeros_like(one_hots)
        action_mask_s[:, 1:, :] = np.cumsum(one_hots[:, :-1, :], axis=1)
        action_mask_ = action_mask_s.reshape((-1, seq_length))

        reward_list, normal_batch_reward, max_reward_batch, td_target = (
            reward_calc.cal_rewards_from_actions(actions_np)
        )

        prev_input = s_list.reshape((-1, embed_dim))
        prev_state_0 = h_list.reshape((-1, embed_dim))
        prev_state_1 = c_list.reshape((-1, embed_dim))

        log_softmax = actor.decoder.log_softmax(
            input=prev_input,
            position=actions,
            mask=action_mask_,
            state_0=prev_state_0,
            state_1=prev_state_1,
        )
        log_softmax = log_softmax.reshape((batch_size, seq_length)).T

        if reward_mode == "episodic":
            critic.predict_env(stats_x=s_list[:, :-1, :])
            critic.predict_tgt(stats_y=s_list[:, 1:, :])
            critic.soft_replacement()
            td_target_slice = np.ascontiguousarray(td_target[::-1][:-1], dtype=np.float32)
            td_t = torch.from_numpy(td_target_slice)

            actor_loss = Score_Func.episodic_actor_loss(
                td_target=td_t,
                prediction_env=critic.prediction_env,
                log_softmax=log_softmax,
                device=device,
            )
            critic_loss = Score_Func.episodic_critic_loss(
                td_target=td_t,
                prediction_env=critic.prediction_env,
                device=device,
            )
        else:
            log_softmax_sum = torch.sum(log_softmax, 0)
            reward_mean = float(np.mean(normal_batch_reward))
            avg_baseline = (alpha * avg_baseline + (1.0 - alpha) * reward_mean).to(torch.float32)
            predict_reward = critic.predict_reward(encoder_output=encoder_output)
            nbr_f32 = normal_batch_reward.astype(np.float32)

            actor_loss = Score_Func.dense_actor_loss(
                nbr_f32, avg_baseline, predict_reward, log_softmax_sum, device=device
            )
            critic_loss = Score_Func.dense_critic_loss(
                nbr_f32, avg_baseline, predict_reward, device=device
            )

        optimizer.zero_grad()
        actor_loss.backward()
        critic_loss.backward()
        optimizer.step()

        if it == 1 or it % lambda_iter_num == 0 or it == iteration:
            best_bic, best_order = reward_calc.get_best_order()
            history.append({
                "iteration": it,
                "elapsed_sec": round(time.time() - t_start, 2),
                "best_bic": round(float(best_bic), 6),
                "batch_mean_reward": round(float(np.mean(normal_batch_reward)), 6),
                "unique_orders": len(reward_calc.d),
                "rss_cache": len(reward_calc.scorer.d_RSS),
            })

    # Final pruning once at end (crucial for GPR GAM pruning speed and matches CORL Algorithm 1)
    best_bic, best_order = reward_calc.get_best_order()
    raw_dag = get_graph_from_order(best_order).T.astype(np.int32)
    est_dag = prune_super_dag(raw_dag, X_work, reg_type=reg_type, device=device)
    elapsed = time.time() - t_start

    acc_pruned = count_accuracy(true_dag, est_dag)
    acc_raw = count_accuracy(true_dag, raw_dag)
    correct_edges = int(np.sum((est_dag > 0) & (true_dag > 0)))

    return {
        "best_order": list(best_order),
        "best_bic": float(best_bic),
        "unique_orders": len(reward_calc.d),
        "rss_cache": len(reward_calc.scorer.d_RSS),
        "elapsed_sec": round(float(elapsed), 2),
        "pruned": acc_pruned,
        "raw": acc_raw,
        "correct_edges": correct_edges,
        "history": history,
    }


def run_single_task(task: dict) -> dict:
    out_path = Path(task["out_path"])
    if out_path.exists() and not task.get("overwrite", False):
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    exp_name = task["exp_name"]
    spec = get_experiment_spec(exp_name, mode="matched_budget")
    sachs_dir = str(REPO_ROOT / "experiments" / "sachs_data")
    X, true_dag = _load_dataset_for_seed(spec["dataset"], task["seed"], sachs_dir)

    res = run_corl_unified(
        X_raw=X,
        true_dag=true_dag,
        reward_mode=VARIANT_TO_MODE[task["variant"]],
        score_type=task["score_type"],
        reg_type=task["reg_type"],
        normalize=task["normalize"],
        iteration=task["iteration"],
        lambda_iter_num=task["lambda_iter_num"],
        batch_size=64,
        input_dim=64,
        embed_dim=64,
        random_seed=task["seed"],
        device_type=task["device"],
    )

    record = {
        "status": "ok",
        "exp_name": exp_name,
        "tag": task["tag"],
        "variant": task["variant"],
        "score_type": task["score_type"],
        "reg_type": task["reg_type"],
        "seed": int(task["seed"]),
        "d": int(true_dag.shape[0]),
        "true_edges": int(np.sum(true_dag > 0)),
        "correct_edges": res["correct_edges"],
        "pruned": res["pruned"],
        "raw": res["raw"],
        "best_bic": res["best_bic"],
        "unique_orders": res["unique_orders"],
        "rss_cache": res["rss_cache"],
        "elapsed_sec": res["elapsed_sec"],
        "history": res["history"],
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = str(out_path) + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, out_path)
    return record


def build_benchmark_tasks(exp_name: str, seeds: list, variants: list, base_out: Path, device: str, overwrite: bool):
    tasks = []
    if exp_name in ("exp1_12_eq_gauss", "exp1_12_eq_lingam", "exp1_12_uneq_gauss", "exp1_12_uneq_lingam"):
        configs = [
            ("CORL-1_BIC", "CORL-1", "BIC_different_var", "LR", False, 2000),
            ("CORL-2_BIC", "CORL-2", "BIC_different_var", "LR", False, 2000),
            ("CORL-1_BIC2", "CORL-1", "BIC", "LR", False, 2000),
            ("CORL-2_BIC2", "CORL-2", "BIC", "LR", False, 2000),
        ]
    elif exp_name in ("exp1_30_gauss", "exp1_30_lingam"):
        configs = [
            ("CORL-1_BIC2", "CORL-1", "BIC", "LR", False, 5000),
            ("CORL-2_BIC2", "CORL-2", "BIC", "LR", False, 5000),
        ]
    elif exp_name == "exp2_quad":
        configs = [
            ("CORL-1_QR", "CORL-1", "BIC", "QR", False, 2000),
            ("CORL-2_QR", "CORL-2", "BIC", "QR", False, 2000),
        ]
    elif exp_name == "exp3_gp":
        configs = [
            ("CORL-1_GPR_BIC", "CORL-1", "BIC_different_var", "GPR", True, 2000),
            ("CORL-2_GPR_BIC", "CORL-2", "BIC_different_var", "GPR", True, 2000),
            ("CORL-1_GPR_BIC2", "CORL-1", "BIC", "GPR", True, 2000),
            ("CORL-2_GPR_BIC2", "CORL-2", "BIC", "GPR", True, 2000),
        ]
    elif exp_name == "exp4_sachs":
        configs = [
            ("CORL-1_Sachs_BIC", "CORL-1", "BIC_different_var", "GPR", True, 2000),
            ("CORL-2_Sachs_BIC", "CORL-2", "BIC_different_var", "GPR", True, 2000),
            ("CORL-1_Sachs_BIC2", "CORL-1", "BIC", "GPR", True, 2000),
            ("CORL-2_Sachs_BIC2", "CORL-2", "BIC", "GPR", True, 2000),
        ]
    else:
        raise ValueError(f"Unsupported exp_name: {exp_name}")

    configs = [c for c in configs if c[1] in variants]

    for seed in seeds:
        for tag, variant, score_type, reg_type, normalize, iters in configs:
            out_path = base_out / exp_name / "runs" / f"{tag}_seed{seed:03d}.json"
            tasks.append({
                "exp_name": exp_name,
                "tag": tag,
                "variant": variant,
                "score_type": score_type,
                "reg_type": reg_type,
                "normalize": normalize,
                "iteration": iters,
                "lambda_iter_num": 500,
                "seed": seed,
                "device": device,
                "out_path": str(out_path),
                "overwrite": overwrite,
            })
    return tasks


def summarize_experiment(exp_dir: Path, exp_name: str, seeds: list, variants: list = None):
    corl_runs_dir = exp_dir / "runs"
    existing_dir = EXISTING_RESULTS_DIR.get(exp_name)
    seed_set = set(seeds)

    # Load CORL results (filtered to active variants if specified) + matched-seed MARL-CD / RL-BIC results
    by_method = {}
    if corl_runs_dir.exists():
        for fp in sorted(corl_runs_dir.glob("*_seed*.json")):
            with open(fp, "r", encoding="utf-8") as f:
                r = json.load(f)
            if variants is not None and r.get("variant") not in variants:
                continue
            if int(r["seed"]) in seed_set:
                by_method.setdefault(r["tag"], {})[int(r["seed"])] = r

    if existing_dir and existing_dir.exists():
        for fp in sorted(existing_dir.glob("*_seed*.json")):
            with open(fp, "r", encoding="utf-8") as f:
                r = json.load(f)
            if int(r["seed"]) in seed_set:
                by_method.setdefault(r["tag"], {})[int(r["seed"])] = r

    if not by_method:
        return

    # Order methods logically: MARL-CD -> RL-BIC -> CORL
    def _sort_key(tag: str):
        if tag.startswith("MARL-CD"):
            grp = 0
        elif tag.startswith("RL-BIC"):
            grp = 1
        else:
            grp = 2
        return (grp, tag)

    ordered_tags = sorted(by_method.keys(), key=_sort_key)

    rows = []
    md_lines = [
        f"# CORL vs MARL-CD vs RL-BIC 同种子对比（{exp_name}, seeds={seeds[0]}..{seeds[-1]}）",
        "",
        "| 方法 | 种子数 | SHD ↓ (中位数) | FDR ↓ | TPR ↑ | 平均边数 | 唯一评估数 | 平均耗时 (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for tag in ordered_tags:
        recs = [by_method[tag][s] for s in sorted(by_method[tag].keys())]
        n_s = len(recs)
        ddof = 1 if n_s > 1 else 0
        shds = np.array([r["pruned"]["shd"] for r in recs], dtype=float)
        fdrs = np.array([r["pruned"]["fdr"] for r in recs], dtype=float)
        tprs = np.array([r["pruned"]["tpr"] for r in recs], dtype=float)
        nnzs = np.array([r["pruned"]["nnz"] for r in recs], dtype=float)
        uniq = np.array([r.get("unique_graphs", r.get("unique_orders", 0)) for r in recs], dtype=float)
        secs = np.array([r["elapsed_sec"] for r in recs], dtype=float)

        row = {
            "Method": tag,
            "N_Seeds": n_s,
            "SHD_mean": float(np.mean(shds)),
            "SHD_std": float(np.std(shds, ddof=ddof)),
            "SHD_median": float(np.median(shds)),
            "FDR_mean": float(np.mean(fdrs)),
            "FDR_std": float(np.std(fdrs, ddof=ddof)),
            "TPR_mean": float(np.mean(tprs)),
            "TPR_std": float(np.std(tprs, ddof=ddof)),
            "NNZ_mean": float(np.mean(nnzs)),
            "Unique_Eval_mean": float(np.mean(uniq)),
            "Time_sec_mean": float(np.mean(secs)),
        }
        rows.append(row)
        md_lines.append(
            f"| {tag} | {n_s} "
            f"| {row['SHD_mean']:.2f} ± {row['SHD_std']:.2f} ({row['SHD_median']:.1f}) "
            f"| {row['FDR_mean']:.3f} ± {row['FDR_std']:.3f} "
            f"| {row['TPR_mean']:.3f} ± {row['TPR_std']:.3f} "
            f"| {row['NNZ_mean']:.1f} | {row['Unique_Eval_mean']:.0f} | {row['Time_sec_mean']:.1f} |"
        )

    # Paired Wilcoxon tests: matching MARL-CD vs CORL tags with same score type
    md_lines.append("")
    md_lines.append("## 配对显著性检验（共同种子，SHD 越低越优）")
    md_lines.append("")
    marl_tags = [t for t in ordered_tags if t.startswith("MARL-CD")]
    corl_tags = [t for t in ordered_tags if t.startswith("CORL")]

    def _score_suffix(t: str):
        if t.endswith("BIC2") or t.endswith("QR"):
            return "BIC2"
        if t.endswith("BIC"):
            return "BIC"
        return ""

    for mt in marl_tags:
        for ct in corl_tags:
            if _score_suffix(mt) != _score_suffix(ct):
                continue
            common = sorted(set(by_method[mt].keys()) & set(by_method[ct].keys()))
            if not common:
                continue
            a = np.array([by_method[mt][s]["pruned"]["shd"] for s in common], dtype=float)
            b = np.array([by_method[ct][s]["pruned"]["shd"] for s in common], dtype=float)
            wins = int(np.sum(a < b))
            ties = int(np.sum(a == b))
            losses = int(np.sum(a > b))
            if np.all(a == b):
                p_str = "1.000"
            else:
                try:
                    _, p_val = wilcoxon(a, b, alternative="two-sided")
                    p_str = f"{p_val:.4e}"
                except Exception:
                    p_str = "N/A"
            md_lines.append(
                f"- **{mt} vs {ct}** (共同 {len(common)} 种子): "
                f"SHD `{np.mean(a):.2f}` vs `{np.mean(b):.2f}` | "
                f"MARL-CD 胜/平/负 = `{wins}/{ties}/{losses}` | 双侧 Wilcoxon p = `{p_str}`"
            )

    csv_path = exp_dir / "summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = exp_dir / "summary.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Run CORL on ICLR2020 non-linear & unequal-var benchmarks")
    parser.add_argument(
        "--exps", nargs="+",
        default=[
            "exp1_12_eq_gauss",
            "exp1_12_eq_lingam",
            "exp1_12_uneq_gauss",
            "exp1_12_uneq_lingam",
            "exp2_quad",
            "exp3_gp",
            "exp4_sachs",
        ],
    )
    parser.add_argument("--variants", nargs="+", default=["CORL-2"], choices=["CORL-1", "CORL-2"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(50)))
    parser.add_argument("--device", type=str, default="gpu", choices=["gpu", "cpu"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", type=str, default="experiments/corl_vs_iclr2020")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    base_out = Path(args.out_dir) if Path(args.out_dir).is_absolute() else (REPO_ROOT / args.out_dir)
    tasks = []
    for exp_name in args.exps:
        tasks.extend(build_benchmark_tasks(exp_name, args.seeds, args.variants, base_out, args.device, args.overwrite))

    # Count how many already exist on disk for cleaner progress reporting
    existing_cnt = sum(1 for t in tasks if Path(t["out_path"]).exists() and not args.overwrite)
    pending_tasks = [t for t in tasks if args.overwrite or not Path(t["out_path"]).exists()]

    print(
        f"Total CORL-ICLR2020 tasks: {len(tasks)} (cached={existing_cnt}, to_run={len(pending_tasks)}) | "
        f"exps={args.exps} | variants={args.variants} | seeds={len(args.seeds)} | workers={args.workers}",
        flush=True,
    )

    t0 = time.time()
    if args.workers <= 1:
        for idx, t in enumerate(pending_tasks, 1):
            r = run_single_task(t)
            p = r["pruned"]
            print(f"[{idx}/{len(pending_tasks)}] {r['exp_name']} {r['tag']} seed={r['seed']} | "
                  f"SHD={p['shd']} TPR={p['tpr']:.3f} FDR={p['fdr']:.3f} | {r['elapsed_sec']:.1f}s",
                  flush=True)
            summarize_experiment(base_out / r["exp_name"], r["exp_name"], args.seeds, args.variants)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_single_task, t): t for t in pending_tasks}
            done_cnt = 0
            for fut in as_completed(futs):
                done_cnt += 1
                r = fut.result()
                p = r["pruned"]
                print(f"[{done_cnt}/{len(pending_tasks)}] {r['exp_name']} {r['tag']} seed={r['seed']} | "
                      f"SHD={p['shd']} TPR={p['tpr']:.3f} FDR={p['fdr']:.3f} | {r['elapsed_sec']:.1f}s",
                      flush=True)
                if done_cnt % 10 == 0 or done_cnt == len(pending_tasks):
                    summarize_experiment(base_out / r["exp_name"], r["exp_name"], args.seeds, args.variants)

    for exp_name in args.exps:
        summarize_experiment(base_out / exp_name, exp_name, args.seeds, args.variants)

    print(f"All done in {(time.time() - t0)/60:.1f} min. Saved to {base_out}", flush=True)


if __name__ == "__main__":
    main()
