# coding=utf-8
"""
Run gCastle non-RL causal discovery baselines on the exact same 9 ICLR 2020 benchmarks
and 50 random seeds (0..49) used by MARL-CD, CORL-2, and RL-BIC2.

Benchmarks & Default Methods:
  - Linear (exp1_12_eq_gauss, exp1_12_eq_lingam, exp1_12_uneq_gauss, exp1_12_uneq_lingam,
            exp1_30_gauss, exp1_30_lingam):
      PC, GES, DirectLiNGAM, NOTEARS, GOLEM (EV on equal-var / NV on unequal-var), DAG-GNN
  - Nonlinear & Real (exp2_quad, exp3_gp, exp4_sachs):
      PC, GES, DAG-GNN, NOTEARS-MLP, GraN-DAG

Outputs under experiments/gcastle_baselines/<exp_name>/:
  - runs/<method>_seed<NNN>.json
  - summary.csv
  - summary.md   (full unified comparison alongside MARL-CD, CORL-2, RL-BIC2)
"""

import argparse
import csv
import json
import logging
import os
import random
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = REPO_ROOT / "experiments"
for p in (str(REPO_ROOT), str(EXP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

warnings.filterwarnings("ignore")

from run_iclr2020_suite import _load_dataset_for_seed, get_experiment_spec

LINEAR_EXPS = {
    "exp1_12_eq_gauss",
    "exp1_12_eq_lingam",
    "exp1_12_uneq_gauss",
    "exp1_12_uneq_lingam",
    "exp1_30_gauss",
    "exp1_30_lingam",
}
NONLINEAR_EXPS = {"exp2_quad", "exp3_gp", "exp4_sachs"}
ALL_EXPS = [
    "exp1_12_eq_gauss",
    "exp1_12_eq_lingam",
    "exp1_12_uneq_gauss",
    "exp1_12_uneq_lingam",
    "exp1_30_gauss",
    "exp1_30_lingam",
    "exp2_quad",
    "exp3_gp",
    "exp4_sachs",
]

DEFAULT_METHODS_BY_EXP = {
    "exp1_12_eq_gauss": ["PC", "GES", "DirectLiNGAM", "NOTEARS", "GOLEM-EV", "DAG-GNN"],
    "exp1_12_eq_lingam": ["PC", "GES", "DirectLiNGAM", "NOTEARS", "GOLEM-EV", "DAG-GNN"],
    "exp1_12_uneq_gauss": ["PC", "GES", "DirectLiNGAM", "NOTEARS", "GOLEM-NV", "DAG-GNN"],
    "exp1_12_uneq_lingam": ["PC", "GES", "DirectLiNGAM", "NOTEARS", "GOLEM-NV", "DAG-GNN"],
    "exp1_30_gauss": ["PC", "GES", "DirectLiNGAM", "NOTEARS", "GOLEM-EV", "DAG-GNN"],
    "exp1_30_lingam": ["PC", "GES", "DirectLiNGAM", "NOTEARS", "GOLEM-EV", "DAG-GNN"],
    "exp2_quad": ["PC", "GES", "DAG-GNN", "NOTEARS-MLP", "GraN-DAG"],
    "exp3_gp": ["PC", "GES", "DAG-GNN", "NOTEARS-MLP", "GraN-DAG"],
    "exp4_sachs": ["PC", "GES", "DAG-GNN", "NOTEARS-MLP", "GraN-DAG"],
}

DETERMINISTIC_METHODS = {"PC", "PC-stable", "GES", "DirectLiNGAM", "NOTEARS"}


def count_accuracy_dag_or_cpdag(B_true: np.ndarray, B_est_raw: np.ndarray) -> dict:
    """
    Exact NOTEARS / ICLR 2020 structural metrics (SHD, FDR, TPR, FPR, NNZ) that handle both:
      - DAG outputs (binary 0/1, strictly identical to marlcd.utils.count_accuracy), and
      - CPDAG outputs (where B_est[i,j] == B_est[j,i] == 1 denotes an undirected edge i - j),
        stored once as -1 in the upper triangle to avoid gCastle MetricsDAG's TPR > 1.0 bug.
    """
    B_true = (np.asarray(B_true) != 0).astype(np.int32).copy()
    B_est = (np.asarray(B_est_raw) != 0).astype(np.int32).copy()
    np.fill_diagonal(B_true, 0)
    np.fill_diagonal(B_est, 0)
    d = B_true.shape[0]

    # Convert bidirectional edges (i,j) & (j,i) to single -1 entry (i < j)
    B_cpdag = B_est.copy()
    for i in range(d):
        for j in range(i + 1, d):
            if B_cpdag[i, j] == 1 and B_cpdag[j, i] == 1:
                B_cpdag[i, j] = -1
                B_cpdag[j, i] = 0

    pred_und = np.flatnonzero(B_cpdag == -1)
    pred = np.flatnonzero(B_cpdag == 1)
    cond = np.flatnonzero(B_true)
    cond_reversed = np.flatnonzero(B_true.T)
    cond_skeleton = np.unique(np.concatenate([cond, cond_reversed]))

    # True positives: directed exact match + undirected edge matching true skeleton (favorable CPDAG convention)
    true_pos = np.intersect1d(pred, cond, assume_unique=True)
    true_pos_und = np.intersect1d(pred_und, cond_skeleton, assume_unique=True)
    tp_cnt = len(true_pos) + len(true_pos_und)

    # False positives: edges not in true skeleton
    false_pos = np.setdiff1d(pred, cond_skeleton, assume_unique=True)
    false_pos_und = np.setdiff1d(pred_und, cond_skeleton, assume_unique=True)
    fp_cnt = len(false_pos) + len(false_pos_und)

    # Reversed directed edges
    extra = np.setdiff1d(pred, cond, assume_unique=True)
    reverse = np.intersect1d(extra, cond_reversed, assume_unique=True)
    rev_cnt = len(reverse)

    pred_size = len(pred) + len(pred_und)
    cond_neg_size = 0.5 * d * (d - 1) - len(cond)
    fdr = float(rev_cnt + fp_cnt) / max(pred_size, 1)
    tpr = float(tp_cnt) / max(len(cond), 1)
    fpr = float(rev_cnt + fp_cnt) / max(cond_neg_size, 1)

    # SHD = undirected extra + undirected missing + directed reverse
    B_und_mask = ((B_est + B_est.T) > 0).astype(np.int32)
    T_und_mask = ((B_true + B_true.T) > 0).astype(np.int32)
    pred_lower = np.flatnonzero(np.tril(B_und_mask))
    cond_lower = np.flatnonzero(np.tril(T_und_mask))
    extra_lower = np.setdiff1d(pred_lower, cond_lower, assume_unique=True)
    missing_lower = np.setdiff1d(cond_lower, pred_lower, assume_unique=True)
    shd = int(len(extra_lower) + len(missing_lower) + rev_cnt)

    return {
        "shd": shd,
        "fdr": float(fdr),
        "tpr": float(tpr),
        "fpr": float(fpr),
        "nnz": int(pred_size),
        "n_undirected": int(len(pred_und)),
    }


def _set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_algorithm(method: str, X: np.ndarray, exp_name: str, algo_seed: int, device: str) -> np.ndarray:
    os.environ["CASTLE_BACKEND"] = "pytorch"
    logging.getLogger().setLevel(logging.ERROR)

    from castle.algorithms import PC, GES, DirectLiNGAM, Notears, GOLEM, DAG_GNN, NotearsNonlinear, GraNDAG

    _set_all_seeds(algo_seed)
    X_work = np.asarray(X, dtype=np.float64)

    # Standardize for GPR/Sachs benchmarks (consistent with RL-BIC / CORL / MARL-CD normalize=True)
    if exp_name in ("exp3_gp", "exp4_sachs"):
        X_work = StandardScaler().fit_transform(X_work)

    d = X_work.shape[1]

    if method == "PC":
        model = PC(variant="original", alpha=0.05, ci_test="fisherz")
        model.learn(X_work)
        return np.asarray(model.causal_matrix, dtype=np.int32)

    if method == "PC-stable":
        model = PC(variant="stable", alpha=0.05, ci_test="fisherz")
        model.learn(X_work)
        return np.asarray(model.causal_matrix, dtype=np.int32)

    if method == "GES":
        # Use causal-learn's official GES (fast and free of gCastle GES's dense-graph infinite loop)
        from causallearn.search.ScoreBased.GES import ges
        max_p = 6 if d >= 30 else None
        G = ges(X_work, score_func="local_score_BIC", maxP=max_p)["G"].graph
        adj = np.zeros((d, d), dtype=np.int32)
        for i in range(d):
            for j in range(d):
                if i == j:
                    continue
                if G[j, i] == 1 and G[i, j] == -1:
                    adj[i, j] = 1
                elif G[i, j] == -1 and G[j, i] == -1:
                    adj[i, j] = 1
                    adj[j, i] = 1
        return adj

    if method == "DirectLiNGAM":
        model = DirectLiNGAM(measure="pwling", thresh=0.3)
        model.learn(X_work)
        return np.asarray(model.causal_matrix, dtype=np.int32)

    if method == "NOTEARS":
        # Exact thin-QR reduction: ||X - XW||_F^2 / (2m) == ||R_s - R_s W||_F^2 / (2d)
        # where X = Q R (Q^T Q = I_d) and R_s = R * sqrt(d / m).
        m_rows, d_cols = X_work.shape
        if m_rows > d_cols:
            _, R = np.linalg.qr(X_work, mode="reduced")
            X_qr = R * np.sqrt(d_cols / float(m_rows))
        else:
            X_qr = X_work
        model = Notears(lambda1=0.1, loss_type="l2", max_iter=100, h_tol=1e-8, w_threshold=0.3)
        model.learn(X_qr)
        return np.asarray(model.causal_matrix, dtype=np.int32)

    if method in ("GOLEM-EV", "GOLEM-NV"):
        # Exact thin-QR reduction: ||X - X B||_F^2 == ||R - R B||_F^2 and columnwise
        # ||(X - X B)_j||_2^2 == ||(R - R B)_j||_2^2 for X = Q R (Q^T Q = I_d).
        m_rows, d_cols = X_work.shape
        if m_rows > d_cols:
            _, R = np.linalg.qr(X_work, mode="reduced")
            X_qr = R
        else:
            X_qr = X_work
        is_ev = (method == "GOLEM-EV")
        model = GOLEM(
            lambda_1=0.02 if is_ev else 2e-3,
            lambda_2=5.0,
            equal_variances=is_ev,
            learning_rate=1e-3,
            num_iter=50000,
            checkpoint_iter=50000,
            seed=algo_seed,
            graph_thres=0.3,
            device_type=device,
            device_ids=0,
        )
        model.learn(X_qr)
        return np.asarray(model.causal_matrix, dtype=np.int32)

    if method == "DAG-GNN":
        bs = min(1000, max(200, X_work.shape[0] // 5))
        model = DAG_GNN(
            encoder_type="mlp",
            decoder_type="mlp",
            epochs=100,
            k_max_iter=10,
            c_a_thresh=1e12,
            batch_size=bs,
            lr=3e-3,
            graph_threshold=0.3,
            seed=algo_seed,
            device_type=device,
            device_ids="0",
        )
        model.learn(X_work)
        return np.asarray(model.causal_matrix, dtype=np.int32)

    if method == "NOTEARS-MLP":
        X_in = X_work if exp_name in ("exp3_gp", "exp4_sachs") else StandardScaler().fit_transform(X_work)
        model = NotearsNonlinear(
            lambda1=0.01,
            lambda2=0.01,
            max_iter=100,
            h_tol=1e-8,
            w_threshold=0.3,
            hidden_layers=(10, 1),
            model_type="mlp",
            device_type=device,
            device_ids=0 if device == "gpu" else None,
        )
        model.learn(X_in)
        return np.asarray(model.causal_matrix, dtype=np.int32)

    if method == "GraN-DAG":
        X_in = X_work if exp_name in ("exp3_gp", "exp4_sachs") else StandardScaler().fit_transform(X_work)
        model = GraNDAG(
            input_dim=d,
            hidden_num=2,
            hidden_dim=10,
            batch_size=64,
            lr=1e-3,
            iterations=10000,
            model_name="NonLinGaussANM",
            nonlinear="leaky-relu",
            device_type=device,
            device_ids="0",
            random_seed=algo_seed,
            jac_thresh=True,
        )
        model.learn(X_in)
        return np.asarray(model.causal_matrix, dtype=np.int32)

    raise ValueError(f"Unknown method: {method}")


def run_single_task(task: dict) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["CASTLE_BACKEND"] = "pytorch"

    import torch
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.ERROR)

    out_path = Path(task["out_path"])
    if out_path.exists() and not task.get("overwrite", False):
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)

    exp_name = task["exp_name"]
    method = task["method"]
    seed = task["seed"]
    device = task["device"]

    spec = get_experiment_spec(exp_name, mode="matched_budget")
    dataset_cfg = spec["dataset"]
    X, B_true = _load_dataset_for_seed(dataset_cfg, seed, str(REPO_ROOT / "datasets" / "sachs"))
    algo_seed = seed if dataset_cfg["kind"] == "sachs" else (1000 + seed)

    t0 = time.time()
    est_mat = _run_algorithm(method, X, exp_name, algo_seed, device)
    elapsed = time.time() - t0

    acc = count_accuracy_dag_or_cpdag(B_true, est_mat)
    record = {
        "status": "ok",
        "exp_name": exp_name,
        "method": method,
        "seed": seed,
        "d": int(B_true.shape[0]),
        "true_edges": int(np.sum(B_true > 0)),
        "pruned": acc,
        "elapsed_sec": float(elapsed),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    os.replace(tmp_path, out_path)
    return record


def _load_runs_map(runs_dir: Path, prefix: str) -> dict:
    out = {}
    if not runs_dir.exists():
        return out
    for fp in sorted(runs_dir.glob(f"{prefix}_seed*.json")):
        with open(fp, "r", encoding="utf-8") as f:
            r = json.load(f)
        out[int(r["seed"])] = r
    return out


def _existing_rl_maps(exp_name: str) -> dict:
    iclr_root = REPO_ROOT / "experiments" / "iclr2020_50seed_results" / exp_name / "runs"
    if exp_name == "exp3_gp":
        iclr_root = REPO_ROOT / "experiments" / "iclr2020_exp3_gp_250up" / "runs"
    corl_root = REPO_ROOT / "experiments" / "corl_vs_iclr2020" / exp_name / "runs"

    if exp_name == "exp2_quad":
        marl_tag, rl_tag, corl_tag = "MARL-CD_QR", "RL-BIC2_QR", "CORL-2_QR"
    elif exp_name == "exp3_gp":
        marl_tag, rl_tag, corl_tag = "MARL-CD_GPR_BIC2", "RL-BIC2_GPR", "CORL-2_GPR_BIC2"
    elif exp_name == "exp4_sachs":
        marl_tag, rl_tag, corl_tag = "MARL-CD_Sachs_BIC2", "RL-BIC2_Sachs", "CORL-2_Sachs_BIC2"
    else:
        marl_tag, rl_tag, corl_tag = "MARL-CD_BIC2", "RL-BIC2", "CORL-2_BIC2"

    return {
        "MARL-CD": _load_runs_map(iclr_root, marl_tag),
        "CORL-2": _load_runs_map(corl_root, corl_tag),
        "RL-BIC2": _load_runs_map(iclr_root, rl_tag),
    }


def summarize_experiment(exp_dir: Path, exp_name: str, eval_seeds: list):
    runs_dir = exp_dir / "runs"
    all_methods = _existing_rl_maps(exp_name)

    for m in DEFAULT_METHODS_BY_EXP[exp_name]:
        rmap = _load_runs_map(runs_dir, m)
        if rmap:
            all_methods[m] = rmap

    rows = []
    md_lines = [
        f"# Full Benchmark Comparison: MARL-CD vs RL & gCastle Baselines ({exp_name}, seeds={eval_seeds[0]}..{eval_seeds[-1]})",
        "",
        "| 方法 | 种子数 | SHD ↓ (中位数) | FDR ↓ | TPR ↑ | 平均边数 | 平均耗时 (s) | MARL-CD 胜/平/负 | Wilcoxon p |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    marl_map = all_methods.get("MARL-CD", {})
    for mname, rmap in all_methods.items():
        used = [rmap[s] for s in eval_seeds if s in rmap]
        if not used:
            continue
        shds = np.array([r["pruned"]["shd"] for r in used], dtype=float)
        fdrs = np.array([r["pruned"]["fdr"] for r in used], dtype=float)
        tprs = np.array([r["pruned"]["tpr"] for r in used], dtype=float)
        nnzs = np.array([r["pruned"]["nnz"] for r in used], dtype=float)
        times = np.array([r.get("elapsed_sec", 0.0) for r in used], dtype=float)

        wtl_str, p_str = "—", "—"
        if mname != "MARL-CD" and marl_map:
            common = [s for s in eval_seeds if s in marl_map and s in rmap]
            if common:
                a = np.array([marl_map[s]["pruned"]["shd"] for s in common], dtype=float)
                b = np.array([rmap[s]["pruned"]["shd"] for s in common], dtype=float)
                wins, ties, losses = int(np.sum(a < b)), int(np.sum(a == b)), int(np.sum(a > b))
                wtl_str = f"{wins}/{ties}/{losses}"
                if np.all(a == b):
                    p_str = "1.000"
                else:
                    try:
                        _, p_val = wilcoxon(a, b, alternative="two-sided")
                        p_str = f"{p_val:.2e}"
                    except Exception:
                        p_str = "N/A"

        row = {
            "Method": mname,
            "N_Seeds": len(used),
            "SHD_mean": float(np.mean(shds)),
            "SHD_std": float(np.std(shds, ddof=1)) if len(shds) > 1 else 0.0,
            "SHD_median": float(np.median(shds)),
            "FDR_mean": float(np.mean(fdrs)),
            "FDR_std": float(np.std(fdrs, ddof=1)) if len(fdrs) > 1 else 0.0,
            "TPR_mean": float(np.mean(tprs)),
            "TPR_std": float(np.std(tprs, ddof=1)) if len(tprs) > 1 else 0.0,
            "NNZ_mean": float(np.mean(nnzs)),
            "Time_sec_mean": float(np.mean(times)),
            "WTL_vs_MARL": wtl_str,
            "Wilcoxon_p": p_str,
        }
        rows.append(row)
        md_lines.append(
            f"| {mname} | {len(used)} "
            f"| {row['SHD_mean']:.2f} ± {row['SHD_std']:.2f} ({row['SHD_median']:.1f}) "
            f"| {row['FDR_mean']:.3f} ± {row['FDR_std']:.3f} "
            f"| {row['TPR_mean']:.3f} ± {row['TPR_std']:.3f} "
            f"| {row['NNZ_mean']:.1f} | {row['Time_sec_mean']:.1f} | {wtl_str} | {p_str} |"
        )

    if rows:
        with open(exp_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    with open(exp_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Run gCastle non-RL baselines across ICLR 2020 benchmarks")
    parser.add_argument("--exps", nargs="+", default=ALL_EXPS, choices=ALL_EXPS)
    parser.add_argument("--methods", nargs="+", default=None, help="Filter to specific method names")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(50)))
    parser.add_argument("--device", type=str, default="gpu", choices=["gpu", "cpu"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", type=str, default="experiments/gcastle_baselines")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    base_out = Path(args.out_dir) if Path(args.out_dir).is_absolute() else (REPO_ROOT / args.out_dir)

    tasks = []
    sachs_det_copies = []  # (exp_name, method, seed0_path, other_seed_paths)
    for exp_name in args.exps:
        exp_methods = DEFAULT_METHODS_BY_EXP[exp_name]
        if args.methods:
            exp_methods = list(args.methods)
        runs_dir = base_out / exp_name / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        for m in exp_methods:
            if exp_name == "exp4_sachs" and m in DETERMINISTIC_METHODS and len(args.seeds) > 1:
                # Deterministic method on fixed Sachs matrix: compute once on first seed, replicate metadata cleanly
                s0 = args.seeds[0]
                p0 = runs_dir / f"{m}_seed{s0:03d}.json"
                tasks.append({
                    "exp_name": exp_name,
                    "method": m,
                    "seed": s0,
                    "device": args.device,
                    "out_path": str(p0),
                    "overwrite": args.overwrite,
                })
                sachs_det_copies.append((exp_name, m, p0, [(s, runs_dir / f"{m}_seed{s:03d}.json") for s in args.seeds[1:]]))
            else:
                for s in args.seeds:
                    tasks.append({
                        "exp_name": exp_name,
                        "method": m,
                        "seed": s,
                        "device": args.device,
                        "out_path": str(runs_dir / f"{m}_seed{s:03d}.json"),
                        "overwrite": args.overwrite,
                    })

    pending = [t for t in tasks if args.overwrite or not Path(t["out_path"]).exists()]
    print(
        f"gCastle baseline tasks: total={len(tasks)}, cached={len(tasks)-len(pending)}, to_run={len(pending)} | "
        f"exps={args.exps} | methods={args.methods or 'default'} | seeds={len(args.seeds)} | device={args.device} | workers={args.workers}",
        flush=True,
    )

    t0 = time.time()
    if pending:
        if args.workers <= 1:
            for idx, t in enumerate(pending, 1):
                r = run_single_task(t)
                p = r["pruned"]
                print(
                    f"[{idx}/{len(pending)}] {r['exp_name']} {r['method']} seed={r['seed']} | "
                    f"SHD={p['shd']} TPR={p['tpr']:.3f} FDR={p['fdr']:.3f} | {r['elapsed_sec']:.1f}s",
                    flush=True,
                )
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(run_single_task, t): t for t in pending}
                done = 0
                for fut in as_completed(futs):
                    done += 1
                    r = fut.result()
                    p = r["pruned"]
                    if done % 20 == 0 or done == len(pending) or r["elapsed_sec"] >= 5.0:
                        print(
                            f"[{done}/{len(pending)}] {r['exp_name']} {r['method']} seed={r['seed']} | "
                            f"SHD={p['shd']} TPR={p['tpr']:.3f} FDR={p['fdr']:.3f} | {r['elapsed_sec']:.1f}s",
                            flush=True,
                        )
                    if done % 50 == 0 or done == len(pending):
                        summarize_experiment(base_out / r["exp_name"], r["exp_name"], args.seeds)

    # Replicate deterministic Sachs single-run records cleanly for paired 50-seed summary
    for exp_name, m, p0, others in sachs_det_copies:
        if p0.exists():
            base_rec = json.loads(p0.read_text(encoding="utf-8"))
            for s, fp in others:
                if args.overwrite or not fp.exists():
                    rec = dict(base_rec)
                    rec["seed"] = s
                    fp.write_text(json.dumps(rec, indent=2), encoding="utf-8")

    for exp_name in args.exps:
        summarize_experiment(base_out / exp_name, exp_name, args.seeds)

    print(f"All gCastle baselines done in {(time.time() - t0)/60:.1f} min. Saved to {base_out}", flush=True)


if __name__ == "__main__":
    main()
