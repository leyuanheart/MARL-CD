# coding=utf-8
"""
Supplementary 12-node fine-grained ablations on the exact same ablation_12 benchmark
(12-node Unequal-Var Linear-Gaussian, BIC_different_var, seeds 0..49) as Full_MARL-CD:
  - wo_Elite_only : disables elite DAG warm-start (elite_init_prob_max=0.0), keeps GMM distillation
  - wo_GMM_only   : disables GMM experience distillation (rectified_loss_coef=0.0), keeps elite warm-start
  - beta_0.0      : purely local potential reward (global_reward_weight=0.0)
  - beta_0.7      : global-heavy mixed potential reward (global_reward_weight=0.7)
  - wo_BiGCN      : replaces BidirectionalDynamicGCN message passing with residual node-wise MLP

Saves atomic per-seed JSONs to experiments/iclr2020_50seed_results/ablation_12_extra/runs/
and writes compact summary.csv & summary.md paired against Full_MARL-CD (ddof=1, two-sided Wilcoxon).
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = REPO_ROOT / "experiments"
for p in (str(REPO_ROOT), str(EXP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from run_iclr2020_suite import _load_dataset_for_seed, get_experiment_spec

BASE_PARAMS = dict(
    score_type="BIC_different_var",
    reg_type="LR",
    num_updates=120,
    num_envs=16,
    episode_steps=18,
)

EXTRA_VARIANTS = {
    "wo_Elite_only": {**BASE_PARAMS, "elite_init_prob_max": 0.0},
    "wo_GMM_only": {**BASE_PARAMS, "rectified_loss_coef": 0.0},
    "beta_0.0": {**BASE_PARAMS, "global_reward_weight": 0.0},
    "beta_0.7": {**BASE_PARAMS, "global_reward_weight": 0.7},
    "wo_BiGCN": {**BASE_PARAMS, "use_gcn": False},
    # Phase 2 clean single-factor ablations:
    "wo_BiGCN_ParamMatched": {**BASE_PARAMS, "use_gcn": False, "gcn_param_matched_mlp": True},
    "wo_GMM_DensityOnly": {**BASE_PARAMS, "use_gmm_rectification": False, "rectified_loss_coef": 0.15},
    "wo_DAG_Coord_Clean": {
        **BASE_PARAMS,
        "enforce_dag": False,
        "soft_preserve_reversal": True,
        "cycle_idle_penalty": 0.0,
        "lambda_update_interval": 15,
        "lambda1_add": 0.5,
        "lambda2_mul": 5.0,
        "lambda2_upper": 0.1,
    },
    "wo_DAG_Coord_Clean_L1": {
        **BASE_PARAMS,
        "enforce_dag": False,
        "soft_preserve_reversal": True,
        "cycle_idle_penalty": 0.0,
        "lambda_update_interval": 15,
        "lambda1_add": 0.5,
        "lambda2_mul": 5.0,
        "lambda2_upper": 1.0,
    },
    "wo_DAG_Coord_Clean_L10": {
        **BASE_PARAMS,
        "enforce_dag": False,
        "soft_preserve_reversal": True,
        "cycle_idle_penalty": 0.0,
        "lambda_update_interval": 10,
        "lambda1_add": 0.5,
        "lambda2_mul": 5.0,
        "lambda2_upper": 10.0,
    },
}


def run_single_task(task: dict) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    import torch
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.WARNING)

    from marlcd import MARLCD, MARLCDConfig, count_accuracy

    out_path = Path(task["out_path"])
    if out_path.exists() and not task.get("overwrite", False):
        return json.loads(out_path.read_text(encoding="utf-8"))

    seed = int(task["seed"])
    tag = task["tag"]
    params = dict(task["params"])
    device = task["device"]

    spec = get_experiment_spec("ablation_12", mode="matched_budget")
    X, B_true = _load_dataset_for_seed(spec["dataset"], seed, str(REPO_ROOT / "datasets" / "sachs"))
    algo_seed = 1000 + seed

    t0 = time.time()
    cfg = MARLCDConfig(
        seed=algo_seed,
        device_type=device,
        show_progress=False,
        verbose=False,
        log_interval=max(10, params.get("num_updates", 120) // 10),
        **params,
    )
    model = MARLCD(cfg)
    est_dag = model.learn(X, dag=B_true)
    raw_dag = model.raw_causal_matrix
    elapsed = time.time() - t0

    acc_pruned = count_accuracy(B_true, est_dag)
    acc_raw = count_accuracy(B_true, raw_dag)
    record = {
        "status": "ok",
        "exp_name": "ablation_12_extra",
        "tag": tag,
        "algo": "marlcd",
        "seed": seed,
        "d": int(B_true.shape[0]),
        "true_edges": int(np.sum(B_true > 0)),
        "params": params,
        "pruned": {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in acc_pruned.items()},
        "raw": {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in acc_raw.items()},
        "unique_graphs": int(model.num_unique_graphs_),
        "rss_cache": int(model.num_unique_rss_),
        "best_score": float(model.best_score_),
        "best_cyc": float(model.best_cyc_),
        "elapsed_sec": float(elapsed),
    }
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)
    return record


def summarize(out_dir: Path, variants: list, seeds: list):
    ref_dir = REPO_ROOT / "experiments" / "iclr2020_50seed_results" / "ablation_12" / "runs"
    runs_dir = out_dir / "runs"

    def load_map(d: Path, prefix: str) -> dict:
        res = {}
        for s in seeds:
            fp = d / f"{prefix}_seed{s:03d}.json"
            if fp.exists():
                res[s] = json.loads(fp.read_text(encoding="utf-8"))
        return res

    all_maps = {
        "Full_MARL-CD": load_map(ref_dir, "Full_MARL-CD"),
        "wo_Elite_GMM": load_map(ref_dir, "wo_Elite_GMM"),
        "wo_Local_Score (beta=1.0)": load_map(ref_dir, "wo_Local_Score"),
    }
    for v in variants:
        all_maps[v] = load_map(runs_dir, v)

    ref_map = all_maps["Full_MARL-CD"]
    rows = []
    md = [
        "# Supplementary 12-Node Ablations (Uneq-Gauss, BIC_different_var)",
        "",
        "| Variant | N | SHD (mean ± std, ddof=1) | Med | SHD=0 | FDR | TPR | NNZ | Time (s) | Full W/T/L | Wilcoxon p |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, rmap in all_maps.items():
        if not rmap:
            continue
        used = [rmap[s] for s in seeds if s in rmap]
        shds = np.array([r["pruned"]["shd"] for r in used], dtype=float)
        fdrs = np.array([r["pruned"]["fdr"] for r in used], dtype=float)
        tprs = np.array([r["pruned"]["tpr"] for r in used], dtype=float)
        nnzs = np.array([r["pruned"]["nnz"] for r in used], dtype=float)
        times = np.array([r["elapsed_sec"] for r in used], dtype=float)
        dd = 1 if len(shds) > 1 else 0
        wtl, pstr = "—", "—"
        if name != "Full_MARL-CD":
            common = [s for s in seeds if s in ref_map and s in rmap]
            if common:
                a = np.array([ref_map[s]["pruned"]["shd"] for s in common], dtype=float)
                b = np.array([rmap[s]["pruned"]["shd"] for s in common], dtype=float)
                w, t, l = int(np.sum(a < b)), int(np.sum(a == b)), int(np.sum(a > b))
                wtl = f"{w}/{t}/{l}"
                if np.all(a == b):
                    pstr = "1.000"
                else:
                    _, pv = wilcoxon(a, b, alternative="two-sided")
                    pstr = f"{pv:.3e}"
        row = {
            "Variant": name,
            "N": len(used),
            "SHD_mean": round(float(shds.mean()), 2),
            "SHD_std": round(float(shds.std(ddof=dd)), 2),
            "SHD_med": round(float(np.median(shds)), 1),
            "SHD_zero": int(np.sum(shds == 0)),
            "FDR_mean": round(float(fdrs.mean()), 3),
            "FDR_std": round(float(fdrs.std(ddof=dd)), 3),
            "TPR_mean": round(float(tprs.mean()), 3),
            "TPR_std": round(float(tprs.std(ddof=dd)), 3),
            "NNZ_mean": round(float(nnzs.mean()), 1),
            "Time_s": round(float(times.mean()), 1),
            "WTL_vs_Full": wtl,
            "Wilcoxon_p": pstr,
        }
        rows.append(row)
        md.append(
            f"| {name} | {row['N']} | {row['SHD_mean']:.2f} ± {row['SHD_std']:.2f} | "
            f"{row['SHD_med']:.1f} | {row['SHD_zero']}/{row['N']} | "
            f"{row['FDR_mean']:.3f} ± {row['FDR_std']:.3f} | {row['TPR_mean']:.3f} ± {row['TPR_std']:.3f} | "
            f"{row['NNZ_mean']:.1f} | {row['Time_s']:.1f} | {wtl} | {pstr} |"
        )

    if rows:
        with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Run supplementary 12-node ablations")
    parser.add_argument("--variants", nargs="+", default=list(EXTRA_VARIANTS.keys()), choices=list(EXTRA_VARIANTS.keys()))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(50)))
    parser.add_argument("--device", type=str, default="gpu", choices=["gpu", "cpu"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=str, default="experiments/iclr2020_50seed_results/ablation_12_extra")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else (REPO_ROOT / args.out_dir)
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for v in args.variants:
        for s in args.seeds:
            tasks.append({
                "tag": v,
                "params": EXTRA_VARIANTS[v],
                "seed": s,
                "device": args.device,
                "out_path": str(runs_dir / f"{v}_seed{s:03d}.json"),
                "overwrite": args.overwrite,
            })

    pending = [t for t in tasks if args.overwrite or not Path(t["out_path"]).exists()]
    print(
        f"Extra ablation tasks: total={len(tasks)}, cached={len(tasks)-len(pending)}, to_run={len(pending)} | "
        f"variants={args.variants} | seeds={len(args.seeds)} | workers={args.workers}",
        flush=True,
    )

    t0 = time.time()
    if pending:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_single_task, t): t for t in pending}
            done = 0
            for fut in as_completed(futs):
                done += 1
                r = fut.result()
                p = r["pruned"]
                if done % 10 == 0 or done == len(pending):
                    print(
                        f"[{done}/{len(pending)}] {r['tag']} seed={r['seed']} | "
                        f"SHD={p['shd']} TPR={p['tpr']:.3f} FDR={p['fdr']:.3f} | {r['elapsed_sec']:.1f}s",
                        flush=True,
                    )
                    summarize(out_dir, args.variants, args.seeds)

    summarize(out_dir, args.variants, args.seeds)
    print(f"Extra ablations finished in {(time.time() - t0)/60:.1f} min. Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
