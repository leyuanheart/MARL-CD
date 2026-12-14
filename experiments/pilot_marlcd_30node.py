# coding=utf-8
"""
30-node MARL-CD matched-budget / OrdElite pilot experiment on ICLR 2020 benchmarks
(exp1_30_gauss, exp1_30_lingam), strictly paired against existing MARL-CD_BIC2 (T30, U180),
CORL-2_BIC2 (320k evals), and RL-BIC2 runs.

Outputs under experiments/marlcd_30node_pilot/<exp_name>/:
  - runs/<tag>_seed<NNN>.json
  - summary.csv
  - summary.md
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

VARIANTS = {
    "T45_U250": dict(episode_steps=45, num_updates=250, use_ordering_elite=False),
    "T45_U250_OrdElite": dict(episode_steps=45, num_updates=250, use_ordering_elite=True),
    "T60_U250": dict(episode_steps=60, num_updates=250, use_ordering_elite=False),
    "T60_U250_OrdElite": dict(episode_steps=60, num_updates=250, use_ordering_elite=True),
    "T60_U300": dict(episode_steps=60, num_updates=300, use_ordering_elite=False),
    "T60_U300_OrdElite": dict(episode_steps=60, num_updates=300, use_ordering_elite=True),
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
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)

    exp_name = task["exp_name"]
    seed = task["seed"]
    tag = task["tag"]
    vcfg = task["variant_cfg"]
    device = task["device"]

    spec = get_experiment_spec(exp_name, mode="matched_budget")
    dataset_cfg = spec["dataset"]
    X, B_true = _load_dataset_for_seed(dataset_cfg, seed, str(REPO_ROOT / "datasets" / "sachs"))
    algo_seed = 1000 + seed

    t0 = time.time()
    cfg = MARLCDConfig(
        score_type="BIC",
        reg_type="LR",
        num_updates=vcfg["num_updates"],
        num_envs=16,
        episode_steps=vcfg["episode_steps"],
        data_sample_dim=128,
        ppo_minibatch_size=48,
        use_ordering_elite=vcfg["use_ordering_elite"],
        ordering_swap_prob=0.6,
        elite_init_prob_max=0.45,
        seed=algo_seed,
        device_type=device,
        show_progress=False,
        verbose=False,
        log_interval=max(10, vcfg["num_updates"] // 10),
    )
    model = MARLCD(cfg)
    est_dag = model.learn(X, dag=B_true)
    raw_dag = model.raw_causal_matrix
    elapsed = time.time() - t0

    acc_pruned = count_accuracy(B_true, est_dag)
    acc_raw = count_accuracy(B_true, raw_dag)
    correct_edges = int(np.sum((est_dag > 0) & (B_true > 0)))

    record = {
        "status": "ok",
        "exp_name": exp_name,
        "tag": tag,
        "algo": "marlcd",
        "seed": seed,
        "d": int(B_true.shape[0]),
        "true_edges": int(np.sum(B_true > 0)),
        "correct_edges": correct_edges,
        "params": vcfg,
        "pruned": {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in acc_pruned.items()},
        "raw": {k: (int(v) if isinstance(v, (int, np.integer)) else float(v)) for k, v in acc_raw.items()},
        "unique_graphs": int(model.num_unique_graphs_),
        "rss_cache": int(model.num_unique_rss_),
        "best_score": float(model.best_score_),
        "best_cyc": float(model.best_cyc_),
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


def summarize_pilot(exp_dir: Path, exp_name: str, eval_seeds: list):
    runs_dir = exp_dir / "runs"
    base_dir = REPO_ROOT / "experiments" / "iclr2020_50seed_results" / exp_name / "runs"
    corl_dir = REPO_ROOT / "experiments" / "corl_vs_iclr2020" / exp_name / "runs"

    methods = {}
    methods["MARL-CD_BIC2 (T30,U180)"] = _load_runs_map(base_dir, "MARL-CD_BIC2")
    methods["CORL-2_BIC2 (320k)"] = _load_runs_map(corl_dir, "CORL-2_BIC2")
    methods["RL-BIC2 (990k)"] = _load_runs_map(base_dir, "RL-BIC2")

    # Discover all pilot tags present in runs_dir
    pilot_tags = sorted(
        {fp.name.split("_seed")[0] for fp in runs_dir.glob("MARL-CD_*_seed*.json")}
    )
    for tag in pilot_tags:
        methods[tag] = _load_runs_map(runs_dir, tag)

    rows = []
    md_lines = [
        f"# 30-Node MARL-CD Matched-Budget / OrdElite Pilot ({exp_name})",
        "",
        "| 方法 | 种子数 | SHD ↓ (中位数) | FDR ↓ | TPR ↑ | 平均边数 | 唯一评估数 | 平均耗时 (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for mname, rmap in methods.items():
        used = [rmap[s] for s in eval_seeds if s in rmap]
        if not used:
            continue
        shds = np.array([r["pruned"]["shd"] for r in used], dtype=float)
        fdrs = np.array([r["pruned"]["fdr"] for r in used], dtype=float)
        tprs = np.array([r["pruned"]["tpr"] for r in used], dtype=float)
        nnzs = np.array([r["pruned"]["nnz"] for r in used], dtype=float)
        evals = np.array([r.get("unique_graphs", 0) for r in used], dtype=float)
        times = np.array([r.get("elapsed_sec", 0.0) for r in used], dtype=float)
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
            "Unique_Eval_mean": float(np.mean(evals)),
            "Time_sec_mean": float(np.mean(times)),
        }
        rows.append(row)
        md_lines.append(
            f"| {mname} | {len(used)} "
            f"| {row['SHD_mean']:.2f} ± {row['SHD_std']:.2f} ({row['SHD_median']:.1f}) "
            f"| {row['FDR_mean']:.3f} ± {row['FDR_std']:.3f} "
            f"| {row['TPR_mean']:.3f} ± {row['TPR_std']:.3f} "
            f"| {row['NNZ_mean']:.1f} | {row['Unique_Eval_mean']:.0f} | {row['Time_sec_mean']:.1f} |"
        )

    # Paired comparisons for each pilot tag vs CORL-2 and vs baseline MARL-CD
    md_lines.append("")
    md_lines.append("## 配对对比（共同种子，SHD 越低越优）")
    md_lines.append("")
    for tag in pilot_tags:
        for ref_name in ("CORL-2_BIC2 (320k)", "MARL-CD_BIC2 (T30,U180)"):
            common = [s for s in eval_seeds if s in methods[tag] and s in methods[ref_name]]
            if not common:
                continue
            a = np.array([methods[tag][s]["pruned"]["shd"] for s in common], dtype=float)
            b = np.array([methods[ref_name][s]["pruned"]["shd"] for s in common], dtype=float)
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
                f"- **{tag} vs {ref_name}** (共同 {len(common)} 种子 {common}): "
                f"SHD `{np.mean(a):.2f}` vs `{np.mean(b):.2f}` | "
                f"胜/平/负 = `{wins}/{ties}/{losses}` | 双侧 Wilcoxon p = `{p_str}`"
            )

    # Per-seed table
    md_lines.append("")
    md_lines.append("## 逐种子 SHD 明细")
    md_lines.append("")
    cols = ["MARL-CD_BIC2 (T30,U180)", "CORL-2_BIC2 (320k)"] + pilot_tags
    md_lines.append("| Seed | " + " | ".join(cols) + " |")
    md_lines.append("| :---: | " + " | ".join([":---:"] * len(cols)) + " |")
    for s in eval_seeds:
        vals = []
        for c in cols:
            if s in methods[c]:
                r = methods[c][s]
                vals.append(f"{r['pruned']['shd']} ({r['elapsed_sec']:.0f}s)")
            else:
                vals.append("—")
        md_lines.append(f"| {s} | " + " | ".join(vals) + " |")

    if rows:
        with open(exp_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    with open(exp_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Pilot matched-budget MARL-CD on 30-node benchmarks")
    parser.add_argument("--exp", type=str, default="exp1_30_gauss", choices=["exp1_30_gauss", "exp1_30_lingam"])
    parser.add_argument("--variants", nargs="+", default=["T60_U250", "T60_U250_OrdElite"], choices=list(VARIANTS.keys()))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 4, 9])
    parser.add_argument("--summary-seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--device", type=str, default="gpu", choices=["gpu", "cpu"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    exp_dir = REPO_ROOT / "experiments" / "marlcd_30node_pilot" / args.exp
    runs_dir = exp_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for vname in args.variants:
        tag = f"MARL-CD_{vname}"
        for s in args.seeds:
            out_path = runs_dir / f"{tag}_seed{s:03d}.json"
            tasks.append({
                "exp_name": args.exp,
                "seed": s,
                "tag": tag,
                "variant_cfg": VARIANTS[vname],
                "device": args.device,
                "out_path": str(out_path),
                "overwrite": args.overwrite,
            })

    pending = [t for t in tasks if args.overwrite or not Path(t["out_path"]).exists()]
    print(
        f"Pilot tasks: total={len(tasks)}, cached={len(tasks) - len(pending)}, to_run={len(pending)} | "
        f"exp={args.exp} | variants={args.variants} | seeds={args.seeds} | workers={args.workers}",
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
                print(
                    f"[{done}/{len(pending)}] {r['tag']} seed={r['seed']} | "
                    f"SHD={p['shd']} TPR={p['tpr']:.3f} FDR={p['fdr']:.3f} | "
                    f"evals={r['unique_graphs']} | {r['elapsed_sec']:.1f}s",
                    flush=True,
                )
                summarize_pilot(exp_dir, args.exp, args.summary_seeds)

    summarize_pilot(exp_dir, args.exp, args.summary_seeds)
    print(f"Pilot finished in {(time.time() - t0)/60:.1f} min. Summary at {exp_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
