# -*- coding: utf-8 -*-
"""
Cross-paradigm zero-shot evaluation of pretrained Causal Discovery Foundation Models
(CDFM and TabCausal) on the exact same 9 ICLR 2020 benchmarks and 50 seeds (0..49)
used by MARL-CD, CORL-2, and RL-BIC.

Models evaluated:
  - CDFM      : DMIRLAB/CDFM (arXiv:2607.11508, official auto-calibrated threshold)
  - TabCausal : LAMDA-Tabular/TabCausal tabcausal-base.pt (arXiv:2605.31156, threshold=0.5)

For every (benchmark, model, seed), records:
  - Raw official zero-shot metrics: SHD, FDR, TPR, FPR, F1, AUROC, NNZ, is_dag, threshold, runtime_sec
  - Same-protocol post-pruned metrics (LR/QR coef > 0.3 or GPR GAM F-test p <= 0.001):
    pruned_shd, pruned_fdr, pruned_tpr, pruned_f1, pruned_nnz, pruned_is_dag

Outputs under experiments/fm_vs_iclr2020/:
  - <exp_name>/runs/<model>_seed<NNN>.json
  - <exp_name>/summary.csv & summary.md
  - master_summary.csv & master_summary.md (side-by-side with MARL-CD / CORL-2 / RL-BIC)
"""

import argparse
import csv
import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore")

import networkx as nx
import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = REPO_ROOT / "experiments"
TABCAUSAL_DIR = REPO_ROOT / "TabCausal"
for p in (str(REPO_ROOT), str(EXP_DIR), str(TABCAUSAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from marlcd.utils import (
    count_accuracy,
    prune_dag_by_greedy_gpr,
    prune_dag_by_linear_coef,
    prune_dag_by_quadratic_coef,
)
from run_iclr2020_suite import _load_dataset_for_seed, get_experiment_spec

BENCHMARKS = [
    "exp4_sachs",
    "exp3_gp",
    "exp2_quad",
    "exp1_12_eq_gauss",
    "exp1_12_eq_lingam",
    "exp1_12_uneq_gauss",
    "exp1_12_uneq_lingam",
    "exp1_30_gauss",
    "exp1_30_lingam",
]

# Reference MARL-CD / CORL-2 / RL-BIC run directories and primary tags (BIC2 / QR)
REF_RUN_SPEC = {
    "exp1_12_eq_gauss": {
        "marl_dir": EXP_DIR / "iclr2020_50seed_results" / "exp1_12_eq_gauss" / "runs",
        "corl_dir": EXP_DIR / "corl_vs_iclr2020" / "exp1_12_eq_gauss" / "runs",
        "marl_tag": "MARL-CD_BIC2",
        "corl_tag": "CORL-2_BIC2",
        "rlbic_tag": "RL-BIC2",
        "prune": "LR",
    },
    "exp1_12_eq_lingam": {
        "marl_dir": EXP_DIR / "iclr2020_50seed_results" / "exp1_12_eq_lingam" / "runs",
        "corl_dir": EXP_DIR / "corl_vs_iclr2020" / "exp1_12_eq_lingam" / "runs",
        "marl_tag": "MARL-CD_BIC2",
        "corl_tag": "CORL-2_BIC2",
        "rlbic_tag": "RL-BIC2",
        "prune": "LR",
    },
    "exp1_12_uneq_gauss": {
        "marl_dir": EXP_DIR / "iclr2020_50seed_results" / "exp1_12_uneq_gauss" / "runs",
        "corl_dir": EXP_DIR / "corl_vs_iclr2020" / "exp1_12_uneq_gauss" / "runs",
        "marl_tag": "MARL-CD_BIC2",
        "corl_tag": "CORL-2_BIC2",
        "rlbic_tag": "RL-BIC2",
        "prune": "LR",
    },
    "exp1_12_uneq_lingam": {
        "marl_dir": EXP_DIR / "iclr2020_50seed_results" / "exp1_12_uneq_lingam" / "runs",
        "corl_dir": EXP_DIR / "corl_vs_iclr2020" / "exp1_12_uneq_lingam" / "runs",
        "marl_tag": "MARL-CD_BIC2",
        "corl_tag": "CORL-2_BIC2",
        "rlbic_tag": "RL-BIC2",
        "prune": "LR",
    },
    "exp2_quad": {
        "marl_dir": EXP_DIR / "iclr2020_50seed_results" / "exp2_quad" / "runs",
        "corl_dir": EXP_DIR / "corl_vs_iclr2020" / "exp2_quad" / "runs",
        "marl_tag": "MARL-CD_QR",
        "corl_tag": "CORL-2_QR",
        "rlbic_tag": "RL-BIC2_QR",
        "prune": "QR",
    },
    "exp3_gp": {
        "marl_dir": EXP_DIR / "iclr2020_exp3_gp_250up" / "runs",
        "corl_dir": EXP_DIR / "corl_vs_iclr2020" / "exp3_gp" / "runs",
        "marl_tag": "MARL-CD_GPR_BIC2",
        "corl_tag": "CORL-2_GPR_BIC2",
        "rlbic_tag": "RL-BIC2_GPR",
        "prune": "GPR",
    },
    "exp4_sachs": {
        "marl_dir": EXP_DIR / "iclr2020_50seed_results" / "exp4_sachs" / "runs",
        "corl_dir": EXP_DIR / "corl_vs_iclr2020" / "exp4_sachs" / "runs",
        "marl_tag": "MARL-CD_Sachs_BIC2",
        "corl_tag": "CORL-2_Sachs_BIC2",
        "rlbic_tag": "RL-BIC2_Sachs",
        "prune": "GPR_NORM",
    },
    "exp1_30_gauss": {
        "marl_dir": EXP_DIR / "iclr2020_50seed_results" / "exp1_30_gauss" / "runs",
        "corl_dir": EXP_DIR / "corl_vs_iclr2020" / "exp1_30_gauss" / "runs",
        "marl_tag": "MARL-CD_BIC2",
        "corl_tag": "CORL-2_BIC2",
        "rlbic_tag": "RL-BIC2",
        "prune": "LR",
    },
    "exp1_30_lingam": {
        "marl_dir": EXP_DIR / "iclr2020_50seed_results" / "exp1_30_lingam" / "runs",
        "corl_dir": EXP_DIR / "corl_vs_iclr2020" / "exp1_30_lingam" / "runs",
        "marl_tag": "MARL-CD_BIC2",
        "corl_tag": "CORL-2_BIC2",
        "rlbic_tag": "RL-BIC2",
        "prune": "LR",
    },
}


def is_dag(A: np.ndarray) -> bool:
    G = nx.from_numpy_array(A, create_using=nx.DiGraph)
    return bool(nx.is_directed_acyclic_graph(G))


def compute_f1(acc: dict) -> float:
    prec = 1.0 - float(acc["fdr"]) if acc["nnz"] > 0 else 0.0
    rec = float(acc["tpr"])
    return float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def compute_auroc(B_true: np.ndarray, probs: np.ndarray) -> float:
    d = B_true.shape[0]
    mask = ~np.eye(d, dtype=bool)
    y_true = (B_true[mask] > 0.5).astype(int)
    y_score = probs[mask].astype(float)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def apply_protocol_pruning(adj: np.ndarray, X: np.ndarray, prune_kind: str) -> np.ndarray:
    if prune_kind == "LR":
        return prune_dag_by_linear_coef(adj, X, threshold=0.3)
    if prune_kind == "QR":
        return prune_dag_by_quadratic_coef(adj, X, threshold=0.3)
    if prune_kind == "GPR":
        return prune_dag_by_greedy_gpr(adj, X, cutoff=0.001)
    if prune_kind == "GPR_NORM":
        X_std = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
        return prune_dag_by_greedy_gpr(adj, X_std, cutoff=0.001)
    raise ValueError(f"Unknown prune_kind: {prune_kind}")


def load_ref_runs(run_dir: Path, tag: str, seeds: list[int]) -> dict[int, dict]:
    out = {}
    for s in seeds:
        p = run_dir / f"{tag}_seed{s:03d}.json"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("status", "ok") == "ok":
                out[s] = data
    return out


def extract_ref_metrics(rec: dict) -> dict:
    # Support pruned dict schema used by run_iclr2020_suite and run_corl_on_iclr2020
    m = rec.get("pruned", rec.get("metrics", rec))
    return {
        "shd": float(m["shd"]),
        "fdr": float(m["fdr"]),
        "tpr": float(m["tpr"]),
        "nnz": float(m["nnz"]),
        "runtime_sec": float(rec.get("elapsed_sec", rec.get("runtime_sec", float("nan")))),
    }


def summarize_experiment(exp_name: str, out_root: Path, num_seeds: int) -> list[dict]:
    exp_dir = out_root / exp_name
    runs_dir = exp_dir / "runs"
    ref = REF_RUN_SPEC[exp_name]
    seeds = [0] if exp_name == "exp4_sachs" else list(range(num_seeds))

    rows = []
    # Load FM runs
    fm_by_model = {}
    for model_name in ["CDFM", "TabCausal"]:
        recs = {}
        for s in seeds:
            p = runs_dir / f"{model_name}_seed{s:03d}.json"
            if p.exists():
                with open(p, "r", encoding="utf-8") as f:
                    recs[s] = json.load(f)
        fm_by_model[model_name] = recs

        if not recs:
            continue
        vals = list(recs.values())
        for variant, prefix in [(model_name, ""), (f"{model_name}+Prune", "pruned_")]:
            shds = [v[f"{prefix}shd"] for v in vals]
            fdrs = [v[f"{prefix}fdr"] for v in vals]
            tprs = [v[f"{prefix}tpr"] for v in vals]
            f1s = [v[f"{prefix}f1"] for v in vals]
            nnzs = [v[f"{prefix}nnz"] for v in vals]
            dags = [1.0 if v[f"{prefix}is_dag"] else 0.0 for v in vals]
            aurocs = [v["auroc"] for v in vals] if prefix == "" else [float("nan")] * len(vals)
            times = [v["runtime_sec"] for v in vals]
            rows.append({
                "exp": exp_name,
                "paradigm": "Foundation (Zero-shot)" if prefix == "" else "Foundation + Prune",
                "method": variant,
                "n_seeds": len(vals),
                "shd_mean": float(np.mean(shds)),
                "shd_std": float(np.std(shds)),
                "shd_med": float(np.median(shds)),
                "fdr_mean": float(np.mean(fdrs)),
                "tpr_mean": float(np.mean(tprs)),
                "f1_mean": float(np.mean(f1s)),
                "auroc_mean": float(np.nanmean(aurocs)) if not np.all(np.isnan(aurocs)) else float("nan"),
                "nnz_mean": float(np.mean(nnzs)),
                "dag_rate": float(np.mean(dags)),
                "time_mean": float(np.mean(times)),
            })

    # Load reference MARL-CD / CORL-2 / RL-BIC runs (all 50 seeds for Sachs too)
    ref_seeds = list(range(num_seeds))
    ref_entries = [
        ("MARL-CD", ref["marl_dir"], ref["marl_tag"]),
        ("CORL-2", ref["corl_dir"], ref["corl_tag"]),
        ("RL-BIC2", ref["marl_dir"], ref["rlbic_tag"]),
    ]
    marl_seed_map = {}
    for label, rdir, rtag in ref_entries:
        recs = load_ref_runs(rdir, rtag, ref_seeds)
        if not recs:
            continue
        ms = [extract_ref_metrics(v) for v in recs.values()]
        if label == "MARL-CD":
            marl_seed_map = {s: extract_ref_metrics(v) for s, v in recs.items()}
        shds = [m["shd"] for m in ms]
        fdrs = [m["fdr"] for m in ms]
        tprs = [m["tpr"] for m in ms]
        f1s = [
            2.0 * (1.0 - m["fdr"]) * m["tpr"] / ((1.0 - m["fdr"]) + m["tpr"])
            if ((1.0 - m["fdr"]) + m["tpr"]) > 0 and m["nnz"] > 0
            else 0.0
            for m in ms
        ]
        nnzs = [m["nnz"] for m in ms]
        times = [m["runtime_sec"] for m in ms]
        dag_rate = 1.0 if label in ("MARL-CD", "CORL-2") else float("nan")
        rows.append({
            "exp": exp_name,
            "paradigm": "Score-based RL",
            "method": label,
            "n_seeds": len(ms),
            "shd_mean": float(np.mean(shds)),
            "shd_std": float(np.std(shds)),
            "shd_med": float(np.median(shds)),
            "fdr_mean": float(np.mean(fdrs)),
            "tpr_mean": float(np.mean(tprs)),
            "f1_mean": float(np.mean(f1s)),
            "auroc_mean": float("nan"),
            "nnz_mean": float(np.mean(nnzs)),
            "dag_rate": dag_rate,
            "time_mean": float(np.mean(times)),
        })

    # Write per-experiment CSV and MD
    csv_path = exp_dir / "summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md_lines = [
        f"# Cross-Paradigm Comparison: {exp_name}",
        "",
        "| Paradigm | Method | Seeds | SHD ↓ (Med) | FDR ↓ | TPR ↑ | F1 ↑ | AUROC ↑ | NNZ | Valid DAG ↑ | Time (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        auroc_s = f"{r['auroc_mean']:.3f}" if not np.isnan(r["auroc_mean"]) else "-"
        dag_s = f"{r['dag_rate']*100:.0f}%" if not np.isnan(r["dag_rate"]) else "-"
        md_lines.append(
            f"| {r['paradigm']} | {r['method']} | {r['n_seeds']} | "
            f"{r['shd_mean']:.2f} ± {r['shd_std']:.2f} ({r['shd_med']:.1f}) | "
            f"{r['fdr_mean']:.3f} | {r['tpr_mean']:.3f} | {r['f1_mean']:.3f} | "
            f"{auroc_s} | {r['nnz_mean']:.1f} | {dag_s} | {r['time_mean']:.2f} |"
        )

    # Paired Wilcoxon tests vs MARL-CD for synthetic multi-seed benchmarks
    if exp_name != "exp4_sachs" and marl_seed_map:
        md_lines += ["", "## Paired Wilcoxon Tests vs MARL-CD (Same Seeds, Lower SHD Better)", ""]
        for model_name in ["CDFM", "TabCausal"]:
            recs = fm_by_model.get(model_name, {})
            common = sorted(set(marl_seed_map.keys()) & set(recs.keys()))
            if len(common) >= 5:
                for label, key in [(model_name, "shd"), (f"{model_name}+Prune", "pruned_shd")]:
                    a = np.array([marl_seed_map[s]["shd"] for s in common])
                    b = np.array([recs[s][key] for s in common])
                    wins = int(np.sum(a < b))
                    ties = int(np.sum(a == b))
                    losses = int(np.sum(a > b))
                    diff = a - b
                    if np.all(diff == 0):
                        pval = 1.0
                    else:
                        pval = float(wilcoxon(a, b, alternative="two-sided").pvalue)
                    md_lines.append(
                        f"- **MARL-CD vs {label}** ({len(common)} seeds): "
                        f"SHD `{a.mean():.2f}` vs `{b.mean():.2f}` | "
                        f"W/T/L = `{wins}/{ties}/{losses}` | p = `{pval:.3e}`"
                    )

    with open(exp_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", nargs="+", default=BENCHMARKS)
    parser.add_argument("--num_seeds", type=int, default=50)
    parser.add_argument("--out_dir", type=str, default=str(EXP_DIR / "fm_vs_iclr2020"))
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    sachs_dir = str(REPO_ROOT / "datasets" / "sachs")

    print("Loading CDFM and TabCausal on CUDA...", flush=True)
    from cdfm import CDFM
    from tabcausal.inference import TabCausalPredictor
    from tabcausal.preprocessing import _as_two_channel

    cdfm_model = CDFM.from_pretrained("DMIRLAB/CDFM", device="cuda")
    tab_model = TabCausalPredictor(
        str(TABCAUSAL_DIR / "checkpoints" / "tabcausal-base.pt"),
        device="cuda:0",
    )

    all_rows = []
    t_total = time.perf_counter()

    for exp_name in args.benchmarks:
        spec = get_experiment_spec(exp_name)
        prune_kind = REF_RUN_SPEC[exp_name]["prune"]
        seeds = [0] if exp_name == "exp4_sachs" else list(range(args.num_seeds))
        runs_dir = out_root / exp_name / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)

        t_exp = time.perf_counter()
        done_new = 0
        for seed in seeds:
            p_cdfm = runs_dir / f"CDFM_seed{seed:03d}.json"
            p_tab = runs_dir / f"TabCausal_seed{seed:03d}.json"
            if p_cdfm.exists() and p_tab.exists():
                continue

            X, B_true = _load_dataset_for_seed(spec["dataset"], seed, sachs_dir)

            for model_name, out_path in [("CDFM", p_cdfm), ("TabCausal", p_tab)]:
                if out_path.exists():
                    continue
                t0 = time.perf_counter()
                if model_name == "CDFM":
                    res = cdfm_model.predict(X)
                    probs = res.probabilities.astype(np.float64)
                    adj = res.adjacency.astype(np.int32)
                    thr = float(res.threshold)
                else:
                    probs = tab_model.predict_proba(_as_two_channel(X))[0].astype(np.float64)
                    np.fill_diagonal(probs, 0.0)
                    thr = 0.5
                    adj = (probs >= thr).astype(np.int32)
                    np.fill_diagonal(adj, 0)
                dt = time.perf_counter() - t0

                acc = count_accuracy(B_true, adj)
                pruned_adj = apply_protocol_pruning(adj, X, prune_kind)
                p_acc = count_accuracy(B_true, pruned_adj)

                record = {
                    "exp": exp_name,
                    "model": model_name,
                    "seed": seed,
                    "n_samples": int(X.shape[0]),
                    "d": int(X.shape[1]),
                    "true_edges": int(B_true.sum()),
                    "threshold": thr,
                    "runtime_sec": float(dt),
                    "shd": int(acc["shd"]),
                    "fdr": float(acc["fdr"]),
                    "tpr": float(acc["tpr"]),
                    "fpr": float(acc["fpr"]),
                    "f1": compute_f1(acc),
                    "auroc": compute_auroc(B_true, probs),
                    "nnz": int(acc["nnz"]),
                    "is_dag": is_dag(adj),
                    "pruned_shd": int(p_acc["shd"]),
                    "pruned_fdr": float(p_acc["fdr"]),
                    "pruned_tpr": float(p_acc["tpr"]),
                    "pruned_f1": compute_f1(p_acc),
                    "pruned_nnz": int(p_acc["nnz"]),
                    "pruned_is_dag": is_dag(pruned_adj),
                }
                tmp_path = out_path.with_suffix(".tmp")
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(record, f, indent=2)
                tmp_path.replace(out_path)
                done_new += 1

        exp_rows = summarize_experiment(exp_name, out_root, args.num_seeds)
        all_rows.extend(exp_rows)
        # Concise 1-line progress print
        by_m = {r["method"]: r for r in exp_rows}
        print(
            f"[{exp_name:19s}] ({len(seeds)}s, new={done_new}, {time.perf_counter()-t_exp:.1f}s) | "
            f"MARL-CD={by_m['MARL-CD']['shd_mean']:.2f} | "
            f"TabCausal={by_m['TabCausal']['shd_mean']:.2f} (DAG {by_m['TabCausal']['dag_rate']*100:.0f}%) | "
            f"CDFM={by_m['CDFM']['shd_mean']:.2f} (DAG {by_m['CDFM']['dag_rate']*100:.0f}%)",
            flush=True,
        )

    # Write master summary CSV & MD
    master_csv = out_root / "master_summary.csv"
    with open(master_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    md_lines = [
        "# Master Cross-Paradigm Summary: MARL-CD vs RL Baselines vs Foundation Models (CDFM & TabCausal)",
        "",
        "| Benchmark | Paradigm | Method | Seeds | SHD ↓ (Med) | FDR ↓ | TPR ↑ | F1 ↑ | AUROC ↑ | Valid DAG ↑ | Time (s) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in all_rows:
        auroc_s = f"{r['auroc_mean']:.3f}" if not np.isnan(r["auroc_mean"]) else "-"
        dag_s = f"{r['dag_rate']*100:.0f}%" if not np.isnan(r["dag_rate"]) else "-"
        md_lines.append(
            f"| {r['exp']} | {r['paradigm']} | {r['method']} | {r['n_seeds']} | "
            f"{r['shd_mean']:.2f} ± {r['shd_std']:.2f} ({r['shd_med']:.1f}) | "
            f"{r['fdr_mean']:.3f} | {r['tpr_mean']:.3f} | {r['f1_mean']:.3f} | "
            f"{auroc_s} | {dag_s} | {r['time_mean']:.2f} |"
        )
    with open(out_root / "master_summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"ALL DONE in {time.perf_counter()-t_total:.1f}s -> {out_root / 'master_summary.md'}", flush=True)


if __name__ == "__main__":
    main()
