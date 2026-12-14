# coding=utf-8
"""Aggregate all 9 ICLR 2020 benchmarks x 50 seeds across RL and non-RL baselines."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parent.parent
EXPS = [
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
NONRL = {
    "exp1_12_eq_gauss": ["GOLEM-EV", "NOTEARS", "DAG-GNN", "DirectLiNGAM", "PC", "GES"],
    "exp1_12_eq_lingam": ["DirectLiNGAM", "GOLEM-EV", "NOTEARS", "DAG-GNN", "PC", "GES"],
    "exp1_12_uneq_gauss": ["GOLEM-NV", "NOTEARS", "DAG-GNN", "DirectLiNGAM", "PC", "GES"],
    "exp1_12_uneq_lingam": ["DirectLiNGAM", "GOLEM-NV", "NOTEARS", "DAG-GNN", "PC", "GES"],
    "exp1_30_gauss": ["GOLEM-EV", "NOTEARS", "DAG-GNN", "DirectLiNGAM", "PC", "GES"],
    "exp1_30_lingam": ["DirectLiNGAM", "GOLEM-EV", "NOTEARS", "DAG-GNN", "PC", "GES"],
    "exp2_quad": ["DAG-GNN", "NOTEARS-MLP", "GraN-DAG", "PC", "GES"],
    "exp3_gp": ["NOTEARS-MLP", "GraN-DAG", "DAG-GNN", "PC", "GES"],
    "exp4_sachs": ["DAG-GNN", "NOTEARS-MLP", "GraN-DAG", "PC", "GES"],
}


def load_map(d: Path, prefix: str) -> dict:
    out = {}
    if not d.exists():
        return out
    for fp in sorted(d.glob(f"{prefix}_seed*.json")):
        r = json.loads(fp.read_text(encoding="utf-8"))
        out[int(r["seed"])] = r
    return out


def main():
    seeds = list(range(50))
    all_rows = []
    md = ["# Master 50-Seed Benchmark Summary (All 9 Benchmarks, All 5 Paradigms)", ""]

    for exp in EXPS:
        iclr_dir = REPO / "experiments" / ("iclr2020_exp3_gp_250up" if exp == "exp3_gp" else f"iclr2020_50seed_results/{exp}") / "runs"
        corl_dir = REPO / "experiments" / "corl_vs_iclr2020" / exp / "runs"
        gc_dir = REPO / "experiments" / "gcastle_baselines" / exp / "runs"
        p30_dir = REPO / "experiments" / "marlcd_30node_pilot" / exp / "runs"

        if exp == "exp2_quad":
            m_tag, r_tag, c_tag = "MARL-CD_QR", "RL-BIC2_QR", "CORL-2_QR"
        elif exp == "exp3_gp":
            m_tag, r_tag, c_tag = "MARL-CD_GPR_BIC2", "RL-BIC2_GPR", "CORL-2_GPR_BIC2"
        elif exp == "exp4_sachs":
            m_tag, r_tag, c_tag = "MARL-CD_Sachs_BIC2", "RL-BIC2_Sachs", "CORL-2_Sachs_BIC2"
        else:
            m_tag, r_tag, c_tag = "MARL-CD_BIC2", "RL-BIC2", "CORL-2_BIC2"

        methods = {}
        if exp in ("exp1_30_gauss", "exp1_30_lingam"):
            methods["MARL-CD (OrdElite)"] = load_map(p30_dir, "MARL-CD_T60_U250_OrdElite")
            methods["MARL-CD (T30,U180)"] = load_map(iclr_dir, m_tag)
            ref_key = "MARL-CD (OrdElite)"
        else:
            methods["MARL-CD"] = load_map(iclr_dir, m_tag)
            ref_key = "MARL-CD"
        methods["CORL-2"] = load_map(corl_dir, c_tag)
        methods["RL-BIC2"] = load_map(iclr_dir, r_tag)
        for m in NONRL[exp]:
            methods[m] = load_map(gc_dir, m)

        md.append(f"## {exp}")
        md.append("")
        md.append(f"| Method | N | SHD (mean ± std) | Med | SHD=0 | FDR | TPR | Time (s) | {ref_key} W/T/L | Wilcoxon p |")
        md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        ref_map = methods[ref_key]
        for mname, rmap in methods.items():
            used = [rmap[s] for s in seeds if s in rmap]
            shds = np.array([r["pruned"]["shd"] for r in used], dtype=float)
            fdrs = np.array([r["pruned"]["fdr"] for r in used], dtype=float)
            tprs = np.array([r["pruned"]["tpr"] for r in used], dtype=float)
            times = np.array([r.get("elapsed_sec", 0.0) for r in used], dtype=float)
            zcnt = int(np.sum(shds == 0))

            wtl, pstr = "—", "—"
            if mname != ref_key:
                common = [s for s in seeds if s in ref_map and s in rmap]
                a = np.array([ref_map[s]["pruned"]["shd"] for s in common], dtype=float)
                b = np.array([rmap[s]["pruned"]["shd"] for s in common], dtype=float)
                w, t, l = int(np.sum(a < b)), int(np.sum(a == b)), int(np.sum(a > b))
                wtl = f"{w}/{t}/{l}"
                if np.all(a == b):
                    pstr = "1.000"
                else:
                    _, pv = wilcoxon(a, b, alternative="two-sided")
                    pstr = f"{pv:.2e}"

            row = {
                "Benchmark": exp,
                "Method": mname,
                "N": len(used),
                "SHD_mean": round(float(np.mean(shds)), 2),
                "SHD_std": round(float(np.std(shds, ddof=1)), 2),
                "SHD_med": round(float(np.median(shds)), 1),
                "SHD_zero": zcnt,
                "FDR_mean": round(float(np.mean(fdrs)), 3),
                "FDR_std": round(float(np.std(fdrs, ddof=1)), 3),
                "TPR_mean": round(float(np.mean(tprs)), 3),
                "TPR_std": round(float(np.std(tprs, ddof=1)), 3),
                "Time_s": round(float(np.mean(times)), 1),
                "WTL": wtl,
                "Wilcoxon_p": pstr,
            }
            all_rows.append(row)
            md.append(
                f"| {mname} | {len(used)} "
                f"| {row['SHD_mean']:.2f} ± {row['SHD_std']:.2f} | {row['SHD_med']:.1f} | {zcnt}/{len(used)} "
                f"| {row['FDR_mean']:.3f} ± {row['FDR_std']:.3f} | {row['TPR_mean']:.3f} ± {row['TPR_std']:.3f} "
                f"| {row['Time_s']:.1f} | {wtl} | {pstr} |"
            )
        md.append("")

    out_dir = REPO / "experiments" / "gcastle_baselines"
    with open(out_dir / "MASTER_SUMMARY_ALL9.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    (out_dir / "MASTER_SUMMARY_ALL9.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {len(all_rows)} rows to {out_dir / 'MASTER_SUMMARY_ALL9.md'}")


if __name__ == "__main__":
    main()
