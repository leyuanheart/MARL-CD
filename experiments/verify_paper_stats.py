# -*- coding: utf-8 -*-
"""
Recompute and verify paper summary statistics directly from results/per_seed_metrics.json.
Runs in ~1 second with zero heavy raw JSON dependencies.
"""

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE.parent / "results" / "per_seed_metrics.json"


def summarize(vals):
    arr = np.asarray(vals, dtype=float)
    dd = 1 if len(arr) > 1 else 0
    return float(arr.mean()), float(arr.std(ddof=dd)), float(np.median(arr)), int((arr == 0).sum())


def paired_report(a_map: dict, b_map: dict):
    common = sorted(set(a_map.keys()) & set(b_map.keys()), key=int)
    a = np.array([a_map[s]["shd"] for s in common], dtype=float)
    b = np.array([b_map[s]["shd"] for s in common], dtype=float)
    w, t, l = int((a < b).sum()), int((a == b).sum()), int((a > b).sum())
    n_eff = w + l
    if n_eff == 0:
        p_auto, p_ex = 1.0, 1.0
    else:
        p_auto = float(wilcoxon(a, b, alternative="two-sided", method="auto").pvalue)
        p_ex = (
            float(wilcoxon(a, b, alternative="two-sided", zero_method="wilcox", method="exact").pvalue)
            if n_eff <= 25
            else p_auto
        )
    diff = a - b
    mean_d = float(diff.mean())
    sd_d = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
    if sd_d > 0 and len(diff) > 1:
        lo, hi = stats.t.interval(0.95, df=len(diff) - 1, loc=mean_d, scale=sd_d / math.sqrt(len(diff)))
    else:
        lo, hi = mean_d, mean_d
    return len(common), w, t, l, mean_d, lo, hi, p_auto, p_ex


def main():
    db = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    print("=== MARL-CD Paper Metrics Verification (ddof=1, two-sided Wilcoxon) ===")

    print("\n[Main Benchmarks: Flagship MARL-CD vs CORL-2]")
    flagship = [
        ("exp1_12_eq_gauss", "MARL-CD_BIC2", "CORL-2_BIC2"),
        ("exp1_12_eq_lingam", "MARL-CD_BIC2", "CORL-2_BIC2"),
        ("exp1_12_uneq_gauss", "MARL-CD_BIC2", "CORL-2_BIC2"),
        ("exp1_12_uneq_lingam", "MARL-CD_BIC2", "CORL-2_BIC2"),
        ("exp1_30_gauss", "MARL-CD_T60_U250_OrdElite", "CORL-2_BIC2"),
        ("exp1_30_lingam", "MARL-CD_T60_U250_OrdElite", "CORL-2_BIC2"),
        ("exp2_quad", "MARL-CD_QR", "CORL-2_QR"),
        ("exp3_gp", "MARL-CD_GPR_BIC2_250up", "CORL-2_GPR_BIC2"),
        ("exp4_sachs", "MARL-CD_Sachs_BIC2", "CORL-2_Sachs_BIC2"),
    ]
    for exp, mtag, ctag in flagship:
        bd = db["benchmarks"][exp]
        n, w, t, l, md, lo, hi, pa, pe = paired_report(bd[mtag], bd[ctag])
        mm, ms, _, mz = summarize([v["shd"] for v in bd[mtag].values()])
        cm, cs, _, cz = summarize([v["shd"] for v in bd[ctag].values()])
        print(
            f"  {exp:20s} (N={n}): MARL {mm:.2f}±{ms:.2f} (z={mz}) | CORL {cm:.2f}±{cs:.2f} (z={cz}) | "
            f"diff={md:+.2f} [{lo:+.2f},{hi:+.2f}] | W/T/L={w}/{t}/{l} | p={pa:.3g} (exact={pe:.3g})"
        )

    print("\n[ALIAS Matched-Budget: det vs best]")
    for bkey, bd in db["alias_7bench"].items():
        marl = bd["MARL-CD"]
        for mode in ("det", "best"):
            ak = f"ALIAS_matched_{mode}"
            n, w, t, l, md, lo, hi, pa, pe = paired_report(marl, bd[ak])
            am, asd, _, az = summarize([v["shd"] for v in bd[ak].values()])
            print(
                f"  {bkey:24s} [{mode:4s}] (N={n}): SHD {am:.2f}±{asd:.2f} (z={az}) | "
                f"W/T/L={w}/{t}/{l} | p={pa:.3g} (exact={pe:.3g})"
            )

    print("\n[12-Node Ablations]")
    ab = db["ablations_12"]
    full = ab["Full_MARL-CD"]
    for tag, rmap in ab.items():
        m, sd, med, z = summarize([v["shd"] for v in rmap.values()])
        if tag == "Full_MARL-CD":
            print(f"  {tag:24s} (N={len(rmap)}): {m:.2f}±{sd:.2f} med={med:.1f} z={z}")
        else:
            n, w, t, l, md, _, _, pa, pe = paired_report(full, rmap)
            print(f"  {tag:24s} (N={n}): {m:.2f}±{sd:.2f} med={med:.1f} z={z} | W/T/L={w}/{t}/{l} | p={pa:.3g}")

    if "ordelite_30_gauss" in db and "MARL-CD_T60_U250" in db["ordelite_30_gauss"]:
        print("\n[30-Node Gaussian OrdElite Isolation]")
        oe = db["ordelite_30_gauss"]["MARL-CD_T60_U250_OrdElite"]
        no = db["ordelite_30_gauss"]["MARL-CD_T60_U250"]
        n, w, t, l, md, lo, hi, pa, pe = paired_report(oe, no)
        om, osd, omed, oz = summarize([v["shd"] for v in oe.values()])
        nm, nsd, nmed, nz = summarize([v["shd"] for v in no.values()])
        print(f"  T60_U250_noOE (N={len(no)}): {nm:.2f}±{nsd:.2f} med={nmed:.1f} z={nz}")
        print(f"  T60_U250_OrdE (N={len(oe)}): {om:.2f}±{osd:.2f} med={omed:.1f} z={oz} | diff={md:+.2f} [{lo:+.2f},{hi:+.2f}] | W/T/L={w}/{t}/{l} | p={pa:.3g}")

    print("\n[Search Controls: MARL-CD vs Greedy_HC_Matched]")
    for bkey, sd_map in db["search_controls_12"].items():
        if "Greedy_HC_Matched" in sd_map:
            n, w, t, l, md, lo, hi, pa, pe = paired_report(sd_map["MARL-CD"], sd_map["Greedy_HC_Matched"])
            mm, ms, _, mz = summarize([v["shd"] for v in sd_map["MARL-CD"].values()])
            gm, gs, _, gz = summarize([v["shd"] for v in sd_map["Greedy_HC_Matched"].values()])
            print(f"  {bkey:24s} (N={n}): MARL {mm:.2f}±{ms:.2f} (z={mz}) | HC {gm:.2f}±{gs:.2f} (z={gz}) | W/T/L={w}/{t}/{l} | p={pa:.3g}")


if __name__ == "__main__":
    main()
