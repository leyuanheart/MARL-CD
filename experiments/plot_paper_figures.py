# coding=utf-8
"""
Generate publication-grade vector PDF figures (Figures 1-6) for the MARL-CD manuscript.
Reads exact 50-seed JSON results across all paradigms:
  - MARL-CD (base, OrdElite on 30-node, 250up on exp3_gp, ablation variants)
  - CORL-2
  - RL-BIC2 / RL-BIC
  - Non-RL gCastle / causal-learn baselines (GOLEM, NOTEARS, NOTEARS-MLP,
    DAG-GNN, GraN-DAG, DirectLiNGAM, PC, GES)

Outputs crisp TrueType-embedded vector PDFs directly into manuscript/figures/.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = REPO_ROOT / "experiments"
FIG_DIR = REPO_ROOT / "manuscript" / "figures"

# Global publication styling
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "axes.linewidth": 0.85,
    "grid.linewidth": 0.65,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Colorblind-safe paradigm palette
COLORS = {
    "MARL-CD": "#00897B",          # Deep Emerald Teal (Flagship)
    "MARL-CD (OrdElite)": "#00695C",
    "MARL-CD (250up)": "#00695C",
    "MARL-CD (base)": "#4DB6AC",
    "MARL-CD (90up)": "#4DB6AC",
    "Full MARL-CD": "#00796B",
    "CORL-2": "#2B6CB0",           # Royal Blue
    "RL-BIC2": "#D95F02",          # Burnt Orange
    "RL-BIC": "#D95F02",
    "GOLEM-EV": "#6B5B95",         # Muted Purple (Continuous Opt)
    "GOLEM-NV": "#6B5B95",
    "NOTEARS": "#807DBA",
    "NOTEARS-MLP": "#6B5B95",
    "GraN-DAG": "#8C6BB1",
    "DAG-GNN": "#9E9AC8",
    "DirectLiNGAM": "#C99700",     # Warm Gold (Functional)
    "PC": "#7F8C8D",               # Cool Gray (Constraint/Greedy)
    "GES": "#95A5A6",
    "GES*": "#95A5A6",
    # Ablation variants
    "w/o 1-Step Rev.": "#2B6CB0",
    "w/o Elite & GMM": "#6B5B95",
    "w/o Local Score": "#C99700",
    "w/o DAG Coord.": "#D95F02",
}


def load_shds(runs_dir: Path, tag: str, seeds=range(50)) -> np.ndarray:
    vals = []
    for s in seeds:
        p = runs_dir / f"{tag}_seed{s:03d}.json"
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            rec = json.load(f)
        if rec.get("status", "ok") != "ok":
            continue
        pr = rec.get("pruned")
        if pr is not None and "shd" in pr and np.isfinite(pr["shd"]):
            vals.append(float(pr["shd"]))
    return np.asarray(vals, dtype=np.float64)


def load_evals_mean(runs_dir: Path, tag: str, seeds=range(50)) -> float:
    vals = []
    for s in seeds:
        p = runs_dir / f"{tag}_seed{s:03d}.json"
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            rec = json.load(f)
        v = rec.get("unique_graphs", rec.get("unique_orders"))
        if v is not None:
            vals.append(float(v))
    return float(np.mean(vals)) if vals else 0.0


def load_conv_curves(
    runs_dir: Path,
    tag: str,
    seeds=range(50),
    n_grid: int = 45,
    log_grid: bool = True,
    y_key: str = "shd",
    append_final_pruned: bool = True,
):
    curves = []
    for s in seeds:
        p = runs_dir / f"{tag}_seed{s:03d}.json"
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            rec = json.load(f)
        hist = [h for h in rec.get("history", []) if y_key in h and "unique_graphs" in h and h["unique_graphs"] > 0]
        if len(hist) >= 2:
            xs = np.array([h["unique_graphs"] for h in hist], dtype=np.float64)
            ys = np.array([h[y_key] for h in hist], dtype=np.float64)
            order = np.argsort(xs)
            xs, ys = xs[order], ys[order]
            # For anytime pruned-SHD plots, ensure final point matches exact final pruned SHD
            if append_final_pruned and y_key == "shd" and rec.get("unique_graphs"):
                fin_x = float(rec["unique_graphs"])
                fin_y = float(rec["pruned"]["shd"])
                if fin_x > xs[-1]:
                    xs = np.append(xs, fin_x)
                    ys = np.append(ys, fin_y)
                else:
                    ys[-1] = fin_y
            curves.append((xs, ys))
    if not curves:
        return None
    # Use median start/end across seeds so one outlier seed does not truncate all 50 trajectories;
    # np.interp naturally holds each seed's final converged anytime SHD beyond its completion point.
    min_x = float(np.median([c[0][0] for c in curves]))
    max_x = float(np.median([c[0][-1] for c in curves]))
    if max_x <= min_x:
        return None
    if log_grid:
        grid_x = np.geomspace(min_x, max_x, n_grid)
    else:
        grid_x = np.linspace(min_x, max_x, n_grid)
    mat = np.stack([np.interp(grid_x, cx, cy) for cx, cy in curves], axis=0)
    mean_y = np.mean(mat, axis=0)
    se_y = np.std(mat, axis=0, ddof=1) / np.sqrt(len(curves))
    return grid_x, mean_y, se_y, len(curves)


def _format_k(x, _pos):
    if x >= 1_000_000:
        return f"{x/1_000_000:g}M"
    if x >= 1_000:
        return f"{x/1_000:g}k"
    return f"{x:g}"


def plot_multiparadigm_boxplot(
    items: list,
    title: str,
    save_path: Path,
    rl_split_idx: int = None,
    figsize=(5.6, 3.55),
    ylim_bottom: float = None,
    ylim_top: float = None,
):
    """
    items: list of (display_label, shd_array)
    rl_split_idx: number of RL methods on the left before subtle vertical separator.
    """
    labels = [it[0] for it in items]
    data = [it[1] for it in items]
    n = len(items)

    fig, ax = plt.subplots(figsize=figsize)
    positions = np.arange(1, n + 1, dtype=float)
    if rl_split_idx is not None and 0 < rl_split_idx < n:
        positions[rl_split_idx:] += 0.35

    bp = ax.boxplot(
        data,
        positions=positions,
        widths=0.56,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="#1A202C", markersize=3.8, markeredgewidth=0.9),
        medianprops=dict(color="#1A202C", linewidth=1.3),
        whiskerprops=dict(color="#4A5568", linewidth=0.9),
        capprops=dict(color="#4A5568", linewidth=0.9),
        flierprops=dict(marker="o", markersize=2.6, markerfacecolor="#718096", markeredgecolor="none", alpha=0.45),
    )

    for idx, (patch, lbl) in enumerate(zip(bp["boxes"], labels)):
        col = COLORS.get(lbl, "#718096")
        is_flagship = lbl in ("MARL-CD", "MARL-CD (OrdElite)", "MARL-CD (250up)", "Full MARL-CD")
        patch.set_facecolor(col)
        patch.set_alpha(0.78 if is_flagship else 0.52)
        patch.set_edgecolor("#004D40" if is_flagship else "#2D3748")
        patch.set_linewidth(1.25 if is_flagship else 0.85)

    if rl_split_idx is not None and 0 < rl_split_idx < n:
        sep_x = 0.5 * (positions[rl_split_idx - 1] + positions[rl_split_idx])
        ax.axvline(sep_x, color="#CBD5E0", linestyle=":", linewidth=1.0, zorder=0)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    # Bold flagship x-tick label
    for tick_lbl, lbl in zip(ax.get_xticklabels(), labels):
        if lbl in ("MARL-CD", "MARL-CD (OrdElite)", "MARL-CD (250up)", "Full MARL-CD"):
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color("#004D40")

    ax.set_title(title, pad=7)
    ax.set_ylabel("Pruned SHD (Lower is Better)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35, color="#A0AEC0")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ymin, ymax = ax.get_ylim()
    y_lo = ylim_bottom if ylim_bottom is not None else (min(-0.4, ymin) if ymin >= 0 else ymin)
    y_hi = ylim_top if ylim_top is not None else ymax * 1.06
    ax.set_ylim(bottom=y_lo, top=y_hi)

    fig.tight_layout(pad=0.6)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_convergence(
    curves: list,
    hlines: list,
    title: str,
    save_path: Path,
    log_x: bool = True,
    figsize=(5.6, 3.55),
    legend_loc: str = "upper right",
    ylabel: str = "Pruned SHD (Mean ± SE)",
):
    """
    curves: list of (label, grid_x, mean_y, se_y, color, linestyle)
    hlines: list of (label, y_val, color, linestyle)
    """
    fig, ax = plt.subplots(figsize=figsize)

    for label, gx, my, se, col, ls in curves:
        lw = 2.2 if ("MARL" in label or "Full" in label) else 1.75
        ax.plot(gx, my, color=col, linestyle=ls, linewidth=lw, label=label, zorder=4)
        ax.fill_between(gx, np.maximum(my - se, 0.0), my + se, color=col, alpha=0.16, linewidth=0, zorder=3)

    for label, yv, col, ls in hlines:
        ax.axhline(yv, color=col, linestyle=ls, linewidth=1.35, label=label, zorder=2)

    if log_x:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(_format_k))
    else:
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(_format_k))

    ax.set_title(title, pad=7)
    ax.set_xlabel("Unique DAGs Evaluated" + (" (Log Scale)" if log_x else ""))
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.35, color="#A0AEC0")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ymin, ymax = ax.get_ylim()
    ax.set_ylim(bottom=max(0.0, ymin) if ymin >= 0 else 0.0, top=ymax * 1.06)
    ax.legend(loc=legend_loc, frameon=True, framealpha=0.92, edgecolor="#E2E8F0")

    fig.tight_layout(pad=0.6)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def load_times(runs_dir: Path, tag: str, seeds=range(50)) -> np.ndarray:
    vals = []
    for s in seeds:
        p = runs_dir / f"{tag}_seed{s:03d}.json"
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            rec = json.load(f)
        if rec.get("status", "ok") == "ok" and "elapsed_sec" in rec:
            vals.append(float(rec["elapsed_sec"]))
    return np.asarray(vals, dtype=np.float64)


def plot_sachs_pareto(points: list, title: str, save_path: Path, figsize=(5.6, 3.55)):
    """
    points: list of (label, shd_arr, time_arr, offset_xy)
    """
    fig, ax = plt.subplots(figsize=figsize)
    for lbl, shds, times, (dx, dy) in points:
        col = COLORS.get(lbl, "#718096")
        mx = float(np.mean(times))
        my = float(np.mean(shds))
        sy = float(np.std(shds, ddof=1) / np.sqrt(len(shds))) if len(shds) > 1 else 0.0
        is_flag = (lbl == "MARL-CD")
        ax.errorbar(
            mx, my, yerr=sy,
            fmt="D" if is_flag else "o",
            color=col,
            ecolor=col,
            markersize=7.5 if is_flag else 5.8,
            markeredgecolor="#004D40" if is_flag else "#1A202C",
            markeredgewidth=1.2 if is_flag else 0.8,
            capsize=2.5,
            elinewidth=1.1,
            zorder=6 if is_flag else 4,
        )
        ax.annotate(
            f"{lbl}\n({my:.2f})",
            xy=(mx, my),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold" if is_flag else "normal",
            color="#004D40" if is_flag else "#2D3748",
            ha="left" if dx >= 0 else "right",
            va="center",
        )

    ax.set_xscale("log")
    ax.set_title(title, pad=7)
    ax.set_xlabel("Mean Runtime per Seed in Seconds (Log Scale)")
    ax.set_ylabel("Pruned SHD (Mean ± SE)")
    ax.set_ylim(11.3, 17.7)
    ax.set_xlim(0.015, 3200)
    ax.grid(True, linestyle="--", alpha=0.35, color="#A0AEC0")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.6)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def generate_all_figures():
    r50 = EXP_DIR / "iclr2020_50seed_results"
    corl = EXP_DIR / "corl_vs_iclr2020"
    gcast = EXP_DIR / "gcastle_baselines"
    p30 = EXP_DIR / "marlcd_30node_pilot"
    gp250 = EXP_DIR / "iclr2020_exp3_gp_250up"

    # ---------------- Figure 1: 12-Node Linear SEMs (all 4 benchmarks) ----------------
    for exp_key, title_short, golem_tag, fname in [
        ("exp1_12_eq_gauss", "12-Node Eq-Gauss (50 Seeds)", "GOLEM-EV", "exp1_12_eq_gauss_boxplot.pdf"),
        ("exp1_12_eq_lingam", "12-Node Eq-LiNGAM (50 Seeds)", "GOLEM-EV", "exp1_12_eq_lingam_boxplot.pdf"),
        ("exp1_12_uneq_gauss", "12-Node Uneq-Gauss (50 Seeds)", "GOLEM-NV", "exp1_12_uneq_gauss_boxplot.pdf"),
        ("exp1_12_uneq_lingam", "12-Node Uneq-LiNGAM (50 Seeds)", "GOLEM-NV", "exp1_12_uneq_lingam_boxplot.pdf"),
    ]:
        items = [
            ("MARL-CD", load_shds(r50 / exp_key / "runs", "MARL-CD_BIC2")),
            ("CORL-2", load_shds(corl / exp_key / "runs", "CORL-2_BIC2")),
            ("RL-BIC2", load_shds(r50 / exp_key / "runs", "RL-BIC2")),
            (golem_tag, load_shds(gcast / exp_key / "runs", golem_tag)),
            ("DAG-GNN", load_shds(gcast / exp_key / "runs", "DAG-GNN")),
            ("NOTEARS", load_shds(gcast / exp_key / "runs", "NOTEARS")),
            ("DirectLiNGAM", load_shds(gcast / exp_key / "runs", "DirectLiNGAM")),
            ("PC", load_shds(gcast / exp_key / "runs", "PC")),
            ("GES", load_shds(gcast / exp_key / "runs", "GES")),
        ]
        plot_multiparadigm_boxplot(items, title_short, FIG_DIR / fname, rl_split_idx=3)

    # ---------------- Figure 2: 30-Node Sparse Linear SEMs (1x2 boxplots) ----------------
    for exp_key, title_short, bp_name in [
        ("exp1_30_gauss", "30-Node Sparse Gaussian", "exp1_30_gauss_boxplot.pdf"),
        ("exp1_30_lingam", "30-Node Sparse LiNGAM", "exp1_30_lingam_boxplot.pdf"),
    ]:
        ord_shd = load_shds(p30 / exp_key / "runs", "MARL-CD_T60_U250_OrdElite")
        corl_shd = load_shds(corl / exp_key / "runs", "CORL-2_BIC2")
        golem_shd = load_shds(gcast / exp_key / "runs", "GOLEM-EV")
        notears_shd = load_shds(gcast / exp_key / "runs", "NOTEARS")
        items = [
            ("MARL-CD (OrdElite)", ord_shd),
            ("MARL-CD (base)", load_shds(r50 / exp_key / "runs", "MARL-CD_BIC2")),
            ("CORL-2", corl_shd),
            ("RL-BIC2", load_shds(r50 / exp_key / "runs", "RL-BIC2")),
            ("GOLEM-EV", golem_shd),
            ("NOTEARS", notears_shd),
            ("DAG-GNN", load_shds(gcast / exp_key / "runs", "DAG-GNN")),
            ("DirectLiNGAM", load_shds(gcast / exp_key / "runs", "DirectLiNGAM")),
            ("PC", load_shds(gcast / exp_key / "runs", "PC")),
            ("GES*", load_shds(gcast / exp_key / "runs", "GES")),
        ]
        plot_multiparadigm_boxplot(items, f"{title_short} (50 Seeds)", FIG_DIR / bp_name, rl_split_idx=4)

    # ---------------- Figure 3: Nonlinear SEMs (1x2: Quadratic QR + Dense GP) ----------------
    corl_qr = load_shds(corl / "exp2_quad/runs", "CORL-2_QR")
    nmlp_qr = load_shds(gcast / "exp2_quad/runs", "NOTEARS-MLP")
    items_qr = [
        ("MARL-CD", load_shds(r50 / "exp2_quad/runs", "MARL-CD_QR")),
        ("CORL-2", corl_qr),
        ("RL-BIC2", load_shds(r50 / "exp2_quad/runs", "RL-BIC2_QR")),
        ("NOTEARS-MLP", nmlp_qr),
        ("GraN-DAG", load_shds(gcast / "exp2_quad/runs", "GraN-DAG")),
        ("DAG-GNN", load_shds(gcast / "exp2_quad/runs", "DAG-GNN")),
        ("GES", load_shds(gcast / "exp2_quad/runs", "GES")),
        ("PC", load_shds(gcast / "exp2_quad/runs", "PC")),
    ]
    plot_multiparadigm_boxplot(items_qr, "10-Node Nonlinear Quadratic (50 Seeds)", FIG_DIR / "exp2_quad_boxplot.pdf", rl_split_idx=3)

    corl_gp = load_shds(corl / "exp3_gp/runs", "CORL-2_GPR_BIC2")
    nmlp_gp = load_shds(gcast / "exp3_gp/runs", "NOTEARS-MLP")
    items_gp = [
        ("MARL-CD (250up)", load_shds(gp250 / "runs", "MARL-CD_GPR_BIC2")),
        ("MARL-CD (90up)", load_shds(r50 / "exp3_gp/runs", "MARL-CD_GPR_BIC2")),
        ("CORL-2", corl_gp),
        ("RL-BIC2", load_shds(gp250 / "runs", "RL-BIC2_GPR")),
        ("NOTEARS-MLP", nmlp_gp),
        ("GraN-DAG", load_shds(gcast / "exp3_gp/runs", "GraN-DAG")),
        ("DAG-GNN", load_shds(gcast / "exp3_gp/runs", "DAG-GNN")),
        ("GES", load_shds(gcast / "exp3_gp/runs", "GES")),
        ("PC", load_shds(gcast / "exp3_gp/runs", "PC")),
    ]
    plot_multiparadigm_boxplot(
        items_gp, "10-Node 40-Edge GP: Final SHD (50 Seeds)", FIG_DIR / "exp3_gp_boxplot.pdf",
        rl_split_idx=4, ylim_bottom=10.0, ylim_top=44.0,
    )

    # ---------------- Figure 5: Real-World Sachs Network (GPR) ----------------
    marl_sa = load_shds(r50 / "exp4_sachs/runs", "MARL-CD_Sachs_BIC2")
    corl_sa = load_shds(corl / "exp4_sachs/runs", "CORL-2_Sachs_BIC2")
    rl_sa = load_shds(r50 / "exp4_sachs/runs", "RL-BIC2_Sachs")
    dag_sa = load_shds(gcast / "exp4_sachs/runs", "DAG-GNN")
    nmlp_sa = load_shds(gcast / "exp4_sachs/runs", "NOTEARS-MLP")
    gran_sa = load_shds(gcast / "exp4_sachs/runs", "GraN-DAG")
    ges_sa = load_shds(gcast / "exp4_sachs/runs", "GES")
    pc_sa = load_shds(gcast / "exp4_sachs/runs", "PC")
    items_sa = [
        ("MARL-CD", marl_sa),
        ("CORL-2", corl_sa),
        ("RL-BIC2", rl_sa),
        ("DAG-GNN", dag_sa),
        ("NOTEARS-MLP", nmlp_sa),
        ("GraN-DAG", gran_sa),
        ("GES", ges_sa),
        ("PC", pc_sa),
    ]
    plot_multiparadigm_boxplot(
        items_sa, "Sachs Protein Network (50 Seeds)", FIG_DIR / "exp4_sachs_boxplot.pdf",
        rl_split_idx=3, ylim_bottom=9.8, ylim_top=18.0,
    )

    sachs_pareto_pts = [
        ("MARL-CD", marl_sa, load_times(r50 / "exp4_sachs/runs", "MARL-CD_Sachs_BIC2"), (-9, -12)),
        ("CORL-2", corl_sa, load_times(corl / "exp4_sachs/runs", "CORL-2_Sachs_BIC2"), (9, -8)),
        ("RL-BIC2", rl_sa, load_times(r50 / "exp4_sachs/runs", "RL-BIC2_Sachs"), (-9, 10)),
        ("DAG-GNN", dag_sa, load_times(gcast / "exp4_sachs/runs", "DAG-GNN"), (9, 2)),
        ("NOTEARS-MLP", nmlp_sa, load_times(gcast / "exp4_sachs/runs", "NOTEARS-MLP"), (-9, 4)),
        ("GraN-DAG", gran_sa, load_times(gcast / "exp4_sachs/runs", "GraN-DAG"), (-9, -2)),
        ("GES", ges_sa, load_times(gcast / "exp4_sachs/runs", "GES"), (9, -12)),
        ("PC", pc_sa, load_times(gcast / "exp4_sachs/runs", "PC"), (9, 12)),
    ]
    plot_sachs_pareto(
        sachs_pareto_pts,
        "Sachs Network: Accuracy vs. Runtime",
        FIG_DIR / "exp4_sachs_pareto.pdf",
    )

    # ---------------- Figure 6: 12-Node Ablation Study ----------------
    abl_dir = r50 / "ablation_12/runs"
    abl_specs = [
        ("Full MARL-CD", "Full_MARL-CD", "-"),
        ("w/o 1-Step Rev.", "wo_1Step_Reversal", "--"),
        ("w/o Elite & GMM", "wo_Elite_GMM", "-."),
        ("w/o Local Score", "wo_Local_Score", ":"),
        ("w/o DAG Coord.", "wo_DAG_Coord", "-"),
    ]
    items_abl = [(lbl, load_shds(abl_dir, tag)) for lbl, tag, _ in abl_specs]
    plot_multiparadigm_boxplot(items_abl, "12-Node Ablation Study (50 Seeds)", FIG_DIR / "ablation_12_boxplot.pdf", rl_split_idx=None)

    abl_curves = []
    for lbl, tag, ls in abl_specs:
        c = load_conv_curves(abl_dir, tag, log_grid=False)
        if c is not None:
            abl_curves.append((lbl, *c[:3], COLORS[lbl], ls))
    plot_convergence(
        curves=abl_curves,
        hlines=[],
        title="12-Node Ablation: Mean SHD Convergence",
        save_path=FIG_DIR / "ablation_12_conv.pdf",
        log_x=False,
        legend_loc="lower left",
    )

    pdfs = sorted(FIG_DIR.glob("*.pdf"))
    print(f"Generated {len(pdfs)} publication-grade vector PDF figures in {FIG_DIR}:")
    for p in pdfs:
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    generate_all_figures()
