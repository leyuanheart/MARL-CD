# -*- coding: utf-8 -*-
"""
ICLR 2020 50 种子实验结果汇总、显著性检验（Wilcoxon 符号秩检验）与自动出图工具。

功能：
1. 读取任意实验目录 {exp_dir}/runs/*.json，自动计算各方法的：
   - SHD / FDR / TPR / NNZ / Correct Edges（均值 ± 标准差 + 中位数）
   - 唯一评估图数、墙钟耗时、最优 BIC 得分
   - MARL-CD 与对应 RL-BIC 基线在相同 50 个种子上的配对 Wilcoxon 检验 p 值与胜率（Win/Tie/Loss）
2. 自动输出：
   - {exp_dir}/summary.csv
   - {exp_dir}/summary.md（Markdown 格式汇报表格，可直接粘贴进论文或展示给导师）
   - {exp_dir}/shd_boxplot.png（50 种子 SHD 分布箱线图 + 散点）
   - {exp_dir}/convergence_mean.png（平均 SHD 随唯一评估图数收敛曲线）
"""

import argparse
import glob
import json
import os
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def summarize_experiment_dir(exp_dir: str, title: str = None) -> pd.DataFrame:
    runs_dir = os.path.join(exp_dir, 'runs')
    files = sorted(glob.glob(os.path.join(runs_dir, '*.json')))
    if not files:
        print(f"[汇总跳过] {runs_dir} 暂无结果文件。")
        return pd.DataFrame()

    by_tag = defaultdict(list)
    for fp in files:
        try:
            with open(fp, 'r', encoding='utf-8') as f:
                rec = json.load(f)
            if rec.get('status') == 'ok':
                by_tag[rec['tag']].append(rec)
        except Exception:
            continue

    rows = []
    for tag, recs in sorted(by_tag.items()):
        recs.sort(key=lambda r: r['seed'])
        shds = np.array([r['pruned']['shd'] for r in recs], dtype=np.float64)
        fdrs = np.array([r['pruned']['fdr'] for r in recs], dtype=np.float64)
        tprs = np.array([r['pruned']['tpr'] for r in recs], dtype=np.float64)
        nnzs = np.array([r['pruned']['nnz'] for r in recs], dtype=np.float64)
        corr_e = np.array([r.get('correct_edges', 0) for r in recs], dtype=np.float64)
        uqs = np.array([r['unique_graphs'] for r in recs], dtype=np.float64)
        tms = np.array([r['elapsed_sec'] for r in recs], dtype=np.float64)
        scs = np.array([r['best_score'] for r in recs], dtype=np.float64)

        rows.append({
            'Method': tag,
            'N_Seeds': len(recs),
            'SHD_mean': float(np.mean(shds)),
            'SHD_std': float(np.std(shds)),
            'SHD_median': float(np.median(shds)),
            'FDR_mean': float(np.mean(fdrs)),
            'FDR_std': float(np.std(fdrs)),
            'TPR_mean': float(np.mean(tprs)),
            'TPR_std': float(np.std(tprs)),
            'NNZ_mean': float(np.mean(nnzs)),
            'Correct_Edges_mean': float(np.mean(corr_e)),
            'Best_Score_mean': float(np.mean(scs)),
            'Unique_Graphs_mean': float(np.mean(uqs)),
            'Time_sec_mean': float(np.mean(tms)),
        })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(exp_dir, 'summary.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')

    # 计算配对显著性检验（配对所有 MARL-CD 与对应 RL-BIC，或消融变体与 Full_MARL-CD）
    pair_lines = []
    pairs_to_test = [
        ('MARL-CD_BIC2', 'RL-BIC2'),
        ('MARL-CD_BIC', 'RL-BIC'),
        ('MARL-CD_QR', 'RL-BIC2_QR'),
        ('MARL-CD_GPR_BIC', 'RL-BIC_GPR'),
        ('MARL-CD_GPR_BIC2', 'RL-BIC2_GPR'),
        ('MARL-CD_Sachs_BIC', 'RL-BIC_Sachs'),
        ('MARL-CD_Sachs_BIC2', 'RL-BIC2_Sachs'),
        ('Full_MARL-CD', 'wo_DAG_Coord'),
        ('Full_MARL-CD', 'wo_1Step_Reversal'),
        ('Full_MARL-CD', 'wo_Elite_GMM'),
        ('Full_MARL-CD', 'wo_Local_Score'),
    ]
    for m_a, m_b in pairs_to_test:
        if m_a in by_tag and m_b in by_tag:
            map_a = {r['seed']: r['pruned']['shd'] for r in by_tag[m_a]}
            map_b = {r['seed']: r['pruned']['shd'] for r in by_tag[m_b]}
            common = sorted(set(map_a.keys()) & set(map_b.keys()))
            if len(common) >= 3:
                sa = np.array([map_a[s] for s in common])
                sb = np.array([map_b[s] for s in common])
                diff = sb - sa  # 正值表示 m_a 的 SHD 更低（更优）
                wins = int(np.sum(diff > 0))
                ties = int(np.sum(diff == 0))
                losses = int(np.sum(diff < 0))
                if np.all(diff == 0):
                    pval = 1.0
                else:
                    try:
                        _, pval = wilcoxon(sa, sb, alternative='less')
                        pval = float(pval)
                    except Exception:
                        pval = float('nan')
                pair_lines.append(
                    f"- **{m_a} vs {m_b}** (共同 {len(common)} 种子): "
                    f"SHD 均值 `{np.mean(sa):.2f}` vs `{np.mean(sb):.2f}` | "
                    f"胜/平/负 = `{wins}/{ties}/{losses}` | 单侧 Wilcoxon p-value = `{pval:.3e}`"
                )

    # 生成 Markdown 摘要报告
    md_lines = [
        f"# {title or os.path.basename(exp_dir)}",
        "",
        "| 方法 | 种子数 | SHD ↓ | FDR ↓ | TPR ↑ | 平均边数 | 唯一评估图数 ↓ | 平均耗时 (s) ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df.iterrows():
        md_lines.append(
            f"| {r['Method']} | {int(r['N_Seeds'])} | "
            f"{r['SHD_mean']:.2f} ± {r['SHD_std']:.2f} | "
            f"{r['FDR_mean']:.3f} ± {r['FDR_std']:.3f} | "
            f"{r['TPR_mean']:.3f} ± {r['TPR_std']:.3f} | "
            f"{r['NNZ_mean']:.1f} | {r['Unique_Graphs_mean']:.0f} | {r['Time_sec_mean']:.1f} |"
        )
    if pair_lines:
        md_lines += ["", "## 配对显著性检验（SHD 越低越优）", ""] + pair_lines

    md_path = os.path.join(exp_dir, 'summary.md')
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(md_lines) + '\n')

    # 打印控制台摘要
    print("\n" + "\n".join(md_lines) + "\n", flush=True)

    # 绘制 SHD 分布箱线图与收敛曲线
    _plot_shd_boxplot(by_tag, title or os.path.basename(exp_dir), os.path.join(exp_dir, 'shd_boxplot.png'))
    _plot_mean_convergence(by_tag, title or os.path.basename(exp_dir), os.path.join(exp_dir, 'convergence_mean.png'))
    return df


def _plot_shd_boxplot(by_tag: dict, title: str, save_path: str):
    tags = sorted(by_tag.keys())
    if not tags:
        return
    data = [[r['pruned']['shd'] for r in by_tag[t]] for t in tags]

    fig, ax = plt.subplots(figsize=(max(6.5, 1.8 * len(tags)), 4.6), dpi=150)
    bp = ax.boxplot(data, tick_labels=tags, patch_artist=True, showmeans=True)
    colors = ['#1B9E77' if ('MARL' in t or 'Full' in t) else '#D95F02' if 'RL-BIC' in t else '#7570B3' for t in tags]
    for patch, col in zip(bp['boxes'], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)

    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_ylabel('Pruned SHD (Lower is Better)', fontsize=10)
    ax.tick_params(axis='x', rotation=15)
    ax.grid(True, axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def _plot_mean_convergence(by_tag: dict, title: str, save_path: str):
    tags = sorted(by_tag.keys())
    if not tags:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    has_curve = False

    for tag in tags:
        recs = by_tag[tag]
        curves = []
        for r in recs:
            hist = [h for h in r.get('history', []) if 'shd' in h and 'unique_graphs' in h]
            if len(hist) >= 2:
                curves.append((
                    np.array([h['unique_graphs'] for h in hist], dtype=np.float64),
                    np.array([h['shd'] for h in hist], dtype=np.float64),
                ))
        if not curves:
            continue
        has_curve = True
        max_x = min(c[0][-1] for c in curves)
        min_x = max(c[0][0] for c in curves)
        if max_x <= min_x:
            continue
        grid_x = np.linspace(min_x, max_x, 30)
        interp_y = np.stack([np.interp(grid_x, cx, cy) for cx, cy in curves], axis=0)
        mean_y = np.mean(interp_y, axis=0)
        std_y = np.std(interp_y, axis=0)

        ax.plot(grid_x, mean_y, linewidth=2.0, label=f"{tag} (n={len(curves)})")
        ax.fill_between(grid_x, np.maximum(mean_y - std_y, 0.0), mean_y + std_y, alpha=0.15)

    if has_curve:
        ax.set_title(f"{title} — Mean SHD Convergence", fontsize=11, fontweight='bold')
        ax.set_xlabel('Unique Graphs Evaluated', fontsize=10)
        ax.set_ylabel('Pruned SHD (Mean ± Std)', fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.legend(fontsize=8.5)
        plt.tight_layout()
        plt.savefig(save_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Aggregate all experiment results under a root save_dir')
    parser.add_argument('--save_dir', type=str, required=True, help='实验保存根目录')
    args = parser.parse_args()

    for sub in sorted(os.listdir(args.save_dir)):
        sub_path = os.path.join(args.save_dir, sub)
        if os.path.isdir(os.path.join(sub_path, 'runs')):
            summarize_experiment_dir(sub_path)


if __name__ == '__main__':
    main()
