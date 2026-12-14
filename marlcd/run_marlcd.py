# -*- coding: utf-8 -*-
"""
MARL-CD 命令行运行脚本：用于在 ICLR 2020 Section 6.1 模拟设定上单次运行与调试 MARL-CD。

示例：
    python marlcd/run_marlcd.py --d 12 --noise_type gaussian --score_type BIC --num_updates 250
    python marlcd/run_marlcd.py --d 12 --noise_type gaussian --unequal_var --score_type BIC_different_var --num_updates 300
"""

import argparse
import logging
import os
import sys

# 确保可同时导入项目根目录下的 marlcd 与 RL-BIC 数据生成器
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, 'RL-BIC'))

from datasets.synthetic_datasets import generate_linear_dataset
from marlcd import MARLCD, MARLCDConfig, count_accuracy


def main():
    parser = argparse.ArgumentParser(description='Run MARL-CD on ICLR 2020 synthetic benchmarks')
    parser.add_argument('--d', type=int, default=12, help='变量数 d')
    parser.add_argument('--n_samples', type=int, default=5000, help='观测样本量 m')
    parser.add_argument('--edge_prob', type=float, default=0.5, help='上三角边生成概率')
    parser.add_argument('--noise_type', type=str, default='gaussian', choices=['gaussian', 'lingam'])
    parser.add_argument('--unequal_var', action='store_true', help='是否使用不等噪声方差 Unif([0.5, 2.0])')
    parser.add_argument('--score_type', type=str, default='BIC', choices=['BIC', 'BIC_different_var'])
    parser.add_argument('--num_updates', type=int, default=250, help='MAPPO 总更新轮数')
    parser.add_argument('--num_envs', type=int, default=16, help='并行环境数 B')
    parser.add_argument('--episode_steps', type=int, default=18, help='单回合精炼步数 T')
    parser.add_argument('--data_seed', type=int, default=42)
    parser.add_argument('--seed', type=int, default=8)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--no_gmm', action='store_true', help='禁用 GMM 整流采样加权（用于消融）')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

    X, B_true, _ = generate_linear_dataset(
        d=args.d,
        n_samples=args.n_samples,
        edge_prob=args.edge_prob,
        noise_type=args.noise_type,
        equal_var=(not args.unequal_var),
        seed=args.data_seed,
    )
    print(f"Dataset: d={args.d}, m={args.n_samples}, true_edges={int(B_true.sum())}, "
          f"noise={args.noise_type}, equal_var={not args.unequal_var}, score_type={args.score_type}")

    cfg = MARLCDConfig(
        score_type=args.score_type,
        num_updates=args.num_updates,
        num_envs=args.num_envs,
        episode_steps=args.episode_steps,
        use_gmm_rectification=(not args.no_gmm),
        seed=args.seed,
        device_type=args.device,
        verbose=True,
        log_interval=25,
    )

    model = MARLCD(cfg)
    est_dag = model.learn(X, dag=B_true)

    acc_raw = count_accuracy(B_true, model.raw_causal_matrix)
    acc_pruned = count_accuracy(B_true, est_dag)

    print(f"\nMARL-CD 完成 | 耗时={model.elapsed_time:.2f}s | "
          f"唯一评估图={model.num_unique_graphs_} | RSS缓存={model.num_unique_rss_} | cyc={model.best_cyc_:.6f}")
    print(f"剪枝前: SHD={acc_raw['shd']}, FDR={acc_raw['fdr']:.4f}, TPR={acc_raw['tpr']:.4f}, NNZ={acc_raw['nnz']}")
    print(f"剪枝后: SHD={acc_pruned['shd']}, FDR={acc_pruned['fdr']:.4f}, TPR={acc_pruned['tpr']:.4f}, NNZ={acc_pruned['nnz']}")


if __name__ == '__main__':
    main()
