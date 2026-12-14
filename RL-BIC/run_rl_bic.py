# -*- coding: utf-8 -*-
"""
RL-BIC 命令行快速运行脚本：用于复现 ICLR 2020 Section 6.1 模拟实验。
示例：
    python run_rl_bic.py --d 12 --noise_type gaussian --score_type BIC --nb_epoch 5000
"""

import argparse
import logging
import sys
import os

# 允许直接作为脚本运行
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from importlib import import_module

# 由于文件夹名含连字符 "RL-BIC"，支持直接从同目录导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets.synthetic_datasets import generate_linear_dataset
from helpers.analyze_utils import count_accuracy


def main():
    parser = argparse.ArgumentParser(description='Run standalone PyTorch RL-BIC on ICLR 2020 synthetic benchmarks')
    parser.add_argument('--d', type=int, default=12, help='Number of variables (12 or 30)')
    parser.add_argument('--n_samples', type=int, default=5000, help='Number of observational samples')
    parser.add_argument('--edge_prob', type=float, default=0.5, help='Upper-triangular edge prob (0.5 for d=12, 0.2 for d=30)')
    parser.add_argument('--noise_type', type=str, default='gaussian', choices=['gaussian', 'lingam'])
    parser.add_argument('--unequal_var', action='store_true', help='Use unequal noise variances Unif([0.5, 2.0])')
    parser.add_argument('--score_type', type=str, default='BIC', choices=['BIC', 'BIC_different_var'])
    parser.add_argument('--nb_epoch', type=int, default=5000, help='Number of RL training iterations')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size per RL iteration')
    parser.add_argument('--input_dimension', type=int, default=64, help='Number of sampled rows per encoder input')
    parser.add_argument('--lambda_iter_num', type=int, default=500, help='Lambda update interval')
    parser.add_argument('--use_bias', action='store_true', help='Enable decoder sparsity bias (for d=30)')
    parser.add_argument('--bias_initial_value', type=float, default=-10.0)
    parser.add_argument('--data_seed', type=int, default=42)
    parser.add_argument('--seed', type=int, default=8)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

    # 动态加载 rl_bic 模块（同目录下直接支持相对导入包）
    import importlib.util
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    spec = importlib.util.spec_from_file_location('rl_bic_pkg', os.path.join(pkg_dir, '__init__.py'),
                                                  submodule_search_locations=[pkg_dir])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules['rl_bic_pkg'] = pkg
    spec.loader.exec_module(pkg)
    RLBIC = pkg.RLBIC

    X, B_true, _ = generate_linear_dataset(
        d=args.d,
        n_samples=args.n_samples,
        edge_prob=args.edge_prob,
        noise_type=args.noise_type,
        equal_var=(not args.unequal_var),
        seed=args.data_seed,
    )
    print(f"Dataset: d={args.d}, m={args.n_samples}, true_edges={int(B_true.sum())}, "
          f"noise={args.noise_type}, equal_var={not args.unequal_var}")

    model = RLBIC(
        batch_size=args.batch_size,
        input_dimension=args.input_dimension,
        score_type=args.score_type,
        reg_type='LR',
        nb_epoch=args.nb_epoch,
        lambda_iter_num=args.lambda_iter_num,
        use_bias=args.use_bias,
        bias_initial_value=args.bias_initial_value if args.use_bias else None,
        seed=args.seed,
        verbose=True,
        device_type=args.device,
    )
    est_dag = model.learn(X, dag=B_true)
    metrics_raw = count_accuracy(B_true, model.raw_causal_matrix)
    metrics_pruned = count_accuracy(B_true, est_dag)

    print(f"\nDone in {model.elapsed_time:.2f}s | unique graphs={model.num_unique_graphs_} | cyc={model.best_cyc_:.6f}")
    print(f"Before pruning: SHD={metrics_raw['shd']}, FDR={metrics_raw['fdr']:.4f}, TPR={metrics_raw['tpr']:.4f}, NNZ={metrics_raw['nnz']}")
    print(f"After  pruning: SHD={metrics_pruned['shd']}, FDR={metrics_pruned['fdr']:.4f}, TPR={metrics_pruned['tpr']:.4f}, NNZ={metrics_pruned['nnz']}")


if __name__ == '__main__':
    main()
