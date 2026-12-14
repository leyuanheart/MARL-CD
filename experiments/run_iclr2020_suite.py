# -*- coding: utf-8 -*-
"""
ICLR 2020 全套实验与消融研究统一并行运行框架（针对 Google Colab L4 / A100 优化）。

核心特性：
1. 完整覆盖 ICLR 2020 论文全部 4 类实验 + 5 组消融实验：
   - exp1_12_eq_gauss    : Section 6.1 Table 1（12 节点等方差线性高斯，BIC & BIC_different_var）
   - exp1_12_eq_lingam   : Section 6.1 Table 1（12 节点等方差 LiNGAM，BIC & BIC_different_var）
   - exp1_12_uneq_gauss  : Appendix E.1 Table 6（12 节点不等方差线性高斯，BIC_different_var & BIC）
   - exp1_12_uneq_lingam : Appendix E.1 Table 6（12 节点不等方差 LiNGAM，BIC_different_var & BIC）
   - exp1_30_lingam      : Section 6.1 末尾（30 节点稀疏 LiNGAM，p=0.2，BIC）
   - exp1_30_gauss       : Section 6.1 末尾（30 节点稀疏线性高斯，p=0.2，BIC）
   - exp2_quad           : Section 6.2 Table 2（10 节点二次非线性模型 QR，BIC）
   - exp3_gp             : Section 6.3 Table 3（10 节点 40 边高斯过程非线性模型 GPR，BIC & BIC_different_var）
   - exp4_sachs          : Section 6.4 Table 4（11 节点 17 边 Sachs 真实蛋白信号网络 GPR，多种子重复验证）
   - ablation_12         : 12 节点不等方差线性高斯（BIC_different_var）5 组核心消融实验
2. 支持 50 种子多进程并行加速（Colab L4 12 vCPU + 24GB 显存推荐 --workers 6）。
3. 原子化逐种子断点续跑：每个 (实验, 方法, 种子) 完成后立即写入 Google Drive 目录，
   断线重连后自动跳过已完成种子，零进度丢失。
4. 两种预算模式（--mode）：
   - matched_budget（默认推荐）：50 种子全套总计可在 Colab L4 上高效完成；
   - paper_full    ：RL-BIC 严格采用原论文完整迭代数（12 节点 20k、30 节点 40k、QR 30k、GP 20k）。

示例：
    python experiments/run_iclr2020_suite.py --exp exp1_12_eq_gauss --num_seeds 50 --workers 4 --save_dir ./experiments/iclr2020_50seed_results
"""

import argparse
import importlib.util
import json
import logging
import multiprocessing as mp
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
RLBIC_DIR = os.path.join(ROOT_DIR, 'RL-BIC')
if RLBIC_DIR not in sys.path:
    sys.path.insert(0, RLBIC_DIR)


# ======================== 实验注册表与预算配置 ========================

ALL_EXPERIMENTS = [
    'exp1_12_eq_gauss',
    'exp1_12_eq_lingam',
    'exp1_12_uneq_gauss',
    'exp1_12_uneq_lingam',
    'exp1_30_lingam',
    'exp1_30_gauss',
    'exp2_quad',
    'exp3_gp',
    'exp4_sachs',
    'ablation_12',
]


def get_experiment_spec(exp_name: str, mode: str = 'matched_budget') -> dict:
    """返回指定实验的数据生成配置及待运行的全部算法变体配置。"""
    full = (mode == 'paper_full')

    if exp_name in ('exp1_12_eq_gauss', 'exp1_12_eq_lingam'):
        noise = 'gaussian' if 'gauss' in exp_name else 'lingam'
        rl_ep = 20000 if full else 6000
        marl_up = 150 if full else 120
        return {
            'title': f'Exp1A: 12-node Equal-Var {"Linear-Gaussian" if noise == "gaussian" else "LiNGAM"} (Table 1)',
            'dataset': {'kind': 'linear', 'd': 12, 'n_samples': 5000, 'edge_prob': 0.5, 'noise_type': noise, 'equal_var': True},
            'methods': [
                {'tag': 'RL-BIC2', 'algo': 'rlbic', 'params': {'score_type': 'BIC', 'reg_type': 'LR', 'nb_epoch': rl_ep, 'batch_size': 64, 'input_dimension': 64, 'lambda_iter_num': 1000}},
                {'tag': 'MARL-CD_BIC2', 'algo': 'marlcd', 'params': {'score_type': 'BIC', 'reg_type': 'LR', 'num_updates': marl_up, 'num_envs': 16, 'episode_steps': 18}},
                {'tag': 'RL-BIC', 'algo': 'rlbic', 'params': {'score_type': 'BIC_different_var', 'reg_type': 'LR', 'nb_epoch': rl_ep, 'batch_size': 64, 'input_dimension': 64, 'lambda_iter_num': 1000}},
                {'tag': 'MARL-CD_BIC', 'algo': 'marlcd', 'params': {'score_type': 'BIC_different_var', 'reg_type': 'LR', 'num_updates': marl_up, 'num_envs': 16, 'episode_steps': 18}},
            ],
        }

    if exp_name in ('exp1_12_uneq_gauss', 'exp1_12_uneq_lingam'):
        noise = 'gaussian' if 'gauss' in exp_name else 'lingam'
        rl_ep = 20000 if full else 6000
        marl_up = 150 if full else 120
        return {
            'title': f'Exp1B: 12-node Unequal-Var {"Linear-Gaussian" if noise == "gaussian" else "LiNGAM"} (Table 6)',
            'dataset': {'kind': 'linear', 'd': 12, 'n_samples': 5000, 'edge_prob': 0.5, 'noise_type': noise, 'equal_var': False},
            'methods': [
                {'tag': 'RL-BIC', 'algo': 'rlbic', 'params': {'score_type': 'BIC_different_var', 'reg_type': 'LR', 'nb_epoch': rl_ep, 'batch_size': 64, 'input_dimension': 64, 'lambda_iter_num': 1000}},
                {'tag': 'MARL-CD_BIC', 'algo': 'marlcd', 'params': {'score_type': 'BIC_different_var', 'reg_type': 'LR', 'num_updates': marl_up, 'num_envs': 16, 'episode_steps': 18}},
                {'tag': 'RL-BIC2', 'algo': 'rlbic', 'params': {'score_type': 'BIC', 'reg_type': 'LR', 'nb_epoch': rl_ep, 'batch_size': 64, 'input_dimension': 64, 'lambda_iter_num': 1000}},
                {'tag': 'MARL-CD_BIC2', 'algo': 'marlcd', 'params': {'score_type': 'BIC', 'reg_type': 'LR', 'num_updates': marl_up, 'num_envs': 16, 'episode_steps': 18}},
            ],
        }

    if exp_name in ('exp1_30_lingam', 'exp1_30_gauss'):
        noise = 'gaussian' if 'gauss' in exp_name else 'lingam'
        rl_ep = 40000 if full else 8000
        marl_up = 250 if full else 180
        return {
            'title': f'Exp1C: 30-node Sparse {"Linear-Gaussian" if noise == "gaussian" else "LiNGAM"} (Section 6.1)',
            'dataset': {'kind': 'linear', 'd': 30, 'n_samples': 5000, 'edge_prob': 0.2, 'noise_type': noise, 'equal_var': True},
            'methods': [
                {
                    'tag': 'RL-BIC2',
                    'algo': 'rlbic',
                    'params': {
                        'score_type': 'BIC',
                        'reg_type': 'LR',
                        'nb_epoch': rl_ep,
                        'batch_size': 128,
                        'input_dimension': 128,
                        'use_bias': True,
                        'bias_initial_value': -10.0,
                        'lambda_iter_num': 1000,
                    },
                },
                {
                    'tag': 'MARL-CD_BIC2',
                    'algo': 'marlcd',
                    'params': {
                        'score_type': 'BIC',
                        'reg_type': 'LR',
                        'num_updates': marl_up,
                        'num_envs': 16,
                        'episode_steps': 30,
                        'data_sample_dim': 128,
                        'ppo_minibatch_size': 48,
                    },
                },
            ],
        }

    if exp_name == 'exp2_quad':
        rl_ep = 30000 if full else 6000
        marl_up = 150 if full else 120
        return {
            'title': 'Exp2: 10-node Nonlinear Quadratic Model (Table 2)',
            'dataset': {'kind': 'quadratic', 'd': 10, 'n_samples': 5000, 'keep_samples': 3000, 'edge_prob': 0.5, 'noise_type': 'lingam'},
            'methods': [
                {'tag': 'RL-BIC2_QR', 'algo': 'rlbic', 'params': {'score_type': 'BIC', 'reg_type': 'QR', 'nb_epoch': rl_ep, 'batch_size': 64, 'input_dimension': 64, 'lambda_iter_num': 1000}},
                {'tag': 'MARL-CD_QR', 'algo': 'marlcd', 'params': {'score_type': 'BIC', 'reg_type': 'QR', 'num_updates': marl_up, 'num_envs': 16, 'episode_steps': 16}},
            ],
        }

    if exp_name == 'exp3_gp':
        rl_ep = 20000 if full else 4000
        marl_up = 120 if full else 90
        return {
            'title': 'Exp3: 10-node 40-edge Nonlinear GP Model (Table 3)',
            'dataset': {'kind': 'gp', 'd': 10, 'n_edges': 40, 'n_samples': 1000},
            'methods': [
                {'tag': 'RL-BIC_GPR', 'algo': 'rlbic', 'params': {'score_type': 'BIC_different_var', 'reg_type': 'GPR', 'normalize': True, 'nb_epoch': rl_ep, 'batch_size': 64, 'input_dimension': 128, 'lambda_iter_num': 1000}},
                {'tag': 'MARL-CD_GPR_BIC', 'algo': 'marlcd', 'params': {'score_type': 'BIC_different_var', 'reg_type': 'GPR', 'normalize': True, 'num_updates': marl_up, 'num_envs': 12, 'episode_steps': 18, 'data_sample_dim': 128}},
                {'tag': 'RL-BIC2_GPR', 'algo': 'rlbic', 'params': {'score_type': 'BIC', 'reg_type': 'GPR', 'normalize': True, 'nb_epoch': rl_ep, 'batch_size': 64, 'input_dimension': 128, 'lambda_iter_num': 1000}},
                {'tag': 'MARL-CD_GPR_BIC2', 'algo': 'marlcd', 'params': {'score_type': 'BIC', 'reg_type': 'GPR', 'normalize': True, 'num_updates': marl_up, 'num_envs': 12, 'episode_steps': 18, 'data_sample_dim': 128}},
            ],
        }

    if exp_name == 'exp4_sachs':
        rl_ep = 20000 if full else 4000
        marl_up = 120 if full else 90
        return {
            'title': 'Exp4: Sachs Real Protein Signaling Network (Table 4)',
            'dataset': {'kind': 'sachs'},
            'methods': [
                {'tag': 'RL-BIC_Sachs', 'algo': 'rlbic', 'params': {'score_type': 'BIC_different_var', 'reg_type': 'GPR', 'normalize': True, 'use_bias': True, 'bias_initial_value': -10.0, 'nb_epoch': rl_ep, 'batch_size': 64, 'input_dimension': 128, 'lambda_iter_num': 1000}},
                {'tag': 'MARL-CD_Sachs_BIC', 'algo': 'marlcd', 'params': {'score_type': 'BIC_different_var', 'reg_type': 'GPR', 'normalize': True, 'num_updates': marl_up, 'num_envs': 12, 'episode_steps': 16, 'data_sample_dim': 128}},
                {'tag': 'RL-BIC2_Sachs', 'algo': 'rlbic', 'params': {'score_type': 'BIC', 'reg_type': 'GPR', 'normalize': True, 'use_bias': True, 'bias_initial_value': -10.0, 'nb_epoch': rl_ep, 'batch_size': 64, 'input_dimension': 128, 'lambda_iter_num': 1000}},
                {'tag': 'MARL-CD_Sachs_BIC2', 'algo': 'marlcd', 'params': {'score_type': 'BIC', 'reg_type': 'GPR', 'normalize': True, 'num_updates': marl_up, 'num_envs': 12, 'episode_steps': 16, 'data_sample_dim': 128}},
            ],
        }

    if exp_name == 'ablation_12':
        marl_up = 120
        base = {'score_type': 'BIC_different_var', 'reg_type': 'LR', 'num_updates': marl_up, 'num_envs': 16, 'episode_steps': 18}
        return {
            'title': 'Ablation Study: 12-node Unequal-Var Linear-Gaussian (BIC_different_var)',
            'dataset': {'kind': 'linear', 'd': 12, 'n_samples': 5000, 'edge_prob': 0.5, 'noise_type': 'gaussian', 'equal_var': False},
            'methods': [
                {'tag': 'Full_MARL-CD', 'algo': 'marlcd', 'params': {**base}},
                {'tag': 'wo_DAG_Coord', 'algo': 'marlcd', 'params': {**base, 'enforce_dag': False}},
                {'tag': 'wo_1Step_Reversal', 'algo': 'marlcd', 'params': {**base, 'use_reversal': False}},
                {'tag': 'wo_Elite_GMM', 'algo': 'marlcd', 'params': {**base, 'elite_init_prob_max': 0.0, 'rectified_loss_coef': 0.0}},
                {'tag': 'wo_Local_Score', 'algo': 'marlcd', 'params': {**base, 'global_reward_weight': 1.0}},
            ],
        }

    raise ValueError(f'未知实验名: {exp_name}，可选：{ALL_EXPERIMENTS}')


# ======================== Worker 子进程执行函数 ========================

def _load_rlbic_class():
    pkg_dir = os.path.join(ROOT_DIR, 'RL-BIC')
    spec = importlib.util.spec_from_file_location(
        'rl_bic_pkg',
        os.path.join(pkg_dir, '__init__.py'),
        submodule_search_locations=[pkg_dir],
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules['rl_bic_pkg'] = pkg
    spec.loader.exec_module(pkg)
    return pkg.RLBIC


def _load_dataset_for_seed(dataset_cfg: dict, seed: int, sachs_dir: str):
    from datasets.synthetic_datasets import (
        generate_linear_dataset,
        generate_quadratic_dataset,
        generate_gp_dataset,
        load_sachs_dataset,
    )
    kind = dataset_cfg['kind']
    if kind == 'linear':
        X, B_true, _ = generate_linear_dataset(
            d=dataset_cfg['d'],
            n_samples=dataset_cfg['n_samples'],
            edge_prob=dataset_cfg['edge_prob'],
            noise_type=dataset_cfg['noise_type'],
            equal_var=dataset_cfg['equal_var'],
            seed=seed,
        )
        return X, B_true
    elif kind == 'quadratic':
        return generate_quadratic_dataset(
            d=dataset_cfg['d'],
            n_samples=dataset_cfg['n_samples'],
            keep_samples=dataset_cfg['keep_samples'],
            edge_prob=dataset_cfg['edge_prob'],
            noise_type=dataset_cfg['noise_type'],
            seed=seed,
        )
    elif kind == 'gp':
        return generate_gp_dataset(
            d=dataset_cfg['d'],
            n_edges=dataset_cfg['n_edges'],
            n_samples=dataset_cfg['n_samples'],
            seed=seed,
        )
    elif kind == 'sachs':
        X, B_true, _ = load_sachs_dataset(data_dir=sachs_dir)
        return X, B_true
    else:
        raise ValueError(f'Unsupported dataset kind: {kind}')


def _run_one_task(task: dict) -> dict:
    """
    在独立子进程中执行单个 (exp_name, method, seed) 任务，并在结束后原子写入 JSON 断点文件。
    """
    # 限制单进程 CPU 线程数，避免多进程并行时 OpenMP/MKL 线程争抢导致降速
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'

    import torch
    torch.set_num_threads(1)

    logging.basicConfig(level=logging.WARNING)
    from marlcd import MARLCD, MARLCDConfig, count_accuracy

    exp_name = task['exp_name']
    dataset_cfg = task['dataset_cfg']
    method_cfg = task['method_cfg']
    seed = task['seed']
    out_path = task['out_path']
    device = task['device']
    sachs_dir = task['sachs_dir']

    tag = method_cfg['tag']
    algo = method_cfg['algo']
    params = dict(method_cfg['params'])

    t_start = time.time()
    try:
        X, B_true = _load_dataset_for_seed(dataset_cfg, seed, sachs_dir)
        # 对 Sachs 真实数据集，seed 控制算法随机种子；对合成数据集，seed 同时决定数据并派生算法种子
        algo_seed = seed if dataset_cfg['kind'] == 'sachs' else (1000 + seed)

        if algo == 'rlbic':
            RLBIC = _load_rlbic_class()
            model = RLBIC(
                seed=algo_seed,
                verbose=False,
                show_progress=False,
                device_type=device,
                **params,
            )
            est_dag = model.learn(X, dag=B_true)
            raw_dag = model.raw_causal_matrix
            unique_graphs = int(model.num_unique_graphs_)
            rss_cache = int(model.num_unique_rss_)
            best_score = float(model.best_score_)
            best_cyc = float(model.best_cyc_)
            history = model.history
        elif algo == 'marlcd':
            cfg = MARLCDConfig(
                seed=algo_seed,
                device_type=device,
                show_progress=False,
                verbose=False,
                log_interval=max(10, params.get('num_updates', 100) // 10),
                **params,
            )
            model = MARLCD(cfg)
            est_dag = model.learn(X, dag=B_true)
            raw_dag = model.raw_causal_matrix
            unique_graphs = int(model.num_unique_graphs_)
            rss_cache = int(model.num_unique_rss_)
            best_score = float(model.best_score_)
            best_cyc = float(model.best_cyc_)
            history = model.history
        else:
            raise ValueError(f'Unknown algo: {algo}')

        acc_pruned = count_accuracy(B_true, est_dag)
        acc_raw = count_accuracy(B_true, raw_dag)
        elapsed = time.time() - t_start

        # 针对 Sachs 额外记录正确边数与总边数（对齐论文 Table 4）
        correct_edges = int(np.sum((B_true > 0) & (est_dag > 0)))
        result = {
            'status': 'ok',
            'exp_name': exp_name,
            'tag': tag,
            'algo': algo,
            'seed': int(seed),
            'd': int(B_true.shape[0]),
            'true_edges': int(np.sum(B_true > 0)),
            'correct_edges': correct_edges,
            'pruned': acc_pruned,
            'raw': acc_raw,
            'unique_graphs': unique_graphs,
            'rss_cache': rss_cache,
            'best_score': best_score,
            'best_cyc': best_cyc,
            'elapsed_sec': float(elapsed),
            'history': history,
        }

        # 原子写入 JSON，防止 Colab 断连造成损坏文件
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        tmp_path = out_path + '.tmp'
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, out_path)

        return {
            'status': 'ok',
            'exp_name': exp_name,
            'tag': tag,
            'seed': seed,
            'shd': acc_pruned['shd'],
            'fdr': acc_pruned['fdr'],
            'tpr': acc_pruned['tpr'],
            'unique_graphs': unique_graphs,
            'elapsed_sec': elapsed,
        }
    except Exception as exc:
        return {
            'status': 'error',
            'exp_name': exp_name,
            'tag': tag,
            'seed': seed,
            'error': f'{type(exc).__name__}: {exc}\n{traceback.format_exc()}',
        }


# ======================== 主调度函数 ========================

def run_experiment(
    exp_name: str,
    seeds: list,
    mode: str,
    workers: int,
    save_dir: str,
    device: str,
    sachs_dir: str,
    only_methods: list = None,
    override_rl_epochs: int = None,
    override_marl_updates: int = None,
):
    spec = get_experiment_spec(exp_name, mode=mode)
    methods = spec['methods']
    if only_methods:
        methods = [m for m in methods if m['tag'] in only_methods]

    # 支持命令行快速覆盖迭代数（用于本地冒烟测试）
    for m in methods:
        if m['algo'] == 'rlbic' and override_rl_epochs is not None:
            m['params']['nb_epoch'] = override_rl_epochs
            m['params']['lambda_iter_num'] = min(m['params'].get('lambda_iter_num', 1000), max(50, override_rl_epochs // 4))
        if m['algo'] == 'marlcd' and override_marl_updates is not None:
            m['params']['num_updates'] = override_marl_updates

    exp_dir = os.path.join(save_dir, exp_name)
    runs_dir = os.path.join(exp_dir, 'runs')
    os.makedirs(runs_dir, exist_ok=True)

    # 若为 Sachs，主进程先确保数据已缓存，避免多进程同时下载碰撞
    if spec['dataset']['kind'] == 'sachs':
        _load_dataset_for_seed(spec['dataset'], seeds[0], sachs_dir)

    # 扫描已完成断点并构建待执行任务列表
    pending_tasks = []
    skipped = 0
    for seed in seeds:
        for m in methods:
            out_path = os.path.join(runs_dir, f"{m['tag']}_seed{seed:03d}.json")
            if os.path.exists(out_path):
                skipped += 1
                continue
            pending_tasks.append({
                'exp_name': exp_name,
                'dataset_cfg': spec['dataset'],
                'method_cfg': m,
                'seed': seed,
                'out_path': out_path,
                'device': device,
                'sachs_dir': sachs_dir,
            })

    total_tasks = len(pending_tasks) + skipped
    print(f"\n{'=' * 86}")
    print(f"[{exp_name}] {spec['title']}")
    print(f"模式: {mode} | 种子数: {len(seeds)} | 方法: {[m['tag'] for m in methods]}")
    print(f"任务进度: 已完成(跳过) {skipped}/{total_tasks}，待运行 {len(pending_tasks)} | 并行进程: {workers} | 设备: {device}")
    print(f"保存路径: {exp_dir}")
    print(f"{'=' * 86}", flush=True)

    if pending_tasks:
        t0 = time.time()
        done_count = 0
        errors = []

        if workers <= 1:
            for t in pending_tasks:
                res = _run_one_task(t)
                done_count += 1
                _log_task_result(res, done_count, len(pending_tasks), t0, errors)
        else:
            # CUDA 多进程必须使用 spawn 启动方式
            ctx = mp.get_context('spawn')
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                future_map = {ex.submit(_run_one_task, t): t for t in pending_tasks}
                for fut in as_completed(future_map):
                    res = fut.result()
                    done_count += 1
                    _log_task_result(res, done_count, len(pending_tasks), t0, errors)

        if errors:
            print(f"\n[警告] {exp_name} 有 {len(errors)} 个子任务失败（详情见上方日志）。", flush=True)

    # 每跑完一个实验立即汇总保存表格与可视化图
    from analyze_iclr2020_results import summarize_experiment_dir
    summarize_experiment_dir(exp_dir, spec['title'])


def _log_task_result(res: dict, done_count: int, total_pending: int, t0: float, errors: list):
    wall = time.time() - t0
    eta = (wall / done_count) * (total_pending - done_count) if done_count > 0 else 0.0
    if res['status'] == 'ok':
        print(
            f"  [{done_count:3d}/{total_pending:3d}] {res['tag']:<18} seed={res['seed']:03d} | "
            f"SHD={res['shd']:2d} FDR={res['fdr']:.3f} TPR={res['tpr']:.3f} | "
            f"graphs={res['unique_graphs']:6d} | {res['elapsed_sec']:5.1f}s | ETA={eta/60:.1f}m",
            flush=True,
        )
    else:
        errors.append(res)
        print(f"  [{done_count:3d}/{total_pending:3d}] ERROR {res['tag']} seed={res['seed']:03d}: {res['error']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description='ICLR 2020 50-seed parallel benchmark suite for MARL-CD vs RL-BIC')
    parser.add_argument('--exp', type=str, nargs='+', default=['exp1_12_eq_gauss'],
                        help=f'实验名列表或 "all"，可选: {ALL_EXPERIMENTS}')
    parser.add_argument('--num_seeds', type=int, default=50, help='每个实验运行的种子数（默认 50，种子 0..num_seeds-1）')
    parser.add_argument('--seed_start', type=int, default=0, help='起始随机种子编号（默认 0）')
    parser.add_argument('--mode', type=str, default='matched_budget', choices=['matched_budget', 'paper_full'],
                        help='预算模式：matched_budget（推荐 50 种子高效运行）或 paper_full（严格对齐原论文迭代数）')
    parser.add_argument('--workers', type=int, default=6, help='并行进程数（Colab L4 推荐 6，RTX3060 推荐 2~4）')
    parser.add_argument('--save_dir', type=str, default=os.path.join(ROOT_DIR, 'experiments', 'iclr2020_50seed_results'),
                        help='结果保存根目录（Colab 上设为 Google Drive 路径以实现断点续跑）')
    parser.add_argument('--sachs_dir', type=str, default=os.path.join(ROOT_DIR, 'experiments', 'sachs_data'),
                        help='Sachs 数据集缓存目录')
    parser.add_argument('--device', type=str, default='cuda', choices=['auto', 'cuda', 'cpu'])
    parser.add_argument('--only_methods', type=str, nargs='+', default=None, help='仅运行指定方法 tag（可选）')
    parser.add_argument('--override_rl_epochs', type=int, default=None, help='覆盖 RL-BIC 迭代数（冒烟测试用）')
    parser.add_argument('--override_marl_updates', type=int, default=None, help='覆盖 MARL-CD 更新轮数（冒烟测试用）')
    args = parser.parse_args()

    # 让 analyze_iclr2020_results 可被同目录导入
    exp_script_dir = os.path.dirname(os.path.abspath(__file__))
    if exp_script_dir not in sys.path:
        sys.path.insert(0, exp_script_dir)

    exps = ALL_EXPERIMENTS if 'all' in args.exp else args.exp
    seeds = list(range(args.seed_start, args.seed_start + args.num_seeds))

    for exp_name in exps:
        run_experiment(
            exp_name=exp_name,
            seeds=seeds,
            mode=args.mode,
            workers=args.workers,
            save_dir=args.save_dir,
            device=args.device,
            sachs_dir=args.sachs_dir,
            only_methods=args.only_methods,
            override_rl_epochs=args.override_rl_epochs,
            override_marl_updates=args.override_marl_updates,
        )


if __name__ == '__main__':
    main()
