# -*- coding: utf-8 -*-
"""
独立运行 Exp3 (10 节点 40 边 GP) 的加强版 MARL-CD（250 updates, 16 envs, 28 steps），
结果保存至独立目录 experiments/iclr2020_exp3_gp_250up，完全保留原 90 轮 exp3_gp 结果，
并复用已测完的 0~4 号种子及 20,000 轮修复版 RL-BIC*_GPR 结果以生成完整 4 方法汇总。
"""
import glob
import multiprocessing as mp
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if EXP_SCRIPT_DIR not in sys.path:
    sys.path.insert(0, EXP_SCRIPT_DIR)

from run_iclr2020_suite import _log_task_result, _run_one_task
from analyze_iclr2020_results import summarize_experiment_dir


def main():
    exp_dir = os.path.join(ROOT_DIR, 'experiments', 'iclr2020_exp3_gp_250up')
    runs_dir = os.path.join(exp_dir, 'runs')
    os.makedirs(runs_dir, exist_ok=True)

    orig_runs_dir = os.path.join(ROOT_DIR, 'experiments', 'iclr2020_50seed_results', 'exp3_gp', 'runs')
    seed5_test_dir = os.path.join(ROOT_DIR, 'experiments', 'iclr2020_exp3_marl250_test')
    sachs_dir = os.path.join(ROOT_DIR, 'experiments', 'sachs_data')

    # 1. 复制 100 份已修复的 20k 轮 RL-BIC*_GPR JSON（绝不修改原 exp3_gp 目录）
    copied_rl = 0
    for fp in sorted(glob.glob(os.path.join(orig_runs_dir, 'RL-BIC*_GPR_seed*.json'))):
        dst = os.path.join(runs_dir, os.path.basename(fp))
        if not os.path.exists(dst):
            shutil.copy2(fp, dst)
            copied_rl += 1

    # 2. 复制已跑完的 0~4 号种子加强版 MARL-CD JSON
    copied_test = 0
    if os.path.isdir(seed5_test_dir):
        for fp in sorted(glob.glob(os.path.join(seed5_test_dir, 'MARL-CD_GPR_*_seed00*.json'))):
            dst = os.path.join(runs_dir, os.path.basename(fp))
            if not os.path.exists(dst):
                shutil.copy2(fp, dst)
                copied_test += 1

    # 3. 构建待跑任务列表（跳过已存在的 JSON）
    dataset_cfg = {'kind': 'gp', 'd': 10, 'n_edges': 40, 'n_samples': 1000}
    methods = [
        ('MARL-CD_GPR_BIC', 'BIC_different_var'),
        ('MARL-CD_GPR_BIC2', 'BIC'),
    ]
    pending_tasks = []
    skipped = 0
    for seed in range(50):
        for tag, st in methods:
            out_path = os.path.join(runs_dir, f'{tag}_seed{seed:03d}.json')
            if os.path.exists(out_path):
                skipped += 1
                continue
            pending_tasks.append({
                'exp_name': 'exp3_gp',
                'dataset_cfg': dataset_cfg,
                'method_cfg': {
                    'tag': tag,
                    'algo': 'marlcd',
                    'params': {
                        'score_type': st,
                        'reg_type': 'GPR',
                        'normalize': True,
                        'num_updates': 250,
                        'num_envs': 16,
                        'episode_steps': 28,
                        'data_sample_dim': 128,
                    },
                },
                'seed': seed,
                'out_path': out_path,
                'device': 'cuda',
                'sachs_dir': sachs_dir,
            })

    print(f"Copied RL-BIC JSONs: {copied_rl} | Copied seed 0..4 MARL-CD 250up JSONs: {copied_test}", flush=True)
    print(f"MARL-CD 250up tasks: skipped {skipped}/100, pending {len(pending_tasks)}", flush=True)

    if pending_tasks:
        t0 = time.time()
        done_count = 0
        errors = []
        ctx = mp.get_context('spawn')
        with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
            future_map = {ex.submit(_run_one_task, t): t for t in pending_tasks}
            for fut in as_completed(future_map):
                res = fut.result()
                done_count += 1
                _log_task_result(res, done_count, len(pending_tasks), t0, errors)
        if errors:
            print(f"\n[警告] 有 {len(errors)} 个任务失败。", flush=True)

    summarize_experiment_dir(exp_dir, 'Exp3: 10-node 40-edge Nonlinear GP Model (MARL-CD 250up vs RL-BIC 20k)')


if __name__ == '__main__':
    main()
