# coding=utf-8
# Copyright (C) 2021. Huawei Technologies Co., Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
This demo script aim to demonstrate
how to use CORL algorithm in `castle` package for causal inference.

If you want to plot causal graph, please make sure you have already install
`networkx` package, then like the following import method.

Warnings: This script is used only for demonstration and cannot be directly
          imported.
"""

import os
import numpy as np
import torch
import pandas as pd

# 设置PyTorch默认数据类型为float32
torch.set_default_dtype(torch.float64)


from evaluation import MetricsDAG
from corl import CORL
from synthetic_data_all import *

excel_filename = 'corl_data.xlsx'
# 创建一个空的DataFrame来存储结果
results = pd.DataFrame(columns=['seed', 'fdr', 'tpr', 'shd'])

# 循环50次，seed从1到50
for seed in range(1, 21):
    print(f"Running experiment with seed {seed}...")

    try:
        # 论文1数据
        np.random.seed(seed)
        d = 12
        W = generate_W(d=d, prob=0.5)  # 0.2
        c = np.zeros(d)
        s = np.ones([d])
        # s = np.round(np.random.uniform(low=0.5, high=2, size=[d]), 1)   # different varicne
        xs, b_, c_ = gen_data_given_model(W, s, c, n_samples=5000, noise_type='gaussian', permutate=True)  # 'lingam','gaussian'

        X = xs  # (5000, 12)
        true_dag = b_  # 存在负权重的邻接矩阵
        for i in range(true_dag.shape[0]):
            for j in range(true_dag.shape[1]):
                if true_dag[i][j] == 0:
                    pass
                else:
                    true_dag[i][j] = 1

        # # 论文2数据
        # type = 'SF'  # or `SF`
        # h = 2  # ER2 when h=5 --> ER5
        # n_nodes = 30
        # n_edges = h * n_nodes
        # method = 'linear'
        # sem_type = 'gauss'
        #
        # if type == 'ER':
        #     weighted_random_dag = DAG.erdos_renyi(n_nodes=n_nodes, n_edges=n_edges,
        #                                           weight_range=(0.5, 2.0), seed=300)
        # elif type == 'SF':
        #     weighted_random_dag = DAG.scale_free(n_nodes=n_nodes, n_edges=n_edges,
        #                                          weight_range=(0.5, 2.0), seed=300)
        # else:
        #     raise ValueError('Just supported `ER` or `SF`.')
        #
        # dataset = IIDSimulation(W=weighted_random_dag, n=2000,
        #                         method=method, sem_type=sem_type)
        # true_dag, X = dataset.B, dataset.X

        X = X.astype(np.float64)  # 改为float64，对应PyTorch的double

        # rl learn
        corl = CORL(encoder_name='transformer',
                  decoder_name='lstm',
                  reward_mode='episodic',
                  reward_regression_type='LR',
                  batch_size=64,
                  input_dim=64,
                  embed_dim=64,
                  iteration=20,
                  device_type='cpu',
                  plot_reward=False)  # episodic 是 CORL1, dense 是 CORL2

        X = X.astype(np.float64)  # 改为float64，对应PyTorch的double
        corl.learn(X)

        # 计算指标  # 论文1数据需要将训练出来的矩阵转置一下
        met = MetricsDAG(corl.causal_matrix.T, true_dag)
        metrics_dict = met.metrics

        # 提取TPR和SHD
        fdr = metrics_dict.get('fdr', np.nan)
        tpr = metrics_dict.get('tpr', np.nan)
        shd = metrics_dict.get('shd', np.nan)

        new_row = pd.DataFrame({'seed': [seed], 'fdr': [fdr], 'tpr': [tpr], 'shd': [shd]})

        # 将新行追加到Excel文件
        if os.path.exists(excel_filename):
            existing_data = pd.read_excel(excel_filename)
            updated_data = pd.concat([existing_data, new_row], ignore_index=True)
            updated_data.to_excel(excel_filename, index=False)
        else:
            new_row.to_excel(excel_filename, index=False)

        results = pd.concat([results, new_row], ignore_index=True)

        print(f"Seed {seed}: FDR = {fdr:.4f}, TPR = {tpr:.4f}, SHD = {shd}")

    except Exception as e:
        print(f"Error with seed {seed}: {e}")
        # 如果出错，记录NaN值
        results = results.append({'seed': seed, 'fdr':np.nan, 'tpr': np.nan, 'shd': np.nan}, ignore_index=True)

# # 保存结果到excel文件
# results.to_excel('./result/corl_data.xlsx', index=False)

# 打印统计摘要
print("\n=== 实验统计摘要 ===")
print(f"平均TPR: {results['tpr'].mean():.4f}")
print(f"TPR标准差: {results['tpr'].std():.4f}")
print(f"平均SHD: {results['shd'].mean():.2f}")
print(f"SHD标准差: {results['shd'].std():.2f}")

# 可选：显示前几次的结果
print("\n=== 前10次实验结果 ===")
print(results)


