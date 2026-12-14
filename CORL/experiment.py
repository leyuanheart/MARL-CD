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


import importlib
import numpy as np
import os
os.environ['CASTLE_BACKEND'] = 'pytorch'  # 设置gCastle库的后端为PyTorch--才能导入CORL

# 从gCastle库导入必要组件
from castle.common import Tensor  # 张量数据类型
from castle.metrics import MetricsDAG  # 有向无环图(DAG)的评估指标
from castle.datasets import DAG, IIDSimulation  # 生成DAG和模拟数据的工具


def run_algorithm(algo: str,
                  X: [np.ndarray, Tensor],
                  true_dag: [np.ndarray, Tensor],
                  iteration: int = 2000,
                  device_type: str = 'gpu'):
    """
    运行指定因果发现算法并评估结果

    参数:
        algo (str): 算法名称（如'CORL'）
        X (np.ndarray/Tensor): 观测数据矩阵(n_samples×n_features)
        true_dag (np.ndarray/Tensor): 真实的因果图邻接矩阵
        iteration (int): 算法迭代次数，默认1000
        device_type (str): 计算设备类型('cpu'或'gpu')

    返回:
        MetricsDAG对象: 包含算法结果与真实DAG的对比指标
    """

    # 动态导入castle.algorithms模块
    module = importlib.import_module(f'.algorithms', 'castle')
    # 获取指定算法类
    model = getattr(module, algo)
    # 初始化模型（指定设备和迭代次数）
    model = model(device_type=device_type, iteration=iteration, reward_mode='dense', plot_reward=True)
    # 在数据上训练模型
    model.learn(X)
    # 计算模型输出的因果矩阵与真实DAG的评估指标
    met = MetricsDAG(model.causal_matrix, true_dag)
    print(met.metrics)

if __name__ == '__main__':
    # --- 参数设置 ---
    algorithm = 'CORL'  # 使用的算法名称
    nodes = 30  # 节点数量
    edges = 5 * nodes  # 边数量（按节点数的2倍设置）
    func = 'ER'  # 图生成方法：ER随机图
    method = 'linear'  # 数据生成模型：线性
    sem_type = \
        'gauss'  # 噪声类型：高斯分布

    # --- 生成随机DAG ---
    if func == 'ER':
        # Erdos-Renyi随机图模型--图邻接矩阵
        weighted_random_dag = DAG.erdos_renyi(n_nodes=nodes, n_edges=edges,
                                              weight_range=(0.5, 2.0),   # 边权重范围
                                              seed=300)
    elif func == 'SF':
        # 无标度网络模型--图邻接矩阵
        weighted_random_dag = DAG.scale_free(n_nodes=nodes, n_edges=edges,
                                             weight_range=(0.5, 2.0), seed=300)
    else:
        raise ValueError('Just supported `ER` or `SF`.')  # 仅支持`ER`或`SF`图生成方法

    # --- 生成模拟数据 ---
    dataset = IIDSimulation(W=weighted_random_dag,  # 使用生成的DAG
                            n=3000,                 # 样本量
                            method=method,          # 线性模型
                            sem_type=sem_type       # 高斯噪声
                            )
    # 获取真实DAG的二元邻接矩阵和观测数据
    true_dag, X = dataset.B, dataset.X
    # --- 运行算法并评估 ---
    met = run_algorithm('CORL', X, true_dag)


    # 注：此处pass仅为占位符，实际可添加结果输出或可视化代码
    pass