# -*- coding: utf-8 -*-
"""
观测数据加载与随机子采样模块（提取自 trustworthyAI-master/gcastle/.../rl/torch/data_loader）
"""

import numpy as np
from sklearn.preprocessing import StandardScaler


class DataGenerator(object):
    """
    管理观测数据矩阵 X，并在每轮 RL 迭代中随机有放回抽样 n 个样本，
    重塑为 (d, n) 形状作为编码器输入序列。
    """

    def __init__(self, X, solution_dag=None, normalize_flag=False, transpose_flag=False):
        self.inputdata = np.asarray(X, dtype=np.float32)
        self.datasize, self.d = self.inputdata.shape

        if normalize_flag:
            self.inputdata = StandardScaler().fit_transform(self.inputdata).astype(np.float32)

        if solution_dag is None:
            gtrue = np.zeros([self.d, self.d], dtype=np.int32)
        else:
            gtrue = np.asarray(solution_dag)
            if transpose_flag:
                gtrue = np.transpose(gtrue)

        # true_graph 遵循标准约定：(i, j) = 1 表示存在有向边 i -> j
        self.true_graph = (np.abs(gtrue) > 1e-3).astype(np.int32)

    def gen_instance_graph(self, max_length, dimension, test_mode=False):
        seq = np.random.randint(self.datasize, size=(dimension,))
        input_ = self.inputdata[seq]  # [dimension, d]
        return input_.T  # [d, dimension]

    def train_batch(self, batch_size, max_length, dimension):
        """生成一个 batch 的采样输入，形状为 [batch_size, d, dimension]"""
        seq = np.random.randint(self.datasize, size=(batch_size, dimension))
        # inputdata[seq] -> [batch_size, dimension, d] -> transpose -> [batch_size, d, dimension]
        return np.transpose(self.inputdata[seq], (0, 2, 1)).astype(np.float32)
