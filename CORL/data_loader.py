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


import numpy as np
import torch
import torch.nn.functional as F


class DataGenerator(object):
    """
    训练数据生成器，用于为因果发现模型生成批量数据

    功能：
    1. 从原始数据集中随机采样生成批量数据
    2. 支持数据归一化处理
    3. 自动处理设备分配（CPU/GPU）

    参数
    ----------
    dataset : array_like
        原始数据集，二维数组形状为 [样本数, 变量数]
    normalize : bool, 默认 False
        是否对数据进行L2归一化处理
    device : torch.device, 可选
        指定数据存放的设备（如 torch.device('cuda')）

    属性
    ----------
    dataset : torch.Tensor
        存储原始数据的张量（自动转换为可求导张量）
    data_size : int
        样本总量
    n_nodes : int
        变量数量（因果发现中的节点数）
    """
    def __init__(self, dataset, normalize=False, device=None) -> None :
        # 转换输入数据为 PyTorch 张量，并设置梯度计算和设备
        self.dataset = dataset
        self.normalize = normalize
        self.device = device
        self.data_size, self.n_nodes = self.dataset.shape  # 获取数据维度
        self.dataset = torch.tensor(self.dataset,
                                    requires_grad=True,   # 允许后续梯度计算
                                    device=self.device)
        # 如果需要，对数据进行L2归一化（沿特征维度）
        if self.normalize:
            self.dataset = F.normalize(self.dataset)  # 默认沿dim=1归一化

    def _draw_single_sample(self, dimension) -> torch.Tensor :
        """
        生成单个样本的特征表示

        参数
        ----------
        dimension : int : 从原始数据中抽取的样本数

        返回
        ----------
        torch.Tensor
            形状为 [n_nodes, dimension] 的张量
            表示用 dimension 个样本描述n_nodes个变量的特征
        """

        # 随机选择样本索引（允许重复采样）
        index = np.random.randint(0, self.data_size, size=dimension)
        single_sample = self.dataset[index]  # [dimension, n_nodes]

        return single_sample.T  # [n_nodes, dimension]

    def draw_batch(self, batch_size, dimension) -> torch.Tensor :
        """
        生成一个批量的训练数据

        参数
        ----------
        batch_size : int
            批量大小（样本数）
        dimension : int
            每个节点的特征维度

        返回
        ----------
        torch.Tensor
            形状为 [batch_size, n_nodes, dimension] 的张量
            表示一个批量的节点特征表示
        """
        batch = []
        for _ in range(batch_size):
            # 生成 dimension 个样本并添加到批次
            single_sample = self._draw_single_sample(dimension=dimension)
            batch.append(single_sample)

        # 堆叠所有样本形成批量张量
        return torch.stack(batch)  # [batch_size, n_nodes, dimension]

