# coding = utf-8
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


import torch
import torch.nn as nn  # 导入PyTorch神经网络模块


class EpisodicCritic(nn.Module):
    """
    基于 episodic reward 的 Critic 网络

    参数说明
    ----------
        input_dim: int
            输入特征的维度，通常与状态表示维度相同

        neurons: tuple, 默认 (512, 256, 1)
            各层神经元数量配置，格式为(hidden1, hidden2, output)
            最后一个值必须为1（标量输出）

        activation: nn.Module, 默认 nn.ReLU()
            激活函数，用于隐藏层的非线性变换

        device: torch.device, 可选
            指定计算设备（CPU/GPU）
    """

    def __init__(self, input_dim, neurons=(512, 256, 1),
                 activation=nn.ReLU(), device=None) -> None:
        super(EpisodicCritic, self).__init__()
        # ===== 网络配置参数 =====
        self.input_dim = input_dim  # 输入维度
        self.neurons = neurons  # 各层神经元数 (hidden1, hidden2, output)
        self.output_dim = neurons[-1]  # 输出维度（必须为1）
        self.hidden_units = neurons[:-1]  # 隐藏层配置
        self.activation = activation  # 激活函数
        self.device = device  # 计算设备

        # ===== 可训练参数（环境网络）=====
        # 第一层权重 (input_dim, hidden1)
        # torch.empty 用于创建未初始化张量。它的核心特点是：只分配内存，不初始化值
        # nn.init.xavier_uniform_ 是 PyTorch 中一种常用的神经网络权重初始化方法, 值呈均匀分布
        env_w0 = nn.init.xavier_uniform_(torch.empty(self.input_dim, self.neurons[0], device=self.device))
        self.env_w0 = nn.Parameter(env_w0.requires_grad_(True))  # 设为可训练参数

        # 第二层权重(hidden1, hidden2)
        env_w1 = nn.init.xavier_uniform_(torch.empty(self.neurons[0], self.neurons[1], device=self.device))
        self.env_w1 = nn.Parameter(env_w1.requires_grad_(True))

        # 输出层权重 (hidden2, output_dim=1)
        env_w2 = nn.init.xavier_uniform_(torch.empty(self.neurons[1], self.neurons[-1], device=self.device))
        self.env_w2 = nn.Parameter(env_w2.requires_grad_(True))

        # 偏置项
        env_b1 = torch.tensor([0.], requires_grad=True, device=self.device)
        self.env_b1 = nn.Parameter(env_b1)

        # ===== 非训练参数（目标网络）=====
        # 使用相同初始化但不需要梯度
        self.tgt_w0 = nn.init.xavier_uniform_(torch.empty(self.input_dim, self.neurons[0], device=self.device))
        self.tgt_w1 = nn.init.xavier_uniform_(torch.empty(self.neurons[0], self.neurons[1], device=self.device))
        self.tgt_w2 = nn.init.xavier_uniform_(torch.empty(self.neurons[1], self.neurons[-1], device=self.device))
        self.tgt_b1 = torch.tensor([0.], device=self.device)

    def predict_env(self, stats_x) -> None:
        """
        预测环境奖励值

        参数
        ----------
        stats_x: Tensor
            输入状态特征，形状通常为(batch_size, seq_len, input_dim)
            表示一批序列状态数据

        处理流程：
            1. 断开计算图（避免影响梯度计算）
            2. 三层前向传播计算
            3. 应用激活函数
            4. 存储预测结果到self.prediction_env

        输出说明：
            - 结果存储在self.prediction_env中
            - 最终输出形状为(batch_size, seq_length-1)
        """
        # 从计算图中分离张量, 同时保留其数值数据, 返回一个新张量不再参与梯度计算
        stats_x = stats_x.detach()

        # 第一层计算
        h0 = torch.einsum('ijk, kl->ijl', stats_x, self.env_w0) # 矩阵乘法
        h0 = self.activation(h0)   # 激活函数

        # 第二层计算
        h1 = torch.einsum('ijk, kl->ijl', h0, self.env_w1)
        h1 = self.activation(h1)

        # 输出层计算
        h2 = torch.einsum('ijk, kl->ijl', h1, self.env_w2)
        h2 = self.activation(h2)

        # 添加偏置并调整形状
        # [batch_size, seq_length - 1]
        self.prediction_env = (h2 + self.env_b1).squeeze()

    def predict_tgt(self, stats_y) -> None:
        """预测 target reward"""

        stats_y = stats_y.detach()

        h0 = torch.einsum('ijk, kl->ijl', stats_y, self.tgt_w0)
        h0 = self.activation(h0)

        h1 = torch.einsum('ijk, kl->ijl', h0, self.tgt_w1)
        h1 = self.activation(h1)

        h2 = torch.einsum('ijk, kl->ijl', h1, self.tgt_w2)
        h2 = self.activation(h2)

        self.prediction_tgt = (h2 + self.tgt_b1).squeeze()

    def soft_replacement(self) -> None:
        # 逐层软更新权重
        self.tgt_w0 = 0.95 * self.tgt_w0 + 0.05 * self.env_w0.detach()
        self.tgt_w1 = 0.95 * self.tgt_w1 + 0.05 * self.env_w1.detach()
        self.tgt_w2 = 0.95 * self.tgt_w2 + 0.05 * self.env_w2.detach()
        # 软更新偏置
        self.tgt_b1 = 0.95 * self.tgt_b1 + 0.05 * self.env_b1.detach()


class DenseCritic(nn.Module):
    """
    基于 dense reward 的 Critic 网络(仅一层网络)

    参数说明
    ----------
    input_dim: int
        输入特征维度

    output_dim: int
        隐藏层维度（非最终输出维度）

    device: torch.device, 可选
        计算设备
    """

    def __init__(self, input_dim, output_dim, device=None) -> None:
        super(DenseCritic, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        # 隐藏层（线性层+ReLU激活）
        self.h0 = nn.Sequential(
            nn.Linear(in_features=input_dim, out_features=output_dim,
                      device=device),
            nn.ReLU().to(device=device)
        )

        # 输出层参数初始化（手动定义以便灵活访问）
        # torch.rand 生成均匀分布随机数
        self.w1 = torch.rand(self.output_dim, 1, device=device).requires_grad_(True)
        self.b1 = torch.tensor([0.], requires_grad=True, device=device)

        # 参数列表（便于优化器管理）
        self.params = nn.ParameterList([nn.Parameter(self.w1),
                                        nn.Parameter(self.b1)])

    def predict_reward(self, encoder_output) -> torch.Tensor:
        """针对`dense reward` 预测奖励"""

        # 序列维度平均 (batch_size, seq_len, feature_dim) -> (batch_size, feature_dim)
        frame = torch.mean(encoder_output, 1).detach()  # 疑问：encoder_output？

        # 隐藏层变换
        h0 = self.h0(frame)

        # 线性输出
        prediction = torch.matmul(h0, self.w1) + self.b1

        return prediction.squeeze()

