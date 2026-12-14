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


import torch
import torch.nn as nn

from _base_network import PointerDecoder


class LSTMDecoder(PointerDecoder):
    """
    LSTM + 指针网络的解码器实现

    继承自PointerDecoder基类，使用LSTM单元处理序列信息，结合指针网络实现序列解码

    属性:
        input_dim: 存储输入维度
        hidden_dim: 存储隐藏层维度
        device: 存储计算设备
        lstm_cell: LSTM单元模块
    """
    def __init__(self, input_dim, hidden_dim, device=None) -> None:
        # 初始化父类PointerDecoder
        super(LSTMDecoder, self).__init__(input_dim=input_dim,
                                          hidden_dim=hidden_dim,
                                          device=device)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.device = device
        self.lstm_cell = nn.LSTMCell(input_size=hidden_dim,
                                     hidden_size=hidden_dim,
                                     device=self.device)

    def forward(self, x) -> tuple:
        """
        前向传播过程

        参数:
            x: 编码器输出，形状为[batch_size, seq_length, input_dim]

        返回:
            tuple: 包含以下元素:
                - actions: 每一步选择的索引 [batch_size, seq_length]
                - mask_scores: 每一步的概率分布 [batch_size, seq_length, seq_length]
                - s_list: 所有步骤的状态向量 [batch_size, seq_length, hidden_dim]
                - h_list: 所有步骤的隐藏状态 [batch_size, seq_length, hidden_dim]
                - c_list: 所有步骤的细胞状态 [batch_size, seq_length, hidden_dim]
        """

        # 获取输入张量的形状信息
        self.batch_size = x.shape[0]
        self.seq_length = x.shape[1]
        self.encoder_output = x  # 保存起来有用

        # 初始状态：对编码器输出在序列维度取平均
        s_i = torch.mean(x, 1)
        # 初始化LSTM的隐藏状态和细胞状态
        hi_ci = (torch.zeros((self.batch_size, self.hidden_dim), device=s_i.device),
                 torch.zeros((self.batch_size, self.hidden_dim), device=s_i.device))
        # 用于存储各时间步信息的列表
        h_list = []  # 存储隐藏状态
        c_list = []  # 存储细胞状态
        s_list = []  # 存储解码器状态
        action_list = []  # 存储每一步的动作(选择的索引)
        prob_list = []  # 存储每一步的概率分布

        # 按时间步循环解码
        for step in range(self.seq_length):
            # 保存当前状态
            h_list.append(hi_ci[0])
            c_list.append(hi_ci[1])
            s_list.append(s_i)

            # 执行单步解码
            s_i, hi_ci, pos, prob = self.step_decode(input=s_i, state=hi_ci)

            # 保存解码结果
            action_list.append(pos)
            prob_list.append(prob)

        # 将列表转换为张量
        h_list = torch.stack(h_list, dim=1).squeeze()  # [Batch,seq_length,hidden]
        c_list = torch.stack(c_list, dim=1).squeeze()  # [Batch,seq_length,hidden]
        s_list = torch.stack(s_list, dim=1).squeeze()  # [Batch,seq_length,hidden]

        # 合并动作和概率
        # Stack visited indices
        actions = torch.stack(action_list, dim=1)  # [Batch,seq_length]
        mask_scores = torch.stack(prob_list, dim=1)  # [Batch,seq_length,seq_length]
        self.mask = torch.zeros(1, device=self.device)  # 初始化mask

        return actions, mask_scores, s_list, h_list, c_list


class MLPDecoder(PointerDecoder):
    """
    多层感知机(MLP) + 指针网络的解码器实现

    继承自PointerDecoder基类，使用简单的MLP代替LSTM处理序列信息

    参数:
        input_dim: 输入维度
        hidden_dim: 隐藏层维度
        device: 计算设备(CPU/GPU)
    """

    def __init__(self, input_dim, hidden_dim, device=None) -> None:
        super(MLPDecoder, self).__init__(input_dim=input_dim,
                                          hidden_dim=hidden_dim,
                                         device=device)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.device = device
        self.mlp = self.feedforward_mlp  # MLP解码器需要的全连接层

    def forward(self, x) -> tuple:
        """
        前向传播过程

        参数:
            x: 编码器输出，形状为[batch_size, seq_length, input_dim]

        返回:
            tuple: 包含以下元素:
                - actions: 每一步选择的索引 [batch_size, seq_length]
                - mask_scores: 每一步的概率分布 [batch_size, seq_length, seq_length]
                - s_list: 所有步骤的状态向量 [batch_size, seq_length, hidden_dim]
        """
        # 获取输入张量的形状信息
        self.batch_size = x.shape[0]
        self.seq_length = x.shape[1]
        self.encoder_output = x

        # 初始状态：对编码器输出在序列维度取平均
        s_i = torch.mean(x, 1)

        # 用于存储各时间步信息的列表
        s_list = []  # 存储解码器状态
        action_list = []  # 存储每一步的动作(选择的索引)
        prob_list = []  # 存储每一步的概率分布

        # 按时间步循环解码
        for step in range(self.seq_length):
            s_list.append(s_i)  # 保存当前状态

            # 执行单步解码(不使用LSTM，state参数为None)
            s_i, _, pos, prob = self.step_decode(input=s_i, state=None)

            # 保存解码结果
            action_list.append(pos)
            prob_list.append(prob)

        # 将状态列表转换为张量
        s_list = torch.stack(s_list, dim=1).squeeze()  # [Batch,seq_length,hidden]

        # 合并动作和概率
        # Stack visited indices
        actions = torch.stack(action_list, dim=1)  # [Batch,seq_length]
        mask_scores = torch.stack(prob_list, dim=1)  # [Batch,seq_length,seq_length]
        self.mask = torch.zeros(1, device=self.device)   # 初始化mask

        return actions, mask_scores, s_list, s_list, s_list
