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
import torch.nn.functional as F

from _base_network import BaseEncoder  # 从本地模块导入基础编码器类


class LSTMEncoder(BaseEncoder):
    """
    LSTM编码器，继承自BaseEncoder，用于处理序列数据

    参数
    ----------
    input_dim: int, 输入特征的维度（特征数量）
    embed_dim: int, 隐藏层的特征维度（嵌入维度）
    device: torch.device, optional, 指定运行设备（如CPU或GPU）
    """

    def __init__(self, input_dim, embed_dim, device=None) -> None:
        # 调用父类BaseEncoder的初始化方法
        super(LSTMEncoder, self).__init__(input_dim=input_dim,
                                          embed_dim=embed_dim,
                                          device=device)
        # 初始化参数
        self.input_dim = input_dim
        self.hidden_dim = embed_dim  # LSTM的隐藏层维度与嵌入维度相同
        self.device = device

        # 定义LSTM层
        self.lstm = nn.LSTM(input_size=self.hidden_dim,   # 输入特征维度
                            hidden_size=self.hidden_dim,  # 隐藏状态维度
                            num_layers=1,  # LSTM层数
                            bias=True,  # 是否使用偏置
                            batch_first=True
                            ).to(device=device)  # 将LSTM移动到指定设备
        # PyTorch默认的维度顺序是(sequence_length, batch_size, feature_dim),
        # batch_first=True时, 维度顺序变为(batch_size, sequence_length, feature_dim)

    def forward(self, x) -> torch.Tensor:
        """
        前向传播过程(embedding层+lstm层)

        参数
        ----------
        x: torch.Tensor, 输入张量，形状为[Batch Size, seq_len, Features]

        返回
        ----------
        torch.Tensor, 输出张量，形状为[Batch Size, seq_len, Hidden Dim]
        """
        # 调整输入维度顺序为[Batch Size, Features, seq_len]
        x = x.permute(0, 2, 1)

        # 通过嵌入层（来自父类BaseEncoder）处理输入
        # output 维度为变回[Batch Size, seq_len, embed_dim]
        output = self.embedding(x).permute(0, 2, 1)
        output, (_, _) = self.lstm(output)

        return output


class MLPEncoder(BaseEncoder):
    """
    多层感知机（MLP）编码器，使用1D卷积实现全连接层效果

    参数
    ----------
    input_dim: int, 输入特征的维度
    embed_dim: int, 嵌入/输出维度
    hidden_dim: int, 隐藏层维度
    device: torch.device, optional, 指定运行设备
    """

    def __init__(self, input_dim, embed_dim, hidden_dim,
                 device=None) -> None:
        # 调用父类初始化
        super(MLPEncoder, self).__init__(input_dim=input_dim,
                                         embed_dim=embed_dim,
                                         hidden_dim=hidden_dim,
                                         device=device)
        self.input_dim = input_dim
        self.embed_dim = embed_dim  # 也是输出维度
        self.hidden_dim = hidden_dim
        self.device = device

    def forward(self, x) -> torch.Tensor:
        # 调整输入维度顺序为[Batch Size, Features, seq_len]
        x = x.permute(0, 2, 1)

        # 通过嵌入层处理输入, 维度为[Batch Size, embed_dim, seq_len]
        output = self.embedding(x)

        # 通过父类定义的1D卷积前馈网络处理, 维度为[Batch Size, embed_dim, seq_len]
        output = self.feedforward_conv1d(output)

        # 批标准化并调整维度顺序为[Batch Size, seq_len, embed_dim]
        output = self.bn(output).permute(0, 2, 1)

        return output


class TransformerEncoder(BaseEncoder):
    """Transformer编码器，使用多头注意力机制

    参数
    ----------
    input_dim: int, 输入特征维度
    embed_dim: int, 嵌入/输出维度
    hidden_dim: int, 前馈网络隐藏层维度
    heads: int, optional, 注意力头的数量（默认为8）
    blocks: int, optional, Transformer块的堆叠次数（默认为3）
    device: torch.device, optional, 指定运行设备
    """

    def __init__(self, input_dim, embed_dim, hidden_dim,
                 heads=8, blocks=3, device=None) -> None:
        super(TransformerEncoder, self).__init__(input_dim=input_dim,
                                                 embed_dim=embed_dim,
                                                 hidden_dim=hidden_dim,
                                                 device=device)
        self.input_dim = input_dim
        self.heads = heads
        self.embed_dim = embed_dim  # 也是输出维度
        self.hidden_dim = hidden_dim
        self.blocks = blocks
        self.device = device

        # 定义多头注意力层
        self.attention = MultiHeadAttention(input_dim=embed_dim,  # 输入维度
                                            output_dim=embed_dim,  # 输出维度
                                            heads=heads,  # 注意力头数
                                            dropout_rate=0.0,  # 不使用dropout
                                            device=device)

    def forward(self, x) -> torch.Tensor:

        # 调整输入维度并通过嵌入层
        # 原始 x 维度为 [batch size, seq_len, input_dim]
        x = x.permute(0, 2, 1)  # [batch size, input_dim, seq_len]
        output = self.embedding(x).permute(0, 2, 1)  # [batch size, seq_len, embed_dim]

        # 堆叠多个Transformer块
        for i in range(self.blocks):
            # 多头注意力处理
            enc = self.attention(output)  # [batch size, seq_len, embed_dim]

            # 调整维度并通过前馈网络
            enc = enc.permute(0, 2, 1)  # [batch size, embed_dim, seq_len]
            output = self.feedforward_conv1d(enc)  # [batch size, embed_dim, seq_len]

            # 残差连接
            output += enc

            # 批标准化并调整维度
            output = self.bn(output).permute(0, 2, 1)  # [batch size, seq_len, embed_dim]

        return output


class MultiHeadAttention(nn.Module):
    """
    多头注意力机制实现

    参数
    ----------
    input_dim: int,  输入特征维度
    output_dim: int, 输出特征维度
    heads: int, 注意力头的数量（默认为8）
    dropout_rate: float, int, dropout概率（默认为0.1）
        若非 0, 对每个 LSTM 层(除最后一层)的输出增加一个 `Dropout` 层
        默认为 0. dropout值的范围是 (0.0, 1.0).
    device: torch.device, optional, 指定运行设备
    """

    def __init__(self, input_dim, output_dim, heads=8, dropout_rate=0.1,
                 device=None) -> None:
        super(MultiHeadAttention, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.heads = heads
        self.dropout_rate = dropout_rate
        self.device = device

        # 定义Q、K、V的线性变换层
        self.w_q = nn.Sequential(
            nn.Linear(in_features=input_dim,
                      out_features=output_dim,
                      device=device),
            nn.ReLU().to(device=device)
        )
        self.w_k = nn.Sequential(
            nn.Linear(in_features=input_dim,
                      out_features=output_dim,
                      device=device),
            nn.ReLU().to(device=device)
        )
        self.w_v = nn.Sequential(
            nn.Linear(in_features=input_dim,
                      out_features=output_dim,
                      device=device),
            nn.ReLU().to(device=device)
        )
        # 定义批标准化层
        self.bn = nn.BatchNorm1d(num_features=output_dim, device=device)

    def forward(self, x) -> torch.Tensor:
        # 计算Q、K、V
        Q = self.w_q(x)  # [batch_size, seq_length, n_hidden]
        K = self.w_k(x)
        V = self.w_v(x)

        # 分割和拼接多头
        Q_ = torch.cat(torch.split(Q,
                                   split_size_or_sections=Q.shape[2]//self.heads,
                                   dim=2),
                       dim=0)  # [num_heads*batch_size, seq_length, n_hidden/num_heads]
        K_ = torch.cat(torch.split(K,
                                   split_size_or_sections=K.shape[2]//self.heads,
                                   dim=2),
                       dim=0)  # [num_heads*batch_size, seq_length, n_hidden/num_heads]
        V_ = torch.cat(torch.split(V,
                                   split_size_or_sections=V.shape[2]//self.heads,
                                   dim=2),
                       dim=0)  # [num_heads*batch_size, seq_length, n_hidden/num_heads]

        # 计算注意力分数 [num_heads*batch_size, seq_length, seq_length]
        output = torch.matmul(Q_, K_.permute(0, 2, 1))

        # 缩放注意力分数
        output = output / (K_.shape[-1] ** 0.5)

        # 使用softmax计算注意力权重  # [num_heads*batch_size, seq_length, seq_length]
        output = F.softmax(output, dim=1)

        # 应用dropout
        output = F.dropout(output, p=self.dropout_rate)

        # # 计算加权和 # [num_heads*batch_size, seq_length, n_hidden/num_heads]
        output = torch.matmul(output, V_)

        # 恢复原始形状 [batch_size, seq_length, n_hidden]
        output = torch.cat(torch.split(output,
                                       split_size_or_sections=output.shape[0]//self.heads,
                                       dim=0),
                           dim=2)

        # 残差连接
        output += x  # [batch_size, seq_length, n_hidden]

        # 批标准化
        # PyTorch的 nn.BatchNorm1d 默认对第1维（C通道维）进行归一化, 因此需要先调整维度
        output = self.bn(output.permute(0, 2, 1)).permute(0, 2, 1)

        return output
