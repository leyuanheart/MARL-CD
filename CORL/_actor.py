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
from torch import Tensor

# 导入自定义的编码器和解码器模块
from encoders import LSTMEncoder, TransformerEncoder, MLPEncoder
from decoders import LSTMDecoder, MLPDecoder


class Actor(object):
    """
    使用强化学习的 Actor-Critic 算法框架设计 Actor 类

    主要包含两个核心组件：
    1. Encoder : 将观测数据映射为嵌入空间 S={s1, · · · , sd}.
    2. Decoder : 将状态空间 S^(S_hat) 映射到动作空间 A.

    参数
    ----------
    input_dim: int
        输入数据的维度, 变量个数/ DAG 节点个数.
    embed_dim: int,默认: 256
        嵌入空间 S 的维度.
    encoder_blocks: int, 默认: 3
        当 `encoder`='transformer' 时有效,
        为 Transformer 编码器的神经网络结构而设计,每个 block 由一个多头注意力网络和前馈神经网络组成.
    encoder_heads: int, 默认: 8
        当 `encoder`='transformer' 时有效,
        多头注意力网络的头数.
    encoder_name: str, 默认: 'transformer'
        编码器类型选择，支持以下选项：
        - 'transformer': 基于自注意力机制的编码器
        - 'lstm': 基于长短期记忆网络的编码器
        - 'mlp': 基于多层感知机的编码器
    decoder_name: str, 默认: 'lstm'
        解码器类型选择，支持以下选项：
        - 'lstm': 基于LSTM的解码器，适合序列决策
        - 'mlp': 基于多层感知机的解码器，结构更简单
    """

    ENCODER_HIDDEN_DIM = 1024  # 编码器隐藏层维度

    def __init__(self, input_dim, embed_dim=256,
                 encoder_name='transformer',
                 encoder_blocks=3,
                 encoder_heads=8,
                 decoder_name='lstm',
                 device=None) -> None:

        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.encoder_blocks = encoder_blocks
        self.encoder_heads = encoder_heads
        self.encoder_name = encoder_name
        self.decoder_name = decoder_name
        self.device = device

        # 实例化编码器和解码器
        self._instantiation()

    def _instantiation(self):
        """
        私有方法：根据配置实例化编码器和解码器

        实现细节：
            1. 编码器选择逻辑：
                - transformer: 使用自注意力机制，适合捕捉全局依赖
                - lstm: 适合序列数据，具有记忆功能
                - mlp: 结构简单，计算效率高
            2. 解码器选择逻辑：
                - lstm: 适合序列决策任务
                - mlp: 结构简单，适合非序列决策

        异常处理：
            - 当输入不支持的编码器/解码器类型时，抛出ValueError
        """
        # ===== 编码器实例化 =====
        # .lower() 用于将字符串中的所有大写字母转换为小写字母
        if self.encoder_name.lower() == 'transformer':
            # Transformer编码器：适合处理图结构数据
            self.encoder = TransformerEncoder(input_dim=self.input_dim,
                                              embed_dim=self.embed_dim,
                                              hidden_dim=self.ENCODER_HIDDEN_DIM,
                                              heads=self.encoder_heads,
                                              blocks=self.encoder_blocks,
                                              device=self.device)
        elif self.encoder_name.lower() == 'lstm':
            # LSTM编码器：适合序列数据
            self.encoder = LSTMEncoder(input_dim=self.input_dim,
                                embed_dim=self.embed_dim,
                                device=self.device)
        elif self.encoder_name.lower() == 'mlp':
            # MLP编码器：简单前馈网络
            self.encoder = MLPEncoder(input_dim=self.input_dim,
                              embed_dim=self.embed_dim,
                              hidden_dim=self.ENCODER_HIDDEN_DIM,
                              device=self.device)
        else:
            # 非法编码器类型处理
            raise ValueError(f'Invalid encoder type, expected one of '
                             f'[`transformer`, `lstm`, `mlp`], but got'
                             f'``{self.encoder_name}``.')

        # ===== 解码器实例化 =====
        if self.decoder_name.lower() == 'lstm':
            # LSTM解码器：适合生成序列决策
            self.decoder = LSTMDecoder(input_dim=self.embed_dim,
                                hidden_dim=self.embed_dim,
                                device=self.device)
        elif self.decoder_name.lower() == 'mlp':
            # MLP解码器：简单前馈网络
            self.decoder = MLPDecoder(input_dim=self.embed_dim,
                              hidden_dim=self.embed_dim,
                              device=self.device)
        else:
            # 非法解码器类型处理
            raise ValueError(f'Invalid decoder type, expected one of '
                             f'[`lstm`, `mlp`], but got ``{self.decoder_name}``.')

    def encode(self, input) -> torch.Tensor:
        """
        从 X 中抽取一批样本，编码为 S 并计算初始状态 ˆs0

        参数
        ----------
        input: Tensor
            来自 X 的一批样本

        返回
        -------
        out: Tensor
            encoder_output.形状为 (batch_size, n_nodes, embed_dim)
            编码器输出，形状为(batch_size, n_nodes, embed_dim)
            其中：
            - batch_size: 批处理大小
            - n_nodes: 节点/变量数量
            - embed_dim: 嵌入维度
        """

        self.encoder_output = self.encoder(input)

        return self.encoder_output

    def decode(self, input) -> torch.Tensor:
        """
        将状态空间 ˆS 映射为动作空间 A.

        参数
        ----------
        input: Tensor
            形状为(batch_size, n_nodes, input_dim)
            来自 X 的一批样本, 通常是编码器的输出.

        返回
        -------
        out: tuple
            (actions, mask_scores, s_list, h_list, c_list)
                1. actions: (batch_size, n_nodes) : 生成的动作序列，表示每一步的选择
                2. mask_scores: (batch_size, n_nodes, n_nodes) : 注意力掩码分数，反映节点间的重要性
                3. s_list: (batch_size, n_nodes, embed_dim) : LSTM的输入状态序列（如使用MLP解码器可能为None）
                4. h_list: (batch_size, n_nodes, embed_dim) : LSTM的隐藏状态序列
                5. c_list: (batch_size, n_nodes, embed_dim) : LSTM的记忆细胞状态序列
        """

        outputs = self.decoder(input)

        return outputs
