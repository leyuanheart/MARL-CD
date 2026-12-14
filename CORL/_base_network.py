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
from torch.distributions.categorical import Categorical  # 用于生成分类分布


# =============================编码器基类=====================================
class BaseEncoder(nn.Module):
    """所有编码器的基类，负责将输入数据映射到嵌入空间"""

    # -> None 表示这个 __init__ 方法 没有返回值
    def __init__(self, input_dim, embed_dim, hidden_dim=1024,
                 device=None) -> None :
        super(BaseEncoder, self).__init__()
        if embed_dim is None:
            embed_dim = input_dim  # 默认嵌入维度等于输入维度

        # 核心嵌入层：1D卷积（用于降维/特征提取）→只用于编码器
        # 顺序容器：将多个网络层按顺序组合，数据会依次通过这些层(此处只有一层)
        self.embedding = nn.Sequential(
            nn.Conv1d(in_channels=input_dim,   # 输入通道数（如城市数量）
                      out_channels=embed_dim,  # 输出嵌入维度
                      kernel_size=(1,),        # 1x1卷积（逐点变换）
                      device=device),          # 指定设备（GPU/CPU）
        )
        # 对于 nn.Conv1d
        # 输入必须形如：[batch_size, in_channels, length]
        # 输出必然形如：[batch_size, out_channels, length]

        if self.__class__.__name__ in ['TransformerEncoder', 'MLPEncoder']:
            # 仅Transformer和MLP编码器需要的额外前馈层
            self.feedforward_conv1d = nn.Sequential(
                # 第一层：扩展维度
                nn.Conv1d(in_channels=embed_dim,
                          out_channels=hidden_dim,
                          kernel_size=(1, ),
                          device=device),
                nn.ReLU(),  # 非线性激活

                # 第二层：压缩维度
                nn.Conv1d(in_channels=hidden_dim,
                          out_channels=embed_dim,
                          kernel_size=(1,),
                          device=device),
            )
        # 批归一化层
        self.bn = nn.BatchNorm1d(num_features=embed_dim, device=device)


# ===================== 解码器基类 =====================
class BaseDecoder(nn.Module):
    """所有解码器的基类"""
    def __init__(self, input_dim, hidden_dim, device=None) -> None:
        # input_dim 即是 embed_dim(编码器的输出维度)
        super(BaseDecoder, self).__init__()
        if self.__class__.__name__ == 'MLPDecoder':
            # 仅MLP解码器需要的全连接层
            self.feedforward_mlp = nn.Sequential(
                nn.Linear(in_features=input_dim,
                          out_features=hidden_dim,
                          device=device),
                nn.ReLU(),
                nn.Linear(in_features=hidden_dim,
                          out_features=input_dim,
                          device=device)
            )
        # 批归一化层
        self.bn = nn.BatchNorm1d(num_features=input_dim, device=device)


class PointerDecoder(BaseDecoder):
    """基于注意力机制的指针网络解码器，用于解决序列决策问题（如TSP, Traveling Salesman Problem）"""
    def __init__(self, input_dim, hidden_dim, device=None) -> None:
        super(PointerDecoder, self).__init__(input_dim=input_dim,
                                             hidden_dim=hidden_dim,
                                             device=device)
        self.hidden_dim = hidden_dim
        self.device = device
        self.positions = []  # 记录已访问的位置（用于计算奖励）
        self.mask = torch.zeros(1, device=self.device)  # 掩码（防止重复访问）
        self.mask_scores = []  # 存储掩码分数

        # ----------------- 注意力机制（Glimpse）-----------------
        # Attention mechanism -- glimpse  _encoder_glimpse
        self.conv1d_ref_g = nn.Conv1d(in_channels=input_dim,
                                 out_channels=hidden_dim,
                                 kernel_size=(1,),
                                 device=device)  # 编码器参考转换
        self.w_q_g = nn.Linear(in_features=hidden_dim,
                                out_features=hidden_dim,
                                bias=False,
                                device=device)  # 查询向量变换
        self.v_g = nn.Linear(in_features=hidden_dim,
                             out_features=1,
                             bias=False,
                             device=device)# 评分函数

        # ----------------- 指针机制（Pointer）-----------------
        # Pointer mechanism  _encoder_pointer
        self.conv1d_ref_p = nn.Conv1d(in_channels=input_dim,
                                  out_channels=hidden_dim,
                                  kernel_size=(1,),
                                  device=device)  # 编码器参考转换
        self.w_q_p = nn.Linear(in_features=hidden_dim,
                             out_features=hidden_dim,
                              bias=False,
                              device=device)
        self.v_p = nn.Linear(in_features=hidden_dim,
                           out_features=1,
                           bias=False,
                           device=device)

    def step_decode(self, input, state=None) -> tuple:
        """
        单步解码过程
        参数
        ----------
        input: 编码器输出或上一步的隐藏状态
        state: tuple 或 None
            (h, c) for Pointer and None for MLP

        返回
        -------
        output: tuple: (next_input, new_state, action, masked_scores)

        """

        # --------------- 状态更新 ---------------
        if self.__class__.__name__ == 'LSTMDecoder':
            # 运行这个cell时，需要结合输入和状态
            h, c = self.lstm_cell(input, state)  # LSTM状态更新
            output = h
            state = (h, c)
        elif self.__class__.__name__ == 'MLPDecoder':
            output = self.mlp(input).squeeze()  # MLP直接变换
            # squeeze() 的作用是 移除张量（tensor）中长度为1的维度
        else:
            raise TypeError(f'Supported subclass of PointerDecoder is one of '
                            f'[`LSTMDecoder`, `MLPDecoder`], but got'
                            f'``{self.__class__.__name__}``.')

        # --------------- 指针网络计算 ---------------
        # [batch_size, time_sequence]
        # 用于生成一个 掩码分数（masked scores），表示在序列中每个位置（如城市、单词等）被选中的概率分布
        masked_scores = self.pointer_net(self.encoder_output, output)

        # 生成概率分布并采样动作
        prob = Categorical(logits=masked_scores)  # 分类分布
        action = prob.sample().long()  # 采样动作（如选择下一个城市）,维度为(batch_size,)
        # .long()将采样结果转换为 整数类型

        # 更新掩码（标记已访问位置）
        self.mask = self.mask + F.one_hot(action, self.seq_length)

        # 获取下一步的输入（通过gather选取对应位置的编码）
        # action.reshape(-1, 1, 1)：将 action 从 (batch_size,) 转换为 (batch_size, 1, 1)
        # .repeat(1, 1, self.hidden_dim) 使得 action_index 维度变为 (batch_size, 1, hidden_dim)
        # 例如：tensor([2, 0])→tensor([[[2]], [[0]]])→[[[2, 2, ..., 2]]  # 256个2  [[0, 0, ..., 0]]]  # 256个0
        action_index = action.reshape(-1, 1, 1).repeat(1, 1, self.hidden_dim)
        # torch.gather : 根据索引 action_index，从 encoder_output 的第0维度（batch维度）收集数据

        next_input = torch.gather(self.encoder_output, 0, action_index)[:, 0, :]
        # [:, 0, :] ：压缩多余的维度，将 (batch_size, 1, hidden_dim) 变为 (batch_size, hidden_dim)

        return next_input, state, action, masked_scores

    def pointer_net(self, ref, query) -> torch.Tensor:
        """
        注意力+指针机制的核心计算

        参数
        ----------
        ref: torch.Tensor
            encoder_states
        query: torch.Tensor
            decoder_states
        """

        # --------------- 注意力机制---------------
        # 先变换编码器输出
        # ref 是编码器的输出，维度为(batch_size, seq_len, embed_dim)，
        # n.Conv1d 要求输入形状为 (batch_size, channels, seq_len)，因此需交换维度，后续再交换回来
        encoder_ref_g = self.conv1d_ref_g(
            ref.permute(0, 2, 1)
        ).permute(0, 2, 1)    # Conv1d 默认在最后一维做卷积
        # 维度为(batch_size, seq_len, hidden_dim)

        # 变换查询向量：query: (batch_size, embed_dim)
        # .unsqueeze(1)用于在指定位置（维度1）增加一个长度为1的维度。这个操作不会改变张量的数据，只是改变它的形状
        encoder_query_g = self.w_q_g(query).unsqueeze(1)  # 维度为(batch_size, 1, hidden_dim)

        # 计算注意力分数
        scores_g = torch.mean(
            self.v_g(torch.tanh(encoder_ref_g + encoder_query_g)), dim=-1
        )   # (batch_size, seq_len)

        # 应用掩码并softmax
        # 已标记过的位置，softmax后会很小
        attention_g = F.softmax(scores_g - self.mask * 1e9, dim=-1)  # (batch_size, seq_len)

        # 加权求和得到上下文向量
        # .unsqueeze(2)将 attention_g 从 (batch_size, seq_len) 扩展为 (batch_size, seq_len, 1)，以便与 ref 广播
        # torch.mul 对 ref 的每个特征维度加权(batch_size, seq_len, embed_dim)*(batch_size, seq_len, 1)→(batch_size, seq_len, embed_dim)
        glimpse = torch.mul(ref, attention_g.unsqueeze(2))
        glimpse = torch.sum(glimpse, dim=1) + query  # (batch_size, embed_dim)

        # --------------- 指针机制 ---------------
        encoder_ref_p = self.conv1d_ref_p(
            ref.permute(0, 2, 1)
        ).permute(0, 2, 1)
        encoder_query_p = self.w_q_p(glimpse).unsqueeze(1)
        scores_p = torch.mean(
            self.v_p(torch.tanh(encoder_ref_p + encoder_query_p)), dim=-1
        )
        # MLP解码器的分数缩放（稳定训练）
        if self.__class__.__name__ == 'MLPDecoder':
            scores_p = 10.0 * torch.tanh(scores_p)
        # 最终掩码分数
        masked_scores = scores_p - self.mask * 1e9

        return masked_scores

    def log_softmax(self, input, position, mask, state_0, state_1) -> torch.Tensor:
        """计算对数概率（用于强化学习训练）"""
        # 状态更新（同step_decode）
        if self.__class__.__name__ == 'LSTMDecoder':
            state = state_0, state_1
            h, c = self.lstm_cell(input, state)
            output = h
        elif self.__class__.__name__ == 'MLPDecoder':
            output = self.mlp(input)
        else:
            raise TypeError(f'Supported subclass of PointerDecoder is one of '
                            f'[`LSTMDecoder`, `MLPDecoder`], but got'
                            f'``{self.__class__.__name__}``.')
        # 应用传入的掩码
        self.mask = torch.tensor(mask, dtype=torch.float32, device=self.device)

        # 扩展编码器输出以计算所有位置的分数
        # encoder_output维度为(batch_size, seq_len, embed_dim)
        encoder_output_ex = self.encoder_output.unsqueeze(1)   # (batch_size, 1, seq_len, embed_dim)
        encoder_output_ex = encoder_output_ex.repeat(1, self.seq_length, 1, 1)  # (batch_size, seq_len, seq_len, embed_dim)
        encoder_output_ex = encoder_output_ex.reshape(-1, self.seq_length, self.hidden_dim)  # (batch_size * seq_len, seq_len, embed_dim)

        # 计算分数并获取对数概率
        # encoder_output_ex 为 encoder_states, output 为 decoder_states
        masked_scores = self.pointer_net(encoder_output_ex, output)
        prob = Categorical(logits=masked_scores)     # 定义分类分布,logits 是未归一化的分数，内部会通过 softmax 转换为概率
        #  position:(batch_size, seq_len),在reshape(-1,)后变为(batch_size * seq_len, )
        log_softmax = prob.log_prob(position.reshape(-1,))  # 根据分类分布 prob，计算真实位置的对数概率

        # 重置掩码
        self.mask = torch.zeros(1, device=self.device)

        return log_softmax
