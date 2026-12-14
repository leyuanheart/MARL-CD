# -*- coding: utf-8 -*-
"""
编码器模块：TransformerEncoder 与 GATEncoder
提取自 trustworthyAI-master/gcastle/.../rl/torch/models/encoder/encoder.py，
并修复了以下原始 PyTorch 移植 Bug：
1. MultiheadAttention / AttnHead 中 softmax 维度错误（dim=0 -> dim=-1）。
2. TransformerEncoder 中 multihead_attention 与 feedforward 使用普通 list 导致参数未注册、
   无法参与反向传播的问题（改为 nn.ModuleList）。
3. BatchNorm1d / MultiheadAttention 通道维度误用 input_dimension 而非 hidden_dim 的问题
   （修复后支持 input_dimension != hidden_dim，如 30 节点实验的 n=128, hidden_dim=64）。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttnHead(nn.Module):
    def __init__(self, in_dim, out_sz, device=None):
        super().__init__()
        self.device = device
        self._seq_fts = nn.Conv1d(in_channels=in_dim, out_channels=out_sz, kernel_size=1, bias=False)
        self._f_1 = nn.Conv1d(in_channels=out_sz, out_channels=1, kernel_size=1)
        self._f_2 = nn.Conv1d(in_channels=out_sz, out_channels=1, kernel_size=1)
        self._ret = nn.Conv1d(in_channels=in_dim, out_channels=out_sz, kernel_size=1)
        self._bias = nn.Parameter(torch.zeros(1))
        if device is not None:
            self.to(device)

    def forward(self, seq, in_drop=0.0, coef_drop=0.0, residual=False):
        # seq: [B, d, C] -> [B, C, d]
        seq_t = seq.permute(0, 2, 1)
        if in_drop != 0.0:
            seq_t = F.dropout(seq_t, p=in_drop, training=self.training)

        seq_fts = self._seq_fts(seq_t)  # [B, out_sz, d]
        f_1 = self._f_1(seq_fts)  # [B, 1, d]
        f_2 = self._f_2(seq_fts)  # [B, 1, d]

        logits = f_1.permute(0, 2, 1) + f_2  # [B, d, d]
        coefs = torch.softmax(F.leaky_relu(logits), dim=-1)  # 修复：沿邻居节点维 softmax

        if coef_drop != 0.0:
            coefs = F.dropout(coefs, p=coef_drop, training=self.training)
        if in_drop != 0.0:
            seq_fts = F.dropout(seq_fts, p=in_drop, training=self.training)

        vals = torch.matmul(coefs, seq_fts.permute(0, 2, 1))  # [B, d, out_sz]
        ret = vals + self._bias

        if residual:
            if seq.shape[-1] != ret.shape[-1]:
                ret = ret + self._ret(seq_t).permute(0, 2, 1)
            else:
                ret = ret + seq

        return F.elu(ret)


class GATEncoder(nn.Module):
    def __init__(self, batch_size, max_length, input_dimension, hidden_dim,
                 num_heads, num_stacks, residual, is_train, device=None):
        super().__init__()
        self.batch_size = batch_size
        self.max_length = max_length
        self.input_dimension = input_dimension
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_stacks = num_stacks
        self.residual = residual
        self.device = device
        self.is_training = is_train

        self.head_hidden_dim = int(self.hidden_dim // self.num_heads)
        self.input_proj = nn.Linear(input_dimension, hidden_dim) if input_dimension != hidden_dim else nn.Identity()

        self.layers = nn.ModuleList([
            nn.ModuleList([AttnHead(hidden_dim, self.head_hidden_dim) for _ in range(num_heads)])
            for _ in range(num_stacks)
        ])
        if device is not None:
            self.to(device)

    def forward(self, inputs):
        h = self.input_proj(inputs)
        for heads in self.layers:
            attns = [head(h, in_drop=0.0, coef_drop=0.0, residual=self.residual) for head in heads]
            h = torch.cat(attns, dim=-1)
        return h


class MultiheadAttention(nn.Module):
    """
    多头自注意力模块（对齐原论文 TF1.x 实现：Q/K/V 线性投影+ReLU -> 缩放点积注意力 -> 残差 -> BatchNorm）
    """

    def __init__(self, hidden_dim, num_units=None, device=None):
        super().__init__()
        if num_units is None:
            num_units = hidden_dim
        self.hidden_dim = hidden_dim
        self.num_units = num_units
        self.device = device

        self.Q_layer = nn.Sequential(nn.Linear(hidden_dim, num_units), nn.ReLU())
        self.K_layer = nn.Sequential(nn.Linear(hidden_dim, num_units), nn.ReLU())
        self.V_layer = nn.Sequential(nn.Linear(hidden_dim, num_units), nn.ReLU())
        self.bn_layer = nn.BatchNorm1d(num_units)
        if device is not None:
            self.to(device)

    def forward(self, inputs, num_heads=16, dropout_rate=0.0, is_training=True):
        # inputs: [B, C, d] -> [B, d, C]
        x = inputs.permute(0, 2, 1)

        Q = self.Q_layer(x)  # [B, d, num_units]
        K = self.K_layer(x)
        V = self.V_layer(x)

        head_dim = self.num_units // num_heads
        Q_ = torch.cat(torch.split(Q, head_dim, dim=2), dim=0)  # [B*H, d, head_dim]
        K_ = torch.cat(torch.split(K, head_dim, dim=2), dim=0)
        V_ = torch.cat(torch.split(V, head_dim, dim=2), dim=0)

        outputs = torch.matmul(Q_, K_.permute(0, 2, 1)) / (head_dim ** 0.5)  # [B*H, d, d]
        # 修复：沿最后一个维度（Key 节点维）进行 softmax
        outputs = torch.softmax(outputs, dim=-1)
        outputs = F.dropout(outputs, p=dropout_rate, training=is_training)

        outputs = torch.matmul(outputs, V_)  # [B*H, d, head_dim]
        outputs = torch.cat(torch.split(outputs, x.shape[0], dim=0), dim=2)  # [B, d, num_units]

        # 残差连接 + BatchNorm
        outputs = (outputs + x).permute(0, 2, 1)  # [B, num_units, d]
        outputs = self.bn_layer(outputs)
        return outputs


class FeedForward(nn.Module):
    """逐位置前馈网络（Conv1d(1) -> ReLU -> Conv1d(1) -> 残差 -> BatchNorm）"""

    def __init__(self, num_units=(256, 64), device=None):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv1d(in_channels=num_units[1], out_channels=num_units[0], kernel_size=1, bias=True)
        self.conv2 = nn.Conv1d(in_channels=num_units[0], out_channels=num_units[1], kernel_size=1, bias=True)
        self.bn_layer1 = nn.BatchNorm1d(num_units[1])
        if device is not None:
            self.to(device)

    def forward(self, inputs):
        outputs = F.relu(self.conv1(inputs))
        outputs = self.conv2(outputs)
        outputs = outputs + inputs
        outputs = self.bn_layer1(outputs)
        return outputs


class TransformerEncoder(nn.Module):
    """
    RL-BIC 默认编码器（对应论文 Section 4）。
    输入：[B, d, input_dimension]
    输出：[B, d, hidden_dim]
    """

    def __init__(self, batch_size, max_length, input_dimension, hidden_dim,
                 num_heads, num_stacks, is_train, device=None):
        super().__init__()
        self.batch_size = batch_size
        self.max_length = max_length
        self.input_dimension = input_dimension
        self.input_embed = hidden_dim
        self.num_heads = num_heads
        self.num_stacks = num_stacks
        self.device = device
        self.is_training = is_train

        self.emb = nn.Parameter(torch.empty(1, self.input_dimension, self.input_embed))
        self.reset_parameters()

        # 修复：通道数为 hidden_dim (self.input_embed)，而非 input_dimension
        self.bn_layer2 = nn.BatchNorm1d(self.input_embed)

        # 修复：使用 nn.ModuleList 注册所有子层，使其正常参与参数更新
        self.multihead_attention = nn.ModuleList([
            MultiheadAttention(self.input_embed, num_units=self.input_embed)
            for _ in range(self.num_stacks)
        ])
        self.feedforward = nn.ModuleList([
            FeedForward(num_units=(4 * self.input_embed, self.input_embed))
            for _ in range(self.num_stacks)
        ])

        if device is not None:
            self.to(device)

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.emb)

    def forward(self, inputs):
        # inputs: [B, d, input_dimension] -> [B, input_dimension, d]
        x = inputs.permute(0, 2, 1)
        w_embed = self.emb.permute(2, 1, 0)  # [hidden_dim, input_dimension, 1]
        embedded = F.conv1d(x, w_embed, stride=1)  # [B, hidden_dim, d]

        enc = self.bn_layer2(embedded)
        for i in range(self.num_stacks):
            enc = self.multihead_attention[i](
                enc, num_heads=self.num_heads, dropout_rate=0.0, is_training=self.is_training
            )
            enc = self.feedforward[i](enc)

        return enc.permute(0, 2, 1)  # [B, d, hidden_dim]
