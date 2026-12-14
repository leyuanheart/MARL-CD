# -*- coding: utf-8 -*-
"""
解码器模块：SingleLayerDecoder / BilinearDecoder / NTNDecoder / TransformerDecoder
提取自 trustworthyAI-master/gcastle/.../rl/torch/models/decoder/decoder.py，
修复了采样张量 requires_grad 误设、constant bias 冻结、TransformerDecoder softmax 维度等问题，
并向量化对角线自环掩码以加速前向采样。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as distr

from ..encoder.encoder import MultiheadAttention, FeedForward


def _init_bias_param(bias_initial_value, use_bias_constant):
    if bias_initial_value is None or bias_initial_value is False:
        init_val = float(torch.randn(1).item())
    else:
        init_val = float(bias_initial_value)
    param = nn.Parameter(torch.tensor([init_val], dtype=torch.float32), requires_grad=(not use_bias_constant))
    return param


def _sample_from_logits(logits, max_length):
    """向量化掩蔽对角线自环并进行伯努利采样，返回 (samples, masked_logits, entropy)"""
    diag_mask = torch.eye(max_length, device=logits.device, dtype=logits.dtype).unsqueeze(0)  # [1, d, d]
    masked_logits = logits - 1e8 * diag_mask
    prob = distr.Bernoulli(logits=masked_logits)
    samples = prob.sample()  # [B, d, d], 无梯度（REINFORCE 梯度经由 masked_logits 反向传播）
    entropy = prob.entropy()  # [B, d, d]
    return samples, masked_logits, entropy


class SingleLayerDecoder(nn.Module):
    """
    单层解码器（论文 Section 4 默认最优解码器）：
        g_ij = u^T tanh(W_1 enc_i + W_2 enc_j) [+ c_tilde]
    """

    def __init__(self, batch_size, max_length, input_dimension, input_embed,
                 decoder_hidden_dim, decoder_activation, use_bias,
                 bias_initial_value, use_bias_constant, is_train, device=None):
        super().__init__()
        self.batch_size = batch_size
        self.max_length = max_length
        self.input_dimension = input_dimension
        self.input_embed = input_embed
        self.decoder_hidden_dim = decoder_hidden_dim
        self.decoder_activation = decoder_activation
        self.use_bias = use_bias
        self.use_bias_constant = use_bias_constant
        self.is_training = is_train
        self.device = device

        if decoder_activation == 'tanh':
            self.activation = nn.Tanh()
        elif decoder_activation == 'relu':
            self.activation = nn.ReLU()
        elif decoder_activation == 'none':
            self.activation = nn.Identity()
        else:
            raise NotImplementedError(f'Decoder activation {decoder_activation} not supported')

        self._wl = nn.Parameter(torch.empty(self.input_embed, self.decoder_hidden_dim))
        self._wr = nn.Parameter(torch.empty(self.input_embed, self.decoder_hidden_dim))
        self._u = nn.Parameter(torch.empty(self.decoder_hidden_dim, 1))
        self._l = _init_bias_param(bias_initial_value, use_bias_constant)

        nn.init.xavier_uniform_(self._wl)
        nn.init.xavier_uniform_(self._wr)
        nn.init.xavier_uniform_(self._u)

        if device is not None:
            self.to(device)

    def forward(self, encoder_output):
        # encoder_output: [B, d, input_embed]
        dot_l = torch.einsum('ijk,kl->ijl', encoder_output, self._wl)  # [B, d, dh]
        dot_r = torch.einsum('ijk,kl->ijl', encoder_output, self._wr)  # [B, d, dh]

        # 广播相加得到 [B, d, d, dh]
        final_sum = self.activation(dot_l.unsqueeze(2) + dot_r.unsqueeze(1))
        logits = torch.einsum('ijkl,l->ijk', final_sum, self._u.view(-1))  # [B, d, d]

        if self.use_bias:
            logits = logits + self._l

        return _sample_from_logits(logits, self.max_length)


class BilinearDecoder(nn.Module):
    """双线性解码器：g_ij = enc_i^T W enc_j [+ c_tilde]"""

    def __init__(self, batch_size, max_length, hidden_dim, use_bias,
                 bias_initial_value, use_bias_constant, is_train, device=None):
        super().__init__()
        self.max_length = max_length
        self.use_bias = use_bias
        self._W = nn.Parameter(torch.empty(hidden_dim, hidden_dim))
        self._l = _init_bias_param(bias_initial_value, use_bias_constant)
        nn.init.xavier_uniform_(self._W)
        if device is not None:
            self.to(device)

    def forward(self, encoder_output):
        logits = torch.einsum('ijk,kn,imn->ijm', encoder_output, self._W, encoder_output)
        if self.use_bias:
            logits = logits + self._l
        return _sample_from_logits(logits, self.max_length)


class NTNDecoder(nn.Module):
    """神经张量网络解码器（Appendix A）"""

    def __init__(self, batch_size, max_length, hidden_dim,
                 decoder_hidden_dim, decoder_activation, use_bias,
                 bias_initial_value, use_bias_constant, is_train, device=None):
        super().__init__()
        self.max_length = max_length
        self.decoder_hidden_dim = decoder_hidden_dim
        self.use_bias = use_bias

        if decoder_activation == 'tanh':
            self.activation = nn.Tanh()
        elif decoder_activation == 'relu':
            self.activation = nn.ReLU()
        elif decoder_activation == 'none':
            self.activation = nn.Identity()
        else:
            raise NotImplementedError(f'Decoder activation {decoder_activation} not supported')

        self._w = nn.Parameter(torch.empty(hidden_dim, hidden_dim, decoder_hidden_dim))
        self._wl = nn.Parameter(torch.empty(hidden_dim, decoder_hidden_dim))
        self._wr = nn.Parameter(torch.empty(hidden_dim, decoder_hidden_dim))
        self._u = nn.Parameter(torch.empty(decoder_hidden_dim, 1))
        self._b = nn.Parameter(torch.empty(decoder_hidden_dim, 1))
        self._l = _init_bias_param(bias_initial_value, use_bias_constant)

        for p in (self._w, self._wl, self._wr, self._u, self._b):
            nn.init.xavier_uniform_(p)

        if device is not None:
            self.to(device)

    def forward(self, encoder_output):
        dot_l = torch.einsum('ijk,kl->ijl', encoder_output, self._wl)
        dot_r = torch.einsum('ijk,kl->ijl', encoder_output, self._wr)
        linear_sum = dot_l.unsqueeze(2) + dot_r.unsqueeze(1)
        bilinear_product = torch.einsum('ijk,knl,imn->ijml', encoder_output, self._w, encoder_output)
        final_sum = self.activation(bilinear_product + linear_sum + self._b.view(-1))
        logits = torch.einsum('ijkl,l->ijk', final_sum, self._u.view(-1))
        if self.use_bias:
            logits = logits + self._l
        return _sample_from_logits(logits, self.max_length)


class TransformerDecoder(nn.Module):
    """Transformer 解码器（Appendix A）"""

    def __init__(self, batch_size, max_length, hidden_dim,
                 num_heads, num_stacks, is_train, device=None):
        super().__init__()
        self.max_length = max_length
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_stacks = num_stacks
        self.is_training = is_train

        self.emb = nn.Parameter(torch.empty(1, hidden_dim, hidden_dim))
        nn.init.xavier_uniform_(self.emb)
        self.bn_layer = nn.BatchNorm1d(hidden_dim)
        self.conv1 = nn.Conv1d(in_channels=hidden_dim, out_channels=max_length, kernel_size=1, bias=True)

        self.attns = nn.ModuleList([MultiheadAttention(hidden_dim, hidden_dim) for _ in range(num_stacks)])
        self.ffns = nn.ModuleList([FeedForward(num_units=(hidden_dim, hidden_dim)) for _ in range(num_stacks)])

        if device is not None:
            self.to(device)

    def forward(self, inputs):
        x = inputs.permute(0, 2, 1)
        w_embed = self.emb.permute(2, 1, 0)
        enc = self.bn_layer(F.conv1d(x, w_embed, stride=1))
        for i in range(self.num_stacks):
            enc = self.attns[i](enc, num_heads=self.num_heads, dropout_rate=0.0, is_training=self.is_training)
            enc = self.ffns[i](enc)
        logits = self.conv1(enc).permute(0, 2, 1)  # [B, d, d]
        return _sample_from_logits(logits, self.max_length)
