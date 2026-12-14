# -*- coding: utf-8 -*-
"""
Critic 参数化基线网络（对应论文 Section 5.2：2 层前馈 ReLU 网络）
提取自 trustworthyAI-master/gcastle/.../rl/torch/models/critic.py，
修复了输入维度误用 input_dimension 而非 hidden_dim 的问题。
"""

import torch
import torch.nn as nn


class Critic(nn.Module):
    def __init__(self, batch_size, max_length, input_dimension, hidden_dim,
                 init_baseline, device=None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.init_baseline = init_baseline

        layer0 = nn.Linear(in_features=hidden_dim, out_features=hidden_dim)
        nn.init.xavier_uniform_(layer0.weight)
        self.h0_layer = nn.Sequential(layer0, nn.ReLU())

        self.layer1 = nn.Linear(in_features=hidden_dim, out_features=1)
        nn.init.xavier_uniform_(self.layer1.weight)
        self.layer1.bias.data.fill_(float(init_baseline))

        if device is not None:
            self.to(device)

    def forward(self, encoder_output):
        # encoder_output: [B, d, hidden_dim] -> 平均池化为 [B, hidden_dim]
        frame = torch.mean(encoder_output.detach(), dim=1)
        h0 = self.h0_layer(frame)
        h1 = self.layer1(h0)
        self.predictions = h1.squeeze(-1)  # [B]
        return self.predictions
