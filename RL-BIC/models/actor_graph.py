# -*- coding: utf-8 -*-
"""
RL-BIC Actor-Critic 算法封装（对应论文 Section 5.2）
提取自 trustworthyAI-master/gcastle/.../rl/torch/models/actor_graph.py，
修复了以下关键 Bug：
1. 原 gCastle 代码每次前向传播都在 build_critic() 中重新创建 Critic 实例，导致 Critic 从未训练；
2. 分离 Actor 与 Critic 优化器及学习率调度，严格对齐原论文 TF1.x 实现（train_step1 / train_step2）。
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import TransformerEncoder, GATEncoder
from .decoder import TransformerDecoder, SingleLayerDecoder, BilinearDecoder, NTNDecoder
from .critic import Critic


class Actor(object):
    _logger = logging.getLogger(__name__)

    def __init__(self,
                 hidden_dim,
                 max_length,
                 num_heads,
                 num_stacks,
                 residual,
                 encoder_type,
                 decoder_type,
                 decoder_activation,
                 decoder_hidden_dim,
                 use_bias,
                 use_bias_constant,
                 bias_initial_value,
                 batch_size,
                 input_dimension,
                 lr1_start,
                 lr1_decay_step,
                 lr1_decay_rate,
                 alpha,
                 init_baseline,
                 device,
                 is_train=True):
        self.input_dimension = input_dimension
        self.hidden_dim = hidden_dim
        self.batch_size = batch_size
        self.max_length = max_length
        self.num_heads = num_heads
        self.num_stacks = num_stacks
        self.residual = residual
        self.alpha = alpha
        self.init_baseline = init_baseline
        self.lr1_start = lr1_start
        self.lr1_decay_rate = lr1_decay_rate
        self.lr1_decay_step = lr1_decay_step
        self.encoder_type = encoder_type
        self.decoder_type = decoder_type
        self.decoder_activation = decoder_activation
        self.decoder_hidden_dim = decoder_hidden_dim
        self.use_bias = use_bias
        self.use_bias_constant = use_bias_constant
        self.bias_initial_value = bias_initial_value
        self.is_train = is_train
        self.device = device

        # 滑动平均基线
        self.avg_baseline = torch.tensor(float(self.init_baseline), dtype=torch.float32, device=self.device)

        # 编码器
        if self.encoder_type == 'TransformerEncoder':
            self.encoder = TransformerEncoder(
                batch_size=self.batch_size,
                max_length=self.max_length,
                input_dimension=self.input_dimension,
                hidden_dim=self.hidden_dim,
                num_heads=self.num_heads,
                num_stacks=self.num_stacks,
                is_train=self.is_train,
                device=self.device,
            )
        elif self.encoder_type == 'GATEncoder':
            self.encoder = GATEncoder(
                batch_size=self.batch_size,
                max_length=self.max_length,
                input_dimension=self.input_dimension,
                hidden_dim=self.hidden_dim,
                num_heads=self.num_heads,
                num_stacks=self.num_stacks,
                residual=self.residual,
                is_train=self.is_train,
                device=self.device,
            )
        else:
            raise NotImplementedError(f'Encoder {self.encoder_type} not implemented')

        # 解码器
        if self.decoder_type == 'SingleLayerDecoder':
            self.decoder = SingleLayerDecoder(
                batch_size=self.batch_size,
                max_length=self.max_length,
                input_dimension=self.input_dimension,
                input_embed=self.hidden_dim,
                decoder_hidden_dim=self.decoder_hidden_dim,
                decoder_activation=self.decoder_activation,
                use_bias=self.use_bias,
                bias_initial_value=self.bias_initial_value,
                use_bias_constant=self.use_bias_constant,
                is_train=self.is_train,
                device=self.device,
            )
        elif self.decoder_type == 'TransformerDecoder':
            self.decoder = TransformerDecoder(
                batch_size=self.batch_size,
                max_length=self.max_length,
                hidden_dim=self.hidden_dim,
                num_heads=self.num_heads,
                num_stacks=self.num_stacks,
                is_train=self.is_train,
                device=self.device,
            )
        elif self.decoder_type == 'BilinearDecoder':
            self.decoder = BilinearDecoder(
                batch_size=self.batch_size,
                max_length=self.max_length,
                hidden_dim=self.hidden_dim,
                use_bias=self.use_bias,
                bias_initial_value=self.bias_initial_value,
                use_bias_constant=self.use_bias_constant,
                is_train=self.is_train,
                device=self.device,
            )
        elif self.decoder_type == 'NTNDecoder':
            self.decoder = NTNDecoder(
                batch_size=self.batch_size,
                max_length=self.max_length,
                hidden_dim=self.hidden_dim,
                decoder_hidden_dim=self.decoder_hidden_dim,
                decoder_activation=self.decoder_activation,
                use_bias=self.use_bias,
                bias_initial_value=self.bias_initial_value,
                use_bias_constant=self.use_bias_constant,
                is_train=self.is_train,
                device=self.device,
            )
        else:
            raise NotImplementedError(f'Decoder {self.decoder_type} not implemented')

        # Critic 网络（初始化一次并持续训练）
        self.critic = Critic(
            batch_size=self.batch_size,
            max_length=self.max_length,
            input_dimension=self.input_dimension,
            hidden_dim=self.hidden_dim,
            init_baseline=self.init_baseline,
            device=self.device,
        )

        # 分离 Actor 与 Critic 的 Adam 优化器及指数衰减调度器
        self.actor_params = list(self.encoder.parameters()) + list(self.decoder.parameters())
        self.critic_params = list(self.critic.parameters())

        self.opt_actor = torch.optim.Adam(self.actor_params, lr=self.lr1_start, betas=(0.9, 0.99), eps=1e-7)
        self.opt_critic = torch.optim.Adam(self.critic_params, lr=self.lr1_start, betas=(0.9, 0.99), eps=1e-7)

        decay_gamma = pow(self.lr1_decay_rate, 1.0 / self.lr1_decay_step)
        self.lr_scheduler_actor = torch.optim.lr_scheduler.ExponentialLR(self.opt_actor, gamma=decay_gamma)
        self.lr_scheduler_critic = torch.optim.lr_scheduler.ExponentialLR(self.opt_critic, gamma=decay_gamma)

        self.criterion = nn.MSELoss()

    def build_permutation(self, inputs):
        """前向传播：编码观测序列 -> 解码采样候选邻接矩阵 -> Critic 预测基线"""
        self.input_ = inputs
        self.encoder_output = self.encoder(self.input_)

        graphs_gen, logits_for_rewards, entropy_for_rewards = self.decoder(self.encoder_output)
        self.graphs_ = graphs_gen  # [B, d, d]
        self.graph_batch = torch.mean(graphs_gen, dim=0)  # [d, d]
        self.test_scores = torch.sigmoid(logits_for_rewards)[:2]

        # BCE(logits, A) = -log p(A | s)
        log_probss = F.binary_cross_entropy_with_logits(
            input=logits_for_rewards,
            target=self.graphs_.detach(),
            reduction='none',
        )
        self.log_softmax = torch.mean(log_probss, dim=(1, 2))  # [B]
        self.entropy_regularization = torch.mean(entropy_for_rewards, dim=(1, 2))  # [B]

        # 修复：直接前向调用已初始化的 self.critic，不再覆盖实例
        self.critic(self.encoder_output)

    def build_reward(self, reward_):
        self.reward = reward_.float()
        self.build_optim()

    def build_optim(self):
        # 1. 更新滑动平均基线
        reward_mean = torch.mean(self.reward)
        self.reward_batch = reward_mean.item()
        self.avg_baseline = self.alpha * self.avg_baseline + (1.0 - self.alpha) * reward_mean.detach()

        # 2. 计算优势函数：A = R - avg_baseline - V(s)
        advantage = (self.reward - self.avg_baseline - self.critic.predictions).detach()

        # 3. Actor 策略梯度损失（最小化 advantage * (-log p) - lr * entropy）
        curr_lr = self.lr_scheduler_actor.get_last_lr()[0]
        self.loss1 = torch.mean(advantage * self.log_softmax) - curr_lr * torch.mean(self.entropy_regularization)

        # 4. Critic 均方误差损失
        self.loss2 = self.criterion(self.critic.predictions, (self.reward - self.avg_baseline).detach())

        # 5. 分别反向传播、梯度裁剪并更新
        self.opt_actor.zero_grad()
        self.loss1.backward()
        nn.utils.clip_grad_norm_(self.actor_params, max_norm=1.0, norm_type=2)
        self.opt_actor.step()
        self.lr_scheduler_actor.step()

        self.opt_critic.zero_grad()
        self.loss2.backward()
        nn.utils.clip_grad_norm_(self.critic_params, max_norm=1.0, norm_type=2)
        self.opt_critic.step()
        self.lr_scheduler_critic.step()
