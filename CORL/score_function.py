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
import torch.nn.functional as F

from validation import Validation


def episodic_actor_loss(td_target, prediction_env, log_softmax, device=None) -> torch.Tensor:
    """
        计算 episodic reward 模式下的 actor 损失（策略梯度损失）

        参数:
            td_target (torch.Tensor): 时序差分目标值，形状为 [batch_size, seq_len]
                                     表示每个时间步的折扣累计奖励
            prediction_env (torch.Tensor): 环境预测值（critic网络的输出），形状为 [batch_size, seq_len]
            log_softmax (torch.Tensor): 策略网络输出的对数 softmax 概率，形状为 [batch_size, seq_len, action_dim]
            device (torch.device): 指定计算设备（CPU/GPU）

        返回:
            torch.Tensor: 计算得到的actor损失标量值

        数学原理:
            loss = -mean( (td_target - prediction_env.detach()) * log_softmax )
            其中：
            1. advantage = td_target - prediction_env 表示优势函数
            2. 使用 detach() 切断 prediction_env 的梯度反传
            3. 负号是因为要最大化奖励（梯度上升）
        """
    # 确保所有张量在相同设备上
    td_target, prediction_env, log_softmax = Validation.to_device(td_target,
                                                            prediction_env,
                                                            log_softmax,
                                                            device=device)
    # 分离 prediction_env 的梯度（不更新 critic 网络）
    prediction_env_no_grad = prediction_env.detach()

    # 计算优势函数（注意转置匹配维度）
    advantage_no_grad = td_target - prediction_env_no_grad.T

    # 计算每个时间步的损失（优势函数 * 对数概率）
    # 默认切片作用在第一个非批处理维度：[batch_size, sequence_length, action_dim] → [batch_size, sequence_length - 1, action_dim]
    step_loss = advantage_no_grad * log_softmax[:-1]

    # 对所有样本和时间步取平均
    actor_loss = - torch.mean(step_loss)

    return actor_loss


def episodic_critic_loss(td_target, prediction_env, device=None) -> torch.Tensor:
    """
    计算 episodic reward 模式下的 critic 损失（值函数损失）

    参数:
        td_target (torch.Tensor): 时序差分目标值，形状为 [batch_size, seq_len]
        prediction_env (torch.Tensor): critic 网络的预测值，形状为 [batch_size, seq_len]
        device (torch.device): 指定计算设备

    返回:
        torch.Tensor: MSE损失标量值

    数学原理:
        loss = mean( (td_target - prediction_env)^2 )
        最小化预测值与目标值的均方误差
    """

    td_target, prediction_env = Validation.to_device(td_target, prediction_env,
                                                     device=device)
    # 计算优势函数
    advantage = td_target - prediction_env.T

    # 展平后计算均方误差
    td_error = advantage.reshape((-1, 1)).squeeze()
    critic_loss = torch.mean(torch.square(td_error))

    return critic_loss


def dense_actor_loss(reward, avg_baseline, predict_reward, log_softmax,
                     device=None) -> torch.Tensor:
    """
    计算 dense reward 模式下的 actor 损失

    参数:
        reward (torch.Tensor): 实际奖励值，形状为 [batch_size, seq_len]
        avg_baseline (torch.Tensor): 平均基线值（用于降低方差），形状为 [1]
        predict_reward (torch.Tensor): critic 网络的预测奖励，形状为 [batch_size, seq_len, 1]
        log_softmax (torch.Tensor): 策略网络输出的对数概率，形状为 [batch_size, seq_len, action_dim]
        device (torch.device): 指定计算设备

    返回:
        torch.Tensor: actor 损失标量值

    数学原理:
        loss = -mean( (reward - baseline - predict_reward) * log_softmax )
        通过减去baseline和预测值来减少方差
    """

    reward, avg_baseline, predict_reward, log_softmax = Validation.to_device(
        reward, avg_baseline, predict_reward, log_softmax, device=device
    )
    # 分离 predict_reward 的梯度
    predict_reward = predict_reward.detach() # [Batch size, 1]

    # 计算调整后的奖励（实际奖励 - 平均基线 - 预测奖励）
    reward_baseline = reward - avg_baseline - predict_reward

    # 计算策略梯度损失（负号表示梯度上升）
    actor_loss = - torch.mean(reward_baseline * log_softmax, 0)

    return actor_loss


def dense_critic_loss(reward, avg_baseline, predict_reward,
                      device=None) -> torch.Tensor:
    """
    计算 dense reward 模式下的critic损失

    参数:
        reward (torch.Tensor): 实际奖励值，形状为 [batch_size, seq_len]
        avg_baseline (torch.Tensor): 平均基线值，形状为 [1]
        predict_reward (torch.Tensor): critic网络的预测值，形状为 [batch_size, seq_len, 1]
        device (torch.device): 指定计算设备

    返回:
        torch.Tensor: MSE损失标量值

    数学原理:
        loss = MSE(reward - baseline, predict_reward)
        让critic学习预测（奖励 - baseline）的值
    """

    reward, avg_baseline, predict_reward = Validation.to_device(
        reward, avg_baseline, predict_reward, device=device
    )
    # 分离reward的梯度（仅更新critic网络）
    reward = reward.detach()

    # 计算均方误差损失
    critic_loss = F.mse_loss(reward - avg_baseline,  predict_reward)

    return critic_loss

