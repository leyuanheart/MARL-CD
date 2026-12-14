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


import os
import logging
import platform
import random
from tqdm import tqdm
import numpy as np
import torch
import matplotlib.pyplot as plt  # 添加matplotlib用于绘图

from base import BaseLearner, Tensor
import consts
from _actor import Actor
from _reward import Reward
from _critic import EpisodicCritic, DenseCritic
import score_function as Score_Func
from data_loader import DataGenerator
from graph_analysis import get_graph_from_order, pruning_by_coef
from graph_analysis import pruning_by_coef_2nd
from validator import check_args_value

def set_seed(seed):
    """

    参考来自:
    - https://stackoverflow.com/questions/38469632/tensorflow-non-repeatable-results
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        os.environ['PYTHONHASHSEED'] = str(seed)
    except:
        pass


class CORL(BaseLearner):
    """
    基于变量序和强化学习的因果发现算法

    一种基于强化学习和顺序的算法，改进了之前基于RL的方法的效率和可扩展性，
    包含使用"episodic"奖励类型的CORL1和使用"dense"奖励类型的CORL2

    参考文献
    ----------
    https://arxiv.org/abs/2105.06631

    参数
    ----------
    1.batch_size: int, 默认: 64 : 训练批次大小
    2.input_dim: int, 默认: 64 : 输入数据的维度
    3.embed_dim: int, 默认: 256 : 嵌入层输出的维度
    4.normalize: bool, 默认: False : 是否对输入数据进行归一化

    5.encoder_name: str, 默认: 'transformer' : 编码器名称，可选['transformer', 'lstm', 'mlp']
    6.encoder_heads: int, 默认: 8 : transformer编码器的多头注意力头数
    7.encoder_blocks: int, 默认: 3 : 编码器的块数
    8.encoder_dropout_rate: float, 默认: 0.1 : 编码器的dropout率

    9.decoder_name: str, 默认: 'lstm' : 解码器名称，可选['lstm', 'mlp']

    10.reward_mode: str, 默认: 'episodic' :奖励模式，'episodic'或'dense'
    11.reward_score_type: str, 默认: 'BIC' : 评分函数类型
    12.reward_regression_type: str, 默认: 'LR' : 回归函数类型，可选['LR', 'QR']
    13.reward_gpr_alpha: float, 默认: 1.0 : GPR的alpha参数

    14.iteration: int, 默认: 5000 : 训练迭代次数
    15.lambda_iter_num: int, 默认: 500 : lambda迭代次数
    16.actor_lr: float, 默认: 1e-4 : Actor网络的学习率，包括编码器和解码器
    17.critic_lr: float, 默认: 1e-3 : Critic网络的学习率
    18.alpha: float, 默认: 0.99 : 评分函数的alpha参数，包括dense_actor_loss和dense_critic_loss
    19.init_baseline: float, 默认: -1.0 : 评分函数的初始化基线，包括dense_actor_loss和dense_critic_loss
    20.random_seed: int, 默认: 0 : 所有随机过程的随机种子

    21.device_type: str, 默认: cpu : 设备类型，'cpu'或'gpu'
    22.device_ids: int or str, 默认 None :
        CUDA设备ID，当use_gpu为True时有效
        对于单设备模块，device_ids可以是int或str，如0或'0'
        对于多设备模块，device_ids必须是str，格式如'0,1'

    示例（实验）
    --------
    >>> from castle.algorithms.gradient.corl.torch import CORL
    >>> from castle.datasets import load_dataset
    >>> from castle.common import GraphDAG
    >>> from castle.metrics import MetricsDAG
    >>> X, true_dag, _ = load_dataset('IID_Test')
    >>> n = CORL()  # 模型定义
    >>> n.learn(X)  # 模型训练
    >>> GraphDAG(n.causal_matrix, true_dag)
    >>> met = MetricsDAG(n.causal_matrix, true_dag)  # 评估指标
    >>> print(met.metrics)
    """

    @check_args_value(consts.CORL_VALID_PARAMS)  # 验证下面的参数值是否有效
    def __init__(self, batch_size=64, input_dim=100, embed_dim=256,
                 normalize=False,
                 encoder_name='transformer',
                 encoder_heads=8,
                 encoder_blocks=3,
                 encoder_dropout_rate=0.1,
                 decoder_name='lstm',
                 reward_mode='episodic',
                 reward_score_type='BIC',
                 reward_regression_type='LR',
                 reward_gpr_alpha=1.0,
                 iteration=10000,
                 lambda_iter_num=500,
                 actor_lr=1e-4,
                 critic_lr=1e-3,
                 alpha=0.99,   # 评分函数的alpha参数
                 init_baseline=-1.0,
                 random_seed=0,
                 device_type='cpu',
                 device_ids=0,
                 plot_reward=False,  # 新增参数：是否绘制奖励曲线
                 plot_save_path=None  # 新增参数：图像保存路径
                 ):
        super(CORL, self).__init__()
        # 初始化所有参数
        self.batch_size             = batch_size
        self.input_dim              = input_dim
        self.embed_dim              = embed_dim
        self.normalize              = normalize
        self.encoder_name           = encoder_name
        self.encoder_heads          = encoder_heads
        self.encoder_blocks         = encoder_blocks
        self.encoder_dropout_rate   = encoder_dropout_rate
        self.decoder_name           = decoder_name
        self.reward_mode            = reward_mode
        self.reward_score_type      = reward_score_type
        self.reward_regression_type = reward_regression_type
        self.reward_gpr_alpha       = reward_gpr_alpha
        self.iteration              = iteration
        self.lambda_iter_num        = lambda_iter_num
        self.actor_lr               = actor_lr
        self.critic_lr              = critic_lr
        self.alpha                  = alpha
        self.init_baseline          = init_baseline
        self.random_seed            = random_seed
        self.device_type            = device_type
        self.device_ids             = device_ids
        self.plot_reward = plot_reward  # 新增参数
        self.plot_save_path = plot_save_path  # 新增参数

        # 初始化奖励记录列表
        self.reward_history = []
        self.max_reward_history = []

        # 如果是dense奖励模式，初始化平均基线
        if reward_mode == 'dense':
            self.avg_baseline = torch.tensor(init_baseline, requires_grad=False)

        # 简化
        # # 检查GPU是否可用
        # if torch.cuda.is_available():
        #     logging.info('GPU is available.')
        # else:
        #     logging.info('GPU is unavailable.')
        #     if self.device_type == 'gpu':
        #         raise ValueError("GPU is unavailable, "
        #                          "please set device_type = 'cpu'.")

        # 设置设备类型
        if self.device_type == 'gpu':
            if self.device_ids:
                os.environ['CUDA_VISIBLE_DEVICES'] = str(self.device_ids)  # 设置哪些 GPU 可以被 CUDA 识别和使用
            device = torch.device('cuda')
        else:
            device = torch.device('cpu')
        self.device = device

    def plot_reward_curve(self):
        """
        绘制奖励曲线
        """
        if not self.reward_history:
            logging.warning("No reward data to plot.")
            return

        plt.figure(figsize=(10, 6))

        # 绘制每个batch的平均奖励
        episodes = list(range(len(self.reward_history)))
        plt.plot(episodes, self.reward_history, 'b-', label='Average Reward', alpha=0.7)

        # 绘制最大奖励
        if self.max_reward_history:
            plt.plot(episodes, self.max_reward_history, 'r-', label='Max Reward', alpha=0.7)

        plt.xlabel('Iterations')
        plt.ylabel('Reward')
        plt.title('CORL Training Reward Curve ({} mode)'.format(self.reward_mode))
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 保存图像
        if self.plot_save_path:
            plt.savefig(self.plot_save_path, dpi=300, bbox_inches='tight')
            logging.info(f"Reward curve saved to {self.plot_save_path}")

        plt.show()

    def learn(self, data, columns=None, **kwargs) -> None:
        """
        设置并运行基于变量序和强化学习的因果发现算法。

        参数
        ----------
        data: castle.Tensor or numpy.ndarray : 要学习的数据
        columns : Index or array-like : 变量的列标签。如果没有提供列标签，则默认为 RangeIndex(0,1,2,...,n)
        其他参数:
            dag_mask : ndarray
                二维数组，值为[0,1]，形状为[n_nodes, n_nodes]
                (i,j)位置的元素0表示节点i和j之间必须没有边，元素1表示可能有边也可能没有边(有点像先验信息)
        """
        # 将输入数据转换为Tensor格式
        X = Tensor(data, columns=columns)
        self.n_samples = X.shape[0]  # 样本数量
        self.seq_length = X.shape[1]  # 序列长度(节点数量)

        # 验证批次大小是否足够
        if X.shape[1] > self.batch_size:
            # batch_size 必须 大于等于 节点数量
            raise ValueError(f'The `batch_size` must greater than or equal to '
                             f'`n_nodes`, but got '
                             f'batch_size: {self.batch_size}, '
                             f'n_nodes: {self.seq_length}.')

        # 从输入参数 kwargs 中提取 dag_mask (如果有的话)
        self.dag_mask = getattr(kwargs, 'dag_mask', None)

        # 使用强化学习搜索因果结构
        causal_matrix = self._rl_search(X)

        # 将结果因果矩阵存储为Tensor格式
        self.causal_matrix = Tensor(causal_matrix,
                                    index=X.columns,
                                    columns=X.columns)
        # 如果需要绘制奖励曲线
        if self.plot_reward:
            self.plot_reward_curve()
    def _rl_search(self, X) -> torch.Tensor:
        """
        使用基于变量序的强化学习搜索 DAG 结构

        参数
        ----------
        X: numpy.ndarray: 要学习的数据
        """
        # 设置随机种子以保证结果可复现
        set_seed(self.random_seed)
        # logging.info('Python version is {}'.format(platform.python_version())) # 简化

        # 生成观测数据
        data_generator = DataGenerator(dataset=X,
                                       normalize=self.normalize,
                                       device=self.device)  # 归一化数据
        # 实例化Actor(策略网络)
        actor = Actor(input_dim=self.input_dim,
                      embed_dim=self.embed_dim,
                      encoder_blocks=self.encoder_blocks,
                      encoder_heads=self.encoder_heads,
                      encoder_name=self.encoder_name,
                      decoder_name=self.decoder_name,
                      device=self.device)
        # 实例化Critic(价值网络)
        if self.reward_mode == 'episodic':
            critic = EpisodicCritic(input_dim=self.embed_dim,
                                    device=self.device)
        else:
            critic = DenseCritic(input_dim=self.embed_dim,
                                 output_dim=self.embed_dim,
                                 device=self.device)
        # 实例化Reward(奖励函数)
        reward = Reward(input_data=data_generator.dataset.cpu().detach().numpy(),
                       reward_mode=self.reward_mode,
                       score_type=self.reward_score_type,
                       regression_type=self.reward_regression_type,
                       alpha=self.reward_gpr_alpha)  # 计算奖励时用的数据库是整个 dataset
        # 实例化优化器
        optimizer = torch.optim.Adam([
            {
                'params': actor.encoder.parameters(), 'lr': self.actor_lr
            },
            {
                'params': actor.decoder.parameters(), 'lr': self.actor_lr
            },
            {
                'params': critic.parameters(), 'lr': self.critic_lr
            }
        ])

        # 初始化最大奖励
        max_reward = float('-inf')
        # 简化
        # logging.info(f'Shape of input batch: {self.batch_size}, '
        #              f'{self.seq_length}, {self.input_dim}')
        # logging.info(f'Shape of input batch: {self.batch_size}, '
        #              f'{self.seq_length}, {self.embed_dim}')
        # logging.info('Starting training.')

        # 初始化一个全连接的非自环图
        graph_batch_pruned = Tensor(np.ones((self.seq_length,
                                             self.seq_length)) -
                                            np.eye(self.seq_length))
        # 开始训练循环
        for i in tqdm(range(1, self.iteration + 1)):
            # 生成输入数据(每个 batch 里有 input_dim 个数据): [batch_size, n_nodes, input_dim]
            input_batch = data_generator.draw_batch(batch_size=self.batch_size,
                                                    dimension=self.input_dim)
            # 编码器输出 (batch_size, n_nodes, input_dim)
            encoder_output = actor.encode(input=input_batch)
            # 解码器输出
            decoder_output = actor.decode(input=encoder_output)
            # 获取动作、掩码分数、状态列表等
            # actions 的维度为 [Batch,seq_length]
            actions, mask_scores, s_list, h_list, c_list = decoder_output

            # 生成图结构
            batch_graphs = []  # 将存储每个样本的邻接矩阵
            action_mask_s = []  # 将存储每个时间步的动作掩码
            for m in range(actions.shape[0]):  # 沿着 batch 的方向
                # 从变量排序生成可能的全连接图的邻接矩阵 [seq_length,seq_length]
                zero_matrix = get_graph_from_order(actions[m].cpu())
                action_mask = np.zeros(zero_matrix.shape[0])  # 初始化数组 [seq_length,]
                for act in actions[m]:  # 沿着 seq_length 的方向
                    action_mask_s.append(action_mask.copy())  # 假设 seq_length=4, [0,0,0,0], 追加上去
                    action_mask += np.eye(zero_matrix.shape[0])[act]  # [1,0,0,0],表示第一个变量已被选择
                batch_graphs.append(zero_matrix)  # 记录每个 batch 数据训练出来的的图邻接矩阵
            batch_graphs = np.stack(batch_graphs)  # 64*10*10 [batch_size, seq_length, seq_length]
            action_mask_s = np.stack(action_mask_s)  # [batch_size * seq_length, seq_length]

            # 计算奖励
            reward_output = reward.cal_rewards(batch_graphs, actions.cpu())  # 排序 position=actions
            # 分别是 负的均方误差、负的 BIC、最大的负的BIC、td_target
            reward_list, normal_batch_reward, max_reward_batch, td_target = reward_output

            # 记录奖励数据
            if self.plot_reward:
                self.reward_history.append(np.mean(normal_batch_reward))
                self.max_reward_history.append(max_reward_batch)

            # 更新最大奖励
            if max_reward < max_reward_batch:
                max_reward = max_reward_batch


            # Critic网络的输出处理
            # 将时间步和批次维度合并，便于逐时间步计算
            # [batch_size, seq_length, embed_dim] 变为 [batch_size * seq_length, embed_dim]
            prev_input = s_list.reshape((-1, self.embed_dim))
            prev_state_0 = h_list.reshape((-1, self.embed_dim))
            prev_state_1 = c_list.reshape((-1, self.embed_dim))

            action_mask_ = action_mask_s.reshape((-1, self.seq_length))  # [batch_size * seq_length, seq_length]

            # 计算对数概率 log softmax
            log_softmax = actor.decoder.log_softmax(input=prev_input,
                                                    position=actions,
                                                    mask=action_mask_,
                                                    state_0=prev_state_0,
                                                    state_1=prev_state_1)  # [batch_size * seq_length, seq_length]
            # (batch_size * seq_len,) → (batch_size, seq_len) → (seq_len, batch_size)
            log_softmax = log_softmax.reshape((self.batch_size, self.seq_length)).T


            # 根据奖励模式计算损失
            if self.reward_mode == 'episodic':
                # 周期性奖励模式处理
                critic.predict_env(stats_x=s_list[:, :-1, :])
                critic.predict_tgt(stats_y=s_list[:, 1:, :])
                critic.soft_replacement()  # 软更新 critic 的参数
                td_target = td_target[::-1][:-1]

                # 计算Actor损失
                actor_loss = Score_Func.episodic_actor_loss(
                    td_target=torch.tensor(td_target),
                    prediction_env=critic.prediction_env,
                    log_softmax=log_softmax,
                    device=self.device
                )
                # 计算Critic损失
                critic_loss = Score_Func.episodic_critic_loss(
                    td_target=torch.tensor(td_target),
                    prediction_env=critic.prediction_env,
                    device=self.device
                )
            elif self.reward_mode == 'dense':
                # 密集奖励模式处理
                log_softmax = torch.sum(log_softmax, 0)  # (batch_size,)
                reward_mean = np.mean(normal_batch_reward)
                self.avg_baseline = self.alpha * self.avg_baseline + \
                                    (1.0 - self.alpha) * reward_mean
                predict_reward = critic.predict_reward(encoder_output=encoder_output)

                # 计算Actor损失
                actor_loss = Score_Func.dense_actor_loss(normal_batch_reward,
                                                         self.avg_baseline,
                                                         predict_reward,
                                                         log_softmax,
                                                         device=self.device)
                # 计算Critic损失
                critic_loss = Score_Func.dense_critic_loss(normal_batch_reward,
                                                           self.avg_baseline,
                                                           predict_reward,
                                                           device=self.device)
            else:
                raise ValueError(f"reward_mode must be one of ['episodic', "
                                 f"'dense'], but got {self.reward_mode}.")

            # 反向传播和优化
            optimizer.zero_grad()
            actor_loss.backward()
            critic_loss.backward()
            optimizer.step()

            # 日志记录
            if i == 1 or i % consts.LOG_FREQUENCY == 0:
                logging.info('[iter {}] max_reward: {:.4}, '
                             'max_reward_batch: {:.4}'.format(i, max_reward,
                                                              max_reward_batch))
            if i == 1 or i % self.lambda_iter_num == 0:
                # 更新所有分数
                ls_kv = reward.update_all_scores()
                # ls_kv = [
                #     (graph_int, (bic_score, reward_list)),  # 第1个图结构及其评分
                #     (graph_int, (bic_score, reward_list)),  # 第2个图结构 ... ]
                score_min, graph_int_key = ls_kv[0][1][0], ls_kv[0][0]  # 最优的BIC分数和变量排序
                logging.info('[iter {}] score_min {:.4}'.format(i, score_min * 1.0))
                # 根据变量排序生成全连接邻接矩阵
                graph_batch = get_graph_from_order(graph_int_key, dag_mask=self.dag_mask)

                # 根据回归类型对图进行剪枝
                if self.reward_regression_type == 'LR':
                    graph_batch_pruned = pruning_by_coef(
                        graph_batch, data_generator.dataset.cpu().detach().numpy()
                    )  # 这里的输入的图结构应该是邻接矩阵的转置
                    # 输出的矩阵每行也代表的是和父节点的关系，即邻接矩阵的转置
                elif self.reward_regression_type == 'QR':
                    graph_batch_pruned = pruning_by_coef_2nd(
                        graph_batch, data_generator.dataset.cpu().detach().numpy()
                    )
                else:
                    raise ValueError(f"reward_regression_type must be one of "
                                     f"['LR', 'QR'], but got "
                                     f"{self.reward_regression_type}.")

        # 返回修剪后的因果图(转置后)
        return graph_batch_pruned.T  # 转置后才是邻接矩阵

