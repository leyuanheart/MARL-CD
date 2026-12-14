# -*- coding: utf-8 -*-
"""
RL-BIC / RL-BIC2 独立 PyTorch 实现（ICLR 2020: Causal Discovery with Reinforcement Learning）

本模块基于 trustworthyAI-master/gcastle/castle/algorithms/gradient/rl/torch/rl.py 提取并解耦，
移除了对 gcastle 外部基类的依赖，并修复了多处原移植版 Bug（详见 README.md）。
"""

import os
import time
import logging
import platform
import numpy as np
import torch
from tqdm import tqdm

from .data_loader import DataGenerator_read_data
from .models import Actor
from .rewards import get_Reward
from .helpers.torch_utils import set_seed
from .helpers.lambda_utils import BIC_lambdas
from .helpers.analyze_utils import (
    convert_graph_int_to_adj_mat,
    graph_prunned_by_coef,
    graph_prunned_by_coef_2nd,
    graph_prunned_by_greedy_gpr,
    count_accuracy,
)


class RLBIC:
    """
    基于单智能体强化学习与 BIC 评分的因果发现算法（RL-BIC / RL-BIC2）。

    约定：
    - 输入数据 X 形状为 (n_samples, d)。
    - 可选参考真值图 dag 与最终输出 self.causal_matrix 均遵循标准方向约定：
      matrix[i, j] = 1 表示存在有向边 i -> j。
    """

    def __init__(
        self,
        encoder_type='TransformerEncoder',
        hidden_dim=64,
        num_heads=16,
        num_stacks=6,
        residual=False,
        decoder_type='SingleLayerDecoder',
        decoder_activation='tanh',
        decoder_hidden_dim=16,
        use_bias=False,
        use_bias_constant=False,
        bias_initial_value=None,
        batch_size=64,
        input_dimension=64,
        normalize=False,
        transpose=False,
        score_type='BIC',
        reg_type='LR',
        lambda_iter_num=1000,
        lambda_flag_default=True,
        score_bd_tight=False,
        lambda2_update=10,
        score_lower=0.0,
        score_upper=0.0,
        seed=8,
        nb_epoch=20000,
        lr1_start=0.001,
        lr1_decay_step=5000,
        lr1_decay_rate=0.96,
        alpha=0.99,
        init_baseline=-1.0,
        l1_graph_reg=0.0,
        prune_threshold=0.3,
        verbose=False,
        show_progress=True,
        device_type='auto',
        device_ids=0,
    ):
        self.encoder_type = encoder_type
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_stacks = num_stacks
        self.residual = residual
        self.decoder_type = decoder_type
        self.decoder_activation = decoder_activation
        self.decoder_hidden_dim = decoder_hidden_dim
        self.use_bias = use_bias
        self.use_bias_constant = use_bias_constant
        self.bias_initial_value = bias_initial_value
        self.batch_size = batch_size
        self.input_dimension = input_dimension
        self.normalize = normalize
        self.transpose = transpose
        self.score_type = score_type
        self.reg_type = reg_type
        self.lambda_iter_num = lambda_iter_num
        self.lambda_flag_default = lambda_flag_default
        self.score_bd_tight = score_bd_tight
        self.lambda2_update = lambda2_update
        self.score_lower = score_lower
        self.score_upper = score_upper
        self.seed = seed
        self.nb_epoch = nb_epoch
        self.lr1_start = lr1_start
        self.lr1_decay_step = lr1_decay_step
        self.lr1_decay_rate = lr1_decay_rate
        self.alpha = alpha
        self.init_baseline = init_baseline
        self.l1_graph_reg = l1_graph_reg
        self.prune_threshold = prune_threshold
        self.verbose = verbose
        self.show_progress = show_progress
        self.device_type = device_type
        self.device_ids = device_ids

        if device_type == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        elif device_type in ('gpu', 'cuda'):
            if not torch.cuda.is_available():
                raise ValueError("GPU is unavailable, please set device_type='cpu'.")
            if device_ids is not None:
                self.device = torch.device(f'cuda:{device_ids}')
            else:
                self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')

        self.causal_matrix = None
        self.raw_causal_matrix = None
        self.history = []

    def _prune_graph(self, graph_internal, X):
        """对内部行父节点约定矩阵执行剪枝（支持 LR / QR / GPR）"""
        if self.reg_type == 'LR':
            return np.array(graph_prunned_by_coef(graph_internal, X, th=self.prune_threshold))
        elif self.reg_type == 'QR':
            return np.array(graph_prunned_by_coef_2nd(graph_internal, X, th=self.prune_threshold))
        elif self.reg_type == 'GPR':
            return np.array(
                graph_prunned_by_greedy_gpr(graph_internal, X, score_type=self.score_type, device=self.device)
            )
        else:
            return np.array(graph_internal, dtype=np.float32)

    def learn(self, data, dag=None):
        """
        在观测数据上运行 RL-BIC 因果结构搜索。

        Parameters
        ----------
        data : np.ndarray, shape=(n_samples, d)
            观测数据矩阵。
        dag : np.ndarray or None, shape=(d, d)
            可选真实 DAG（仅用于训练过程日志监控，绝不参与训练决策）。

        Returns
        -------
        causal_matrix : np.ndarray, shape=(d, d), dtype=int32
            剪枝后的估计因果邻接矩阵（标准约定：causal_matrix[i, j] = 1 表示 i -> j）。
        """
        X = np.asarray(data, dtype=np.float32)
        self.dag = dag
        self.data_size, self.max_length = X.shape
        self.history = []

        start_time = time.time()
        causal_matrix = self._rl(X, start_time)
        self.elapsed_time = time.time() - start_time
        self.causal_matrix = (causal_matrix > 0.5).astype(np.int32)
        return self.causal_matrix

    def _rl(self, X, start_time):
        set_seed(self.seed)
        logger = logging.getLogger(__name__)
        logger.info('Python %s | Device: %s', platform.python_version(), self.device)

        training_set = DataGenerator_read_data(X, self.dag, self.normalize, self.transpose)
        score_type = self.score_type
        reg_type = self.reg_type

        # 1. 初始化 BIC 上下界与罚项参数（对应论文 Algorithm 1）
        if self.lambda_flag_default:
            gtrue_internal = training_set.true_graph.T if self.dag is not None else None
            sl, su, strue = BIC_lambdas(
                training_set.inputdata, None, None, gtrue_internal, reg_type, score_type
            )
            lambda1 = 0.0
            lambda1_upper = 5.0
            lambda1_update_add = 1.0
            lambda2 = 1.0 / (10.0 ** np.ceil(self.max_length / 3.0))
            lambda2_upper = 0.01
            lambda2_update_mul = 10.0
            lambda_iter_num = self.lambda_iter_num
        else:
            sl = self.score_lower
            su = self.score_upper
            if self.score_bd_tight:
                lambda1 = 2.0
                lambda1_upper = 2.0
                lambda1_update_add = 0.0
            else:
                lambda1 = 0.0
                lambda1_upper = 5.0
                lambda1_update_add = 1.0
            lambda2 = 1.0 / (10.0 ** np.ceil(self.max_length / 3.0))
            lambda2_upper = 0.01
            lambda2_update_mul = self.lambda2_update
            lambda_iter_num = self.lambda_iter_num

        # 2. 构建 Actor-Critic 与奖励计算器
        actor = Actor(
            encoder_type=self.encoder_type,
            hidden_dim=self.hidden_dim,
            max_length=self.max_length,
            num_heads=self.num_heads,
            num_stacks=self.num_stacks,
            residual=self.residual,
            decoder_type=self.decoder_type,
            decoder_activation=self.decoder_activation,
            decoder_hidden_dim=self.decoder_hidden_dim,
            use_bias=self.use_bias,
            use_bias_constant=self.use_bias_constant,
            bias_initial_value=self.bias_initial_value,
            batch_size=self.batch_size,
            input_dimension=self.input_dimension,
            lr1_start=self.lr1_start,
            lr1_decay_step=self.lr1_decay_step,
            lr1_decay_rate=self.lr1_decay_rate,
            alpha=self.alpha,
            init_baseline=self.init_baseline,
            device=self.device,
        )

        callreward = get_Reward(
            self.batch_size,
            self.max_length,
            self.input_dimension,
            training_set.inputdata,
            sl,
            su,
            lambda1_upper,
            score_type,
            reg_type,
            self.l1_graph_reg,
            False,
            device=self.device,
        )

        max_reward_score_cyc = (lambda1_upper + 1.0, 0.0)
        graph_batch = np.zeros((self.max_length, self.max_length), dtype=np.int32)
        graph_batch_pruned = np.zeros((self.max_length, self.max_length), dtype=np.float32)

        iterator = range(1, self.nb_epoch + 1)
        if self.show_progress:
            iterator = tqdm(iterator, desc=f'RL-BIC ({score_type})')

        for i in iterator:
            input_batch = training_set.train_batch(self.batch_size, self.max_length, self.input_dimension)
            inputs = torch.from_numpy(input_batch).float().to(self.device)

            # 前向生成候选图并计算奖励
            actor.build_permutation(inputs)
            graphs_np = actor.graphs_.detach().cpu().numpy()

            reward_feed = callreward.cal_rewards(graphs_np, lambda1, lambda2)
            # 奖励取负号（最大化 -penalized_score）
            actor.build_reward(reward_=-torch.from_numpy(reward_feed[:, 0]).float().to(self.device))

            # 跟踪当前最优奖励
            max_reward = -callreward.update_scores([max_reward_score_cyc], lambda1, lambda2)[0]
            best_idx = int(np.argmin(reward_feed[:, 0]))
            max_reward_batch = -float(reward_feed[best_idx, 0])
            if max_reward < max_reward_batch:
                max_reward = max_reward_batch
                max_reward_score_cyc = (float(reward_feed[best_idx, 1]), float(reward_feed[best_idx, 2]))

            # 定期更新罚项权重 lambda1, lambda2 并记录阶段指标
            is_update_step = (i % lambda_iter_num == 0) or (i == self.nb_epoch)
            if is_update_step:
                ls_kv = callreward.update_all_scores(lambda1, lambda2)
                graph_key, (pen_min, score_min, cyc_min) = ls_kv[0]

                if cyc_min < 1e-5:
                    lambda1_upper = min(lambda1_upper, score_min)
                lambda1 = min(lambda1 + lambda1_update_add, lambda1_upper)
                lambda2 = min(lambda2 * lambda2_update_mul, lambda2_upper)

                graph_batch = convert_graph_int_to_adj_mat(graph_key)
                if self.reg_type != 'GPR' or i == self.nb_epoch:
                    graph_batch_pruned = self._prune_graph(graph_batch, training_set.inputdata)
                else:
                    graph_batch_pruned = np.array(graph_batch, dtype=np.float32)

                record = {
                    'iter': i,
                    'unique_graphs': len(callreward.d),
                    'rss_cache_size': len(callreward.d_RSS),
                    'elapsed_sec': time.time() - start_time,
                    'score_min': float(score_min),
                    'cyc_min': float(cyc_min),
                    'pen_min': float(pen_min),
                    'lambda1': float(lambda1),
                    'lambda2': float(lambda2),
                }
                if self.dag is not None:
                    acc_raw = count_accuracy(training_set.true_graph, graph_batch.T)
                    acc_pruned = count_accuracy(training_set.true_graph, graph_batch_pruned.T)
                    record.update({
                        'raw_shd': acc_raw['shd'],
                        'raw_fdr': acc_raw['fdr'],
                        'raw_tpr': acc_raw['tpr'],
                        'shd': acc_pruned['shd'],
                        'fdr': acc_pruned['fdr'],
                        'tpr': acc_pruned['tpr'],
                    })
                    if self.verbose:
                        logger.info(
                            '[iter %d] unique=%d | score=%.4f cyc=%.4f | pruned SHD=%d FDR=%.3f TPR=%.3f',
                            i, len(callreward.d), score_min, cyc_min,
                            acc_pruned['shd'], acc_pruned['fdr'], acc_pruned['tpr'],
                        )
                self.history.append(record)

        # 最终输出：优先选择历史访问中分数最优的无环图（DAG）
        ls_kv = callreward.update_all_scores(lambda1, lambda2)
        dag_candidates = [item for item in ls_kv if item[1][2] < 1e-5]
        best_item = min(dag_candidates, key=lambda x: x[1][1]) if dag_candidates else ls_kv[0]

        best_graph_internal = convert_graph_int_to_adj_mat(best_item[0])
        best_graph_pruned_internal = self._prune_graph(best_graph_internal, training_set.inputdata)

        self.raw_causal_matrix = best_graph_internal.T.astype(np.int32)
        self.best_score_ = float(best_item[1][1])
        self.best_cyc_ = float(best_item[1][2])
        self.num_unique_graphs_ = len(callreward.d)
        self.num_unique_rss_ = len(callreward.d_RSS)

        return best_graph_pruned_internal.T
