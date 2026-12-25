# -*- coding: utf-8 -*-
"""
向量化多智能体因果发现马尔可夫博弈环境（VectorizedCausalEnv）。

核心建模：
1. 智能体集合：d 个节点级智能体，智能体 i 负责维护指向变量 x_i 的父节点集合 pa(i)。
2. 完整 DAG 算子动作空间（每智能体维度仅 d）：
   在第 t 步，智能体 i 选择离散动作 a_{i,t} in {0, ..., d-1}：
   - a_{i,t} == i：NO-OP（不参与修改）
   - a_{i,t} == j != i：
       * 若当前存在边 j -> i（A[j, i] == 1）：DELETE（删除入边 j -> i）
       * 若当前存在反向边 i -> j（A[i, j] == 1）：REVERSE（单步将 i -> j 反转为 j -> i，跨越局部极小值谷底！）
       * 若两节点间无边：ADD（添加入边 j -> i）
3. 多智能体协同无环冲突消解（enforce_dag=True，默认）：
   - 合法动作掩码（valid_mask）：屏蔽单智能体独自会导致成环的 ADD / REVERSE 动作；
   - 两阶段同步执行：
       * 阶段 1（先删）：同步执行全部 DELETE 动作（删边永不成环）；
       * 阶段 2（后加与反转 + 优先级冲突消解）：将所有提出的 ADD / REVERSE 动作按智能体策略置信度
         （action_log_probs）降序仲裁，逐一检验加入后是否闭环；不闭环则接受，闭环则仲裁驳回并给予
         轻微协调惩罚 conflict_penalty。
   - 由此确保 100% 的评估预算集中在有效 DAG 流形上，避免高维下大量无效环图采样。
4. 软惩罚模式（enforce_dag=False，用于消融实验）：
   允许临时成环，使用精确节点环负载 h_i(A) = (e^A)_{ii} - 1 与 (lambda1, lambda2) 惩罚引导破环。
"""

import numpy as np

from .config import MARLCDConfig
from .scoring import NodeDecomposedBICScorer
from .elite_buffer import EliteDAGArchive
from .utils import (
    compute_batch_reachability,
    compute_batch_valid_action_mask,
    is_path_exists,
)


class VectorizedCausalEnv:
    """
    同时管理 B 个独立并行的因果图探索环境，实现高效向量化多智能体 Rollout。
    """

    def __init__(
        self,
        scorer: NodeDecomposedBICScorer,
        elite_archive: EliteDAGArchive,
        config: MARLCDConfig,
        rng: np.random.RandomState,
    ):
        self.scorer = scorer
        self.elite_archive = elite_archive
        self.cfg = config
        self.rng = rng

        self.B = config.num_envs
        self.d = scorer.d
        self.T = config.episode_steps
        self.enforce_dag = bool(config.enforce_dag)
        self.use_reversal = bool(config.use_reversal)

        # 当前自适应无环罚项权重（仅在 enforce_dag=False 时影响势能）
        self.lambda1 = float(config.lambda1_init)
        self.lambda2 = (
            float(config.lambda2_init)
            if config.lambda2_init is not None
            else float(1.0 / (10.0 ** np.ceil(self.d / 3.0)))
        )

        # 环境运行时状态缓存
        self.adj = np.zeros((self.B, self.d, self.d), dtype=np.int32)
        self.step_count = 0
        self.curr_eval = None
        self.curr_reach = None
        self.curr_mask = None
        self.curr_potentials = None        # [B, d]
        self.curr_global_potential = None  # [B]

    def set_lambdas(self, lambda1: float, lambda2: float) -> None:
        """更新双拉格朗日罚项权重，并同步刷新当前势能缓存。"""
        self.lambda1 = float(lambda1)
        self.lambda2 = float(lambda2)
        if self.curr_eval is not None:
            self.curr_potentials, self.curr_global_potential = self._compute_potentials(self.curr_eval)

    def _compute_potentials(self, eval_dict: dict):
        """
        计算每个环境下各节点智能体的混合势能 Phi_i(A) 与全局势能 Phi_global(A)。
        """
        tau = self.cfg.cyc_threshold
        beta = self.cfg.global_reward_weight

        g_score = eval_dict['global_score']  # [B]
        l_scores = eval_dict['local_scores']  # [B, d]
        h_nodes = eval_dict['h_nodes']       # [B, d]
        h_total = eval_dict['h_total']       # [B]

        if self.enforce_dag:
            # 协同无环模式下所有访问图恒满足 h(A) = 0，无需任何环惩罚超参
            phi_local = -l_scores
            phi_global = -g_score
        else:
            p_cyc_nodes = self.lambda1 * (h_nodes > tau).astype(np.float64) + self.lambda2 * h_nodes
            p_cyc_global = self.lambda1 * (h_total > tau).astype(np.float64) + self.lambda2 * h_total
            phi_local = -(l_scores + p_cyc_nodes)
            phi_global = -(g_score + p_cyc_global)

        phi_mixed = (1.0 - beta) * phi_local + beta * phi_global[:, None]  # [B, d]
        return phi_mixed, phi_global

    def reset(self, elite_init_prob: float = 0.0) -> dict:
        """
        重置 B 个并行环境：
        - 以概率 elite_init_prob 从精英 DAG 库抽样并施加无环扰动作为初始图；
        - 其余环境从空图 A_0 = 0 开始，保障充分的全局探索。
        """
        self.step_count = 0
        self.adj = np.zeros((self.B, self.d, self.d), dtype=np.int32)

        if elite_init_prob > 0.0 and len(self.elite_archive) > 0:
            for b in range(self.B):
                if self.rng.rand() < elite_init_prob:
                    if self.cfg.use_ordering_elite and self.enforce_dag and (self.rng.rand() < self.cfg.ordering_swap_prob):
                        perturbed = self.elite_archive.sample_ordering_perturbed(
                            self.rng,
                            prefer_sparse=self.cfg.ordering_prune_warmstart,
                        )
                    else:
                        perturbed = self.elite_archive.sample_perturbed(
                            self.rng,
                            perturb_min=self.cfg.elite_perturb_min,
                            perturb_max=self.cfg.elite_perturb_max,
                            preserve_dag=self.enforce_dag,
                        )
                    if perturbed is not None:
                        self.adj[b] = perturbed

        self.curr_eval = self.scorer.evaluate_batch(self.adj, known_dag=self.enforce_dag)
        self.curr_reach = compute_batch_reachability(self.adj)
        if self.enforce_dag:
            self.curr_mask = compute_batch_valid_action_mask(
                self.adj, self.curr_reach, use_reversal=self.use_reversal
            )
        else:
            self.curr_mask = np.ones((self.B, self.d, self.d), dtype=bool)
        self.curr_potentials, self.curr_global_potential = self._compute_potentials(self.curr_eval)

        self._register_dags(self.adj, self.curr_eval)
        return self._get_obs()

    def _register_dags(self, adj_batch: np.ndarray, eval_dict: dict) -> np.ndarray:
        """将新发现的无环图登记到精英档案库，并标记哪些环境刷新了历史全局最优 DAG。"""
        B = adj_batch.shape[0]
        is_new_global_best = np.zeros(B, dtype=bool)
        h_total = eval_dict['h_total']
        g_score = eval_dict['global_score']

        prev_best = self.elite_archive.best()[1]
        l_scores = eval_dict['local_scores']
        for b in range(B):
            if h_total[b] < self.cfg.cyc_threshold:
                if g_score[b] < prev_best - 1e-8:
                    is_new_global_best[b] = True
                    prev_best = g_score[b]
                self.elite_archive.add(adj_batch[b], g_score[b], local_scores=l_scores[b])
        return is_new_global_best

    def _get_obs(self) -> dict:
        """返回供神经网络使用的当前多智能体观察字典。"""
        return {
            'adj': self.adj.astype(np.float32).copy(),
            'local_scores': self.curr_eval['local_scores'].astype(np.float32).copy(),
            'h_nodes': self.curr_eval['h_nodes'].astype(np.float32).copy(),
            'reach': self.curr_reach.astype(np.float32).copy(),
            'action_mask': self.curr_mask.copy(),
            'step_frac': float(self.step_count) / max(self.T, 1),
        }

    def _apply_dag_coordinated_actions(
        self,
        actions: np.ndarray,
        priorities: np.ndarray = None,
    ):
        """
        两阶段协同无环冲突消解执行（enforce_dag=True）：
        - 阶段 1（删除优先）：同步执行全部 DELETE（A[j, i] == 1 -> 0），永不成环。
        - 阶段 2（添加与单步反转 + 优先级无环仲裁）：
          按智能体置信度优先级降序处理所有 ADD 与 REVERSE 提案：
          * 若为 REVERSE（当前存在 i -> j）：先临时移除 i -> j，检验 i ->* j 是否仍存在路径；
            若不存在，则成功完成单步反转（删 i -> j 并加 j -> i）；否则恢复 i -> j 并标记冲突。
          * 若为 ADD（两节点间无边）：检验 i ->* j 是否存在路径；
            若不存在，则成功添加 j -> i；否则标记冲突并驳回。

        返回：
        - next_adj      : [B, d, d] 严格无环的后继邻接矩阵
        - effected      : [B, d] 哪些智能体的父节点集实际发生了有效变更（含因他人反转而被影响者）
        - conflicted    : [B, d] 哪些智能体的提案在并发冲突仲裁中被驳回
        """
        B, d = actions.shape
        next_adj = self.adj.copy()
        effected = np.zeros((B, d), dtype=bool)
        conflicted = np.zeros((B, d), dtype=bool)

        for b in range(B):
            g = next_adj[b]
            act_b = actions[b]
            prio_b = priorities[b] if priorities is not None else self.rng.rand(d)

            # 分类各智能体的提案
            proposals = []  # (priority, agent_i, parent_j, kind: 'add' | 'rev')
            for i in range(d):
                j = int(act_b[i])
                if j == i:
                    continue
                if g[j, i] == 1:
                    # 阶段 1：立即执行删除 j -> i
                    g[j, i] = 0
                    effected[b, i] = True
                elif g[i, j] == 1:
                    if self.use_reversal:
                        proposals.append((float(prio_b[i]), i, j, 'rev'))
                    else:
                        conflicted[b, i] = True
                else:
                    proposals.append((float(prio_b[i]), i, j, 'add'))

            # 阶段 2：按置信度降序仲裁所有加边与反转提案
            proposals.sort(key=lambda x: x[0], reverse=True)
            for _, i, j, kind in proposals:
                # 若本步前面某高优先级反转已经改变了 (i, j) 或 (j, i) 的状态，重新判定
                if g[j, i] == 1:
                    continue
                if g[i, j] == 1:
                    # 单步反转 i -> j => j -> i
                    g[i, j] = 0
                    if not is_path_exists(g, i, j):
                        g[j, i] = 1
                        effected[b, i] = True
                        effected[b, j] = True  # 节点 j 的父集也被协作修改（失去了父节点 i）
                    else:
                        g[i, j] = 1
                        conflicted[b, i] = True
                else:
                    # 添加新边 j -> i
                    if not is_path_exists(g, i, j):
                        g[j, i] = 1
                        effected[b, i] = True
                    else:
                        conflicted[b, i] = True

        return next_adj, effected, conflicted

    def step(self, actions: np.ndarray, action_log_probs: np.ndarray = None):
        """
        同步执行全部 B 个环境中 d 个节点智能体的动作。

        Parameters
        ----------
        actions          : np.ndarray, shape=(B, d), dtype=int64
        action_log_probs : np.ndarray or None, shape=(B, d), dtype=float32
            用于协同无环冲突仲裁时的置信度优先级（概率越高越优先获胜）。
        """
        actions = np.asarray(actions, dtype=np.int64)
        B, d = actions.shape
        assert B == self.B and d == self.d

        prev_potentials = self.curr_potentials          # [B, d]
        prev_global_pot = self.curr_global_potential    # [B]
        prev_h_nodes = self.curr_eval['h_nodes']        # [B, d]

        agent_ids = np.arange(d, dtype=np.int64)[None, :]
        proposed = (actions != agent_ids)               # [B, d]

        # 1. 状态转移 A_t -> A_{t+1}
        if self.enforce_dag:
            # 置信度优先级 = 动作对数概率 + 极小随机抖动打破平手
            if action_log_probs is not None:
                priorities = action_log_probs + 1e-4 * self.rng.randn(B, d)
            else:
                priorities = self.rng.rand(B, d)
            next_adj, effected, conflicted = self._apply_dag_coordinated_actions(actions, priorities)
            participated = effected
        else:
            if self.cfg.soft_preserve_reversal:
                prev_adj = self.adj
                next_adj = prev_adj.copy()
                effected = np.zeros((B, d), dtype=bool)
                for b in range(B):
                    act_b = actions[b]
                    # Phase 1: Delete actions proposed against previous graph
                    rem = []
                    for i in range(d):
                        j = int(act_b[i])
                        if j == i:
                            continue
                        if prev_adj[b, j, i] == 1:
                            next_adj[b, j, i] = 0
                            effected[b, i] = True
                        else:
                            rem.append((i, j))
                    # Phase 2: Preserve Reverse / Add semantics without acyclicity rejection
                    for i, j in rem:
                        if prev_adj[b, i, j] == 1 and self.use_reversal:
                            next_adj[b, i, j] = 0
                            next_adj[b, j, i] = 1
                            effected[b, i] = True
                            effected[b, j] = True
                        else:
                            next_adj[b, j, i] = 1
                            effected[b, i] = True
                participated = effected
            else:
                next_adj = self.adj.copy()
                b_idx, i_idx = np.nonzero(proposed)
                j_idx = actions[b_idx, i_idx]
                next_adj[b_idx, j_idx, i_idx] = 1 - next_adj[b_idx, j_idx, i_idx]
                participated = proposed
            conflicted = np.zeros((B, d), dtype=bool)

        # 2. 批量精确评分与后继拓扑特征
        next_eval = self.scorer.evaluate_batch(next_adj, known_dag=self.enforce_dag)
        next_reach = compute_batch_reachability(next_adj)
        if self.enforce_dag:
            next_mask = compute_batch_valid_action_mask(
                next_adj, next_reach, use_reversal=self.use_reversal
            )
        else:
            next_mask = np.ones((B, d, d), dtype=bool)
        next_potentials, next_global_pot = self._compute_potentials(next_eval)

        # 3. 势能差分奖励塑形 + 参与度分配
        delta_mixed = next_potentials - prev_potentials                # [B, d]
        delta_global = (next_global_pot - prev_global_pot)[:, None]    # [B, 1]
        beta = self.cfg.global_reward_weight

        if self.enforce_dag:
            noop_reward = beta * delta_global
            rewards = np.where(participated, delta_mixed, noop_reward)
            if self.cfg.conflict_penalty > 0.0 and np.any(conflicted):
                rewards[conflicted] -= self.cfg.conflict_penalty
        else:
            in_cycle_prev = (prev_h_nodes > self.cfg.cyc_threshold).astype(np.float64)
            noop_reward = beta * delta_global - self.cfg.cycle_idle_penalty * in_cycle_prev
            rewards = np.where(participated, delta_mixed, noop_reward)

        # 4. 更新精英 DAG 档案库；若刷新历史全局最优 DAG，全体智能体获得正向协作加成
        is_new_best = self._register_dags(next_adj, next_eval)
        if np.any(is_new_best):
            rewards[is_new_best, :] += self.cfg.new_best_bonus

        # 5. 提交状态更新
        self.adj = next_adj
        self.curr_eval = next_eval
        self.curr_reach = next_reach
        self.curr_mask = next_mask
        self.curr_potentials = next_potentials
        self.curr_global_potential = next_global_pot
        self.step_count += 1
        done = (self.step_count >= self.T)

        next_is_dag = (next_eval['h_total'] < self.cfg.cyc_threshold)
        info = {
            'dag_ratio': float(np.mean(next_is_dag)),
            'next_is_dag': next_is_dag,
            'mean_score': float(np.mean(next_eval['global_score'])),
            'mean_cyc': float(np.mean(next_eval['h_total'])),
            'mean_edges': float(np.mean(np.sum(next_adj, axis=(1, 2)))),
            'participation_rate': float(np.mean(participated)),
            'conflict_rate': float(np.mean(conflicted)),
        }
        return self._get_obs(), rewards.astype(np.float32), done, info
