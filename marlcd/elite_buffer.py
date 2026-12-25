# -*- coding: utf-8 -*-
"""
精英无环图档案库与高质量样本整流经验池（深度借鉴 KDD 2019 MARLFS）。

包含两个核心组件：
1. EliteDAGArchive：
   维护搜索过程中发现的 Top-K 个结构互异的高分无环图（DAG），
   支持 Boltzmann 温度采样并施加轻量随机边扰动，为多智能体提供高质量热启动状态，
   加速在优质 DAG 子空间内的深度精炼。
2. RectifiedExperienceBuffer：
   借鉴 KDD 2019 MARLFS Algorithm 1（GMM-Based Generative Rectified Sampling）的思想：
   - 仅保留每一轮探索中排名 Top-p（默认 20%）的高正优势 / 高步级收益转移，过滤低质量噪声样本；
   - 可选对高奖励节点上下文潜特征拟合高斯混合模型（GMM），依据混合密度与优势幅值对精英转移进行
     整流重要性加权采样，辅助 MAPPO 策略网络做 Self-Imitation / 整流蒸馏更新，
     快速固化有效的父边选择与破环策略。
"""

from typing import Optional, List, Dict
import numpy as np
from sklearn.mixture import GaussianMixture

from .utils import is_path_exists


class EliteDAGArchive:
    """Top-K 精英无环图（DAG）档案库。"""

    def __init__(self, max_size: int = 20, temperature: float = 0.25):
        self.max_size = int(max_size)
        self.temperature = max(float(temperature), 1e-4)
        # 字典按图结构字节串去重：bytes_key -> {'adj': np.ndarray, 'score': float, 'local_scores': Optional[np.ndarray]}
        self._items: Dict[bytes, dict] = {}
        # 稀疏剪枝温启动池（仅在 use_ordering_elite 启用时填充，消除多余边造成的 Reverse 阻塞）
        self._sparse_items: Dict[bytes, dict] = {}

    def __len__(self) -> int:
        return len(self._items)

    def add(self, adj: np.ndarray, score: float, local_scores: Optional[np.ndarray] = None) -> bool:
        """
        尝试将一张无环图加入精英档案库。若刷新库内成员则返回 True。
        注意：score 越低表示 BIC 越优。
        """
        adj_bin = (adj > 0.5).astype(np.int8)
        key = adj_bin.tobytes()
        lsc_copy = None if local_scores is None else np.asarray(local_scores, dtype=np.float64).copy()

        if key in self._items:
            if score < self._items[key]['score']:
                self._items[key]['score'] = float(score)
                if lsc_copy is not None:
                    self._items[key]['local_scores'] = lsc_copy
            return False

        if len(self._items) < self.max_size:
            self._items[key] = {'adj': adj_bin.copy(), 'score': float(score), 'local_scores': lsc_copy}
            return True

        # 若已满，淘汰库内得分最差（score 最大）的图
        worst_key = max(self._items.keys(), key=lambda k: self._items[k]['score'])
        if score < self._items[worst_key]['score']:
            del self._items[worst_key]
            self._items[key] = {'adj': adj_bin.copy(), 'score': float(score), 'local_scores': lsc_copy}
            return True
        return False

    def add_sparse(self, adj: np.ndarray, score: float, local_scores: Optional[np.ndarray] = None) -> bool:
        """向稀疏剪枝温启动池登记一张剪枝后的无环精英图（容量为 max_size）。"""
        adj_bin = (adj > 0.5).astype(np.int8)
        key = adj_bin.tobytes()
        lsc_copy = None if local_scores is None else np.asarray(local_scores, dtype=np.float64).copy()

        if key in self._sparse_items:
            if score < self._sparse_items[key]['score']:
                self._sparse_items[key]['score'] = float(score)
                if lsc_copy is not None:
                    self._sparse_items[key]['local_scores'] = lsc_copy
            return False

        if len(self._sparse_items) < self.max_size:
            self._sparse_items[key] = {'adj': adj_bin.copy(), 'score': float(score), 'local_scores': lsc_copy}
            return True

        worst_key = max(self._sparse_items.keys(), key=lambda k: self._sparse_items[k]['score'])
        if score < self._sparse_items[worst_key]['score']:
            del self._sparse_items[worst_key]
            self._sparse_items[key] = {'adj': adj_bin.copy(), 'score': float(score), 'local_scores': lsc_copy}
            return True
        return False

    def best(self):
        """返回档案库中得分最优的 (adj, score)。"""
        if not self._items:
            return None, float('inf')
        best_key = min(self._items.keys(), key=lambda k: self._items[k]['score'])
        item = self._items[best_key]
        return item['adj'].astype(np.int32).copy(), item['score']

    def sample_perturbed(
        self,
        rng: np.random.RandomState,
        perturb_min: int = 1,
        perturb_max: int = 2,
        preserve_dag: bool = True,
    ) -> Optional[np.ndarray]:
        """
        按 Boltzmann 分布抽取一张精英 DAG，并随机扰动 [perturb_min, perturb_max] 条非对角边，
        作为新回合的热启动初始图 A_0，兼顾高质量利用与局部极值跳出。
        当 preserve_dag=True 时，每步扰动均保持无环性（安全删除、安全添加或安全反转）。
        """
        if not self._items:
            return None

        items = list(self._items.values())
        scores = np.array([it['score'] for it in items], dtype=np.float64)
        logits = -(scores - np.min(scores)) / self.temperature
        logits = np.clip(logits, -30.0, 0.0)
        probs = np.exp(logits)
        probs = probs / np.sum(probs)

        chosen_idx = int(rng.choice(len(items), p=probs))
        adj = items[chosen_idx]['adj'].astype(np.int32).copy()
        d = adj.shape[0]

        n_flips = int(rng.randint(perturb_min, perturb_max + 1))
        for _ in range(n_flips):
            for _attempt in range(15):
                u = int(rng.randint(0, d))
                v = int(rng.randint(0, d - 1))
                if v >= u:
                    v += 1
                if not preserve_dag:
                    adj[u, v] = 1 - adj[u, v]
                    break
                # 无环扰动：删边恒安全；加边或反转需校验不形成有向环
                if adj[u, v] == 1:
                    adj[u, v] = 0
                    break
                elif adj[v, u] == 1:
                    # 尝试反转 v -> u 为 u -> v
                    adj[v, u] = 0
                    if not is_path_exists(adj, v, u):
                        adj[u, v] = 1
                        break
                    else:
                        adj[v, u] = 1
                else:
                    if not is_path_exists(adj, v, u):
                        adj[u, v] = 1
                        break

        np.fill_diagonal(adj, 0)
        return adj

    @staticmethod
    def _random_topological_order(adj: np.ndarray, rng: np.random.RandomState) -> List[int]:
        """对无环图 adj (adj[u, v]=1 表示 u -> v) 执行随机化 Kahn 拓扑排序。"""
        d = adj.shape[0]
        in_deg = np.sum(adj > 0, axis=0).astype(np.int32)
        ready = [i for i in range(d) if in_deg[i] == 0]
        order: List[int] = []
        while ready:
            pick = int(rng.randint(0, len(ready)))
            u = ready.pop(pick)
            order.append(u)
            children = np.flatnonzero(adj[u] > 0)
            for v in children:
                in_deg[v] -= 1
                if in_deg[v] == 0:
                    ready.append(int(v))
        if len(order) < d:
            # 极端回退（仅当输入非 DAG 时）
            remaining = [i for i in range(d) if i not in set(order)]
            rng.shuffle(remaining)
            order.extend(remaining)
        return order

    def sample_ordering_perturbed(
        self,
        rng: np.random.RandomState,
        prefer_sparse: bool = True,
    ) -> Optional[np.ndarray]:
        """
        基于精英 DAG 拓扑序的宏观节点重排扰动（纯 RL 驱动、严格保持无环性）：
        1. 按 Boltzmann 权重从稀疏剪枝精英池（优先）或主精英库抽取一张高分 DAG；
        2. 计算其随机化拓扑序 Pi；
        3. 按节点局部 BIC 得分 softmax 倾向性挑选拟合最差的节点 v，将其在 Pi 中重定位；
        4. 沿新拓扑序 Pi' 将与新序冲突的既有边一次性安全反转，严格保持 DAG 性质与稀疏骨架。
        """
        use_sparse = prefer_sparse and len(self._sparse_items) > 0 and (rng.rand() < 0.75)
        pool = self._sparse_items if use_sparse else self._items
        if not pool:
            return None

        items = list(pool.values())
        scores = np.array([it['score'] for it in items], dtype=np.float64)
        logits = -(scores - np.min(scores)) / self.temperature
        logits = np.clip(logits, -30.0, 0.0)
        probs = np.exp(logits)
        probs = probs / np.sum(probs)

        chosen = items[int(rng.choice(len(items), p=probs))]
        adj = chosen['adj'].astype(np.int32).copy()
        lsc = chosen.get('local_scores', None)
        d = adj.shape[0]
        if d <= 1:
            return adj

        order = self._random_topological_order(adj, rng)

        # 进行 1~2 次拓扑节点重定位（优先聚焦高局部 BIC 节点，跨过单边 Reverse 的成环壁垒）
        n_moves = 1 if rng.rand() < 0.7 else 2
        for _ in range(n_moves):
            if lsc is not None and rng.rand() < 0.7:
                l_arr = np.asarray(lsc, dtype=np.float64)
                l_std = float(np.std(l_arr)) + 1e-6
                w = np.clip((l_arr - float(np.mean(l_arr))) / l_std, -5.0, 5.0)
                node_probs = np.exp(w - np.max(w))
                node_probs = node_probs / np.sum(node_probs)
                pivot_node = int(rng.choice(d, p=node_probs))
                cur_pos = order.index(pivot_node)
            else:
                cur_pos = int(rng.randint(0, d))
                pivot_node = order[cur_pos]

            if rng.rand() < 0.65:
                max_shift = max(2, d // 3)
                shift = int(rng.randint(1, max_shift + 1))
                if rng.rand() < 0.5:
                    new_pos = max(0, cur_pos - shift)
                else:
                    new_pos = min(d - 1, cur_pos + shift)
                if new_pos == cur_pos:
                    new_pos = int(rng.randint(0, d - 1))
                    if new_pos >= cur_pos:
                        new_pos += 1
            else:
                new_pos = int(rng.randint(0, d - 1))
                if new_pos >= cur_pos:
                    new_pos += 1

            order.pop(cur_pos)
            order.insert(new_pos, pivot_node)

        # 按新拓扑序 Pi' 重定向原骨架中的冲突边（保证严格无环！）
        pos_of = np.empty(d, dtype=np.int32)
        for idx_p, node_id in enumerate(order):
            pos_of[node_id] = idx_p

        new_adj = np.zeros((d, d), dtype=np.int32)
        us, vs = np.nonzero(adj)
        for u, v in zip(us, vs):
            if pos_of[u] < pos_of[v]:
                new_adj[u, v] = 1
            else:
                new_adj[v, u] = 1
        np.fill_diagonal(new_adj, 0)
        return new_adj


class RectifiedExperienceBuffer:
    """
    高质量单智能体转移整流缓冲池（借鉴 KDD 2019 MARLFS 的 Top-p 筛选与 GMM 整流采样思想）。

    每条记录存储完整图快照与目标智能体索引，使策略网络能够对历史高价值动作
    重新计算当前策略下的对数似然 log pi_theta(a_i | o_i) 并执行整流蒸馏更新：
    - adj        : [d, d] 决策时刻的邻接矩阵 A_t
    - local_sc   : [d]    决策时刻各节点局部得分 s_i(A_t)
    - h_nodes    : [d]    决策时刻各节点环负载 h_i(A_t)
    - reach      : [d, d] 决策时刻可达矩阵 R_t
    - agent_idx  : int    执行动作的智能体编号 i
    - action     : int    该智能体采取的高质量动作 a_{i,t}
    - advantage  : float  该动作获得的标准化正优势 / 收益评分
    - latent_feat: [F]    用于 GMM 密度整流建模的紧凑状态-收益特征向量
    """

    def __init__(
        self,
        max_size: int = 8000,
        top_p: float = 0.20,
        use_gmm: bool = True,
        gmm_components: int = 3,
        persist_gmm: bool = False,
    ):
        self.max_size = int(max_size)
        self.top_p = float(top_p)
        self.use_gmm = bool(use_gmm)
        self.gmm_components = int(gmm_components)
        self.persist_gmm = bool(persist_gmm)

        self.storage: List[dict] = []
        self._sample_weights: Optional[np.ndarray] = None
        self._dirty: bool = True
        self._add_calls: int = 0
        self._gmm_refresh_interval: int = 5
        self._last_gmm: Optional[GaussianMixture] = None

    def __len__(self) -> int:
        return len(self.storage)

    def add_top_transitions(
        self,
        adjs: np.ndarray,
        local_scores: np.ndarray,
        h_nodes: np.ndarray,
        reaches: np.ndarray,
        action_masks: np.ndarray,
        actions: np.ndarray,
        advantages: np.ndarray,
        step_rewards: np.ndarray,
        next_is_dag: Optional[np.ndarray] = None,
    ) -> int:
        """
        从一轮并行 Rollout 中筛选出 Top-p 高正优势且带来正向收益（且后继图为 DAG）的转移写入精英池。
        """
        N, d = actions.shape
        flat_adv = advantages.reshape(-1)
        flat_rew = step_rewards.reshape(-1)

        quality = 0.7 * flat_adv + 0.3 * flat_rew
        positive_mask = (flat_adv > 0.1) & (flat_rew > 0.0)
        if next_is_dag is not None:
            dag_mask = np.repeat(next_is_dag.reshape(-1), d)
            positive_mask = positive_mask & dag_mask

        cand_indices = np.flatnonzero(positive_mask)
        if len(cand_indices) == 0:
            return 0

        k = max(1, int(np.ceil(len(cand_indices) * self.top_p)))
        cand_qual = quality[cand_indices]
        top_local_idx = np.argsort(cand_qual)[-k:]
        selected = cand_indices[top_local_idx]

        added = 0
        for flat_i in selected:
            n_idx = int(flat_i // d)
            a_idx = int(flat_i % d)
            act = int(actions[n_idx, a_idx])
            adv_val = float(flat_adv[flat_i])
            rew_val = float(flat_rew[flat_i])

            in_deg_ratio = float(np.sum(adjs[n_idx, :, a_idx])) / max(d - 1, 1)
            out_deg_ratio = float(np.sum(adjs[n_idx, a_idx, :])) / max(d - 1, 1)
            latent_feat = np.array([
                in_deg_ratio,
                out_deg_ratio,
                float(local_scores[n_idx, a_idx]),
                float(np.log1p(h_nodes[n_idx, a_idx])),
                float(act != a_idx),
                adv_val,
                rew_val,
            ], dtype=np.float32)

            self.storage.append({
                'adj': adjs[n_idx].astype(np.int8),
                'local_sc': local_scores[n_idx].astype(np.float32),
                'h_nodes': h_nodes[n_idx].astype(np.float32),
                'reach': reaches[n_idx].astype(np.int8),
                'mask': action_masks[n_idx, a_idx].astype(bool),
                'agent_idx': a_idx,
                'action': act,
                'advantage': adv_val,
                'quality': float(quality[flat_i]),
                'latent_feat': latent_feat,
            })
            added += 1

        if len(self.storage) > self.max_size:
            keep_recent = self.max_size // 2
            keep_best = self.max_size - keep_recent
            recent_part = self.storage[-keep_recent:]
            older_part = self.storage[:-keep_recent]
            older_part.sort(key=lambda x: x['quality'], reverse=True)
            self.storage = older_part[:keep_best] + recent_part

        self._add_calls += 1
        self._dirty = True
        return added

    def _refresh_weights(self, force_gmm: bool = False) -> None:
        """
        基于高质量样本特征拟合高斯混合模型（GMM），计算整流采样权重。
        为兼顾效率，每 _gmm_refresh_interval 次入池重新拟合一次 GMM，其余时刻直接用质量归一化权重。
        """
        n = len(self.storage)
        quals = np.array([item['quality'] for item in self.storage], dtype=np.float64)
        base_w = np.maximum(quals - np.min(quals) + 1e-3, 1e-3)

        run_gmm = self.use_gmm and (force_gmm or (self._add_calls % self._gmm_refresh_interval == 0))
        if run_gmm and n >= max(30, self.gmm_components * 5):
            feats = np.stack([item['latent_feat'] for item in self.storage], axis=0)
            f_mean = np.mean(feats, axis=0)
            f_std = np.std(feats, axis=0) + 1e-6
            feats_norm = (feats - f_mean) / f_std
            try:
                gmm = GaussianMixture(
                    n_components=min(self.gmm_components, max(1, n // 15)),
                    covariance_type='diag',
                    reg_covar=1e-4,
                    max_iter=40,
                    random_state=0,
                )
                gmm.fit(feats_norm)
                self._last_gmm = gmm
                log_prob = gmm.score_samples(feats_norm)
                log_prob = log_prob - np.max(log_prob)
                density_w = np.exp(0.25 * np.clip(log_prob, -10.0, 0.0))
                weights = base_w * density_w
            except Exception:
                weights = base_w
        elif self.use_gmm and self.persist_gmm and self._last_gmm is not None and n >= max(30, self.gmm_components * 5):
            feats = np.stack([item['latent_feat'] for item in self.storage], axis=0)
            f_mean = np.mean(feats, axis=0)
            f_std = np.std(feats, axis=0) + 1e-6
            feats_norm = (feats - f_mean) / f_std
            try:
                log_prob = self._last_gmm.score_samples(feats_norm)
                log_prob = log_prob - np.max(log_prob)
                density_w = np.exp(0.25 * np.clip(log_prob, -10.0, 0.0))
                weights = base_w * density_w
            except Exception:
                weights = base_w
        else:
            weights = base_w

        weights = weights / np.sum(weights)
        self._sample_weights = weights
        self._dirty = False

    def sample_batch(self, batch_size: int, rng: np.random.RandomState) -> Optional[dict]:
        """按整流权重抽取一个高质量蒸馏批次。"""
        n = len(self.storage)
        if n < batch_size:
            return None

        if self._dirty or self._sample_weights is None or len(self._sample_weights) != n:
            self._refresh_weights()

        indices = rng.choice(n, size=batch_size, replace=False, p=self._sample_weights)
        batch = [self.storage[int(i)] for i in indices]

        return {
            'adjs': np.stack([b['adj'] for b in batch], axis=0).astype(np.float32),
            'local_scores': np.stack([b['local_sc'] for b in batch], axis=0).astype(np.float32),
            'h_nodes': np.stack([b['h_nodes'] for b in batch], axis=0).astype(np.float32),
            'reaches': np.stack([b['reach'] for b in batch], axis=0).astype(np.float32),
            'action_masks': np.stack([b['mask'] for b in batch], axis=0),
            'agent_indices': np.array([b['agent_idx'] for b in batch], dtype=np.int64),
            'actions': np.array([b['action'] for b in batch], dtype=np.int64),
            'weights': np.array([max(b['advantage'], 0.05) for b in batch], dtype=np.float32),
        }
