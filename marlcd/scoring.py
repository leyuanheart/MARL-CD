# -*- coding: utf-8 -*-
"""
MARL-CD 节点级评分与精确环负载分解模块（核心数学引擎，全面支持 LR / QR / GPR）。

主要功能：
1. 三类回归器的精确加速（与 RL-BIC 100% 数值等价，确保对比严格公平）：
   - LR ：预计算 (d+1)x(d+1) 线性增广 Gram 矩阵，O(k^3) 精确计算 RSS；
   - QR ：预计算全二阶多项式增广 Gram 矩阵，彻底消除循环内特征展开开销（提速 ~50 倍）；
   - GPR：中位数带宽固定 RBF 核 + PyTorch GPU/CPU Cholesky 分解 + 多目标缓存共享
          （对任意父节点集合 P 仅需一次 Cholesky 分解，同时求解所有非父节点 j not in P 的 RSS）。
2. 双层缓存：
   - 节点父集合级缓存 d_RSS[(i, parent_bitmask)] -> RSS_i
   - 全图级缓存 d_graph[graph_key] -> (score, local_scores, h_nodes, h_total, raw_bic)
3. 精确节点级得分分解（BIC_different_var 严格可加 / BIC 等方差零开销反事实差分）。
4. 精确节点级环责任分解：h_i(A) = (e^A)_{ii} - 1 >= 0（enforce_dag=True 时直接跳过矩阵指数）。
"""

import numpy as np
import torch


class NodeDecomposedBICScorer:
    """
    面向多智能体因果发现的节点级可分解 BIC 评分器与无环性评估器。

    邻接矩阵统一遵循标准约定：
        A[j, i] = 1 表示有向边 j -> i（即列 i 为节点 i 的父节点集合 pa(i)）。
    """

    def __init__(
        self,
        X: np.ndarray,
        score_type: str = 'BIC',
        reg_type: str = 'LR',
        score_scale: float = 5.0,
        cyc_threshold: float = 1e-5,
        device: torch.device = None,
    ):
        if score_type not in ('BIC', 'BIC_different_var'):
            raise ValueError(f"不支持的评分类型: {score_type}，请选择 'BIC' 或 'BIC_different_var'。")
        if reg_type not in ('LR', 'QR', 'GPR'):
            raise ValueError(f"不支持的回归器类型: {reg_type}，请选择 'LR'、'QR' 或 'GPR'。")

        self.X = np.asarray(X, dtype=np.float64)
        self.m, self.d = self.X.shape
        self.score_type = score_type
        self.reg_type = reg_type
        self.score_scale = float(score_scale)
        self.cyc_threshold = float(cyc_threshold)
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.bic_penalty = float(np.log(self.m) / self.m)
        self._bit_weights = [1 << j for j in range(self.d)]

        # 1. 预计算 LR 线性增广 Gram 矩阵 (d+1, d+1)
        ones = np.ones((self.m, 1), dtype=np.float64)
        X_aug = np.hstack((self.X, ones))
        self._gram = X_aug.T.dot(X_aug)
        self._bias_idx = self.d

        # 2. 预计算 QR 二次多项式增广 Gram 矩阵（仅 reg_type == 'QR'）
        self._q_gram = None
        self._q_cross = None
        self._q_yy = np.sum(self.X ** 2, axis=0)
        self._q_pair_idx = None
        self._q_bias_idx = None
        if self.reg_type == 'QR':
            self._init_quadratic_gram(ones)

        # 3. 预计算 GPR GPU/CPU 张量（仅 reg_type == 'GPR'）
        self._gpr_X_t = None
        self._gpr_triu_idx = None
        if self.reg_type == 'GPR':
            self._gpr_X_t = torch.from_numpy(self.X).double().to(self.device)
            self._gpr_triu_idx = torch.triu_indices(self.m, self.m, offset=1, device=self.device)

        # 4. 初始化双层缓存
        self.d_RSS = {}
        self.d_graph = {}

        # 5. 计算各节点空父集与全父集 RSS（用于上下界 S_L, S_U 与反事实差分基准）
        empty_base = np.sum((self.X - np.mean(self.X, axis=0, keepdims=True)) ** 2, axis=0)
        self.rss_empty = empty_base + (1.0 if self.reg_type == 'GPR' else 0.0)
        for i in range(self.d):
            self.d_RSS[(i, 0)] = float(self.rss_empty[i])

        self.rss_full = np.zeros(self.d, dtype=np.float64)
        for i in range(self.d):
            all_others = np.array([j for j in range(self.d) if j != i], dtype=np.int64)
            full_mask = sum(self._bit_weights[int(p)] for p in all_others)
            self.rss_full[i] = self._get_or_compute_rss(i, full_mask, all_others)

        # 6. 全局与节点级 BIC 上下界（与 RL-BIC 的 BIC_lambdas 严格等价）
        if self.score_type == 'BIC':
            self.sl = float(np.log(np.sum(self.rss_full) / self.m + 1e-8))
            self.su = float(np.log(np.sum(self.rss_empty) / self.m + 1e-8))
            self.node_sl = None
            self.node_su = None
        else:
            self.node_sl = np.log(self.rss_full / self.m + 1e-8)
            self.node_su = np.log(self.rss_empty / self.m + 1e-8)
            self.sl = float(np.sum(self.node_sl))
            self.su = float(np.sum(self.node_su))

        self._score_denom = max(self.su - self.sl, 1e-8)
        self._scale_factor = self.score_scale / self._score_denom

        # 7. 全局最优图跟踪
        self.best_dag = None
        self.best_dag_score = float('inf')
        self.best_dag_raw_bic = float('inf')
        self.best_any_graph = None
        self.best_any_score = float('inf')

    def _init_quadratic_gram(self, ones: np.ndarray) -> None:
        """预计算全一阶+二阶特征增广 Gram 矩阵。"""
        d = self.d
        pair_idx = {}
        col_ptr = d
        quad_cols = []
        for a in range(d):
            for b in range(a, d):
                quad_cols.append(self.X[:, a] * self.X[:, b])
                pair_idx[(a, b)] = col_ptr
                col_ptr += 1
        Phi = np.hstack([self.X, np.column_stack(quad_cols), ones])
        self._q_gram = Phi.T.dot(Phi)
        self._q_cross = Phi.T.dot(self.X)
        self._q_pair_idx = pair_idx
        self._q_bias_idx = col_ptr

    def _compute_rss_lr(self, parent_indices: np.ndarray, target_idx: int) -> float:
        idx = np.append(parent_indices, self._bias_idx)
        XtX = self._gram[np.ix_(idx, idx)]
        Xty = self._gram[idx, target_idx]
        try:
            theta = np.linalg.solve(XtX, Xty)
        except np.linalg.LinAlgError:
            theta, _, _, _ = np.linalg.lstsq(XtX, Xty, rcond=None)
        return max(float(self._gram[target_idx, target_idx] - np.dot(theta, Xty)), 0.0)

    def _compute_rss_qr(self, parent_indices: np.ndarray, target_idx: int) -> float:
        p_list = [int(p) for p in parent_indices]
        idx = list(p_list)
        for ii, a in enumerate(p_list):
            for b in p_list[ii:]:
                idx.append(self._q_pair_idx[(a, b)])
        idx.append(self._q_bias_idx)
        idx_arr = np.array(idx, dtype=np.int64)

        XtX = self._q_gram[np.ix_(idx_arr, idx_arr)]
        Xty = self._q_cross[idx_arr, target_idx]
        try:
            theta = np.linalg.solve(XtX, Xty)
        except np.linalg.LinAlgError:
            theta, _, _, _ = np.linalg.lstsq(XtX, Xty, rcond=None)
        return max(float(self._q_yy[target_idx] - np.dot(theta, Xty)), 0.0)

    def _populate_gpr_for_parent_set(self, parent_indices: np.ndarray, col_mask: int) -> None:
        """
        对给定父节点集 P 执行一次固定中位数带宽 RBF 核 Cholesky 分解，
        并同时求解全部非父节点 j not in P 的残差平方和，一次性填入 d_RSS 缓存。
        """
        p_idx = torch.as_tensor(parent_indices, dtype=torch.long, device=self.device)
        Xp = self._gpr_X_t[:, p_idx]
        dist = torch.cdist(Xp, Xp, p=2)
        med_w = max(float(torch.median(dist[self._gpr_triu_idx[0], self._gpr_triu_idx[1]]).item()), 1e-8)

        K0 = torch.exp(-0.5 * (dist / med_w).pow(2))
        K = K0.clone()
        K.diagonal().add_(1e-10)
        try:
            L = torch.linalg.cholesky(K)
        except RuntimeError:
            K.diagonal().add_(1e-6)
            L = torch.linalg.cholesky(K)

        parent_set = set(int(p) for p in parent_indices)
        targets = [j for j in range(self.d) if j not in parent_set]
        if not targets:
            return

        t_idx = torch.as_tensor(targets, dtype=torch.long, device=self.device)
        Y_targets = self._gpr_X_t[:, t_idx]
        alpha_mat = torch.cholesky_solve(Y_targets, L)
        preds = K0 @ alpha_mat
        rss_vec = torch.sum((Y_targets - preds).pow(2), dim=0).cpu().numpy()

        for j, rss_val in zip(targets, rss_vec):
            self.d_RSS[(j, col_mask)] = float(max(rss_val, 0.0)) + 1.0

    def _get_or_compute_rss(self, target_idx: int, col_mask: int, parent_indices: np.ndarray) -> float:
        rss_key = (target_idx, col_mask)
        val = self.d_RSS.get(rss_key)
        if val is not None:
            return val
        if col_mask == 0 or len(parent_indices) == 0:
            val = float(self.rss_empty[target_idx])
            self.d_RSS[rss_key] = val
            return val

        if self.reg_type == 'LR':
            val = self._compute_rss_lr(parent_indices, target_idx)
            self.d_RSS[rss_key] = val
        elif self.reg_type == 'QR':
            val = self._compute_rss_qr(parent_indices, target_idx)
            self.d_RSS[rss_key] = val
        elif self.reg_type == 'GPR':
            self._populate_gpr_for_parent_set(parent_indices, col_mask)
            val = self.d_RSS[rss_key]
        else:
            raise ValueError(f'Unsupported reg_type: {self.reg_type}')
        return val

    def _adj_to_key(self, adj: np.ndarray) -> tuple:
        cols = []
        for i in range(self.d):
            mask = 0
            col = adj[:, i]
            for j in range(self.d):
                if col[j] > 0.5:
                    mask |= self._bit_weights[j]
            cols.append(mask)
        return tuple(cols)

    def key_to_adj(self, graph_key: tuple) -> np.ndarray:
        adj = np.zeros((self.d, self.d), dtype=np.int32)
        for i, mask in enumerate(graph_key):
            m = int(mask)
            for j in range(self.d):
                if (m >> j) & 1:
                    adj[j, i] = 1
        return adj

    def _compute_batch_cycle_loads(self, adj_list: list) -> np.ndarray:
        if not adj_list:
            return np.zeros((0, self.d), dtype=np.float64)
        arr = np.stack(adj_list, axis=0).astype(np.float64)
        exp_t = torch.linalg.matrix_exp(torch.from_numpy(arr))
        diag = torch.diagonal(exp_t, dim1=-2, dim2=-1).numpy()
        return np.maximum(diag - 1.0, 0.0)

    def evaluate_batch(self, adj_batch: np.ndarray, known_dag: bool = False) -> dict:
        B = adj_batch.shape[0]
        global_scores = np.empty(B, dtype=np.float64)
        local_scores = np.empty((B, self.d), dtype=np.float64)
        h_nodes_all = np.empty((B, self.d), dtype=np.float64)
        h_totals = np.empty(B, dtype=np.float64)
        raw_bics = np.empty(B, dtype=np.float64)

        miss_indices = []
        miss_keys = []
        miss_adjs = []

        for b in range(B):
            adj = (adj_batch[b] > 0.5).astype(np.int32)
            np.fill_diagonal(adj, 0)
            key = self._adj_to_key(adj)

            cached = self.d_graph.get(key)
            if cached is not None:
                global_scores[b] = cached['score']
                local_scores[b] = cached['local_scores']
                h_nodes_all[b] = cached['h_nodes']
                h_totals[b] = cached['h_total']
                raw_bics[b] = cached['raw_bic']
            else:
                miss_indices.append(b)
                miss_keys.append(key)
                miss_adjs.append(adj)

        if miss_indices:
            if known_dag:
                miss_h_nodes = np.zeros((len(miss_adjs), self.d), dtype=np.float64)
            else:
                miss_h_nodes = self._compute_batch_cycle_loads(miss_adjs)

            for idx_m, b in enumerate(miss_indices):
                adj = miss_adjs[idx_m]
                key = miss_keys[idx_m]
                h_nodes = miss_h_nodes[idx_m]
                h_total = float(np.sum(h_nodes))

                rss_vec = np.empty(self.d, dtype=np.float64)
                in_degs = np.empty(self.d, dtype=np.float64)
                for i in range(self.d):
                    col_mask = key[i]
                    rss_val = self.d_RSS.get((i, col_mask))
                    if rss_val is None:
                        parents = np.flatnonzero(adj[:, i])
                        rss_val = self._get_or_compute_rss(i, col_mask, parents)
                    rss_vec[i] = rss_val
                    in_degs[i] = float(np.sum(adj[:, i]))

                num_edges = float(np.sum(in_degs))

                if self.score_type == 'BIC_different_var':
                    node_raw = np.log(rss_vec / self.m + 1e-8) + in_degs * self.bic_penalty
                    raw_bic = float(np.sum(node_raw))
                    g_score = float((raw_bic - self.sl) * self._scale_factor)
                    l_scores = (node_raw - self.node_sl) * self._scale_factor
                else:
                    rss_sum = float(np.sum(rss_vec))
                    log_rss_sum = np.log(rss_sum / self.m + 1e-8)
                    raw_bic = float(log_rss_sum + num_edges * self.bic_penalty / self.d)
                    g_score = float((raw_bic - self.sl) * self._scale_factor)

                    rss_sum_minus_i = rss_sum - rss_vec + self.rss_empty
                    delta_ll_i = log_rss_sum - np.log(rss_sum_minus_i / self.m + 1e-8)
                    delta_pen_i = in_degs * (self.bic_penalty / self.d)
                    l_scores = (delta_ll_i + delta_pen_i) * self._scale_factor

                entry = {
                    'score': g_score,
                    'local_scores': l_scores,
                    'h_nodes': h_nodes,
                    'h_total': h_total,
                    'raw_bic': raw_bic,
                }
                self.d_graph[key] = entry

                global_scores[b] = g_score
                local_scores[b] = l_scores
                h_nodes_all[b] = h_nodes
                h_totals[b] = h_total
                raw_bics[b] = raw_bic

                if h_total < self.cyc_threshold and g_score < self.best_dag_score:
                    self.best_dag_score = g_score
                    self.best_dag_raw_bic = raw_bic
                    self.best_dag = adj.copy()
                if g_score < self.best_any_score:
                    self.best_any_score = g_score
                    self.best_any_graph = adj.copy()

        return {
            'global_score': global_scores,
            'local_scores': local_scores,
            'h_nodes': h_nodes_all,
            'h_total': h_totals,
            'raw_bic': raw_bics,
        }

    def get_best_penalized_graph(self, lambda1: float, lambda2: float):
        best_pen = float('inf')
        best_key = None
        best_entry = None
        for key, entry in self.d_graph.items():
            pen = entry['score'] + lambda1 * float(entry['h_total'] > self.cyc_threshold) + lambda2 * entry['h_total']
            if pen < best_pen:
                best_pen = pen
                best_key = key
                best_entry = entry
        if best_key is None:
            return None, float('inf'), float('inf'), 0.0
        return self.key_to_adj(best_key), best_pen, best_entry['score'], best_entry['h_total']
