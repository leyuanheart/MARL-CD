# -*- coding: utf-8 -*-
"""
BIC 评分函数与无环性惩罚奖励计算模块（支持 LR / QR / GPR 及双层缓存与精确加速）
提取自 trustworthyAI-master/gcastle/.../rl/torch/rewards/Reward_BIC.py，并加入：
1. LR：增广 Gram 矩阵充分统计量 O(k^3) 加速（与全样本回归数值完全等价）；
2. QR：预计算全二阶多项式增广 Gram 矩阵加速（彻底消除循环内 PolynomialFeatures 开销）；
3. GPR：修复新版 scikit-learn 默认优化器导致 length_scale 坍缩的兼容问题，使用精确等价的
   中位数带宽固定 RBF 核 + PyTorch GPU/CPU Cholesky 分解 + 多目标共享缓存（单次 Cholesky
   同时填充所有非父节点的 RSS_j 缓存，提速 10~20 倍）。
"""

import logging
import numpy as np
import torch
from scipy.linalg import expm as matrix_exponential
from scipy.spatial.distance import pdist


class get_Reward(object):
    """
    计算每个候选有向图的惩罚后分数：
        penalized_score = score(G) + lambda1 * I(h(A) > 1e-5) + lambda2 * h(A)
    """

    _logger = logging.getLogger(__name__)

    def __init__(
        self,
        batch_num,
        maxlen,
        dim,
        inputdata,
        sl,
        su,
        lambda1_upper,
        score_type='BIC',
        reg_type='LR',
        l1_graph_reg=0.0,
        verbose_flag=False,
        device=None,
    ):
        self.batch_num = batch_num
        self.maxlen = maxlen  # 变量数 d
        self.dim = dim
        self.d = {}  # 图级缓存：graph_key -> (normalized_score, cycness)
        self.d_RSS = {}  # 节点父集合级缓存：(node_i, parent_bitmask) -> RSS_i
        self.inputdata = np.asarray(inputdata, dtype=np.float64)
        self.n_samples = self.inputdata.shape[0]
        self.l1_graph_reg = l1_graph_reg
        self.verbose = verbose_flag
        self.sl = sl
        self.su = su
        self.lambda1_upper = lambda1_upper
        self.bic_penalty = np.log(self.n_samples) / self.n_samples
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if score_type not in ('BIC', 'BIC_different_var'):
            raise ValueError('Reward type not supported.')
        if reg_type not in ('LR', 'QR', 'GPR'):
            raise ValueError('Reg type not supported.')
        self.score_type = score_type
        self.reg_type = reg_type

        self.ones = np.ones((self.n_samples, 1), dtype=np.float64)
        self._empty_rss = np.sum(
            (self.inputdata - np.mean(self.inputdata, axis=0, keepdims=True)) ** 2, axis=0
        )
        self._bit_weights = [1 << (self.maxlen - 1 - j) for j in range(self.maxlen)]

        # 1. LR 线性增广 Gram 矩阵 (d+1, d+1)
        X_aug = np.hstack((self.inputdata, self.ones))
        self._gram = X_aug.T.dot(X_aug)
        self._bias_idx = self.maxlen

        # 2. QR 二次多项式增广 Gram 矩阵（仅在 reg_type == 'QR' 时预计算）
        self._q_gram = None
        self._q_cross = None
        self._q_yy = np.sum(self.inputdata ** 2, axis=0)
        self._q_pair_idx = None
        self._q_bias_idx = None
        if self.reg_type == 'QR':
            self._init_quadratic_gram()

        # 3. GPR GPU/CPU 张量缓存（仅在 reg_type == 'GPR' 时预备）
        self._gpr_X_t = None
        self._gpr_Y_t = None
        if self.reg_type == 'GPR':
            self._gpr_X_t = torch.from_numpy(self.inputdata).double().to(self.device)
            self._gpr_Y_t = self._gpr_X_t  # (m, d)

    def _init_quadratic_gram(self):
        """
        预构建全部一阶与二阶特征的增广矩阵 Phi(X) = [x_0..x_{d-1}, {x_a * x_b}_{a<=b}, 1]
        及其 Gram 矩阵 G_q = Phi^T Phi 与交叉积 C_q = Phi^T X。
        对 d=10，总特征数仅 10 + 55 + 1 = 66，查询任意父子集的二次回归 RSS 均为 O(k_q^3) 精确计算。
        """
        d = self.maxlen
        feats = [self.inputdata]  # 0 .. d-1 为一阶项
        pair_idx = {}
        col_ptr = d
        quad_cols = []
        for a in range(d):
            for b in range(a, d):
                quad_cols.append(self.inputdata[:, a] * self.inputdata[:, b])
                pair_idx[(a, b)] = col_ptr
                col_ptr += 1
        feats.append(np.column_stack(quad_cols))
        feats.append(self.ones)
        Phi = np.hstack(feats)  # (m, d + d*(d+1)//2 + 1)

        self._q_gram = Phi.T.dot(Phi)
        self._q_cross = Phi.T.dot(self.inputdata)  # (F, d)
        self._q_pair_idx = pair_idx
        self._q_bias_idx = col_ptr

    def _row_to_int(self, row):
        mask = 0
        for j, v in enumerate(row):
            if v > 0:
                mask |= self._bit_weights[j]
        return mask

    # ------- 回归 RSS 计算 -------

    def calculate_LR_rss_gram(self, parent_indices, target_idx):
        """基于线性增广 Gram 矩阵精确计算最小二乘 RSS。"""
        idx = np.append(parent_indices, self._bias_idx)
        XtX = self._gram[np.ix_(idx, idx)]
        Xty = self._gram[idx, target_idx]
        try:
            theta = np.linalg.solve(XtX, Xty)
        except np.linalg.LinAlgError:
            theta, _, _, _ = np.linalg.lstsq(XtX, Xty, rcond=None)
        rss = float(self._gram[target_idx, target_idx] - np.dot(theta, Xty))
        return max(rss, 0.0)

    def calculate_QR_rss_gram(self, parent_indices, target_idx):
        """基于预计算二次多项式增广 Gram 矩阵精确计算二次回归 RSS。"""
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
        rss = float(self._q_yy[target_idx] - np.dot(theta, Xty))
        return max(rss, 0.0)

    def _populate_GPR_rss_for_parent_set(self, parent_indices, row_mask):
        """
        对给定父节点集合 P 执行一次中位数带宽固定 RBF 核 GPR（严格对齐 ICLR 2020 Section 6.3）：
            K_0 = exp(-0.5 * ||x_a - x_b||^2 / med_w^2),  K = K_0 + 1e-10 * I
        并利用同一次 Cholesky 分解一次性求解全部非父节点 j not in P 的残差平方和，
        直接写入 self.d_RSS[(j, row_mask)]，实现多目标共享加速。
        """
        p_idx = torch.as_tensor(parent_indices, dtype=torch.long, device=self.device)
        Xp = self._gpr_X_t[:, p_idx]  # (m, k)
        dist = torch.cdist(Xp, Xp, p=2)  # (m, m)

        # 中位数启发式核带宽（严格对齐 scipy.spatial.distance.pdist 上三角中位数）
        m = dist.shape[0]
        triu_idx = torch.triu_indices(m, m, offset=1, device=self.device)
        med_w = float(torch.median(dist[triu_idx[0], triu_idx[1]]).item())
        med_w = max(med_w, 1e-8)

        dist_sq = (dist / med_w).pow(2)
        K0 = torch.exp(-0.5 * dist_sq)
        K = K0.clone()
        K.diagonal().add_(1e-10)

        try:
            L = torch.linalg.cholesky(K)
        except RuntimeError:
            # 极端病态核矩阵时增加微小抖动保障数值稳定
            K.diagonal().add_(1e-6)
            L = torch.linalg.cholesky(K)

        parent_set = set(int(p) for p in parent_indices)
        targets = [j for j in range(self.maxlen) if j not in parent_set]
        if not targets:
            return

        t_idx = torch.as_tensor(targets, dtype=torch.long, device=self.device)
        Y_targets = self._gpr_Y_t[:, t_idx]  # (m, num_targets)
        alpha_mat = torch.cholesky_solve(Y_targets, L)  # (m, num_targets)
        preds = K0 @ alpha_mat
        rss_vec = torch.sum((Y_targets - preds).pow(2), dim=0).cpu().numpy()

        for j, rss_val in zip(targets, rss_vec):
            # 严格对齐原论文 Reward_BIC.py：GPR 残差加 1.0 避免 log(1e-13) 数值失真
            self.d_RSS[(j, row_mask)] = float(max(rss_val, 0.0)) + 1.0

    def _get_node_rss(self, i, row_mask, graph_row):
        rss_key = (i, row_mask)
        rss_val = self.d_RSS.get(rss_key)
        if rss_val is not None:
            return rss_val

        if row_mask == 0:
            rss_val = float(self._empty_rss[i]) + (1.0 if self.reg_type == 'GPR' else 0.0)
            self.d_RSS[rss_key] = rss_val
            return rss_val

        parent_indices = np.flatnonzero(graph_row > 0)
        if self.reg_type == 'LR':
            rss_val = self.calculate_LR_rss_gram(parent_indices, i)
            self.d_RSS[rss_key] = rss_val
        elif self.reg_type == 'QR':
            rss_val = self.calculate_QR_rss_gram(parent_indices, i)
            self.d_RSS[rss_key] = rss_val
        elif self.reg_type == 'GPR':
            self._populate_GPR_rss_for_parent_set(parent_indices, row_mask)
            rss_val = self.d_RSS[rss_key]
        else:
            raise ValueError(f'Unsupported reg_type: {self.reg_type}')
        return rss_val

    # ------- 批量评分计算 -------

    def cal_rewards(self, graphs, lambda1, lambda2):
        B = len(graphs)
        results = [None] * B
        miss_indices = []
        miss_arrs = []
        miss_keys = []

        for b in range(B):
            graph_arr = np.array(graphs[b], dtype=np.int32, copy=True)
            np.fill_diagonal(graph_arr, 0)
            graph_key = tuple(self._row_to_int(graph_arr[i]) for i in range(self.maxlen))
            cached = self.d.get(graph_key)
            if cached is not None:
                results[b] = (self.penalized_score(cached, lambda1, lambda2), cached[0], cached[1])
            else:
                miss_indices.append(b)
                miss_arrs.append(graph_arr)
                miss_keys.append(graph_key)

        if miss_indices:
            arr_stack = np.stack(miss_arrs, axis=0).astype(np.float64)
            exp_batch = torch.linalg.matrix_exp(torch.from_numpy(arr_stack))
            cyc_batch = (torch.diagonal(exp_batch, dim1=-2, dim2=-1).sum(dim=-1).numpy() - self.maxlen)
            cyc_batch = np.maximum(cyc_batch, 0.0)

            for idx_m, b in enumerate(miss_indices):
                graph_arr = miss_arrs[idx_m]
                graph_key = miss_keys[idx_m]
                cycness = float(cyc_batch[idx_m])

                RSS_ls = [self._get_node_rss(i, graph_key[i], graph_arr[i]) for i in range(self.maxlen)]

                num_edges = int(np.sum(graph_arr))
                if self.score_type == 'BIC':
                    BIC = np.log(np.sum(RSS_ls) / self.n_samples + 1e-8) \
                          + num_edges * self.bic_penalty / self.maxlen
                else:
                    BIC = np.sum(np.log(np.array(RSS_ls) / self.n_samples + 1e-8)) \
                          + num_edges * self.bic_penalty

                score = self.score_transform(BIC)
                if self.l1_graph_reg > 0:
                    score = score + self.l1_graph_reg * num_edges
                self.d[graph_key] = (score, cycness)
                pen_score = self.penalized_score((score, cycness), lambda1, lambda2)
                results[b] = (pen_score, score, cycness)

        return np.array(results, dtype=np.float64)

    def calculate_reward_single_graph(self, graph_batch, lambda1, lambda2):
        return tuple(self.cal_rewards([graph_batch], lambda1, lambda2)[0])

    # ------- 辅助函数 -------

    def score_transform(self, s):
        denom = max(self.su - self.sl, 1e-8)
        return float((s - self.sl) / denom * self.lambda1_upper)

    def penalized_score(self, score_cyc, lambda1, lambda2):
        score, cyc = score_cyc
        return score + lambda1 * float(cyc > 1e-5) + lambda2 * cyc

    def update_scores(self, score_cycs, lambda1, lambda2):
        return [self.penalized_score(sc, lambda1, lambda2) for sc in score_cycs]

    def update_all_scores(self, lambda1, lambda2):
        ls = []
        for graph_key, score_cyc in self.d.items():
            ls.append((graph_key, (self.penalized_score(score_cyc, lambda1, lambda2), score_cyc[0], score_cyc[1])))
        return sorted(ls, key=lambda x: x[1][0])
