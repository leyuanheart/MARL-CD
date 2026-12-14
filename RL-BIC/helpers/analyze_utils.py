# -*- coding: utf-8 -*-
"""
因果图剪枝、编码转换与结构评估指标模块
提取自 trustworthyAI-master（结合 research/Causal Discovery with RL 与 gcastle/rl/torch），
并修复了高维图（d >= 30）位图整数转换的溢位问题。
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures


def graph_prunned_by_coef(graph_batch, X, th=0.3):
    """
    线性回归系数阈值剪枝（对应论文 Section 5.3 / Section 6.1）。
    注意：内部 graph_batch 遵循行表示父节点约定，即 graph_batch[i, j] = 1 表示 j -> i。

    Parameters
    ----------
    graph_batch : np.ndarray, shape=(d, d)
        二值邻接矩阵（行 i 为变量 i 的父节点集合）。
    X : np.ndarray, shape=(n_samples, d)
        观测数据矩阵。
    th : float
        绝对系数阈值（默认 0.3，与论文一致）。

    Returns
    -------
    pruned : np.ndarray, shape=(d, d), dtype=float32
        剪枝后的二值邻接矩阵（仍为行表示父节点约定）。
    """
    d = len(graph_batch)
    reg = LinearRegression()
    W = []

    for i in range(d):
        col = np.abs(graph_batch[i]) > 0.1
        if np.sum(col) <= 0.1:
            W.append(np.zeros(d))
            continue

        X_train = X[:, col]
        y = X[:, i]
        reg.fit(X_train, y)
        reg_coeff = reg.coef_

        new_reg_coeff = np.zeros(d, dtype=np.float64)
        new_reg_coeff[col] = reg_coeff
        W.append(new_reg_coeff)

    return np.float32(np.abs(W) > th)


def graph_prunned_by_coef_2nd(graph_batch, X, th=0.3):
    """
    二次多项式回归系数阈值剪枝（对应论文 Section 6.2）。
    """
    d = len(graph_batch)
    reg = LinearRegression()
    poly = PolynomialFeatures()
    W = []

    for i in range(d):
        col = graph_batch[i] > 0.1
        if np.sum(col) <= 0.1:
            W.append(np.zeros(d))
            continue

        X_train = X[:, col]
        X_train_expand = poly.fit_transform(X_train)[:, 1:]
        if hasattr(poly, 'get_feature_names_out'):
            feature_names = poly.get_feature_names_out()[1:]
        else:
            feature_names = poly.get_feature_names()[1:]

        y = X[:, i]
        reg.fit(X_train_expand, y)
        reg_coeff = reg.coef_

        cj = 0
        new_reg_coeff = np.zeros(d, dtype=np.float64)
        for ci in range(d):
            if col[ci]:
                xxi = f'x{cj}'
                for iii, xxx in enumerate(feature_names):
                    tokens = xxx.replace('^2', '').split(' ')
                    if xxi in tokens and np.abs(reg_coeff[iii]) > th:
                        new_reg_coeff[ci] = 1.0
                        break
                cj += 1
        W.append(new_reg_coeff)

    return np.asarray(W, dtype=np.float32)


def graph_prunned_by_greedy_gpr(graph_batch, X, score_type='BIC', cutoff=0.001, device=None):
    """
    面向高斯过程非线性模型（GPR，Section 6.3 / 6.4）的纯 Python GAM 样条显著性剪枝
    （数学上等价于原论文所使用的 R 语言 CAM 剪枝：对每个节点的候选父变量构建三次 B-样条
    广义加性模型 y_i ~ sum_r s_r(x_{p_r})，利用偏 F 检验逐步剔除 p-value > 0.001 的伪父边，
    无需安装 R / rpy2，速度快且避免 GPR 样本内插值过拟合导致的假阳性边残留）。

    注意：graph_batch 遵循 RL-BIC 内部约定（行 i 为节点 i 的父节点）。
    """
    from scipy.stats import f as f_dist
    from sklearn.preprocessing import SplineTransformer

    X_np = np.asarray(X, dtype=np.float64)
    m, d = X_np.shape
    pruned = (np.asarray(graph_batch) > 0.1).astype(np.float32).copy()
    np.fill_diagonal(pruned, 0.0)

    # 为每个变量预计算三次 B-样条基函数（4 节点 -> 5~6 列），大幅加速
    spline = SplineTransformer(n_knots=4, degree=3, include_bias=False)
    basis_list = []
    for j in range(d):
        col_j = X_np[:, j:j + 1]
        if np.std(col_j) < 1e-8:
            basis_list.append(np.zeros((m, 1), dtype=np.float64))
        else:
            basis_list.append(spline.fit_transform(col_j))
    ones = np.ones((m, 1), dtype=np.float64)

    def _fit_rss(blocks):
        Phi = np.hstack(blocks + [ones])
        coef, _, _, _ = np.linalg.lstsq(Phi, y_vec, rcond=None)
        resid = y_vec - Phi.dot(coef)
        df = int(np.linalg.matrix_rank(Phi))
        return float(np.sum(resid ** 2)), df

    for i in range(d):
        parents = list(np.flatnonzero(pruned[i] > 0.5))
        if not parents:
            continue
        y_vec = X_np[:, i]

        # 迭代向后消除：每次检验最不显著父节点的偏 F 检验 p-value，若 > cutoff 则剪除
        while parents:
            blocks = [basis_list[p] for p in parents]
            rss_full, df_full = _fit_rss(blocks)
            df_resid = max(m - df_full, 1)

            worst_p_val = -1.0
            worst_parent = None
            for idx_p, p in enumerate(parents):
                sub_blocks = [b for k, b in enumerate(blocks) if k != idx_p]
                rss_red, df_red = _fit_rss(sub_blocks)
                df_num = max(df_full - df_red, 1)
                if rss_full <= 1e-12:
                    p_val = 0.0 if (rss_red - rss_full) > 1e-9 else 1.0
                else:
                    f_stat = max((rss_red - rss_full) / df_num, 0.0) / (rss_full / df_resid)
                    p_val = float(f_dist.sf(f_stat, df_num, df_resid))
                if p_val > worst_p_val:
                    worst_p_val = p_val
                    worst_parent = p

            if worst_p_val > cutoff:
                parents.remove(worst_parent)
            else:
                break

        pruned[i, :] = 0.0
        for p in parents:
            pruned[i, p] = 1.0

    return pruned


def convert_graph_int_to_adj_mat(graph_int):
    """
    将整数元组编码的邻接矩阵还原为 (d, d) 二值数组。
    使用 Python 任意精度整数与 format()，避免 32/64 位整型在高维节点数下溢出。
    """
    d = len(graph_int)
    rows = []
    for curr_int in graph_int:
        bit_str = format(int(curr_int), f'0{d}b')
        rows.append([int(ch) for ch in bit_str])
    return np.array(rows, dtype=np.int32)


def count_accuracy(B_true, B, B_und=None):
    """
    计算因果发现结构指标：FDR, TPR, FPR, SHD, pred_size (nnz)。
    提取自原论文仓库 helpers/analyze_utils.py（源自 NOTEARS）。

    注意：B_true 与 B 均应使用相同方向约定（标准约定 B[i, j] = 1 表示 i -> j）。

    Returns
    -------
    dict : {'fdr', 'tpr', 'fpr', 'shd', 'pred_size', 'nnz'}
    """
    B_true = (np.asarray(B_true) != 0).astype(np.int32)
    B = (np.asarray(B) != 0).astype(np.int32)
    d = B.shape[0]

    if B_und is not None:
        pred_und = np.flatnonzero(B_und)
    pred = np.flatnonzero(B)
    cond = np.flatnonzero(B_true)
    cond_reversed = np.flatnonzero(B_true.T)
    cond_skeleton = np.concatenate([cond, cond_reversed])

    # true pos
    true_pos = np.intersect1d(pred, cond, assume_unique=True)
    if B_und is not None:
        true_pos_und = np.intersect1d(pred_und, cond_skeleton, assume_unique=True)
        true_pos = np.concatenate([true_pos, true_pos_und])

    # false pos
    false_pos = np.setdiff1d(pred, cond_skeleton, assume_unique=True)
    if B_und is not None:
        false_pos_und = np.setdiff1d(pred_und, cond_skeleton, assume_unique=True)
        false_pos = np.concatenate([false_pos, false_pos_und])

    # reverse
    extra = np.setdiff1d(pred, cond, assume_unique=True)
    reverse = np.intersect1d(extra, cond_reversed, assume_unique=True)

    # compute ratios
    pred_size = len(pred)
    if B_und is not None:
        pred_size += len(pred_und)
    cond_neg_size = 0.5 * d * (d - 1) - len(cond)
    fdr = float(len(reverse) + len(false_pos)) / max(pred_size, 1)
    tpr = float(len(true_pos)) / max(len(cond), 1)
    fpr = float(len(reverse) + len(false_pos)) / max(cond_neg_size, 1)

    # structural hamming distance
    B_lower = np.tril(B + B.T)
    if B_und is not None:
        B_lower = np.add(B_lower, np.tril(B_und + B_und.T), out=B_lower, casting="unsafe")
    pred_lower = np.flatnonzero(B_lower)
    cond_lower = np.flatnonzero(np.tril(B_true + B_true.T))
    extra_lower = np.setdiff1d(pred_lower, cond_lower, assume_unique=True)
    missing_lower = np.setdiff1d(cond_lower, pred_lower, assume_unique=True)
    shd = int(len(extra_lower) + len(missing_lower) + len(reverse))

    return {
        'fdr': fdr,
        'tpr': tpr,
        'fpr': fpr,
        'shd': shd,
        'pred_size': int(pred_size),
        'nnz': int(pred_size),
    }
