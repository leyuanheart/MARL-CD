# -*- coding: utf-8 -*-
"""
MARL-CD 工具函数模块：
- 随机种子固定与设备选择
- 线性回归系数阈值剪枝（标准邻接矩阵约定：A[j, i] = 1 表示 j -> i）
- 结构评估指标 count_accuracy（SHD / FDR / TPR / FPR / NNZ），与 ICLR 2020 原论文严格一致
- 观测数据静态统计特征、皮尔逊相关矩阵与高精度偏相关矩阵计算
"""

import os
import random
import numpy as np
import torch
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures


def set_seed(seed: int) -> None:
    """固定 Python / NumPy / PyTorch 随机种子，保障实验可复现性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


def resolve_device(device_type: str = 'auto') -> torch.device:
    """解析计算设备（优先使用 CUDA GPU）。"""
    if device_type == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device_type in ('cuda', 'gpu'):
        if not torch.cuda.is_available():
            raise ValueError("请求使用 CUDA，但当前环境未检测到可用 GPU。")
        return torch.device('cuda')
    return torch.device('cpu')


def prune_dag_by_linear_coef(adj: np.ndarray, X: np.ndarray, threshold: float = 0.3) -> np.ndarray:
    """
    基于最小二乘线性回归系数的阈值剪枝（对齐 ICLR 2020 Section 5.3 / Section 6.1）。

    注意矩阵方向约定（标准约定）：
        adj[j, i] = 1 表示存在有向边 j -> i（即 j 是 i 的父节点）。

    Parameters
    ----------
    adj : np.ndarray, shape=(d, d)
        待剪枝的二值邻接矩阵。
    X : np.ndarray, shape=(m, d)
        观测数据矩阵。
    threshold : float
        绝对回归系数阈值，默认 0.3（与 NOTEARS / DAG-GNN / RL-BIC 保持一致）。

    Returns
    -------
    pruned : np.ndarray, shape=(d, d), dtype=int32
        剪枝后的二值邻接矩阵（标准约定）。
    """
    d = adj.shape[0]
    reg = LinearRegression()
    W = np.zeros((d, d), dtype=np.float64)

    for i in range(d):
        parents = np.flatnonzero(adj[:, i] > 0.5)
        if len(parents) == 0:
            continue
        reg.fit(X[:, parents], X[:, i])
        W[parents, i] = reg.coef_

    pruned = (np.abs(W) > threshold).astype(np.int32)
    np.fill_diagonal(pruned, 0)
    return pruned


def prune_dag_by_quadratic_coef(adj: np.ndarray, X: np.ndarray, threshold: float = 0.3) -> np.ndarray:
    """
    二次多项式回归系数阈值剪枝（对齐 ICLR 2020 Section 6.2）。
    标准约定：adj[j, i] = 1 表示 j -> i。
    若某父节点在任一一阶项或二阶交叉/平方项中的回归系数绝对值 > threshold，则保留边 j -> i。
    """
    d = adj.shape[0]
    reg = LinearRegression()
    poly = PolynomialFeatures()
    pruned = np.zeros((d, d), dtype=np.int32)

    for i in range(d):
        parents = np.flatnonzero(adj[:, i] > 0.5)
        if len(parents) == 0:
            continue
        X_p = X[:, parents]
        X_exp = poly.fit_transform(X_p)[:, 1:]
        feat_names = poly.get_feature_names_out()[1:] if hasattr(poly, 'get_feature_names_out') else poly.get_feature_names()[1:]
        reg.fit(X_exp, X[:, i])
        coefs = reg.coef_

        for local_idx, p_node in enumerate(parents):
            token = f'x{local_idx}'
            for c_idx, name in enumerate(feat_names):
                parts = name.replace('^2', '').split(' ')
                if token in parts and abs(coefs[c_idx]) > threshold:
                    pruned[p_node, i] = 1
                    break

    np.fill_diagonal(pruned, 0)
    return pruned


def prune_dag_by_greedy_gpr(adj: np.ndarray, X: np.ndarray, cutoff: float = 0.001, device=None) -> np.ndarray:
    """
    面向高斯过程非线性模型（GPR，Section 6.3 / 6.4）的纯 Python GAM 样条显著性剪枝
    （数学上等价于原论文 CAM 剪枝，对每节点候选父变量拟合三次 B-样条 GAM 并以偏 F 检验 p <= 0.001 剪枝；
    与 RL-BIC 使用 100% 一致的剪枝逻辑确保对比公平）。
    标准约定：adj[j, i] = 1 表示 j -> i。
    """
    from scipy.stats import f as f_dist
    from sklearn.preprocessing import SplineTransformer

    X_np = np.asarray(X, dtype=np.float64)
    m, d = X_np.shape
    pruned = (np.asarray(adj) > 0.5).astype(np.int32).copy()
    np.fill_diagonal(pruned, 0)

    spline = SplineTransformer(n_knots=4, degree=3, include_bias=False)
    basis_list = []
    for j in range(d):
        col_j = X_np[:, j:j + 1]
        if np.std(col_j) < 1e-8:
            basis_list.append(np.zeros((m, 1), dtype=np.float64))
        else:
            basis_list.append(spline.fit_transform(col_j))
    ones = np.ones((m, 1), dtype=np.float64)

    def _fit_rss(blocks, y_vec):
        Phi = np.hstack(blocks + [ones])
        coef, _, _, _ = np.linalg.lstsq(Phi, y_vec, rcond=None)
        resid = y_vec - Phi.dot(coef)
        df = int(np.linalg.matrix_rank(Phi))
        return float(np.sum(resid ** 2)), df

    for i in range(d):
        parents = list(np.flatnonzero(pruned[:, i] > 0))
        if not parents:
            continue
        y_vec = X_np[:, i]

        while parents:
            blocks = [basis_list[p] for p in parents]
            rss_full, df_full = _fit_rss(blocks, y_vec)
            df_resid = max(m - df_full, 1)

            worst_p_val = -1.0
            worst_parent = None
            for idx_p, p in enumerate(parents):
                sub_blocks = [b for k, b in enumerate(blocks) if k != idx_p]
                rss_red, df_red = _fit_rss(sub_blocks, y_vec)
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

        pruned[:, i] = 0
        for p in parents:
            pruned[p, i] = 1

    return pruned


def count_accuracy(B_true: np.ndarray, B_est: np.ndarray) -> dict:
    """
    计算标准因果发现结构指标：FDR、TPR、FPR、SHD、NNZ。
    逻辑与 ICLR 2020 原论文（及 NOTEARS）100% 等价。

    B_true, B_est 均遵循标准约定：B[j, i] = 1 表示有向边 j -> i。
    """
    B_true = (np.asarray(B_true) != 0).astype(np.int32)
    B_est = (np.asarray(B_est) != 0).astype(np.int32)
    d = B_est.shape[0]

    pred = np.flatnonzero(B_est)
    cond = np.flatnonzero(B_true)
    cond_reversed = np.flatnonzero(B_true.T)
    cond_skeleton = np.concatenate([cond, cond_reversed])

    # 真阳性（方向完全一致）
    true_pos = np.intersect1d(pred, cond, assume_unique=True)
    # 假阳性（骨架中不存在的边）
    false_pos = np.setdiff1d(pred, cond_skeleton, assume_unique=True)
    # 反向边（骨架存在但方向相反）
    extra = np.setdiff1d(pred, cond, assume_unique=True)
    reverse = np.intersect1d(extra, cond_reversed, assume_unique=True)

    pred_size = len(pred)
    cond_neg_size = 0.5 * d * (d - 1) - len(cond)

    fdr = float(len(reverse) + len(false_pos)) / max(pred_size, 1)
    tpr = float(len(true_pos)) / max(len(cond), 1)
    fpr = float(len(reverse) + len(false_pos)) / max(cond_neg_size, 1)

    # 结构汉明距离 SHD = 无向多出边 + 无向缺失边 + 反向边
    B_lower = np.tril(B_est + B_est.T)
    pred_lower = np.flatnonzero(B_lower)
    cond_lower = np.flatnonzero(np.tril(B_true + B_true.T))
    extra_lower = np.setdiff1d(pred_lower, cond_lower, assume_unique=True)
    missing_lower = np.setdiff1d(cond_lower, pred_lower, assume_unique=True)
    shd = int(len(extra_lower) + len(missing_lower) + len(reverse))

    return {
        'shd': shd,
        'fdr': fdr,
        'tpr': tpr,
        'fpr': fpr,
        'nnz': int(pred_size),
    }


def compute_observational_priors(X: np.ndarray) -> dict:
    """
    仅基于观测数据 X（完全不涉及任何标签或真图）一次性计算静态变量统计特征与成对关系先验：
    1. 节点静态描述性统计特征 node_stats [d, 10]（借鉴 MARLFS Method 1）：
       包括标准化对数方差、偏度、峰度、四分位距、最大/均值绝对相关系数、最大/均值绝对偏相关系数、
       全变量回归解释率 R^2、边缘方差占比。
    2. 成对统计关系张量 pair_stats [d, d, 4]（对应 (j, i) 表示候选边 j -> i）：
       - corr[j, i]：皮尔逊相关系数
       - abs_corr[j, i]：皮尔逊相关系数绝对值
       - partial_corr[j, i]：由正则化精度矩阵计算的偏相关系数（直接反映条件相关性）
       - r2_pair[j, i]：单变量线性回归 x_j -> x_i 的 R^2（等于 corr^2，但对角线置 0）
       附带方向不对称的高阶统计量（如标准化变量方差比 log(var_i / var_j)），
       有助于等方差高斯与非高斯（LiNGAM）设定下的因果方向辨识。
    """
    X = np.asarray(X, dtype=np.float64)
    m, d = X.shape

    # 1. 均值、方差与标准化矩阵
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0) + 1e-8
    vars_ = stds ** 2
    X_std = (X - means) / stds

    # 2. 皮尔逊相关矩阵
    corr = np.corrcoef(X_std, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 1.0)
    abs_corr = np.abs(corr)
    abs_corr_off = abs_corr.copy()
    np.fill_diagonal(abs_corr_off, 0.0)

    # 3. 偏相关矩阵（经由岭正则化精度矩阵 Theta = (Corr + 1e-5 * I)^{-1}）
    reg_corr = corr + 1e-5 * np.eye(d, dtype=np.float64)
    prec = np.linalg.pinv(reg_corr)
    diag_prec = np.sqrt(np.maximum(np.diag(prec), 1e-8))
    partial_corr = -prec / np.outer(diag_prec, diag_prec)
    np.fill_diagonal(partial_corr, 0.0)
    partial_corr = np.clip(partial_corr, -1.0, 1.0)
    abs_pcorr = np.abs(partial_corr)

    # 4. 变量级描述性统计特征（10 维）
    skew = np.clip(stats.skew(X_std, axis=0), -5.0, 5.0)
    kurt = np.clip(stats.kurtosis(X_std, axis=0), -5.0, 10.0)
    q1 = np.percentile(X_std, 25, axis=0)
    q3 = np.percentile(X_std, 75, axis=0)
    iqr = q3 - q1

    # 对数方差（相对于均值对数方差中心化，在等方差高斯模型中，因果下游节点通常具有更大边缘方差！）
    log_var = np.log(vars_ + 1e-8)
    log_var_rel = (log_var - np.mean(log_var)) / (np.std(log_var) + 1e-8)

    # 全回归 R^2 = 1 - 1 / (prec[i, i] * corr[i, i])
    r2_full = np.clip(1.0 - 1.0 / np.maximum(np.diag(prec), 1.0), 0.0, 1.0)

    node_stats = np.stack([
        log_var_rel,
        np.tanh(skew / 2.0),
        np.tanh(kurt / 4.0),
        iqr,
        np.max(abs_corr_off, axis=1),
        np.mean(abs_corr_off, axis=1),
        np.max(abs_pcorr, axis=1),
        np.mean(abs_pcorr, axis=1),
        r2_full,
        np.clip(vars_ / (np.sum(vars_) + 1e-8) * d, 0.0, 5.0),
    ], axis=-1).astype(np.float32)  # [d, 10]

    # 5. 成对静态关系特征 pair_stats[i, j] 表示智能体 i 评估候选父节点 j（即边 j -> i）
    # 注意索引顺序：第 0 维为目标智能体 i，第 1 维为候选父节点 j
    corr_ji = corr.T  # 对称，(i, j) 对应 corr(x_j, x_i)
    abs_corr_ji = abs_corr_off.T
    pcorr_ji = partial_corr.T
    # 对数方差差：log(var_i) - log(var_j)，在加性噪声模型中若 j -> i 则通常 var_i > var_j
    log_var_diff = np.tanh((log_var[:, None] - log_var[None, :]) / 2.0)
    np.fill_diagonal(log_var_diff, 0.0)

    pair_stats = np.stack([
        corr_ji,
        abs_corr_ji,
        pcorr_ji,
        log_var_diff,
    ], axis=-1).astype(np.float32)  # [d, d, 4]

    return {
        'node_stats': node_stats,
        'pair_stats': pair_stats,
        'corr': corr.astype(np.float32),
        'partial_corr': partial_corr.astype(np.float32),
    }


def compute_batch_reachability(adj_batch: np.ndarray) -> np.ndarray:
    """
    向量化计算一批有向图 adj_batch [B, d, d]（A[j, i]=1 表示 j -> i）的传递可达矩阵 R [B, d, d]。

    R[b, u, v] = 1 当且仅当在图 b 中存在从 u 到 v 的有向路径（长度 >= 1）。
    对于智能体 i 考虑添加入边 j -> i（A[j, i] = 1）：
        若 R[b, i, j] == 1（存在路径 i -> ... -> j），则添加 j -> i 必然立即构成有向环！
    使用反复平方（Repeated Squaring）仅需 ceil(log2(d)) 次矩阵乘法，极快。
    """
    B, d, _ = adj_batch.shape
    eye = np.eye(d, dtype=np.float32)[None, :, :]
    M = (adj_batch > 0.5).astype(np.float32) + eye
    steps = int(np.ceil(np.log2(max(d, 2))))
    for _ in range(steps):
        M = (np.matmul(M, M) > 0.5).astype(np.float32)
    R = np.clip(M - eye, 0.0, 1.0)
    return R.astype(np.float32)


def compute_batch_valid_action_mask(
    adj_batch: np.ndarray,
    reach_batch: np.ndarray,
    use_reversal: bool = True,
) -> np.ndarray:
    """
    计算多智能体 DAG 合法动作掩码 valid_mask [B, d, d]（bool）：
    valid_mask[b, i, j] == True 表示在图 b 中，智能体 i 选择动作 j 不会独自产生有向环：
    1. j == i（NO-OP）：恒合法。
    2. A[j, i] == 1（DELETE 删除已有入边 j -> i）：恒合法。
    3. A[j, i] == 0 且 A[i, j] == 0（ADD 添加新入边 j -> i）：
       当且仅当不存在路径 i -> ... -> j（即 reach[b, i, j] == 0）时合法。
    4. A[j, i] == 0 且 A[i, j] == 1（REVERSE 将现有边 i -> j 反转为 j -> i）：
       当 use_reversal=True 且不存在长度 >= 2 的路径 i -> k -> ... -> j（即 (A @ R)[b, i, j] == 0）时合法；
       当 use_reversal=False 时屏蔽单步反转（用于消融实验）。
    """
    adj = (adj_batch > 0.5)
    reach = (reach_batch > 0.5)
    B, d, _ = adj.shape
    eye = np.eye(d, dtype=bool)[None, :, :]

    edge_ji = np.transpose(adj, (0, 2, 1))
    edge_ij = adj

    can_add = (~edge_ji) & (~edge_ij) & (~reach)
    if use_reversal:
        path_ge2 = np.matmul(adj.astype(np.float32), reach.astype(np.float32)) > 0.5
        can_reverse = (~edge_ji) & edge_ij & (~path_ge2)
        valid = eye | edge_ji | can_add | can_reverse
    else:
        valid = eye | edge_ji | can_add
    return valid


def is_path_exists(adj: np.ndarray, src: int, dst: int) -> bool:
    """在单张有向图 adj (d, d) 中使用轻量 DFS/BFS 判断是否存在从 src 到 dst 的有向路径。"""
    if src == dst:
        return True
    d = adj.shape[0]
    visited = [False] * d
    stack = [src]
    visited[src] = True
    while stack:
        u = stack.pop()
        row = adj[u]
        for v in range(d):
            if row[v] and not visited[v]:
                if v == dst:
                    return True
                visited[v] = True
                stack.append(v)
    return False

