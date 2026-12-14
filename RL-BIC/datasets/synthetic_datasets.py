# -*- coding: utf-8 -*-
"""
合成数据集生成模块
提取自 trustworthyAI-master/datasets/synthetic_datasets.py，并适配新版 scikit-learn。
支持 ICLR 2020 论文 Section 6.1 (线性高斯 / LiNGAM) 与 Section 6.2 (二次非线性) 模拟数据生成。

注意矩阵方向约定：
- 本模块内部系数矩阵 b 为严格下三角矩阵，遵循 X = B X + N（即 b[i, j] != 0 表示 j -> i）。
- 提供辅助函数 `generate_linear_dataset` 直接返回标准因果邻接矩阵 B_true（B_true[i, j] = 1 表示 i -> j），
  方便与 RL-BIC 及 MARL-CD 算法统一对接。
"""

import numpy as np
from copy import deepcopy
from sklearn.preprocessing import PolynomialFeatures


def generate_W(d=6, prob=0.5, low=0.5, high=2.0, seed=None):
    """
    生成随机加权严格下三角邻接矩阵 W（W[i, j] != 0 表示 j -> i）。

    Parameters
    ----------
    d : int
        变量（节点）数量。
    prob : float
        严格下三角每条边存在的概率（Bern(prob)）。
    low : float
        边权重绝对值下界。
    high : float
        边权重绝对值上界。
    seed : int or None
        随机种子（可选）。

    Returns
    -------
    W : np.ndarray, shape=(d, d)
        严格下三角加权矩阵。
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random

    g_random = np.float32(rng.rand(d, d) < prob)
    g_random = np.tril(g_random, -1)
    U = np.round(rng.uniform(low=low, high=high, size=[d, d]), 1)
    U[rng.randn(d, d) < 0] *= -1
    W = (g_random != 0).astype(float) * U
    return W


def gen_data_given_model(b, s, c, n_samples=5000, noise_type='lingam', permutate=True, seed=None):
    """
    根据给定的线性结构方程模型生成观测数据（提取自原仓库，源自 ICA-LiNGAM）。

    Parameters
    ----------
    b : np.ndarray, shape=(d, d)
        严格下三角系数矩阵，每行对应一个变量的父节点系数（X = B X + N）。
    s : np.ndarray, shape=(d,)
        各变量噪声的标准差（scale）。
    c : np.ndarray, shape=(d,)
        各变量的均值偏移。
    n_samples : int
        样本量 m。
    noise_type : str
        'gaussian'（线性高斯）或 'lingam'（非高斯幂次变换噪声）。
    permutate : bool
        是否对变量顺序进行随机置换。
    seed : int or None
        随机种子（可选）。

    Returns
    -------
    xs : np.ndarray, shape=(n_samples, d)
        观测数据矩阵。
    b_ : np.ndarray, shape=(d, d)
        置换后的系数矩阵（b_[i, j] != 0 表示 j -> i）。
    c_ : np.ndarray, shape=(d,)
        置换后的均值向量。
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random

    n_vars = b.shape[0]
    assert b.shape == (n_vars, n_vars)
    assert s.shape == (n_vars,)
    assert np.sum(np.abs(np.diag(b))) == 0
    assert np.allclose(b, np.tril(b))

    if noise_type == 'lingam':
        # 非线性幂指数 q in [0.5, 0.8] U [1.2, 2.0]（<1 次高斯，>1 超高斯）
        q = rng.rand(n_vars) * 1.1 + 0.5
        ixs = np.where(q > 0.8)
        q[ixs] = q[ixs] + 0.4

        ss = rng.randn(n_samples, n_vars)
        ss = np.sign(ss) * (np.abs(ss) ** q)
        ss = ss / np.std(ss, axis=0) * s
    elif noise_type == 'gaussian':
        ss = rng.randn(n_samples, n_vars) * s
    else:
        raise ValueError(f"Unsupported noise_type: {noise_type}")

    # 沿拓扑序逐变量生成数据
    xs = np.zeros((n_samples, n_vars), dtype=np.float64)
    for i in range(n_vars):
        xs[:, i] = ss[:, i] + xs.dot(b[i, :]) + c[i]

    b_ = deepcopy(b)
    c_ = deepcopy(c)
    if permutate:
        p = rng.permutation(n_vars)
        xs = xs[:, p]
        b_ = b_[p, :][:, p]
        c_ = c[p]

    return xs, b_, c_


def gen_data_given_model_2nd_order(b, s, c, n_samples=5000, noise_type='lingam', permutate=True, seed=None):
    """
    根据二次多项式非线性结构方程模型生成观测数据（对应论文 Section 6.2）。
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random

    n_vars = b.shape[0]
    assert b.shape == (n_vars, n_vars)
    assert s.shape == (n_vars,)
    assert np.sum(np.abs(np.diag(b))) == 0
    assert np.allclose(b, np.tril(b))

    if noise_type == 'lingam':
        q = rng.rand(n_vars) * 1.1 + 0.5
        ixs = np.where(q > 0.8)
        q[ixs] = q[ixs] + 0.4
        ss = rng.randn(n_samples, n_vars)
        ss = np.sign(ss) * (np.abs(ss) ** q)
        ss = ss / np.std(ss, axis=0) * s
    elif noise_type == 'gaussian':
        ss = rng.randn(n_samples, n_vars) * s
    else:
        raise ValueError(f"Unsupported noise_type: {noise_type}")

    xs = np.zeros((n_samples, n_vars), dtype=np.float64)
    poly = PolynomialFeatures()
    newb = []

    for i in range(n_vars):
        xs[:, i] = ss[:, i] + c[i]
        col = b[i]
        col_false_true = np.abs(col) > 0.3
        len_parents = int(np.sum(col_false_true))
        if len_parents == 0:
            newb.append(np.zeros(n_vars,))
            continue
        else:
            X_parents = xs[:, col_false_true]
            X_2nd = poly.fit_transform(X_parents)[:, 1:]
            dd = X_2nd.shape[1]
            U = np.round(rng.uniform(low=0.5, high=1.0, size=[dd,]), 1)
            U[rng.randn(dd,) < 0] *= -1
            U[rng.randn(dd,) < 0] *= 0
            xs[:, i] = xs[:, i] + np.sum(U * X_2nd, axis=1)

            # 兼容新旧版本 sklearn
            if hasattr(poly, 'get_feature_names_out'):
                feature_names = poly.get_feature_names_out()[1:]
            else:
                feature_names = poly.get_feature_names()[1:]

            cj = 0
            new_reg_coeff = np.zeros(n_vars,)
            for ci in range(n_vars):
                if col_false_true[ci]:
                    xxi = f'x{cj}'
                    for iii, xxx in enumerate(feature_names):
                        tokens = xxx.replace('^2', '').split(' ')
                        if xxi in tokens and np.abs(U[iii]) > 0.3:
                            new_reg_coeff[ci] = 1.0
                            break
                    cj += 1
            newb.append(new_reg_coeff)

    b_ = deepcopy(np.array(newb))
    c_ = deepcopy(c)
    if permutate:
        p = rng.permutation(n_vars)
        xs = xs[:, p]
        b_ = b_[p, :][:, p]
        c_ = c[p]

    return xs, b_, c_


def generate_linear_dataset(
    d=12,
    n_samples=5000,
    edge_prob=0.5,
    noise_type='gaussian',
    equal_var=True,
    var_low=0.5,
    var_high=2.0,
    weight_low=0.5,
    weight_high=2.0,
    permutate=True,
    seed=42,
):
    """
    按 ICLR 2020 Section 6.1 / Appendix E.1 设定生成线性因果数据集的便捷接口。

    Parameters
    ----------
    d : int
        节点数（论文中 12 或 30）。
    n_samples : int
        样本数（论文中 5000）。
    edge_prob : float
        边的生成概率（d=12 时为 0.5，d=30 时为 0.2）。
    noise_type : str
        'gaussian' 或 'lingam'。
    equal_var : bool
        True 表示单位噪声方差（Table 1）；False 表示噪声方差服从 Unif([var_low, var_high])（Table 6）。
    seed : int
        随机种子。

    Returns
    -------
    X : np.ndarray, shape=(n_samples, d), dtype=float32
        观测数据矩阵。
    B_true : np.ndarray, shape=(d, d), dtype=int32
        标准方向的真实因果二值邻接矩阵，B_true[i, j] = 1 表示存在有向边 i -> j。
    W_true : np.ndarray, shape=(d, d), dtype=float64
        标准方向的真实加权邻接矩阵，W_true[i, j] 为边 i -> j 的权重。
    """
    rng = np.random.RandomState(seed)
    b = generate_W(d=d, prob=edge_prob, low=weight_low, high=weight_high, seed=int(rng.randint(0, 10**6)))

    if equal_var:
        noise_std = np.ones(d, dtype=np.float64)
    else:
        noise_var = rng.uniform(var_low, var_high, size=d)
        noise_std = np.sqrt(noise_var)

    means = np.zeros(d, dtype=np.float64)
    X, b_perm, _ = gen_data_given_model(
        b=b,
        s=noise_std,
        c=means,
        n_samples=n_samples,
        noise_type=noise_type,
        permutate=permutate,
        seed=int(rng.randint(0, 10**6)),
    )
    # b_perm[i, j] != 0 表示 j -> i，转置得到标准约定 W_true[i, j] != 0 表示 i -> j
    W_true = b_perm.T
    B_true = (np.abs(W_true) > 1e-3).astype(np.int32)
    return X.astype(np.float32), B_true, W_true


def generate_quadratic_dataset(
    d=10,
    n_samples=5000,
    keep_samples=3000,
    edge_prob=0.5,
    noise_type='lingam',
    permutate=True,
    seed=42,
):
    """
    按 ICLR 2020 Section 6.2 & Appendix E.2 设定生成二次非线性因果数据集：
    - 生成 d=10 节点、edge_prob=0.5 的随机 DAG；
    - 每个节点对父节点展开一阶与二阶项，系数以 0.5 概率为 0 或从 Unif([-1,-0.5] U [0.5,1]) 采样；
    - 先生成 n_samples=5000 个样本，按样本 L2 范数升序排序，保留前 keep_samples=3000 个样本
      以剔除二次多项式产生的极端离群值（严格对齐 Appendix E.2）。

    Returns
    -------
    X : np.ndarray, shape=(keep_samples, d), dtype=float32
    B_true : np.ndarray, shape=(d, d), dtype=int32（标准约定：B_true[j, i] = 1 表示 j -> i）
    """
    rng = np.random.RandomState(seed)
    b = generate_W(d=d, prob=edge_prob, low=0.5, high=1.0, seed=int(rng.randint(0, 10**6)))
    noise_std = np.ones(d, dtype=np.float64)
    means = np.zeros(d, dtype=np.float64)

    X, b_perm, _ = gen_data_given_model_2nd_order(
        b=b,
        s=noise_std,
        c=means,
        n_samples=n_samples,
        noise_type=noise_type,
        permutate=permutate,
        seed=int(rng.randint(0, 10**6)),
    )

    # Appendix E.2：按样本 L2 范数升序选取前 keep_samples 个样本剔除离群点
    if keep_samples is not None and keep_samples < X.shape[0]:
        norms = np.linalg.norm(X, axis=1)
        keep_idx = np.argsort(norms)[:keep_samples]
        X = X[keep_idx]

    B_true = (np.abs(b_perm.T) > 1e-3).astype(np.int32)
    np.fill_diagonal(B_true, 0)
    return X.astype(np.float32), B_true


def generate_gp_dataset(
    d=10,
    n_edges=40,
    n_samples=1000,
    noise_var_low=0.4,
    noise_var_high=0.8,
    permutate=True,
    seed=42,
):
    """
    按 ICLR 2020 Section 6.3（及 GraN-DAG）设定生成高斯过程（GP）非线性因果数据集：
    - 随机生成 d=10 节点、n_edges=40 条边的有向无环图；
    - 每个非根节点的因果函数 f_i 从带宽为 1.0 的 RBF 核高斯过程采样；
    - 加性高斯噪声方差从 Unif([0.4, 0.8]) 独立均匀采样；
    - 根节点从 N(0, 1) 采样；总样本量 m=1000。

    Returns
    -------
    X : np.ndarray, shape=(n_samples, d), dtype=float32
    B_true : np.ndarray, shape=(d, d), dtype=int32（标准约定：B_true[j, i] = 1 表示 j -> i）
    """
    rng = np.random.RandomState(seed)

    # 在严格下三角中随机精确抽取 n_edges 条边（b[i, j]=1 表示 j -> i）
    tril_rows, tril_cols = np.tril_indices(d, k=-1)
    max_edges = len(tril_rows)
    n_edges = min(int(n_edges), max_edges)
    chosen = rng.choice(max_edges, size=n_edges, replace=False)

    b = np.zeros((d, d), dtype=np.int32)
    b[tril_rows[chosen], tril_cols[chosen]] = 1

    noise_vars = rng.uniform(noise_var_low, noise_var_high, size=d)
    noise_stds = np.sqrt(noise_vars)

    X = np.zeros((n_samples, d), dtype=np.float64)
    for i in range(d):
        parents = np.flatnonzero(b[i])
        if len(parents) == 0:
            X[:, i] = rng.randn(n_samples)
        else:
            Xp = X[:, parents]  # (m, k)
            # 计算 RBF 核矩阵 K_ab = exp(-0.5 * ||x_a - x_b||^2)（带宽为 1.0）
            sq_norms = np.sum(Xp ** 2, axis=1, keepdims=True)
            dist_sq = np.maximum(sq_norms + sq_norms.T - 2.0 * Xp.dot(Xp.T), 0.0)
            K = np.exp(-0.5 * dist_sq)
            K[np.diag_indices(n_samples)] += 1e-6
            # Cholesky 采样 f_i ~ GP(0, K)
            L = np.linalg.cholesky(K)
            f_i = L.dot(rng.randn(n_samples))
            X[:, i] = f_i + noise_stds[i] * rng.randn(n_samples)

    if permutate:
        p = rng.permutation(d)
        X = X[:, p]
        b = b[p, :][:, p]

    B_true = b.T.astype(np.int32)
    np.fill_diagonal(B_true, 0)
    return X.astype(np.float32), B_true


def load_sachs_dataset(data_dir=None):
    """
    加载真实蛋白信号网络数据集 Sachs（ICLR 2020 Section 6.4）：
    - 11 个变量节点，17 条共识真实有向边，m = 853 条纯观测样本。
    - 查找顺序：
      1) 若 data_dir 下已有 sachs_data.npy 与 sachs_dag.npy（或 data.npy / DAG.npy），直接加载；
      2) 否则尝试从公开学术镜像（GitHub / cdt / bnlearn）自动下载纯观测 CSV 并缓存至 data_dir。

    Returns
    -------
    X : np.ndarray, shape=(853, 11), dtype=float32
    B_true : np.ndarray, shape=(11, 11), dtype=int32（标准约定：B_true[j, i] = 1 表示 j -> i）
    node_names : list[str]
    """
    import os
    import urllib.request
    import pandas as pd

    node_names = ['raf', 'mek', 'plcg', 'pip2', 'pip3', 'erk', 'akt', 'pka', 'pkc', 'p38', 'jnk']
    # Sachs et al. (2005) Science 共识 17 条有向边（标准基准真值图）
    true_edges = [
        ('raf', 'mek'), ('mek', 'erk'), ('plcg', 'pip2'), ('plcg', 'pip3'),
        ('plcg', 'pkc'), ('pip3', 'pip2'), ('pip3', 'akt'), ('erk', 'akt'),
        ('pka', 'raf'), ('pka', 'mek'), ('pka', 'erk'), ('pka', 'akt'),
        ('pka', 'p38'), ('pka', 'jnk'), ('pkc', 'raf'), ('pkc', 'mek'),
        ('pkc', 'p38'), ('pkc', 'jnk'),
    ]
    # 注：文献中常见 17 边或 18 边版本（部分版本不含 plcg->pip3，ICLR2020 使用 17 边共识图）
    true_edges_17 = [
        ('raf', 'mek'), ('mek', 'erk'), ('plcg', 'pip2'), ('plcg', 'pkc'),
        ('pip3', 'pip2'), ('pip3', 'akt'), ('erk', 'akt'),
        ('pka', 'raf'), ('pka', 'mek'), ('pka', 'erk'), ('pka', 'akt'),
        ('pka', 'p38'), ('pka', 'jnk'), ('pkc', 'raf'), ('pkc', 'mek'),
        ('pkc', 'p38'), ('pkc', 'jnk'),
    ]
    name_to_idx = {n: idx for idx, n in enumerate(node_names)}
    B_default = np.zeros((11, 11), dtype=np.int32)
    for u, v in true_edges_17:
        B_default[name_to_idx[u], name_to_idx[v]] = 1

    if data_dir is not None:
        os.makedirs(data_dir, exist_ok=True)
        # 优先检查原论文格式 data.npy + DAG.npy 或缓存文件
        for x_name, g_name in [('data.npy', 'DAG.npy'), ('sachs_data.npy', 'sachs_dag.npy')]:
            xp = os.path.join(data_dir, x_name)
            gp = os.path.join(data_dir, g_name)
            if os.path.exists(xp):
                X = np.load(xp).astype(np.float32)
                B = (np.abs(np.load(gp)) > 1e-3).astype(np.int32) if os.path.exists(gp) else B_default
                np.fill_diagonal(B, 0)
                return X, B, node_names

    # 尝试从公开学术仓库下载 Sachs 观测数据集（853 行）
    candidate_urls = [
        # Causal Discovery Toolbox (CDT) / gCastle / bnlearn 常用公开 Sachs 观测 CSV
        'https://raw.githubusercontent.com/FenTechSolutions/CausalDiscoveryToolbox/master/cdt/data/resources/cyto_full_data.csv',
        'https://raw.githubusercontent.com/huawei-noah/trustworthyAI/master/gcastle/castle/datasets/builtin/sachs.csv',
    ]

    df = None
    last_err = None
    for url in candidate_urls:
        try:
            df = pd.read_csv(url)
            break
        except Exception as exc:
            last_err = exc

    if df is None:
        raise FileNotFoundError(
            "无法自动下载 Sachs 数据集（可能无外网连接或链接不可达）。\n"
            "请将 Sachs 观测数据保存为 data.npy (shape 853x11) 与 DAG.npy (shape 11x11) "
            f"放入目录 {data_dir}，或参考 ICLR 2020 仓库说明从 https://github.com/zhushy/causal-datasets 下载。\n"
            f"最后一次下载错误：{last_err}"
        )

    # 统一列名大小写并按 node_names 顺序排列；若包含多干预批次，取前 853 条观测样本
    df.columns = [c.strip().lower().replace('p44/42', 'erk').replace('pjnk', 'jnk')
                  .replace('praf', 'raf').replace('pmek', 'mek').replace('pakt', 'akt')
                  for c in df.columns]
    if all(n in df.columns for n in node_names):
        df = df[node_names]
    else:
        df = df.iloc[:, :11]

    if len(df) > 853:
        df = df.iloc[:853]

    X = df.values.astype(np.float32)
    if data_dir is not None:
        np.save(os.path.join(data_dir, 'sachs_data.npy'), X)
        np.save(os.path.join(data_dir, 'sachs_dag.npy'), B_default)
    return X, B_default, node_names

