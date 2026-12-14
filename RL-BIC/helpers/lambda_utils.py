# -*- coding: utf-8 -*-
"""
BIC 分数上下界估计模块（用于奖励归一化与自适应罚项参数设置）
提取自 trustworthyAI-master/gcastle/.../rl/torch/helpers/lambda_utils.py。
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF
from sklearn.preprocessing import PolynomialFeatures
from scipy.spatial.distance import pdist


def BIC_input_graph(X, g, reg_type='LR', score_type='BIC'):
    """计算给定图 g（行表示父节点约定）的不含边数惩罚项的似然部分 BIC 分数"""
    RSS_ls = []
    n, d = X.shape

    if reg_type in ('LR', 'QR'):
        reg = LinearRegression()
    else:
        # 显式固定 RBF 核带宽（兼容 scikit-learn >= 1.x，严格对齐 ICLR 2020 Section 6.3）
        kernel = ConstantKernel(1.0, 'fixed') * RBF(1.0, 'fixed')
        reg = GaussianProcessRegressor(kernel=kernel, alpha=1e-10, optimizer=None)

    poly = PolynomialFeatures()

    for i in range(d):
        y_ = X[:, [i]]
        inds_x = np.abs(g[i]) > 0.1

        if np.sum(inds_x) < 0.1:
            y_pred = np.full_like(y_, np.mean(y_), dtype=np.float64)
        else:
            X_ = X[:, inds_x]
            if reg_type == 'QR':
                X_ = poly.fit_transform(X_)[:, 1:]
            elif reg_type == 'GPR':
                med_w = np.median(pdist(X_, 'euclidean'))
                X_ = X_ / max(med_w, 1e-8)
            reg.fit(X_, y_)
            # 新版 scikit-learn (>= 1.x) 中 GPR.predict 返回 1D 向量，必须显式转为 (n, 1) 避免 NumPy 广播成 (n, n)
            y_pred = np.asarray(reg.predict(X_), dtype=np.float64).reshape(-1, 1)
        RSSi = float(np.sum(np.square(y_ - y_pred)))

        if reg_type == 'GPR':
            RSS_ls.append(RSSi + 1.0)
        else:
            RSS_ls.append(RSSi)

    if score_type == 'BIC':
        return float(np.log(np.sum(RSS_ls) / n + 1e-8))
    elif score_type == 'BIC_different_var':
        return float(np.sum(np.log(np.array(RSS_ls) / n + 1e-8)))
    else:
        raise ValueError(f"Unsupported score_type: {score_type}")


def BIC_lambdas(X, gl=None, gu=None, gtrue=None, reg_type='LR', score_type='BIC'):
    """
    计算 BIC 分数的下界 sl（完全图 RSS 项）、上界 su（空图）及可选真实图分数 strue。
    """
    n, d = X.shape

    if score_type == 'BIC':
        bic_penalty = np.log(n) / (n * d)
    elif score_type == 'BIC_different_var':
        bic_penalty = np.log(n) / n
    else:
        raise ValueError(f"Unsupported score_type: {score_type}")

    if gl is None:
        gl = np.ones((d, d), dtype=np.float32) - np.eye(d, dtype=np.float32)

    if gu is None:
        gu = np.zeros((d, d), dtype=np.float32)

    sl = BIC_input_graph(X, gl, reg_type, score_type)
    su = BIC_input_graph(X, gu, reg_type, score_type)
    if su <= sl:
        raise ValueError(f"Invalid BIC bounds: su ({su}) <= sl ({sl}) for reg_type={reg_type}, score_type={score_type}")

    if gtrue is None:
        strue = sl - 10.0
    else:
        strue = BIC_input_graph(X, gtrue, reg_type, score_type) + np.sum(gtrue) * bic_penalty

    return sl, su, strue
