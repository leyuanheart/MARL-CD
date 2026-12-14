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


import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures


def get_graph_from_order(sequence, dag_mask=None) -> np.ndarray:
    """
    按照变量排序生成一个全连接的 DAG 图像


    参数
    ----------
    sequence: iterable
        变量的一个排序, 序列中在节点vj之前的节点是vj的潜在父节点
    dag_mask : ndarray
        二维掩码矩阵，形状为[n_nodes, n_nodes]，值为0或1
        - (i,j)位置为0表示禁止i→j的边
        - (i,j)位置为1表示允许i→j的边
        如果为None，则生成全连接图（除自环外）

    返回
    -------
    init_graph:图邻接矩阵，形状[n_nodes, n_nodes]

    示例
    --------
    >>> order = [2, 0, 1, 3]
    >>> graph = get_graph_from_order(sequence=order)
    >>> print(graph)
        [[0. 1. 0. 1.]
         [0. 0. 0. 1.]
         [1. 1. 0. 1.]
         [0. 0. 0. 0.]]
    """

    num_node = len(sequence)  # 获取节点数量
    init_graph = np.zeros((num_node, num_node))  # 初始化一个全零的邻接矩阵

    # 根据变量排序构建全连接 DAG
    for i in range(num_node - 1):
        # 遍历除最后一个节点外的所有节点(因为最后一个节点无子节点)
        pa_node = sequence[i]  # 当前节点-父节点
        sub_node = sequence[i + 1:]  # 后续节点列表-子节点
        init_graph[pa_node, sub_node] = 1   # 设置父节点到所有后续子节点的边

    # 处理掩码矩阵
    if dag_mask is None:
        # 默认掩码：全1矩阵减去单位矩阵（允许所有边，禁止自环）
        gtrue_mask = np.ones([num_node, num_node]) - np.eye(num_node)
    else:
        gtrue_mask = dag_mask
    # 将掩码转换为二进制（>1e-3视为1）
    dag_mask = np.int32(np.abs(gtrue_mask) > 1e-3)
    # 应用掩码（按元素相乘）
    init_graph = init_graph * dag_mask

    return init_graph


def cover_rate(graph, graph_true) -> np.ndarray:
    """
    计算图结构的覆盖率（graph与graph_true相比的正确边比例）

    参数:
    ----------
    graph : np.ndarray
        预测的图邻接矩阵
    graph_true : np.ndarray
        真实图邻接矩阵

    返回:
    -------
    np.ndarray
        覆盖率值（正确预测的边数比例）
    """
    error = graph - graph_true  # 计算差异矩阵(1:预测错的，0:预测正确，-1:漏预测的)

    return np.sum(np.float32(error > -0.1))  # 统计误差大于0.1的元素数量


def pruning_by_coef(graph_batch, X, thresh=0.3) -> np.ndarray:
    """
    通过线性回归系数剪枝图结构
    对图中的每条边，用线性回归拟合其权重，然后根据系数阈值剪枝

    参数:
    ----------
    graph_batch : np.ndarray
        初始图邻接矩阵的转置，形状[n_nodes, n_nodes]
    X : np.ndarray
        观测数据矩阵，形状[n_samples, n_nodes]
    thresh : float, optional
        系数阈值，默认0.3

    返回:
    -------
    np.ndarray
        剪枝后的邻接矩阵，形状[n_nodes, n_nodes]
    """

    n, d = X.shape  # n:样本数，d:变量数
    reg = LinearRegression()  # 初始化线性回归模型
    W = []  # 存储权重矩阵

    loss = 0  # 初始化损失值

    for i in range(d):  # 遍历每个变量作为目标变量
        # 找出当前变量的潜在父节点（graph_batch中>0.1的位置）
        col = np.abs(graph_batch[i]) > 0.1

        # 如果没有父节点，则添加全零行
        if np.sum(col) <= 0.1:
            W.append(np.zeros(d))
            continue

        X_train = X[:, col]  # 父节点对应的特征数据
        y = X[:, i]   # 当前目标变量

        # 拟合线性模型
        reg.fit(X_train, y)

        # 计算并累加MSE损失
        loss += 0.5 / n * np.sum(np.square(reg.predict(X_train) - y))

        # 提取回归系数
        reg_coeff = reg.coef_

        # 将系数映射回原始变量位置
        cj = 0
        new_reg_coeff = np.zeros(d, )
        for ci in range(d):
            if col[ci]:  # 若ci为父节点
                new_reg_coeff[ci] = reg_coeff[cj]
                cj += 1

        W.append(new_reg_coeff)  # W 的第 i 行表示第 i 个变量和它的父节点的权重

    return np.float32(np.abs(W) > thresh)  # 若大于阈值，则保留，为True


def pruning_by_coef_2nd(graph_batch, X, thresh=0.3) -> np.ndarray:
    """
    通过二次回归系数剪枝图结构
    对图中的每条边，用二次多项式回归拟合其权重，然后根据系数阈值剪枝

    参数:
    ----------
    graph_batch : np.ndarray
        初始图邻接矩阵的转置
    X : np.ndarray
        观测数据矩阵
    thresh : float, optional
        系数阈值，默认0.3

    返回:
    -------
    np.ndarray
        剪枝后的邻接矩阵
    """

    d = len(graph_batch)  # 变量数量
    reg = LinearRegression()  # 线性回归模型
    poly = PolynomialFeatures()  # 多项式特征生成器
    W = []  # 存储权重矩阵

    for i in range(d):  # 遍历每个变量
        # 找出当前变量的潜在父节点
        col = graph_batch[i] > 0.1

        # 如果没有父节点，添加全零行
        if np.sum(col) <= 0.1:
            W.append(np.zeros(d))
            continue

        # 准备多项式回归数据
        X_train = X[:, col]
        X_train_expand = poly.fit_transform(X_train)[:, 1:]  # 生成二次项（跳过常数项）
        X_train_expand_names = poly.get_feature_names()[1:]  # 获取特征名称

        y = X[:, i]  # 目标变量

        # 拟合回归模型
        reg.fit(X_train_expand, y)
        reg_coeff = reg.coef_  # 获取回归系数

        # 将系数映射回原始变量
        cj = 0
        new_reg_coeff = np.zeros(d, )

        for ci in range(d):  # 对于当前变量，遍历所有变量找到显著边
            if col[ci]:  # 若 ci 为父节点
                xxi = 'x{}'.format(cj)  # 构造特征名称基础：例如ci=1时：x1
                for iii, xxx in enumerate(X_train_expand_names):
                    if xxi in xxx:  # 检查是否是该变量的特征：x1, x1^2, x0x1
                        if np.abs(reg_coeff[iii]) > thresh:  # 只要这几个其中一个的系数超过阈值，则记录x0与x1的边显著
                            new_reg_coeff[ci] = 1.0
                            break
                cj += 1
        W.append(new_reg_coeff)

    return np.array(W)

