"""
codes for generating synthetic datasets
"""
import numpy as np
from copy import deepcopy
from sklearn.preprocessing import PolynomialFeatures

# 生成图邻接矩阵
def generate_W(d=6, prob=0.5, low=0.5, high=2.0):
    """
    generate a random weighted adjaceecy matrix
    :param d: number of nodes
    :param prob: prob of existing an edge
    :param low and high:权重的上下界
    :return:邻接矩阵W
    """
    g_random = np.float32(np.random.rand(d,d)<prob)  # 生成d维矩阵表示边的存在性：每个边存在的概率为prob
    g_random = np.tril(g_random, -1)  # 只保留主对角线以下的元素,对角线元素为0，确保生成的是有向无环图(此处k=-1，主对角线下方的第|k|条对角线及以下的部分)
    U = np.round(np.random.uniform(low=low, high=high, size=[d, d]), 1)  # 生成均匀分布的权重矩阵
    U[np.random.randn(d, d) < 0] *= -1  # 使用标准正态分布随机数，小于0的位置乘以-1，大约50%的概率会使权重变为负值
    W = (g_random != 0).astype(float) * U  # 结合边的存在性和权重矩阵，生成最终的加权邻接矩阵,当不存在反向边(-1)的时候(!= 0)不是很影响
    return W

# 生成数据
def gen_data_given_model(b, s, c, n_samples=10, noise_type='lingam', permutate=False):
    """Generate artificial data based on the given model.
       Based on ICA-LiNGAM codes.
       https://github.com/cdt15/lingam
    Parameters
    ----------
    b : numpy.ndarray, shape=(n_features, n_features)
        Strictly lower triangular coefficient matrix.即权重矩阵
        NOTE: Each row of `b` corresponds to each variable, i.e., X = BX.
    s : numpy.ndarray, shape=(n_features,)
        Scales of disturbance variables.观测变量的标准差
    c : numpy.ndarray, shape=(n_features,)
        Means of observed variables.观测变量的均值

    Returns
    -------
    xs, b_, c_ : Tuple
        `xs` is observation matrix, where `xs.shape==(n_samples, n_features)`.观测数据矩阵
        `b_` is permuted coefficient matrix. Note that rows of `b_` correspond
        to columns of `xs`.权重矩阵(若permutate=True，则为变量随机排序后的权重矩阵)
        `c_` if permuted mean vectors.均值向量(若permutate=True，则为变量随机排序后的均值向量)
    """

    n_vars = b.shape[0] # 变量个数

    # Check args 使用assert进行检查，条件为True则程序正常执行
    assert (b.shape == (n_vars, n_vars))  # 检查权重矩阵b是否为方阵
    assert (s.shape == (n_vars,))  # 检查s的维度是否匹配
    assert (np.sum(np.abs(np.diag(b))) == 0)  # 确保b对角线为0，无自环
    np.allclose(b, np.tril(b))  # 检查b是否为严格下三角矩阵

    if noise_type == 'lingam':
        # 生成非线性指数 q
        # Nonlinearity exponent, selected to lie in [0.5, 0.8] or [1.2, 2.0].
        # 跳过 [0.8, 1.2]是因为避免接近高斯分布q ≈ 1
        # (q<1 gives subgaussian亚高斯分布（轻尾，峰度低于高斯分布）, q>1 gives supergaussian超高斯分布（重尾，峰度高于高斯分布）)
        q = np.random.rand(n_vars) * 1.1 + 0.5 # 生成 [0,1) 的随机数，缩放后得到 [0.5, 1.6]
        ixs = np.where(q > 0.8)
        q[ixs] = q[ixs] + 0.4 # # 将 (0.8, 1.6] 映射到 (1.2, 2.0]

        # Generates disturbance variables
        # 生成一个形状为 (n_samples, n_vars) 的矩阵，元素服从标准正态分布（均值=0，标准差=1）
        ss = np.random.randn(n_samples, n_vars)
        # 对高斯噪声进行非线性变换(对噪声的绝对值取 q 次幂)，生成非高斯噪声，保留原始噪声的符号
        ss = np.sign(ss) * (np.abs(ss) ** q)

        # Normalizes the disturbance variables to have the appropriate scales
        # 将噪声的每一列（对应每个变量）标准化到指定的标准差 s
        ss = ss / np.std(ss, axis=0) * s
        # 由此得到零均值、指定标准差的非高斯噪声

    elif noise_type == 'gaussian':
        ss = np.random.randn(n_samples, n_vars) * s
        # 由此得到零均值、指定标准差的高斯噪声

    # Generate the data one component at a time
    xs = np.zeros((n_samples, n_vars))
    # 按变量顺序生成数据
    for i in range(n_vars):
        # NOTE: columns of xs and ss correspond to rows of b
        # 当前变量的扰动噪声 + 当前变量对之前变量的线性依赖（因果效应）+ 均值偏移
        xs[:, i] = ss[:, i] + xs.dot(b[i, :]) + c[i]

        # Permute variables
    b_ = deepcopy(b)
    c_ = deepcopy(c)
    # 若 permutate=True，随机打乱变量顺序
    if permutate:
        p = np.random.permutation(n_vars)
        xs[:, :] = xs[:, p]  # 对数据矩阵 xs 的列重排
        b_[:, :] = b_[p, :]  # 同步调整 b 的行列和 c 的顺序，保持因果关系的正确性。
        b_[:, :] = b_[:, p]
        c_[:] = c[p]

    return xs, b_, c_


def gen_data_given_model_2nd_order(b, s, c, n_samples=10, noise_type='lingam', permutate=False):
    """Generate artificial data based on the given model.
       Quadratic functions
        二次函数关系
    Parameters
    ----------
    b : numpy.ndarray, shape=(n_features, n_features)
        Strictly lower triangular coefficient matrix.
        NOTE: Each row of `b` corresponds to each variable, i.e., X = BX.
    s : numpy.ndarray, shape=(n_features,)
        Scales of disturbance variables.
    c : numpy.ndarray, shape=(n_features,)
        Means of observed variables.

    Returns
    -------
    xs, b_, c_ : Tuple
        `xs` is observation matrix, where `xs.shape==(n_samples, n_features)`.
        `b_` is permuted coefficient matrix. Note that rows of `b_` correspond
        to columns of `xs`. `c_` if permuted mean vectors.

    """
    # rng = np.random.RandomState(random_state)
    n_vars = b.shape[0]

    # Check args
    assert (b.shape == (n_vars, n_vars))
    assert (s.shape == (n_vars,))
    assert (np.sum(np.abs(np.diag(b))) == 0)
    np.allclose(b, np.tril(b))

    # 生成噪声的步骤相同
    if noise_type == 'lingam':
        # Nonlinearity exponent, selected to lie in [0.5, 0.8] or [1.2, 2.0].
        # (<1 gives subgaussian, >1 gives supergaussian)
        q = np.random.rand(n_vars) * 1.1 + 0.5
        ixs = np.where(q > 0.8)
        q[ixs] = q[ixs] + 0.4

        # Generates disturbance variables
        ss = np.random.randn(n_samples, n_vars)
        ss = np.sign(ss) * (np.abs(ss) ** q)

        # Normalizes the disturbance variables to have the appropriate scales
        ss = ss / np.std(ss, axis=0) * s

    elif noise_type == 'gaussian':

        ss = np.random.randn(n_samples, n_vars) * s

    # Generate the data one component at a time

    xs = np.zeros((n_samples, n_vars))
    poly = PolynomialFeatures() # 生成多项式特征，默认degree=2
    newb = [] # 存储新的系数矩阵

    for i in range(n_vars):
        # NOTE: columns of xs and ss correspond to rows of b
        xs[:, i] = ss[:, i] + c[i] # 数据初始化为噪声+均值
        col = b[i] # 获取变量i的因果父变量
        col_false_true = np.abs(col) > 0.3 # 筛选显著因果父变量（权重>0.3）
        len_parents = int(np.sum(col_false_true))
        # 若无显著父变量：跳过当前变量，保持初始噪声和均值。
        if len_parents == 0:
            newb.append(np.zeros(n_vars, ))
            continue
        else:
            X_parents = xs[:, col_false_true] # 提取父变量数据
            X_2nd = poly.fit_transform(X_parents)  # 生成二阶特征 [1, x1, x2, x1^2, x1x2, x2^2]
            X_2nd = X_2nd[:, 1:] # 剔除常数列（偏置项）
            # 为每个多项式特征分配随机权重（部分权重被置零以增加稀疏性）
            dd = X_2nd.shape[1]
            U = np.round(np.random.uniform(low=0.5, high=1.5, size=[dd, ]), 1)
            U[np.random.randn(dd, ) < 0] *= -1 # 50%概率负权重
            U[np.random.randn(dd, ) < 0] *= 0 # 50%概率置零
            X_sum = np.sum(U * X_2nd, axis=1)
            xs[:, i] = xs[:, i] + X_sum # 叠加非线性效应

            # remove zero-weight variables
            X_train_expand_names = poly.get_feature_names()[1:] # 获取多项式特征的名称列表，并跳过第一个元素（常数列 '1'）
            cj = 0
            new_reg_coeff = np.zeros(n_vars, )

            # hard coding; to be optimized for reading
            for ci in range(n_vars):
                # ci是父变量，i为子变量，当前仅处理被标记为父变量的 ci
                if col_false_true[ci]:
                    xxi = 'x{}'.format(cj)
                    for iii, xxx in enumerate(X_train_expand_names):
                        if xxi in xxx:  # 匹配所有包含 'x0' 的特征（如 'x0', 'x0^2', 'x0 x1'）
                            if np.abs(U[iii]) > 0.3:  # 只要这些匹配项中任意一个的权重显著
                                new_reg_coeff[ci] = 1.0  # 则标记ci对i有影响
                                break
                    cj += 1 # 移动到下一个父变量
            newb.append(new_reg_coeff)  # 二进制的邻接矩阵

    # Permute variables
    b_ = deepcopy(np.array(newb))
    c_ = deepcopy(c)
    # 若 permutate=True，随机打乱变量顺序
    if permutate:
        p = np.random.permutation(n_vars)
        xs[:, :] = xs[:, p]
        b_[:, :] = b_[p, :]
        b_[:, :] = b_[:, p]
        c_[:] = c[p]

    return xs, b_, c_


# coding=utf-8
# 2020.12 added (1) low rank DAG generations;
#               (2) quad functons for causal functions;
#               (3) event-type data
# 2021.08 deleted (1) condition: sem_type == 'poisson'
# Huawei Technologies Co., Ltd.
#
# Copyright (C) 2021. Huawei Technologies Co., Ltd. All rights reserved.
#
# Copyright (c) Xun Zheng (https://github.com/xunzheng/notears)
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

# 定义了四个类：DAG(生成图模型对应邻接矩阵), IIDSimulation(生成对应SEM的数据), Topology, THPSimulation
import logging
import random
from random import sample
import numpy as np
import pandas as pd
import networkx as nx
from networkx.algorithms import bipartite
from tqdm import tqdm
from copy import deepcopy
from itertools import combinations
from scipy.special import expit as sigmoid


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


class DAG(object):
    '''
    A class for simulating random (causal) DAG, where any DAG generator
    method would return the weighed/binary adjacency matrix of a DAG.
    Besides, we recommend using the python package "NetworkX"
    to create more structures types.
    '''

    @staticmethod  # √
    def _random_permutation(M):
        # 目的：
        # 1.随机拓扑排序：通过打乱节点顺序，确保后续的 _random_acyclic_orientation 方法不会偏向特定方向的边。
        # 2.打破对称性：避免生成的 DAG 因节点编号顺序引入人为偏差。
        P = np.random.permutation(np.eye(M.shape[0]))  # np.random.permutation()：对d维单位矩阵的行（第一维）随机打乱顺序
        return P.T @ M @ P  # 对矩阵 M 进行相似变换，生成一个等价的图表示

    @staticmethod  # √
    def _random_acyclic_orientation(B_und):
        '''
        参数：
            B_und：无向图的邻接矩阵(因为无向，所以是对称的)
        '''
        # 取矩阵的严格下三角部分（即对角线及其上方元素置零），确保所有边方向为 从低序号节点指向高序号节点，从而避免环路。
        # k=-1 表示保留对角线下方第一条对角线以下的元素。
        B = np.tril(DAG._random_permutation(B_und), k=-1)
        # 对生成的下三角矩阵 B 再进行一次随机排列，目的是打乱节点的编号顺序，避免因固定的三角化方向引入偏差。
        B_perm = DAG._random_permutation(B)
        return B_perm

    @staticmethod  # √
    def _graph_to_adjmat(G):
        return np.asmatrix(nx.to_numpy_array(G))

    @staticmethod  # √
    def _BtoW(B, d, w_range):
        U = np.random.uniform(low=w_range[0], high=w_range[1], size=[d, d])  # 以均匀分布为d维矩阵的每个元素赋予区间内的值
        U[np.random.rand(d, d) < 0.5] *= -1  # 随机使一半的权重变为负数
        W = (B != 0).astype(float) * U
        return W

    @staticmethod
    def _low_rank_dag(d, degree, rank):
        """
        Simulate random low rank DAG with some expected degree.

        Parameters
        ----------
        d: int
            Number of nodes.
        degree: int
            Expected node degree, in + out.
        rank: int
            Maximum rank (rank < d-1).

        Return
        ------
        B: np.nparray
            Initialize DAG.
        """
        prob = float(degree) / (d - 1)
        B = np.triu((np.random.rand(d, d) < prob).astype(float), k=1)
        total_edge_num = np.sum(B == 1)
        sampled_pa = sample(range(d - 1), rank)
        sampled_pa.sort(reverse=True)
        sampled_ch = []
        for i in sampled_pa:
            candidate = set(range(i + 1, d))
            candidate = candidate - set(sampled_ch)
            sampled_ch.append(sample(list(candidate), 1)[0])
            B[i, sampled_ch[-1]] = 1
        remaining_pa = list(set(range(d)) - set(sampled_pa))
        remaining_ch = list(set(range(d)) - set(sampled_ch))
        B[np.ix_(remaining_pa, remaining_ch)] = 0
        after_matching_edge_num = np.sum(B == 1)

        # delta = total_edge_num - after_matching_edge_num
        # mask B
        maskedB = B + np.tril(np.ones((d, d)))
        maskedB[np.ix_(remaining_pa, remaining_ch)] = 1
        B[maskedB == 0] = 1

        remaining_ch_set = set([i + d for i in remaining_ch])
        sampled_ch_set = set([i + d for i in sampled_ch])
        remaining_pa_set = set(remaining_pa)
        sampled_pa_set = set(sampled_pa)

        edges = np.transpose(np.nonzero(B))
        edges[:, 1] += d
        bigraph = nx.Graph()
        bigraph.add_nodes_from(range(2 * d))
        bigraph.add_edges_from(edges)
        M = nx.bipartite.maximum_matching(bigraph, top_nodes=range(d))
        while len(M) > 2 * rank:
            keys = set(M.keys())
            rmv_cand = keys & (remaining_pa_set | remaining_ch_set)
            p = sample(list(rmv_cand), 1)[0]
            c = M[p]
            # destroy p-c
            bigraph.remove_edge(p, c)
            M = nx.bipartite.maximum_matching(bigraph, top_nodes=range(d))

        new_edges = np.array(bigraph.edges)
        for i in range(len(new_edges)):
            new_edges[i,].sort()
        new_edges[:, 1] -= d

        BB = np.zeros((d, d))
        B = np.zeros((d, d))
        BB[new_edges[:, 0], new_edges[:, 1]] = 1

        if np.sum(BB == 1) > total_edge_num:
            delta = total_edge_num - rank
            BB[sampled_pa, sampled_ch] = 0
            rmv_cand_edges = np.transpose(np.nonzero(BB))
            if delta <= 0:
                raise RuntimeError(r'Number of edges is below the rank, please \
                                   set a larger edge or degree \
                                   (you can change seed or increase degree).')
            selected = np.array(sample(rmv_cand_edges.tolist(), delta))
            B[selected[:, 0], selected[:, 1]] = 1
            B[sampled_pa, sampled_ch] = 1
        else:
            B = deepcopy(BB)

        B = B.transpose()
        return B

    @staticmethod  # √
    def erdos_renyi(n_nodes, n_edges, weight_range=None, seed=None):
        '''
        参数：
            n_nodes：图的节点数(即变量个数)
            n_edges：期望的边数量
            weight_range：边权重的范围（如 (0.5, 2.0)），若为 None 则返回二进制邻接矩阵
            seed：随机种子(保证可重复性)
        '''
        # 确保图的节点数大于0，并设置随机种子
        assert n_nodes > 0
        set_random_seed(seed)

        # Erdos-Renyi
        # 计算边生成概率
        # 在无向图中，n_nodes 个节点的最大可能边数为 n_nodes * (n_nodes - 1) / 2 ≈ n_nodes²/2
        # 因此，生成概率 p = 目标边数 / 最大边数 ≈ (2 * n_edges) / n_nodes²
        creation_prob = (2 * n_edges) / (n_nodes ** 2)

        # 使用 NetworkX 的 erdos_renyi_graph 生成无向随机图
        G_und = nx.erdos_renyi_graph(n=n_nodes, p=creation_prob, seed=seed)
        # 将 NetworkX 图对象转换为邻接矩阵 B_und（无向，对称）
        B_und = DAG._graph_to_adjmat(G_und)
        # 随机定向为有向无环图（DAG）
        B = DAG._random_acyclic_orientation(B_und)
        # 若未指定 weight_range，返回二进制邻接矩阵 B
        # 否则，调用 _BtoW 为边赋予随机权重（如 0.5 到 2.0 之间的均匀分布值）
        if weight_range is None:
            return B
        else:
            W = DAG._BtoW(B, n_nodes, weight_range)
        return W

    @staticmethod  # √
    def scale_free(n_nodes, n_edges, weight_range=None, seed=None):
        '''
        实现了无标度网络（Scale-Free Network）的生成，并将其转换为带权重的有向无环图（DAG）
        '''
        # 确保：
        # 1.节点数合法（n_nodes > 0）。
        # 2.边数至少为 n_nodes（连通图的最小边数）。
        # 3.边数不超过完全图的边数 n_nodes²。
        assert (n_nodes > 0 and n_edges >= n_nodes and n_edges < n_nodes * n_nodes)
        # 固定随机性，使结果可复现。
        set_random_seed(seed)

        # m：每次新增节点时连接的边数（近似平均度数）
        m = int(round(n_edges / n_nodes))
        # 使用 NetworkX 的 barabasi_albert_graph 生成无标度网络：
        # 生长机制：逐步添加节点，每个新节点优先连接到已有高度连接的节点（“富者愈富”效应）。
        # 结果特性：度分布服从幂律分布（少量枢纽节点 + 大量普通节点）
        G_und = nx.barabasi_albert_graph(n=n_nodes, m=m)
        # 将 NetworkX 图对象转换为邻接矩阵 B_und（无向，对称）
        B_und = DAG._graph_to_adjmat(G_und)
        # 转化为有向无环图
        B = DAG._random_acyclic_orientation(B_und)
        if weight_range is None:
            return B
        else:
            W = DAG._BtoW(B, n_nodes, weight_range)
        return W

    @staticmethod
    def bipartite(n_nodes, n_edges, split_ratio=0.2, weight_range=None, seed=None):

        assert n_nodes > 0
        set_random_seed(seed)
        # Bipartite, Sec 4.1 of (Gu, Fu, Zhou, 2018)
        n_top = int(split_ratio * n_nodes)
        n_bottom = n_nodes - n_top
        creation_prob = n_edges / (n_top * n_bottom)
        G_und = bipartite.random_graph(n_top, n_bottom, p=creation_prob, directed=True)
        B_und = DAG._graph_to_adjmat(G_und)
        B = DAG._random_acyclic_orientation(B_und)
        if weight_range is None:
            return B
        else:
            W = DAG._BtoW(B, n_nodes, weight_range)
        return W

    @staticmethod
    def hierarchical(n_nodes, degree=5, graph_level=5, weight_range=None, seed=None):

        assert n_nodes > 1
        set_random_seed(seed)
        prob = float(degree) / (n_nodes - 1)
        B = np.tril((np.random.rand(n_nodes, n_nodes) < prob).astype(float), k=-1)
        point = sample(range(n_nodes - 1), graph_level - 1)
        point.sort()
        point = [0] + [x + 1 for x in point] + [n_nodes]
        for i in range(graph_level):
            B[point[i]:point[i + 1], point[i]:point[i + 1]] = 0
        if weight_range is None:
            return B
        else:
            W = DAG._BtoW(B, n_nodes, weight_range)
        return W

    @staticmethod
    def low_rank(n_nodes, degree=1, rank=5, weight_range=None, seed=None):

        assert n_nodes > 0
        set_random_seed(seed)
        B = DAG._low_rank_dag(n_nodes, degree, rank)
        if weight_range is None:
            return B
        else:
            W = DAG._BtoW(B, n_nodes, weight_range)
        return W


class IIDSimulation(object):
    '''
    为因果结构学习生成独立同分布（IID）的模拟数据集。

    参数
    ----------
    W: np.ndarray: 目标因果图的加权邻接矩阵（表示变量间的因果强度和方向）
    n: int: 标准训练数据集的样本数量
    method: str, 可选值（linear 或 nonlinear）, 默认='linear'
        数据生成模型类型：
        - 'linear'：线性结构方程模型
        - 'nonlinear'：非线性结构方程模型
    sem_type: str: 噪声/函数类型：
        - 线性情况可选: gauss（高斯分布）, exp（指数分布）, gumbel, uniform（均匀分布）, logistic
        - 非线性情况可选: mlp（多层感知机）, mim（交互模型）, gp（高斯过程）, gp-add（可加高斯过程）, quadratic（二次函数）
    noise_scale: float: 线性SEM中噪声分布的尺度参数（控制噪声强度）
    '''

    def __init__(self, W, n=1000, method='linear',
                 sem_type='gauss', noise_scale=1.0):

        # B为二元邻接矩阵
        # X为数据矩阵
        self.B = (W != 0).astype(int)
        if method == 'linear':
            self.X = IIDSimulation._simulate_linear_sem(
                W, n, sem_type, noise_scale)
        elif method == 'nonlinear':
            self.X = IIDSimulation._simulate_nonlinear_sem(
                W, n, sem_type, noise_scale)
        logging.info('Finished synthetic dataset')

    @staticmethod  # √
    def _simulate_linear_sem(W, n, sem_type, noise_scale):
        """
        通过线性结构方程模型(SEM)生成模拟数据，支持多种噪声类型
        例如均匀分布, 噪声 z ~ uniform(-a, a), 其中 a 是 noise_scale.

        参数
        ----------
        W: np.ndarray : d维加权邻接矩阵，表示DAG结构中变量间的因果权重
        n: int : 生成的样本数量, n=inf时表示生成理论总体分布？(mimics population risk).
        sem_type: str or list of str : 噪声类型:
            - 若为str，所有变量使用同种噪声（如'gauss', 'exp', 'gumbel', 'uniform', 'logistic'.
            - 若为list，需指定每个变量的噪声类型，长度必须等于变量数d
        noise_scale : float: 线性 SEM噪声分布的尺度参数（控制噪声强度）

        返回
        ------
        X: np.ndarray: [n, d] 的样本矩阵（n=inf时返回[d,d]协方差矩阵）
        """

        def _simulate_single_equation(X, w, scale, sem_type_single):
            """
            模拟单个结构方程（一个变量的生成过程）
            该方程的噪声类型取决于参数 sem_type_single

            参数
            ----------
            X: np.ndarray: 维度为[n, 父节点个数] 的矩阵展示了父变量的值.
            w: np.ndarray, 维度为[父节点个数] 的数组 为父变量权重向量.
            scale: float: SEM中噪声分布的尺度参数
            sem_type_single: str: 当前变量的噪声类型, 可以是 'gauss', 'exp', 'gumbel', 'uniform', 'logistic'.

            返回
            -------
            x: np.ndarray
                [n] 数组为生成的当前变量值.
            """

            # 根据噪声类型生成随机噪声
            if sem_type_single == 'gauss':
                z = np.random.normal(scale=scale, size=n)  # 高斯噪声
                x = X @ w + z
            elif sem_type_single == 'exp':
                z = np.random.exponential(scale=scale, size=n)  # 指数分布噪声
                x = X @ w + z
            elif sem_type_single == 'gumbel':
                z = np.random.gumbel(scale=scale, size=n)  # Gumbel分布噪声
                x = X @ w + z
            elif sem_type_single == 'uniform':
                z = np.random.uniform(low=-scale, high=scale, size=n)  # 均匀分布噪声
                x = X @ w + z
            elif sem_type_single == 'logistic':  # 逻辑回归特殊处理：生成0/1二值数据
                x = np.random.binomial(1, sigmoid(X @ w)) * 1.0
            else:
                raise ValueError('Unknown sem type. In a linear model, \
                                 the options are as follows: gauss, exp, \
                                 gumbel, uniform, logistic.')
            return x

        # 检查输入矩阵的维度
        d = W.shape[0]

        # 处理噪声尺度参数
        if noise_scale is None:
            scale_vec = np.ones(d)  # 默认所有变量噪声尺度为1
        elif np.isscalar(noise_scale):
            # 检查数据是否为标量，若是，则扩展为d维向量
            scale_vec = noise_scale * np.ones(d)
        else:  # 数据为向量，则直接取它
            if len(noise_scale) != d:
                raise ValueError('noise scale must be a scalar or has length d')  # 噪声尺度必须是标量或长度为d的向量
            scale_vec = noise_scale

        # 判断当前邻接矩阵是否是有向无环的
        # nx.DiGraph() 是 NetworkX 库中用于创建有向图（Directed Graph）的构造函数
        G_nx = nx.DiGraph(W)
        # nx.is_directed_acyclic_graph() 是 NetworkX 库中用于检查有向图是否为有向无环图的函数
        if not nx.is_directed_acyclic_graph(G_nx):
            raise ValueError('W must be a DAG')

        # 处理n = inf情况（生成理论协方差矩阵）
        if np.isinf(n):  # population risk for linear gauss SEM
            if sem_type == 'gauss':
                # make 1/d X'X = true cov = (I-W)^(-T) * D * (I-W)^(-1), 其中D是对角噪声方差矩阵
                # 因此此时 X = 根号d * 根号D * (I-W)^(-1)
                X = np.sqrt(d) * np.diag(scale_vec) @ np.linalg.inv(np.eye(d) - W)
                return X
            else:
                raise ValueError('population risk not available')
        # empirical risk

        # 处理噪声类型参数z: 检查 sem_type 是否是单个字符串
        if isinstance(sem_type, str):
            # 若为单一噪声类型，则扩展为列表
            sem_type = [sem_type] * d
        elif isinstance(sem_type, list):
            # 若为列表, 检查列表长度是否等于变量数d
            if len(sem_type) != d:
                raise ValueError(f"The length of sem_type needs to be equal to {d} (the number of variables).")
            # 需确认列表中所有元素均为字符串
            # all()用于判断一个可迭代对象中的所有元素是否都满足某个条件
            if not all(isinstance(i, str) for i in sem_type):
                raise ValueError("All elements in the sem_type list must be strings.")
        else:
            raise TypeError("sem_type should be either a string or a list of strings")

        # 按照拓扑排序顺序生成变量（确保父变量先生成）→真实排序？
        # topological_sort 函数对一个有向无环图（DAG）进行拓扑排序
        # list(...) 的作用：将生成器转换为列表，方便后续按索引访问
        ordered_vertices = list(nx.topological_sort(G_nx))
        assert len(ordered_vertices) == d

        # 初始化数据矩阵
        X = np.zeros([n, d])

        # 逐个变量生成数据
        for j in ordered_vertices:
            parents = list(G_nx.predecessors(j))  # 返回一个生成器（iterator），按顺序产生节点 j 的所有直接前驱节点（父节点）
            # 调用单个结构方程和初始的数据矩阵来生成最终数据X
            X[:, j] = _simulate_single_equation(X[:, parents],  # 父变量数据
                                                W[parents, j],  # 父变量权重
                                                scale_vec[j],  # 当前变量噪声尺度
                                                sem_type[j]  # 当前变量噪声类型
                                                )
        return X

    @staticmethod  # √
    def _simulate_nonlinear_sem(W, n, sem_type, noise_scale):
        """
        通过非线性结构方程构造数据

        参数
        ----------
        W: np.ndarray: DAG的d维二元邻接矩阵
        n: int: 样本数量
        sem_type: str, 结构方程类型，可选: mlp, mim, gp, gp-add, or quadratic.
        noise_scale: float, 噪声分布的尺度参数

        返回
        ------
        X: np.ndarray, [n, d]维的样本矩阵
        """

        # 特殊处理二次模型（调用专用方法）
        if sem_type == 'quadratic':
            return IIDSimulation._simulate_quad_sem(W, n, noise_scale)

        def _simulate_single_equation(X, scale):
            """
            生成单个变量的非线性方程值

            参数
            ----------
            X : np.ndarray : [n, num_parents] 父变量观测矩阵
            scale : float : 当前变量的噪声尺度

            返回
            -------
            x : np.ndarray : [n] 当前变量的生成值
            """
            # 生成高斯噪声
            z = np.random.normal(scale=scale, size=n)

            # 无父节点时直接返回噪声
            pa_size = X.shape[1]  # 父节点数量
            if pa_size == 0:
                return z

            # --- MLP（多层感知机）模型 ---
            if sem_type == 'mlp':
                hidden = 100  # 隐层节点数
                # 随机初始化权重矩阵（带正负）
                W1 = np.random.uniform(low=0.5, high=2.0, size=[pa_size, hidden])
                # np.random.rand(*W1.shape)	生成与 W1 同形状的矩阵，元素为 [0,1) 区间的均匀分布随机数
                W1[np.random.rand(*W1.shape) < 0.5] *= -1  # 50%概率取负
                W2 = np.random.uniform(low=0.5, high=2.0, size=hidden)
                W2[np.random.rand(hidden) < 0.5] *= -1
                # 计算：sigmoid(X*W1) * W2 + 噪声
                x = sigmoid(X @ W1) @ W2 + z

            # --- MIM（混合三角函数）模型 ---
            elif sem_type == 'mim':
                # 生成三组随机权重（带正负）
                w1 = np.random.uniform(low=0.5, high=2.0, size=pa_size)
                w1[np.random.rand(pa_size) < 0.5] *= -1
                w2 = np.random.uniform(low=0.5, high=2.0, size=pa_size)
                w2[np.random.rand(pa_size) < 0.5] *= -1
                w3 = np.random.uniform(low=0.5, high=2.0, size=pa_size)
                w3[np.random.rand(pa_size) < 0.5] *= -1
                # 组合：tanh + cos + sin + 噪声
                x = np.tanh(X @ w1) + np.cos(X @ w2) + np.sin(X @ w3) + z

            # 可加性GP : x=∑ifi(Xi)+ϵ
            # 标准GP	: x=f(X1,X2,...,Xk)+ϵ
            # --- 高斯过程（GP）模型 ---
            elif sem_type == 'gp':
                from sklearn.gaussian_process import GaussianProcessRegressor
                # 初始化高斯过程回归模型（使用默认参数）
                gp = GaussianProcessRegressor()
                # 使用GP生成非线性映射
                # sample_y(X) 从GP先验中采样生成与输入 X 对应的随机函数值（非线性映射）
                # .flatten() 将输出从二维 [n,1] 压缩为一维 [n]
                # random_state=None：每次调用生成不同的随机采样（非确定性）。若需可复现结果，可设为固定值（如 random_state=42）
                x = gp.sample_y(X, random_state=None).flatten() + z

            # --- 可加性高斯过程（GP-Additive）模型 ---
            elif sem_type == 'gp-add':
                from sklearn.gaussian_process import GaussianProcessRegressor
                gp = GaussianProcessRegressor()
                # 每个父变量独立通过GP映射后相加
                # None 增加维度，将 [n] 向量转为 [n,1] 矩阵（sample_y 的输入要求）
                x = sum([gp.sample_y(X[:, i, None], random_state=None).flatten()
                         for i in range(X.shape[1])]) + z
            else:
                raise ValueError('Unknown sem type. In a nonlinear model, \
                                 the options are as follows: mlp, mim, \
                                 gp, gp-add, or quadratic.')
            return x

        # --- 主流程开始 ---
        # 将权重矩阵转换为二元邻接矩阵（非零即1）
        B = (W != 0).astype(int)
        d = B.shape[0]  # 变量数量

        # 处理噪声尺度参数
        if noise_scale is None:
            scale_vec = np.ones(d)  # 默认所有变量噪声标准差为1
        elif np.isscalar(noise_scale):
            scale_vec = noise_scale * np.ones(d)  # 标量扩展为向量
        else:  # 若已经是向量
            if len(noise_scale) != d:
                raise ValueError('noise scale must be a scalar or has length d')
            scale_vec = noise_scale

        # 初始化数据矩阵
        X = np.zeros([n, d])
        # 构建有向图并获取拓扑排序
        G_nx = nx.DiGraph(B)
        ordered_vertices = list(nx.topological_sort(G_nx))
        assert len(ordered_vertices) == d

        # 按拓扑顺序逐个生成变量
        for j in ordered_vertices:
            parents = list(G_nx.predecessors(j))  # 获取父节点
            # 调用非线性方程生成当前变量数据
            X[:, j] = _simulate_single_equation(X[:, parents], scale_vec[j])
        return X

    @staticmethod  # √
    def _simulate_quad_sem(W, n, noise_scale):
        """
        从二次结构方程模型（Quadratic SEM）生成模拟数据，
        系数的生成虽然是随机的，但通过特定的设计策略来避免数值溢出问题

        参数
        ----------
        W: np.ndarray: DAG的权重矩阵
        n: int: 要生成的样本数量
        noise_scale: float: 高斯噪声分布的尺度参数

        返回
        ------
        X: np.ndarray
            [n, d]维的样本矩阵
        """

        def generate_quadratic_coef(random_zero=True):
            """
                生成一个随机系数，用于线性项、平方项或交互项。
                设计特点：
                   - 50%概率生成零系数（当random_zero=True时）
                   - 非零系数范围限制在[-1, -0.5]或[0.5, 1]，避免数值不稳定

                参数
                ----------
                random_zero : bool, 是否允许生成零系数（单父节点时强制为False）

                返回
                -------
                coef : float, 随机生成的系数值
                   """

            # np.random.randint()生成半开区间 [low, high) 内的随机整数, 此处为0或1
            # 50%概率为零
            if random_zero and np.random.randint(low=0, high=2):
                return 0
            else:
                coef = np.random.uniform(low=0.5, high=1)
                if np.random.randint(low=0, high=2):  # 50%概率取负
                    coef *= -1
                return coef

        # 将邻接矩阵转换为有向图，并检查是否为DAG
        G = nx.DiGraph(W)
        d = W.shape[0]  # 获取变量数量
        X = np.zeros([n, d])  # 初始化样本矩阵

        # 获取拓扑排序，确保父节点先于子节点处理 → 生成变量排序
        ordered_vertices = list(nx.topological_sort(G))
        assert len(ordered_vertices) == d  # 验证节点数量一致

        #  按拓扑顺序逐个生成变量数据
        for j in ordered_vertices:
            # 取出当前变量j的父变量
            parents = list(G.predecessors(j))

            # Case 1: 无父节点（根节点）
            if len(parents) == 0:
                eta = np.zeros([n])  # 根节点仅包含噪声

            # Case 2: 单父节点（强制至少一个非零系数）
            elif len(parents) == 1:
                # 此时不随机生成 0 系数
                eta = np.zeros([n])
                used_parents = set()  # 初始化一个空集合放置使用的父节点
                p = parents[0]  # 获取唯一的父节点
                num_terms = 0  # 记录有效项数量

                # 线性项（强制生成非零系数）
                coef = generate_quadratic_coef(random_zero=False)
                if coef != 0:
                    eta += coef * X[:, p]  # 线性组合：coef * 父变量
                    used_parents.add(p)
                    num_terms += 1  # 有效项数量+1

                # 平方项（强制生成非零系数）
                coef = generate_quadratic_coef(random_zero=False)
                if coef != 0:
                    eta += coef * np.square(X[:, p])  # 非线性项：coef * 父变量^2
                    used_parents.add(p)
                    num_terms += 1  # 有效项数量+1

                # 计算有效项的平均贡献（防止数值过大）
                if num_terms > 0:
                    eta /= num_terms

                # 如果父节点未被使用则移除该父节点（理论上不会发生，因为random_zero=False）
                if p not in used_parents:
                    W[p, j] = 0  # 从邻接矩阵移除无效边
            else:  # Case 3: 多父节点（允许稀疏连接）
                eta = np.zeros([n])
                used_parents = set()  # 初始化一个空集合放置使用的父节点
                num_terms = 0  # 记录有效项数量

                # 处理每个父节点的线性项和平方项
                for p in parents:
                    # 线性项（允许零系数）
                    coef = generate_quadratic_coef(random_zero=True)
                    if coef > 0:
                        eta += coef * X[:, p]
                        used_parents.add(p)
                        num_terms += 1

                    # 平方项（允许零系数）
                    coef = generate_quadratic_coef(random_zero=True)
                    if coef > 0:
                        eta += coef * np.square(X[:, p])
                        used_parents.add(p)
                        num_terms += 1

                # 处理交互项（父节点两两组合）
                # combinations() 是 Python 标准库 itertools 中的一个函数，用于生成父节点列表中所有可能的组合（r=2即两两配对）
                for p1, p2 in combinations(parents, 2):
                    coef = generate_quadratic_coef(random_zero=True)
                    if coef > 0:
                        eta += coef * X[:, p1] * X[:, p2]  # 交互项：coef * 父1 * 父2
                        used_parents.add(p1)
                        used_parents.add(p2)
                        num_terms += 1

                if num_terms > 0:
                    eta /= num_terms  # 计算平均贡献

                # 移除未使用的父节点连接
                unused_parents = set(parents) - used_parents
                if p in unused_parents:
                    W[p, j] = 0  # 更新邻接矩阵

            # 添加高斯噪声生成最终数据
            X[:, j] = eta + np.random.normal(scale=noise_scale, size=n)

        # 输出最终数据矩阵
        return X


