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
from scipy.spatial.distance import pdist, squareform  # 距离计算工具
from scipy.linalg import cholesky, cho_solve  # 矩阵分解与求解
from sklearn.gaussian_process import GaussianProcessRegressor as GPR  # 高斯过程回归
from sklearn.preprocessing import PolynomialFeatures  # 多项式特征生成
from sklearn.gaussian_process.kernels import RBF, WhiteKernel  # 核函数

from validation import Validation  # 参数验证工具


class GPRMine(object):
    """
    自定义高斯过程回归实现

    功能特性：
        - 支持基于欧氏距离的核函数计算
        - 提供拟合(fit)和预测(predict)接口
        - 可配置正则化参数alpha

    属性说明：
        is_fit : bool - 模型是否已训练
        params : dict - 核函数参数(l=长度尺度, sigma_f=信号方差)
        alpha : float - 正则化系数(防止矩阵奇异)
    """
    def __init__(self, optimize=False):
        self.is_fit = False
        self.train_X, self.train_y = None, None
        self.params = {"l": 1, "sigma_f": 1}  # 核函数超参数
        self.optimize = optimize  # 是否优化超参数
        self.alpha = 1e-10  # 正则化系数
        self.m = None  # 样本量记录

    def fit(self, y, median, p_eu):
        """
        拟合高斯过程模型

        参数：
            y : array - 目标变量
            median : float - 距离中位数(用于归一化)
            p_eu : array - 成对欧氏距离矩阵(平方的？)

        数学过程：
            1. K = exp(-0.5 * norm_dist) 计算核矩阵
            2. L = cholesky(K + alpha*I) 柯列斯基分解
            3. alpha = L^T \ (L \ y) 求解系数
        """
        self.train_y = np.asarray(y)
        K = self.kernel(median, p_eu)    # 计算核矩阵
        np.fill_diagonal(K, 1)  # 对角线填充1保证正定
        self.K_trans = K.copy()  # 保存未正则化核矩阵
        # np.diag_indices_from(K)	获取矩阵 K 的对角线索引
        K[np.diag_indices_from(K)] += self.alpha  # 在对角线上添加正则项
        # self.KK = K.copy()

        self.L_ = cholesky(K, lower=True)  # Line 2  # 柯列斯基分解
        # self.L_ changed, self._K_inv needs to be recomputed
        self._K_inv = None  # 清空逆矩阵缓存
        self.alpha_ = cho_solve((self.L_, True), self.train_y)  # Line 3  # 求解线性系统
        self.is_fit = True

    def predict(self, return_std=False):
        """预测方法(暂不支持方差计算)"""
        if not self.is_fit:
            print("GPR Model not fit yet.")
            return

        K_trans = self.K_trans
        y_mean = K_trans.dot(self.alpha_)  # Line 4 (y_mean = f_star)  # 计算预测均值
        if return_std == False:
            return y_mean
        else:
            raise ('To cal std')

    def kernel(self, median, p_eu):
        """自定义核函数：基于归一化欧氏距离的RBF核"""
        p_eu_nor = p_eu / median  # 距离归一化
        K = np.exp(-0.5 * p_eu_nor)  # RBF核计算
        # squareform() 是 SciPy 中用于在压缩距离矩阵和对称全矩阵之间转换的函数
        K = squareform(K)  # 向量转化为对称核矩阵
        return K


class Reward(object):
    """
    在基于变量序的因果发现中计算奖励

    在基于变量序的方法中, 只有在先前决策步中被选择的变量可能是当前被选择变量的潜在父变量.
    因此, 奖励被设计为下列两种情形: `episodic reward` and `dense reward`.

    核心功能：
    - 支持episodic/dense两种奖励模式
    - 提供BIC/BIC_different_var两种评分标准
    - 实现LR/QR/GPR三种回归方法
    (疑问：好像无法实现QR：
    1.calculate_QR 函数中使用了 self.ones（偏置项），但该变量仅在 regression_type='LR' 时初始化。当 regression_type='QR' 时，self.ones 未被定义)
    2.在核心的残差计算函数 cal_RSSi 中，仅处理了 LR、GPR、GPR_learnable 三种类型，完全遗漏了 QR 的分支。
    """

    def __init__(self, input_data, reward_mode='episodic',
                 score_type='BIC', regression_type='LR', alpha=1.0):
        """
        参数说明：
            input_data : array - 输入数据[n_samples, n_features]
            reward_mode : str - 奖励类型(episodic/dense)
            score_type : str - 评分标准(BIC/BIC_different_var)
            regression_type : str - 回归方法(LR/QR/GPR)
            alpha : float - 正则化系数
        """
        self.input_data = input_data
        self.reward_type = reward_mode
        self.alpha = alpha
        self.n_samples = input_data.shape[0]
        self.seq_length = input_data.shape[1]

        # 初始化缓存字典
        self.d = {}  # 存储结果
        self.d_RSS = [{} for _ in range(self.seq_length)]  # 存储 RSS 方便再次使用

        # BIC惩罚项计算
        self.bic_penalty = np.log(input_data.shape[0]) / input_data.shape[0]  # log(n)/n

        # 参数验证
        Validation.validate_value(score_type, ('BIC', 'BIC_different_var'))
        Validation.validate_value(regression_type, ('LR', 'QR', 'GPR', 'GPR_learnable'))

        self.score_type = score_type
        self.regression_type = regression_type

        self.poly = PolynomialFeatures()

        # 预计算组件的初始化
        if self.regression_type == 'GPR_learnable':
            self.kernel_learnable = 1.0 * RBF(length_scale=1.0,
                                              length_scale_bounds=(1e-2, 1e2)) \
                                    + WhiteKernel(noise_level=1.0,
                                                  noise_level_bounds=(
                                                  1e-10, 1e+1))
        elif regression_type == 'LR':
            self.ones = np.ones((input_data.shape[0], 1), dtype=np.float32)  # 偏置项
            X = np.hstack((self.input_data, self.ones))
            self.X = X
            self.XtX = X.T.dot(X)
        elif regression_type == 'GPR':
            self.gpr = GPRMine()
            m = input_data.shape[0]  # 输入样本量
            self.gpr.m = m
            dist_matrix = []  # 计算数据集中所有样本点之间的平方欧氏距离
            for i in range(m):
                for j in range(i + 1, m):
                    dist_matrix.append((input_data[i] - input_data[j]) ** 2)
            self.dist_matrix = np.array(dist_matrix)

    def cal_rewards(self, graphs, positions=None, ture_flag=False, gamma=0.98):
        """
        批量计算图结构奖励

        参数：
            graphs : list - 待评估的图结构列表
            positions : list - 变量位置信息
            ture_flag : bool - 是否真实图结构(影响缓存)
            gamma : float - 折扣因子(episodic模式使用)

        返回：
            reward_list : array - 原始奖励序列
            normalized_reward : array - 归一化奖励
            max_reward : float - 最大奖励值
            td_target : list - 时序差分目标(episodic模式)
        """
        rewards_batches = []
        # 批量处理每个图结构
        if not ture_flag:
            for graphi, position in zip(graphs, positions):
                reward_ = self.calculate_reward_single_graph(graphi,
                                                             position=position,
                                                             ture_flag=ture_flag)  # 返回 BIC 和 reward (均方误差)
                rewards_batches.append(reward_)
        else:
            for graphi in graphs:
                # 真实图时，不传入position
                reward_ = self.calculate_reward_single_graph(graphi,
                                                             ture_flag=ture_flag)
                rewards_batches.append(reward_)

        # 奖励归一化处理
        max_reward_batch = -float('inf')
        reward_list, normal_batch_reward = [], []  # 分别放 BIC 和 reward
        # (reward_, reward_list_) 应该是 (BIC, reward (均方误差))
        for nu, (reward_, reward_list_) in enumerate(rewards_batches):
            reward_list.append(reward_list_)
            normalized_reward = -reward_  # 奖励取负(BIC越小越好, 这里变成负的BIC了，所以应该越大越好)
            normal_batch_reward.append(normalized_reward)
            if normalized_reward > max_reward_batch:
                max_reward_batch = normalized_reward  # 更新最大奖励(即最小 BIC)
        normal_batch_reward = np.stack(normal_batch_reward)
        reward_list = - np.stack(reward_list)

        # 时序差分计算(episodic模式)
        if self.reward_type == 'episodic':
            G = 0
            td_target = []
            for r in np.transpose(reward_list, [1, 0])[::-1]:
                G = r + gamma * G  # 逆向累计折扣奖励
                td_target.append(G)
        elif self.reward_type == 'dense':
            td_target = None
        else:
            raise ValueError(f"reward_type must be one of ['episodic', "
                             f"'dense'], but got ``{self.reward_type}``.")

        return reward_list, normal_batch_reward, max_reward_batch, td_target

    def calculate_yerr(self, X_train, y_train, XtX=None, Xty=None):
        """误差计算方法(依据不同回归方法)"""
        if self.regression_type == 'LR':
            return self.calculate_LR(X_train, y_train, XtX, Xty)
        elif self.regression_type == 'QR':
            return self.calculate_QR(X_train, y_train)
        elif self.regression_type == 'GPR':
            return self.calculate_GPR(y_train, XtX)
        elif self.regression_type == 'GPR_learnable':
            return self.calculate_GPR_learnable(X_train, y_train)
        else:
            raise TypeError(f"The parameter `regression_type` must be one of "
                                f"[`LR`, `QR`, `GPR`, `GPR_learnable`], "
                                f"but got ``{self.regression_type}``.")

    def calculate_LR(self, X_train, y_train, XtX, Xty):
        """线性回归实现"""
        theta = np.linalg.solve(XtX, Xty)  # 解析解
        y_pre = X_train.dot(theta)
        y_err = y_pre - y_train
        return y_err   # 返回预测误差

    def calculate_QR(self, X_train, y_train):
        """二次多项式回归"""
        X_train = self.poly.fit_transform(X_train)[:, 1:]  # 生成二次项(剔除偏置项)
        X = np.hstack((X_train, self.ones))  # 将偏置项放在最后 # 疑问：QR的回归类型没有设置self.ones，为什么可以直接用
        XtX = X.T.dot(X)
        Xty = X.T.dot(y_train)
        return self.calculate_LR(X_train, y_train, XtX, Xty)  # 返回预测误差

    def calculate_GPR(self, y_train, XtX):
        """自定义高斯过程回归"""
        p_eu = XtX  # our K1 don't sqrt # 欧氏距离的平方
        med_w = np.median(p_eu)  # 距离中位数
        self.gpr.fit(y_train, med_w, p_eu)
        pre = self.gpr.predict()
        return y_train - pre  # 返回预测误差

    def calculate_GPR_learnable(self, X_train, y_train):
        """可学习核的GPR"""
        gpr = GPR(kernel=self.kernel_learnable, alpha=0.0).fit(X_train, y_train)
        return y_train.reshape(-1, 1) - gpr.predict(X_train).reshape(-1, 1)  # 返回预测误差(n_samples, 1)（列向量）

    def calculate_reward_single_graph(self, graph_batch, position=None, ture_flag=False):
        """
            计算单个图结构的奖励分数（BIC分数和节点奖励列表）

            参数：
                graph_batch: array - 当前批次的图邻接矩阵的转置 [seq_length, seq_length]
                position: array - 节点排序（用于稀疏奖励计算）
                ture_flag: bool - 是否为真实图结构（True则跳过缓存）

            返回：
                tuple: (BIC分数, 各节点奖励数组)
            """
        # 将位置信息转为可哈希的元组形式（用于缓存键）
        # 可哈希（Hashable） 的对象是指可以被用作字典（dict）的键或集合（set）的成员的对象。可哈希对象必须满足以下条件：
        # 1.不可变性（Immutable）：对象的值在其生命周期内不能改变（如整数、字符串、元组）。
        # 2.能计算哈希值（Hashable）：Python 可以通过 hash() 函数计算其哈希值，并且哈希值在其生命周期内不变。
        graph_to_int2 = list(np.int32(position))
        graph_batch_to_tuple = tuple(graph_to_int2)  # 变量排序  # 疑问：ture_flag=True时未传入position怎么办？

        # 缓存检查（若非真实图结构且已计算过，则直接返回已记录的得分和奖励）
        if not ture_flag:
            if graph_batch_to_tuple in self.d:
                # 若变量排序已记录，则直接使用
                graph_score = self.d[graph_batch_to_tuple]
                reward = graph_score[0]  # 疑问：这里是不是放反了？：BIC 和 reward
                return reward, np.array(graph_score[1])

        # 按节点自身顺序，计算各节点的残差平方和（RSS）
        RSS_ls = []
        for i in range(self.seq_length):
            RSSi = self.cal_RSSi(i, graph_batch)   # 核心计算
            RSS_ls.append(RSSi)  # 追加到该条排序的 RSS_ls 中

        RSS_ls = np.array(RSS_ls)
        # 根据回归类型计算节点奖励(将残差平方和转换为均方误差（MSE），消除样本量的影响)
        # 疑问：这里有必要区分处理吗？
        if self.regression_type == 'GPR' or self.regression_type == 'GPR_learnable':
            # RSS_ls[position] 是按变量排序 position 的顺序取出相应的残差值
            reward_list = RSS_ls[position] / self.n_samples  # GPR类回归的特殊处理
        else:
            reward_list = RSS_ls[position] / self.n_samples  # 常规回归的奖励计算

        # 计算BIC分数（两种模式）
        if self.score_type == 'BIC':
            BIC = np.log(np.sum(RSS_ls) / self.n_samples + 1e-8)
                   # + np.sum(graph_batch)*self.bic_penalty/self.seq_length  # 整体RSS的对数

        elif self.score_type == 'BIC_different_var':
            BIC = np.sum(np.log(np.array(RSS_ls) / self.n_samples + 1e-8))
                   # + np.sum(graph_batch)*self.bic_penalt)  # 各变量独立计算

        else:
            raise TypeError(f"The parameter `score_type` must be one of "
                            f"[`BIC`,`BIC_different_var`], "
                            f"but got ``{self.score_type}``.")

        # 结果缓存（非真实图结构时）
        if not ture_flag:
            self.d[graph_batch_to_tuple] = (BIC, reward_list)  # reward_list为均方误差，非奖励

        return BIC, np.array(reward_list)

    def cal_RSSi(self, i, graph_batch):
        """
        计算第i个节点的残差平方和（Residual Sum of Squares）

        参数：
            i: int - 当前节点索引
            graph_batch: array - 图邻接矩阵的转置

        返回：
            float: 当前节点的RSS值
        """
        col = graph_batch[i]  # 获取邻接矩阵转置的第i行，表示当前节点的父节点连接情况：[1 0 1]
        str_col = str(col)  # 转为字符串用于缓存键：'[1 0 1]'
        # 这里转为字符串是因为：列表 list 和 NumPy 数组 np.array 是不可哈希的，不能直接用作字典的键。
        # 但它们的字符串形式（str(col)）是可哈希的，可以作为键

        # 缓存检查
        if str_col in self.d_RSS[i]:
            # 若当前节点的父节点连接情况已被记录，则直接使用记录值作为 RSS
            RSSi = self.d_RSS[i][str_col]
            return RSSi

        # 无存储记录时，计算RSS并记录
        if np.sum(col) < 0.1:
            # 无父节点时的处理（使用均值模型）
            y_err = self.input_data[:, i]   # 当前变量的那一列
            y_err = y_err - np.mean(y_err)
        else:
            # 有父节点时的处理(使用回归模型)
            cols_TrueFalse = col > 0.5  # 二值化连接关系：[True False True]

            if self.regression_type == 'LR':
                # 线性回归处理
                cols_TrueFalse = np.append(cols_TrueFalse, True)  # 添加截距项：[True False True True]
                X_train = self.X[:, cols_TrueFalse]  # 提取父节点列作为训练数据
                y_train = self.X[:, i]
                XtX = self.XtX[:, cols_TrueFalse][cols_TrueFalse, :]  # 子矩阵
                Xty = self.XtX[:, i][cols_TrueFalse]
                y_err = self.calculate_yerr(X_train, y_train, XtX, Xty)  # 依据不同回归方法计算预测残差
            elif self.regression_type == 'GPR':
                # 高斯过程回归处理
                X_train = self.input_data[:, cols_TrueFalse]  # 提取父节点列为训练数据
                y_train = self.input_data[:, i]
                p_eu = pdist(X_train, 'sqeuclidean')  # 平方欧氏距离
                train_y = np.asarray(y_train)

                # 核矩阵计算
                p_eu_nor = p_eu / np.median(p_eu)
                K = np.exp(-0.5 * p_eu_nor)
                K = squareform(K)   # 转化为对称核矩阵
                np.fill_diagonal(K, 1)  # 对角线填充为1

                # 高斯过程求解
                K_trans = K.copy()
                K[np.diag_indices_from(K)] += self.alpha  # 1e-10  # 正则化
                L_ = cholesky(K, lower=True)  # Line 2  # 柯列斯基分解
                alpha_ = cho_solve((L_, True), train_y)  # Line 3  # 求解线性系统
                y_mean = K_trans.dot(alpha_)  # Line 4 (y_mean = f_star) # 预测值
                y_err = y_train - y_mean # 残差
            elif self.regression_type == 'GPR_learnable':
                # 可学习核的GPR
                X_train = self.input_data[:, cols_TrueFalse]
                y_train = self.input_data[:, i]
                y_err = self.calculate_yerr(X_train, y_train, X_train, y_train)
            else:
                raise TypeError(f"The parameter `regression_type` must be one of "
                                f"[`LR`, `GPR`, `GPR_learnable`], "
                                f"but got ``{self.regression_type}``.")
        # 计算并缓存RSS
        RSSi = np.sum(np.square(y_err))
        self.d_RSS[i][str_col] = RSSi  # 记录到 d_RSS 中

        return RSSi

    def penalized_score(self, score_cyc, lambda1=1, lambda2=1):
        """
        带惩罚项的分数计算（用于处理循环结构）

        参数：
            score_cyc: tuple - (基础分数, 循环度量值)
            lambda1: float - 离散循环惩罚系数
            lambda2: float - 连续循环惩罚系数

        返回：
            float: 惩罚后的分数
        """
        score, cyc = score_cyc
        return score + lambda1 * float(cyc > 1e-5) + lambda2 * cyc

    def update_scores(self, score_cycs):
        """分数列表更新（兼容性方法）"""
        ls = []
        for score_cyc in score_cycs:
            ls.append(score_cyc)
        return ls

    def update_all_scores(self):
        """
        获取所有缓存分数并按BIC排序

        返回：
            list: 排序后的(图结构, (BIC分数, 奖励列表))元组列表
        """
        score_cycs = list(self.d.items())
        ls = []
        for graph_int, score_l in score_cycs:
            ls.append((graph_int, (score_l[0], score_l[-1])))
        return sorted(ls, key=lambda x: x[1][0])  # 按BIC分数排序

