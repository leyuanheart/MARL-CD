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

# 导入必要的库
import copy
import numpy as np
import pandas as pd


class MetricsDAG(object):
    """
    为 B_est 计算评估指标
    true positive(TP): 方向正确的估计边
    true nagative(TN): 真实图和估计图中都不存在的边
    false positive(FP): 估计图中存在但真实图中不存在的边
    false negative(FN): 真实图中存在但估计图中不存在的边
    reverse: 方向相反的估计边

    fdr: (reverse + FP) / (TP + FP)
    tpr: TP/(TP + FN)
    fpr: (reverse + FP) / (TN + FP)
    shd: 多余边 + 缺失边 + 反向边
    nnz: TP + FP
    precision: TP/(TP + FP)
    recall: TP/(TP + FN)
    F1: 2*(recall*precision)/(recall+precision)
    gscore: max(0, (TP-FP))/(TP+FN), 范围[0,1]的评分
    """

    def __init__(self, B_est, B_true):
        """
        初始化MetricsDAG类

        执行流程
        ----------
        1. 参数类型校验
        2. 深拷贝输入矩阵(避免修改原始数据)
        3. 调用_count_accuracy方法计算各项指标
        """
        # 参数类型校验
        if not isinstance(B_est, np.ndarray):
            raise TypeError("Input B_est is not numpy.ndarray!")

        if not isinstance(B_true, np.ndarray):
            raise TypeError("Input B_true is not numpy.ndarray!")

        # 深拷贝输入矩阵
        self.B_est = copy.deepcopy(B_est)
        self.B_true = copy.deepcopy(B_true)

        # 调用静态方法计算指标
        self.metrics = MetricsDAG._count_accuracy(self.B_est, self.B_true)

    @staticmethod
    def _count_accuracy(B_est, B_true, decimal_num=4):
        """
        参数
        ----------
        B_est: np.ndarray
            [d, d]维的估计矩阵，取值{0, 1, -1}，-1表示CPDAG中的无向边
        B_true: np.ndarray
            [d, d]维的真实图矩阵，取值{0, 1}
        decimal_num: int
            结果保留的小数位数，默认为4

        返回
        ------
        metrics: dict
            包含以下指标的字典:
            fdr: float, 错误发现率: (reverse + FP) / (TP + FP)
            tpr: float, 真正例率: TP/(TP + FN)
            fpr: float, 假正例率: (reverse + FP) / (TN + FP)
            shd: int, 结构汉明距离: undirected extra + undirected missing + reverse
            nnz: int, 非零元素数量: TP + FP
            precision: float, 精确率: TP/(TP + FP)
            recall: float, 召回率: TP/(TP + FN)
            F1: float, F1分数: 2*(recall*precision)/(recall+precision)
            gscore: float, G分数: max(0, (TP-FP))/(TP+FN), A score ranges from 0 to 1
        """

        # 1. 处理对角线元素(设为0)
        for i in range(len(B_est)):
            if B_est[i, i] == 1:
                B_est[i, i] = 0
            if B_true[i, i] == 1:
                B_true[i, i] = 0

        # 2. 转换CPDAG表示:将双向边转为-1(无向边)
        for i in range(len(B_est)):
            for j in range(len(B_est[i])):
                if B_est[i, j] == B_est[j, i] == 1:
                    B_est[i, j] = -1
                    B_est[j, i] = 0

        # 3. 矩阵有效性验证
        if (B_est == -1).any():  # cpdag
            # 检查值是否在{0,1,-1}中
            if not ((B_est == 0) | (B_est == 1) | (B_est == -1)).all():
                raise ValueError('B_est should take value in {0,1,-1}')
            # 检查无向边是否只出现一次
            if ((B_est == -1) & (B_est.T == -1)).any():
                raise ValueError('undirected edge should only appear once')
        else:  # dag
            # 检查值是否在{0,1}中
            if not ((B_est == 0) | (B_est == 1)).all():
                raise ValueError('B_est should take value in {0,1}')
            # if not is_dag(B_est):
            #     raise ValueError('B_est should be a DAG')
        d = B_true.shape[0]  # 获取矩阵维度

        # 4. 计算各种边的情况(非零元素的线性索引)
        # np.flatnonzero(==-1)找到数组中所有等于 -1 的元素的位置索引（按扁平化后的一维形式返回）（两个方向都考虑）
        pred_und = np.concatenate([np.flatnonzero(B_est == -1), np.flatnonzero(B_est.T == -1)])
        # 获取有向边的线性索引
        pred = np.flatnonzero(B_est == 1)
        # 获取真实图中的边
        cond = np.flatnonzero(B_true)
        # 获取真实图中反向的边
        cond_reversed = np.flatnonzero(B_true.T)
        # 获取真实图的骨架(不考虑方向)
        # np.unique() 对合并后的数组去重，确保每条无向边只被计算一次
        cond_skeleton = np.unique(np.concatenate([cond, cond_reversed]))

        # 计算真正例(TP): 方向正确的边
        # np.intersect1d() 返回交集，assume_unique=True 表示函数会假设输入的两个数组已经是唯一值数组（即内部没有重复元素），从而跳过内部的去重步骤，直接计算交集。
        true_pos = np.intersect1d(pred, cond, assume_unique=True)
        # 对无向边做有利处理:如果无向边在真实图的骨架中，也算作正确
        true_pos_und = np.intersect1d(pred_und, cond_skeleton, assume_unique=True)
        true_pos = np.concatenate([true_pos, true_pos_und])

        # 计算假正例(FP): 估计中存在但真实中不存在的边
        # np.setdiff1d(a, b)：返回在数组 a 中但不在数组 b 中的元素
        false_pos = np.setdiff1d(pred, cond_skeleton, assume_unique=True)
        false_pos_und = np.setdiff1d(pred_und, cond_skeleton, assume_unique=True)
        false_pos = np.concatenate([false_pos, false_pos_und])

        # 计算多余边
        extra = np.setdiff1d(pred, cond, assume_unique=True)
        # 计算反向边: 预测方向与实际相反的边
        reverse = np.intersect1d(extra, cond_reversed, assume_unique=True)

        # 5. 计算各项指标
        # 计算预测边总数(有向+无向)
        pred_size = len(pred) + len(pred_und)
        # 计算真实负例数量(总可能的边数减去真实边数)
        cond_neg_size = 0.5 * d * (d - 1) - len(cond)

        # 错误发现率(FDR): (反向边+FP)/预测边总数
        fdr = float(len(reverse) + len(false_pos)) / max(pred_size, 1)
        # 真正例率(TPR): TP/真实边数
        tpr = float(len(true_pos)) / max(len(cond), 1)
        # 假正例率(FPR): (反向边+FP)/真实负例数
        fpr = float(len(reverse) + len(false_pos)) / max(cond_neg_size, 1)
        # 结构汉明距离(SHD): 多余的边 + 缺失的边 + 反向边
        # 获取下三角矩阵的边(避免重复计算)
        pred_lower = np.flatnonzero(np.tril(B_est + B_est.T))
        cond_lower = np.flatnonzero(np.tril(B_true + B_true.T))
        # 多余的边(估计有但真实没有)
        extra_lower = np.setdiff1d(pred_lower, cond_lower, assume_unique=True)
        # 缺失的边(真实有但估计没有)
        missing_lower = np.setdiff1d(cond_lower, pred_lower, assume_unique=True)
        # SHD计算
        shd = len(extra_lower) + len(missing_lower) + len(reverse)

        # 将CPDAG表示转换回[0,1]矩阵(恢复无向边为双向边)
        for i in range(len(B_est)):
            for j in range(len(B_est[i])):
                if B_est[i, j] == -1:
                    B_est[i, j] = 1
                    B_est[j, i] = 1

        # 转换为DataFrame用于后续计算
        W_p = pd.DataFrame(B_est)
        W_true = pd.DataFrame(B_true)

        # 计算G分数
        gscore = MetricsDAG._cal_gscore(W_p, W_true)
        # 计算精确率、召回率和F1分数
        precision, recall, F1 = MetricsDAG._cal_precision_recall(W_p, W_true)

        # 汇总所有指标
        mt = {
            'fdr': fdr,  # 错误发现率
            'tpr': tpr,  # 真正例率
            'fpr': fpr,  # 假正例率
            'shd': shd,  # 结构汉明距离
            'nnz': pred_size,  # 非零元素数量
            'precision': precision,  # 精确率
            'recall': recall,  # 召回率
            'F1': F1,  # F1分数
            'gscore': gscore  # G分数
              }
        # 对结果进行舍入处理
        for i in mt:
            mt[i] = round(mt[i], decimal_num)
        
        return mt

    @staticmethod
    def _cal_gscore(W_p, W_true):
        """
        计算G分数

        公式: max(0, (TP-FP))/(TP+FN)
        范围: [0,1]，越大表示性能越好

        参数
        ----------
        W_p: pd.DataFrame
            [d, d]维估计矩阵
        W_true: pd.DataFrame
            [d, d]维真实矩阵

        返回
         ------
        score: float
            G分数
        """

        # 计算真实边总数(TP+FN)
        num_true = W_true.sum(axis=1).sum()
        assert num_true!=0  # 确保真实图不是空图

        # 计算真正例(TP): 估计和真实都存在的边(对应位置和为2)
        if pd.__version__ >= "2.1.0":
            num_tp = (W_p + W_true).map(lambda elem: 1 if elem == 2 else 0).sum(axis=1).sum()
        else:
            num_tp =  (W_p + W_true).applymap(lambda elem:1 if elem==2 else 0).sum(axis=1).sum()

        # 计算假正例(FP): 估计存在但真实不存在的边(对应位置差为1)
        if pd.__version__ >= "2.1.0":
            num_fn_r = (W_p - W_true).map(lambda elem: 1 if elem == 1 else 0).sum(axis=1).sum()
        else:
            num_fn_r = (W_p - W_true).applymap(lambda elem:1 if elem==1 else 0).sum(axis=1).sum()

        # 应用G分数公式
        score = np.max((num_tp-num_fn_r,0))/num_true
        
        return score

    @staticmethod
    def _cal_precision_recall(W_p, W_true):
        """
        计算精确率、召回率和F1分数

        参数
        ----------
        W_p: pd.DataFrame
            [d, d]维估计矩阵
        W_true: pd.DataFrame
            [d, d]维真实矩阵

        返回
        ------
        precision: float
            TP/(TP + FP)
        recall: float
            TP/(TP + FN)
        F1: float
            2*(召回率*精确率)/(召回率+精确率)
        """
        # 检查输入矩阵维度和形状
        assert(W_p.shape==W_true.shape and W_p.shape[0]==W_p.shape[1])

        # 计算真正例(TP)
        if pd.__version__ >= "2.1.0":
            TP = (W_p + W_true).map(lambda elem: 1 if elem == 2 else 0).sum(axis=1).sum()
        else:
            TP = (W_p + W_true).applymap(lambda elem:1 if elem==2 else 0).sum(axis=1).sum()

        # 计算TP+FP(估计边总数)
        TP_FP = W_p.sum(axis=1).sum()
        # 计算TP+FN(真实边总数)
        TP_FN = W_true.sum(axis=1).sum()

        # 计算精确率: TP/(TP+FP)
        precision = TP/TP_FP
        # 计算召回率: TP/(TP+FN)
        recall = TP/TP_FN
        # 计算F1分数: 2*(召回率*精确率)/(召回率+精确率)
        F1 = 2*(recall*precision)/(recall+precision)
        
        return precision, recall, F1
