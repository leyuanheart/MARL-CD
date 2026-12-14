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
import matplotlib.pyplot as plt


class GraphDAG(object):
    '''
    对因果发现学习的结果进行可视化
    该类用于可视化估计的DAG(有向无环图)矩阵和真实的DAG矩阵，
    可以同时显示或单独显示，并支持保存图像到文件
    '''

    def __init__(self, est_dag, true_dag=None, show=True, save_name=None):
        """
        初始化GraphDAG类

        参数
        ----------
        est_dag: np.ndarray
            估计的DAG矩阵
        true_dag: np.ndarray, 可选
            真实的DAG矩阵，默认为None
        show: bool, 可选
            是否显示图像，默认为True
        save_name: str, 可选
            要保存的图像文件名，默认为None

        执行流程
        ----------
        1. 参数校验
        2. 参数存储
        3. 调用_plot_dag方法进行绘图
        """
        self.est_dag = est_dag
        self.true_dag = true_dag
        self.show = show
        self.save_name = save_name

        # 参数校验：确保 est_dag 是 numpy 数组
        if not isinstance(est_dag, np.ndarray):
            raise TypeError("Input est_dag is not numpy.ndarray!")

        # 参数校验：确保true_dag是numpy数组（如果提供了）
        if true_dag is not None and not isinstance(true_dag, np.ndarray):
            raise TypeError("Input true_dag is not numpy.ndarray!")

        # 参数校验：确保至少显示或保存图像
        if not show and save_name is None:
            raise ValueError('Neither display nor save the picture! ' + \
                             'Please modify the parameter show or save_name.')

        # 调用静态方法进行绘图
        GraphDAG._plot_dag(self.est_dag, self.true_dag, self.show, self.save_name)

    @staticmethod
    def _plot_dag(est_dag, true_dag, show=True, save_name=None):
        """
        静态方法：实际执行 DAG 矩阵的绘图操作

        参数
        ----------
        est_dag: np.ndarray
            估计的DAG矩阵
        true_dag: np.ndarray
            真实的DAG矩阵
        show: bool
            是否显示图像
        save_name: str
            要保存的图像文件名

        功能说明
        ----------
        1. 如果提供了真实DAG，则并排显示估计DAG和真实DAG
        2. 如果只提供了估计DAG，则只显示估计DAG
        3. 对角线元素设置为0（不显示自循环）
        4. 使用灰度图表示矩阵，黑色表示有边，白色表示无边
        5. 支持显示和保存图像
        """

        # 情况1：同时提供了估计DAG和真实DAG
        if isinstance(true_dag, np.ndarray):
            
            # 处理对角线元素：设置为0（不显示自循环）
            for i in range(len(true_dag)):
                if est_dag[i][i] == 1:
                    est_dag[i][i] = 0
                if true_dag[i][i] == 1:
                    true_dag[i][i] = 0

            # 创建图形窗口：设置大小为8x3英寸，创建1行2列的子图
            fig, (ax1, ax2) = plt.subplots(figsize=(8, 3), ncols=2)

            # 绘制估计DAG子图
            # 1.使用matplotlib的imshow函数显示矩阵
            # 2.使用'Greys'颜色映射（灰度）
            # 3.关闭插值('interpolation=none')以获得清晰的像素边界
            ax1.set_title('est_graph')  # 设置估计图的图标题
            map1 = ax1.imshow(est_dag, cmap='Greys', interpolation='none')
            fig.colorbar(map1, ax=ax1)  # 添加颜色条(colorbar)作为图例

            ax2.set_title('true_graph')  # 设置真实图的图标题
            map2 = ax2.imshow(true_dag, cmap='Greys', interpolation='none')
            fig.colorbar(map2, ax=ax2)  # 添加颜色条(colorbar)作为图例

            # 保存图像（如果指定了文件名）
            if save_name is not None:
                fig.savefig(save_name)

            # 显示图像（如果show为True）
            if show:
                plt.show()

        # 情况2：只提供了估计DAG
        elif isinstance(est_dag, np.ndarray):

            # 处理对角线元素为0
            for i in range(len(est_dag)):
                if est_dag[i][i] == 1:
                    est_dag[i][i] = 0

            # 创建图形窗口：设置大小为4x3英寸，只有1个子图
            fig, ax1 = plt.subplots(figsize=(4, 3), ncols=1)

            # 绘制估计DAG
            ax1.set_title('est_graph')
            map1 = ax1.imshow(est_dag, cmap='Greys', interpolation='none')
            fig.colorbar(map1, ax=ax1)

            # 保存和显示图像
            if save_name is not None:
                fig.savefig(save_name)
            if show:
                plt.show()
