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

"""
基础数据结构和学习器模块

包含两个核心类：
1. BaseLearner - 所有学习算法的基类
2. Tensor - 扩展自numpy.ndarray的数据结构，增加了行列索引功能
"""

import abc
import numpy as np
import pandas as pd
from collections.abc import Iterable
from pandas import Index, RangeIndex


# abc.ABCMeta 是 Python 抽象基类（Abstract Base Class）的核心元类，用于实现面向对象编程中的接口强制机制。
class BaseLearner(metaclass=abc.ABCMeta):
    """所有因果学习算法的抽象基类

        定义了因果学习算法的基本接口和属性：
        - causal_matrix: 存储学习得到的因果矩阵
        - learn(): 抽象方法，子类必须实现的具体学习逻辑
        """
    def __init__(self):
        # 初始化因果矩阵为None
        self._causal_matrix = None

    @abc.abstractmethod   # 强制子类必须实现被装饰的方法
    def learn(self, data, *args, **kwargs):
        """抽象学习方法，子类必须实现

            参数:
                data: 输入数据
                *args: 可变位置参数
                **kwargs: 可变关键字参数
         """
        raise NotImplementedError

    @property  # 将方法伪装成属性读取
    def causal_matrix(self):
        """获取因果矩阵"""
        return self._causal_matrix

    @causal_matrix.setter   # 将方法伪装成属性赋值
    def causal_matrix(self, value):
        """设置因果矩阵"""
        self._causal_matrix = value


class Tensor(np.ndarray):
    """扩展的numpy数组类

    在标准numpy.ndarray基础上增加了两个属性：
    - index: 行索引
    - columns: 列索引

    它可以像标准的 numpy.ndarray 一样使用。
    但需要注意的是，在对 Tensor 进行任何操作（如切片、转置、算术运算等）后，
    用户自定义的 index 和 columns 属性值将会丢失，并被替换为默认的数字索引。

    参数
    ----------
    object: 类数组对象
        可接受多种输入类型：嵌套列表(list)、NumPy数组(ndarray)、Pandas数据框(DataFrame)
    index : 索引或类数组对象
        指定结果张量的行索引。若输入数据不含索引信息且未提供本参数，将默认使用RangeIndex自动生成
    columns : 索引或类数组对象
        指定结果张量的列标签。若未提供本参数，将默认使用RangeIndex生成(0, 1, 2, ..., n)形式的列索引

    示例
    --------
    从 list 或 numpy.ndarray 建立一个 Tensor

    >>> x = [[0, 3, 8, 1],
    ...      [8, 4, 1, 9],
    ...      [7, 3, 3, 7]]

    Or

    >>> x = np.random.randint(0, 10, size=12).reshape((3, 4))
    >>> arr = Tensor(x)
    >>> arr
    Tensor([[0, 3, 8, 1],
            [8, 4, 1, 9],
            [7, 3, 3, 7]])
    >>> arr.index
    RangeIndex(start=0, stop=3, step=1)
    >>> list(arr.index)
    [0, 1, 2]
    >>> arr.columns
    RangeIndex(start=0, stop=4, step=1)
    >>> list(arr.columns)
    [0, 1, 2, 3]

    可以通过关键字参数（kwargs）的形式设置 index 和 columns

    >>> arr = Tensor(x, index=list('XYZ'), columns=list('ABCD'))
    >>> arr
    Tensor([[6, 1, 8, 9],
            [1, 5, 2, 1],
            [5, 9, 4, 5]])
    >>> arr.index
    Index(['x', 'y', 'z'], dtype='object')
    >>> arr.columns
    Index(['a', 'b', 'c', 'd'], dtype='object')

    也可以通过直接赋值的方式设置 arr.index 或 arr.columns，但赋值对象必须是一个可迭代对象（Iterable）

    >>> arr.index = list('xyz')
    >>> arr.index
    Index(['x', 'y', 'z'], dtype='object')
    >>> arr.columns = list('abcd')
    >>> arr.columns
    Index(['a', 'b', 'c', 'd'], dtype='object')

    也可以从 pandas.DataFrame 建立一个 Tensor .

    >>> x = pd.DataFrame(np.random.randint(0, 10, size=12).reshape((3, 4)),
    ...                  index=list('xyz'),
    ...                  columns=list('abcd'))
    >>> x
       a  b  c  d
    x  6  1  8  9
    y  1  5  2  1
    z  5  9  4  5
    >>> arr = Tensor(x)
    >>> arr
    Tensor([[6, 1, 8, 9],
            [1, 5, 2, 1],
            [5, 9, 4, 5]])
    >>> arr.index
    Index(['x', 'y', 'z'], dtype='object')
    >>> arr.columns
    Index(['a', 'b', 'c', 'd'], dtype='object')

    可以对Tensor进行numpy.ndarray的方法，例如`sum`, `@`, etc.

    >>> arr.sum(axis=0)
    Tensor([15, 10, 12, 17])
    >>> arr @ arr.T
    Tensor([[ 74,  29,  40],
            [ 29, 162, 134],
            [ 40, 134, 116]])

    如果 Tensor 进行了切片, 那么 `index` and `columns` 的值会消失,将自动生成新的 RangeIndex 类型的索引值

    >>> new_arr = arr[:, 1:3]
    >>> new_arr
    Tensor([[1, 8],
            [5, 2],
            [9, 4]])
    >>> new_arr.index
    RangeIndex(start=0, stop=3, step=1)
    >>> new_arr.columns
    RangeIndex(start=0, stop=2, step=1)

    若需保留原有的 index 和 columns 索引值，可通过重新赋值的方式进行恢复。

    >>> new_arr.index = arr.index[:]
    >>> new_arr.index
    Index(['x', 'y', 'z'], dtype='object')

    >>> new_arr.columns = arr.columns[1:3]
    >>> new_arr.columns
    Index(['b', 'c'], dtype='object')

    我们建议通过以下方式进行切片操作，以保留原有的 index 和 columns 索引值

    >>> new_arr = Tensor(array=arr[:, 1:3],
    ...                  index=arr.index[:, 1:3],
    ...                  columns=arr.columns[:, 1:3])
    >>> new_arr.index
    Index(['x', 'y', 'z'], dtype='object')
    >>> new_arr.columns
    Index(['b', 'c'], dtype='object')
    """

    def __new__(cls, object=None, index=None, columns=None):
        """创建新Tensor实例的工厂方法

        处理不同类型的输入数据：
            - 列表转换为numpy数组
            - DataFrame提取值和索引
            - 处理索引默认值

        在实例方法中self指向实例
        在类方法中cls指向类本身，即当前正在构造的 Tensor 类
         """

        if object is None:
            raise TypeError("Tensor() missing required argument 'object' (pos 0)")
        elif isinstance(object, list):
            object = np.array(object)   # 列表转数组
        elif isinstance(object, pd.DataFrame):
            # 从DataFrame提取数据和索引
            index = object.index
            columns = object.columns
            object = object.values
        elif isinstance(object, (np.ndarray, cls)):
            pass   # 已经是数组或Tensor，直接使用
        else:
            raise TypeError(
                "Type of the required argument 'object' must be array-like."
            )

        # 若无设置行列索引，则自动设置默认索引
        if index is None:
            index = range(object.shape[0])  # 行索引
        if columns is None:
            columns = range(object.shape[1])  # 列索引

        # 创建视图并设置属性
        # np.asarray()将输入数据转换为 NumPy 数组, 再将 ndarray 视图转换为 Tensor 类型
        obj = np.asarray(object).view(cls)
        obj.index = index
        obj.columns = columns

        return obj

    def __array_finalize__(self, obj):
        """数组操作后的回调方法

        当Tensor被切片或操作后，自动重置索引为数值索引
        """
        if obj is None: return
        if self.ndim == 0: return  # 标量不处理
        elif self.ndim == 1:
            # 一维数组只设置列索引
            self.columns = RangeIndex(0, 1, step=1, dtype=int)
        else:
            # 多维数组设置行列索引
            self.columns = RangeIndex(0, self.shape[1], step=1, dtype=int)
        self.index = RangeIndex(0, self.shape[0], step=1, dtype=int)

    @property
    def index(self):
        """获取行索引"""
        return self._index

    @index.setter
    def index(self, value):
        """设置行索引

        参数:
            value: 可迭代对象，长度必须匹配数组行数
        """
        assert isinstance(value, Iterable)
        if len(list(value)) != self.shape[0]:
            raise ValueError("Size of value is not equal to the shape[0].")
        self._index = Index(value)  # 转换为pandas Index

    @property
    def columns(self):
        """获取列索引"""
        return self._columns

    @columns.setter
    def columns(self, value):
        """设置列索引

        参数:
            value: 可迭代对象，长度必须匹配数组列数
        """
        assert isinstance(value, Iterable)
        if (self.ndim > 1 and len(list(value)) != self.shape[1]):
            raise ValueError("Size of value is not equal to the shape[1].")
        self._columns = Index(value)  # 转换为pandas Index
