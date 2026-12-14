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
Module contains many utils for validating data or function arguments
"""
"""
参数验证工具模块

包含两个核心功能：
1. transfer_to_device - 将数据转移到指定计算设备
2. check_args_value - 参数值验证装饰器
"""


import inspect  # 用于获取函数参数信息
import functools  # 用于装饰器开发
import numpy as np
import torch


def transfer_to_device(*args, device=None):
    """
    将输入数据`*args` 转移到指定计算设备`device`（CPU/GPU）

    参数
    ----------
    args: np.ndarray 或 torch.Tensor, 需要转移设备的变量，支持多个参数输入
    device: str, 目标设备，'cpu'或'cuda'（GPU），默认为'cpu'

    返回
    -------
    out: args, 转换后的数据, 保持输入时的数量（单个返回对象，多个返回元组）
    """

    out = []
    for each in args:
        if isinstance(each, np.ndarray):
            # 将numpy数组转为torch tensor并指定设备
            each = torch.tensor(each, device=device)
        elif isinstance(each, torch.Tensor):
            # 转移现有tensor到目标设备
            each = each.to(device=device)
        else:
            raise TypeError(f"Expected type of the args is np.ndarray "
                            f"or torch.Tensor, but got `{type(each)}`.")
        out.append(each)

    # 保持输入输出结构一致
    if len(out) > 1:
        return tuple(out)
    else:
        return out[0]


def check_args_value(compat):
    """
    参数值验证装饰器工厂函数

    参数：
    ----------
    compat : dict, 参数校验规则字典，格式为 {参数名: [允许值列表]}

    返回：
    -------
    decorator : 装饰器函数, 用于装饰需要进行参数检查的函数

    实现原理：
        1. 使用inspect获取被装饰函数的参数签名
        2. 检查位置参数和关键字参数是否在允许值范围内
        3. 若校验失败抛出ValueError
        """
    def decorator(func):
        @functools.wraps(func)  # 保留被装饰函数的元信息
        # *args ：接收任意数量的位置参数
        # **kwargs ：接收任意数量的关键字参数
        def wrapper(*args, **kwargs):
            # 获取函数参数信息
            # inspect.getfullargspec() 是库 inspect 模块提供的一个函数，用于深度获取函数的参数信息
            params = inspect.getfullargspec(func)

            # 处理位置参数（跳过self/cls）
            pos_args = args
            if params.args[0] in ['self', 'cls']:
                pos_args = pos_args[1:]

            # 检查位置参数值
            for i, v in enumerate(pos_args):
                valid = compat[params.args[i]]
                if v not in valid:
                    raise ValueError(f"Invalid value at position [{i}], "
                                     f"expected one of {valid}, but got '{v}'.")
            # 检查关键字参数值
            for key, value in kwargs.items():
                if key not in compat.keys():
                    continue
                valid = compat[key]
                if value not in valid:
                    raise ValueError(f"Invalid value at `{key}`, expected one "
                                     f"of {valid}, but got '{value}'.")
            return func(*args, **kwargs)
        return wrapper
    return decorator
