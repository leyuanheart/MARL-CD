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
import torch


class Validation(object):
    """
    参数验证工具类

    检查参数是否合法, 包含参数类型及取值.
    """

    @staticmethod
    def validate_type(x, valid_type):
        """
        检查参数类型是否合法.

        参数
        ----------
        x: object
            待验证对象
        valid_type: type or tuple of type
            允许的类型或类型元组。当传入元组时，满足其中任一类型即通过验证

        返回
        -------
        out: True（验证通过）或抛出TypeError
        """

        if isinstance(x, valid_type):
            pass
        else:
            raise TypeError(f'Expected type of {x} is an instance '
                            f'of {valid_type}, but got ``{type(x)}``.')

    @staticmethod
    def validate_value(x, valid_value):
        """
        检查参数取值是否合法.

        参数
        ----------
        x: object
            待验证的值
        valid_value: tuple, list
            允许的值集合（列表/元组等可迭代对象）

        Returns
        -------
        out: True（验证通过）或抛出ValueError
        """

        if x in valid_value:
            pass
        else:
            raise ValueError(f'Expected `x` is one of {valid_value}, '
                             f'but got ``{x}``.')

    @staticmethod
    def to_device(*args, device=None):
        """
        设备转移方法

        参数说明：
        ----------
        *args : Iterable[np.ndarray|torch.Tensor]
            可变参数
        device : torch.device
            目标设备（如'cpu'或'cuda:0'）
        """

        out = []
        for each in args:
            # 类型分支处理
            if isinstance(each, np.ndarray):
                each = torch.tensor(each, device=device)
            elif isinstance(each, torch.Tensor):
                each = each.to(device=device)
            else:
                raise TypeError(f"Expected type of the args is ``np.ndarray` "
                                f"or ``torch.Tensor``, "
                                f"but got ``{type(each)}``.")
            out.append(each)

        # 返回结果自动解包
        if len(out) > 1:
            return tuple(out)
        else:
            return out[0]

