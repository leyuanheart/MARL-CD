# -*- coding: utf-8 -*-
"""随机种子与设备工具（提取自 trustworthyAI-master/gcastle/.../rl/torch/helpers/torch_utils.py）"""

import os
import random
import torch
import numpy as np


def is_cuda_available():
    return torch.cuda.is_available()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    try:
        os.environ['PYTHONHASHSEED'] = str(seed)
    except Exception:
        pass
