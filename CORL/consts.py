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
参数验证和日志配置模块

本模块为多种因果发现算法提供参数验证和日志配置功能：
1. 定义日志记录频率和格式
2. 为每个算法定义参数的有效取值范围
3. 用于输入参数验证，确保算法接收合法的参数值
"""

# ========================================================
# 日志配置部分
# ========================================================

# 日志记录频率（每200次迭代记录一次）
LOG_FREQUENCY = 200

# 日志格式配置
# 包含以下信息：
# - 时间戳
# - 文件名和行号
# - 日志级别
# - 具体消息
LOG_FORMAT = ("[%(asctime)s][%(filename)s - line %(lineno)s] "
              "- %(levelname)s - %(message)s")


# ========================================================
# 算法参数验证部分
#
# 字典结构说明：
# - key: 参数名称
# - value: 该参数允许的取值列表
# ========================================================

# CORL 算法的参数验证
CORL_VALID_PARAMS = {
    # 编码器类型：transformer(Transformer架构)/lstm(LSTM网络)/mlp(多层感知机)
    'encoder_name': ['transformer', 'lstm', 'mlp'],
    # 解码器类型：lstm(LSTM网络)/mlp(多层感知机)
    'decoder_name': ['lstm', 'mlp'],
    # 奖励模式：episodic(阶段性奖励)/dense(密集奖励)
    'reward_mode': ['episodic', 'dense'],
    # 评分类型：BIC(标准贝叶斯信息准则)/BIC_different_var(考虑变量差异的BIC)
    'reward_score_type': ['BIC', 'BIC_different_var'],
    # 回归类型：目前仅支持LR(线性回归)
    'reward_regression_type': ['LR']
}


# RL 算法的参数验证
RL_VALID_PARAMS = {
    # 编码器类型
    'encoder_type': ['TransformerEncoder', 'GATEncoder'],
    # 解码器类型
    'decoder_type': ['SingleLayerDecoder', 'TransformerDecoder',
                     'BilinearDecoder', 'NTNDecoder'],
    # 解码器激活函数：tanh(双曲正切)/relu(修正线性单元)/none(无激活函数)
    'decoder_activation': ['tanh', 'relu', 'none'],
    # 评分类型
    'score_type': ['BIC', 'BIC_different_var'],
    # 回归类型：LR(线性回归)/QR(二次回归)
    'reg_type': ['LR', 'QR']
}


# GraNDAG 算法的参数验证
GRANDAG_VALID_PARAMS = {
    # 模型名称
    'model_name': ['NonLinGaussANM', 'NonLinGauss'],
    # 非线性函数类型：leaky-relu/sigmoid
    'nonlinear': ['leaky-relu', 'sigmoid'],
    # 优化器类型：rmsprop(RMSProp优化器)/sgd(随机梯度下降)
    'optimizer': ['rmsprop', 'sgd'],
    # 归一化方法：paths(路径归一化)/none(不归一化)
    'norm_prod': ['paths', 'none']
}


# Notears 算法的参数验证
NOTEARS_VALID_PARAMS = {
    # 损失函数类型：l2(L2损失)/logistic(逻辑损失)/poisson(泊松损失)
    'loss_type': ['l2', 'logistic', 'poisson']
}


# nonlinear Notears 算法的参数验证
NONLINEAR_NOTEARS_VALID_PARAMS = {
    # 模型类型：mlp(多层感知机)/sob(SOB模型)
    'model_type': ['mlp', 'sob']
}


# mcsl 算法的参数验证
MCSL_VALID_PARAMS = {
    # 模型类型：nn(神经网络)/qr(？)
    'model_type': ['nn', 'qr']
}


# direct lingam 算法的参数验证
DIRECT_LINGAM_VALID_PARAMS = {
    # 测量方法：pwling(基于pairwise的方法)/kernel(基于核的方法)
    'measure': ['pwling' , 'kernel']
}


# pc 算法的参数验证
PC_VALID_PARAMS = {
    # 算法变体：original(原始版本)/stable(稳定版本)/parallel(并行版本)
    'variant': ['original', 'stable', 'parallel'],
    # 条件独立性测试方法：fisher(Fisher精确检验)/g2(G平方检验)/chi2(卡方检验)
    'ci_test': ['fisher', 'g2', 'chi2']
}


# TTPM 算法的参数验证
TTPM_VALID_PARAMS = {
    # 惩罚项类型：BIC(贝叶斯信息准则)/AIC(赤池信息准则)
    'penalty': ['BIC', 'AIC']
}


# DAG_GNN 算法的参数验证
GNN_VALID_PARAMS = {
    # 编码器类型：mlp(多层感知机)/sem(结构方程模型)
    'encoder_type': ['mlp', 'sem'],
    # 解码器类型
    'decoder_type': ['mlp', 'sem'],
    # 优化器类型：adam(Adam优化器)/sgd(随机梯度下降)
    'optimizer': ['adam', 'sgd']
}
