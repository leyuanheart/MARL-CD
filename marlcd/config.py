# -*- coding: utf-8 -*-
"""
MARL-CD（基于节点级多智能体强化学习的因果发现）统一超参数配置模块。

所有核心超参数均按照方案文档《MARL_CD_Proposal.md》组织，
涵盖：评分函数与罚项调度、多智能体环境、神经网络结构、MAPPO 训练、
以及借鉴 KDD 2019 MARLFS 的精英无环图库与高质量样本整流机制。
"""

from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class MARLCDConfig:
    """MARL-CD 全流程超参数配置类。"""

    # ========================== 1. 评分函数与后处理 ==========================
    # 评分函数类型：
    # - 'BIC'：等方差假设下的 BIC2（对应 ICLR 2020 Eq. 3，RL-BIC2）
    # - 'BIC_different_var'：允许各变量噪声方差不同的 BIC（对应 Eq. 2，RL-BIC）
    score_type: str = 'BIC'
    # 回归器类型：
    # - 'LR' ：线性回归（增广 Gram 矩阵精确 O(k^3) 加速）
    # - 'QR' ：二次多项式回归（预计算全二阶增广 Gram 矩阵精确加速，对应论文 Section 6.2）
    # - 'GPR'：中位数带宽 RBF 核高斯过程回归（PyTorch GPU/CPU 多目标共享 Cholesky 加速，对应 Section 6.3/6.4）
    reg_type: str = 'LR'
    # BIC 归一化区间上界 S_0（对齐 ICLR 2020 的 S_0 = 5.0）
    score_scale: float = 5.0
    # 最终线性/二次回归系数剪枝阈值（对齐 ICLR 2020 Section 6.1/6.2：th = 0.3）
    prune_threshold: float = 0.3
    # 是否对输入数据做零均值单位方差标准化（线性模型保持 False；GPR 模型推荐 True，与论文一致）
    normalize: bool = False

    # ========================== 2. 多智能体环境配置 ==========================
    # 并行向量化环境数量 B（每轮同时展开 B 条探索轨迹）
    num_envs: int = 16
    # 每回合迭代精炼步数 T（12 节点推荐 18 步，30 节点推荐 28~32 步）
    episode_steps: int = 18
    # 是否启用多智能体协同无环冲突消解机制（推荐 True；设为 False 用于消融对比）
    enforce_dag: bool = True
    # 是否启用单步边反转算子 REVERSE（推荐 True；设为 False 仅保留 Add/Delete，用于消融对比）
    use_reversal: bool = True
    # 软惩罚消融模式（enforce_dag=False）下是否保留完整的 Add/Delete/Reverse 语义（默认 False 保持向后兼容）
    soft_preserve_reversal: bool = False
    # 多智能体冲突（本步提出的加边/反转与其他高优先级智能体动作构成环而被拒绝）时的轻微协调惩罚
    conflict_penalty: float = 0.02
    # 局部-全局混合势能中的全局协作权重 beta in (0, 1)
    # Phi_i(A) = -(1 - beta) * [s_i(A) + p_i^cyc(A)] - beta * [S(A) + P^cyc(A)]
    global_reward_weight: float = 0.35
    # 处于环中的节点若选择 NO-OP 时施加的轻微怠惰惩罚（仅 enforce_dag=False 时生效）
    cycle_idle_penalty: float = 0.05
    # 刷新历史全局最优 DAG 时的终端协作奖励加成
    new_best_bonus: float = 0.25
    # 折扣因子 gamma（势能差分塑形下接近 1 可保持策略最优性不变）
    gamma: float = 0.99
    # 判定存在有向环的数值阈值 tau（与 RL-BIC 保持一致：1e-5）
    cyc_threshold: float = 1e-5

    # ========================== 3. 精英图库与整流探索（借鉴 MARLFS） ==========================
    # 精英无环图档案库容量 Top-K
    elite_archive_size: int = 20
    # 精英热启动最大概率 rho_max（随训练进度从 0 线性上升至 rho_max）
    elite_init_prob_max: float = 0.45
    # 从精英图出发时随机扰动（翻转）的边数范围 [min_perturb, max_perturb]
    elite_perturb_min: int = 1
    elite_perturb_max: int = 2
    # 精英图库 Boltzmann 采样温度（越小越偏向得分最高的精英图）
    elite_sample_temp: float = 0.25
    # 方案②：基于精英拓扑序的宏观节点重排 + 剪枝去阻塞温启动（纯 RL 驱动、无外部求解器、默认关闭以保持向后兼容）
    use_ordering_elite: bool = False
    # 从精英库热启动时，采用拓扑序宏观重排扰动的概率（其余仍使用单边扰动）
    ordering_swap_prob: float = 0.6
    # 是否对精英最优图做周期性剪枝并加入稀疏温启动池（消除冗余边对单步 Reverse 的成环阻塞）
    ordering_prune_warmstart: bool = True
    # 高质量轨迹整流经验池容量（按单智能体转移条数计）
    rectified_buffer_size: int = 8000
    # 高质量样本筛选比例 Top-p（对应 KDD 2019 MARLFS Section 4.8 最优值 p = 0.20）
    rectified_top_p: float = 0.20
    # 整流蒸馏辅助策略损失权重 alpha_elite
    rectified_loss_coef: float = 0.15
    # 是否启用潜空间 GMM 整流密度加权（借鉴 MARLFS Algorithm 1）
    use_gmm_rectification: bool = True
    # 在 GMM 刷新间隔轮次内是否持续复用上一轮拟合的 GMM 密度（默认 False 保持向后兼容）
    gmm_persist_weights: bool = False
    # GMM 分量个数 K
    gmm_components: int = 3
    # 每次 MAPPO 更新抽取的整流辅助批次大小
    rectified_batch_size: int = 128

    # ========================== 4. 神经网络架构 ==========================
    # 静态数据编码器输出维度 d_e
    data_embed_dim: int = 48
    # 静态数据编码器 Transformer 采样序列长度与层数
    data_sample_dim: int = 64
    data_transformer_layers: int = 2
    data_transformer_heads: int = 4
    # 双向动态图 GCN 隐藏维度 d_h 与层数（use_gcn=False 时退化为逐节点残差 MLP 用于架构消融）
    gcn_hidden_dim: int = 64
    gcn_num_layers: int = 2
    use_gcn: bool = True
    # 当 use_gcn=False 时是否实例化等参数量逐节点两层 MLP（精确匹配 BiGCN 参数量，默认 False 保持向后兼容）
    gcn_param_matched_mlp: bool = False
    # 成对动作打分 MLP 隐藏维度
    actor_hidden_dim: int = 64
    # 中心化 Critic MLP 隐藏维度
    critic_hidden_dim: int = 128

    # ========================== 5. MAPPO 训练与罚项调度 ==========================
    # 总 MAPPO 更新轮次（每轮采样 num_envs * episode_steps 张图）
    num_updates: int = 300
    # 每轮 Rollout 上的 PPO 内部更新轮数 K_ppo
    ppo_epochs: int = 4
    # PPO mini-batch 大小（按环境步 B*T 切片）
    ppo_minibatch_size: int = 64
    # PPO 剪切阈值 epsilon
    clip_eps: float = 0.2
    # GAE 优势估计参数 lambda_GAE
    gae_lambda: float = 0.95
    # 价值损失权重
    value_loss_coef: float = 0.5
    # 熵正则起始与终止系数（线性退火：前期充分探索，后期精细收敛）
    entropy_coef_start: float = 0.03
    entropy_coef_end: float = 0.005
    # 学习率与梯度裁剪上限
    lr: float = 3e-4
    max_grad_norm: float = 0.5

    # 自适应双拉格朗日无环罚项调度（对齐 ICLR 2020 Algorithm 1）
    # 每隔 lambda_update_interval 轮更新一次 lambda1, lambda2
    lambda_update_interval: int = 25
    lambda1_init: float = 0.0
    lambda1_add: float = 1.0
    lambda1_upper_init: float = 5.0
    # 若 lambda2_init 为 None，则按原论文自动设为 10^{-ceil(d/3)}
    lambda2_init: Optional[float] = None
    lambda2_mul: float = 10.0
    lambda2_upper: float = 0.01

    # ========================== 6. 运行控制 ==========================
    seed: int = 42
    device_type: str = 'auto'  # 'auto' | 'cuda' | 'cpu'
    log_interval: int = 20
    show_progress: bool = True
    verbose: bool = False

    def to_dict(self):
        return asdict(self)
