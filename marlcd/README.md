# MARL-CD（Multi-Agent Reinforcement Learning for Causal Discovery）

本目录包含基于节点级多智能体强化学习的因果发现框架 **MARL-CD** 的完整 PyTorch 实现（完整项目说明与复现命令见根目录 [README.md](../README.md)）。

## 目录结构

```text
marlcd/
├── __init__.py          # 包导出接口（MARLCD, MARLCDConfig, count_accuracy 等）
├── config.py            # 统一超参数配置类 MARLCDConfig
├── scoring.py           # 基于增广 Gram 矩阵的 O(k^3) BIC/BIC2 评分器 + 节点级环负载精确分解 h_i(A)=(e^A)_{ii}-1
├── env.py               # 向量化多智能体马尔可夫博弈环境（并行迭代图精炼、势能差分与参与度奖励分配）
├── networks.py          # 静态数据编码器（统计+Transformer）+ 双向动态图 GCN + 参数共享 Actor + 中心化 Critic（CTDE）
├── elite_buffer.py      # 精英 DAG 档案库（Boltzmann 热启动微扰）+ Top-p / GMM 高质量轨迹整流经验池
├── mappo.py             # MAPPO 训练器、GAE 优势估计、自适应双拉格朗日罚项调度与线性系数剪枝
├── utils.py             # 观测统计先验、传递可达性成环预警 R_t、线性剪枝与结构评估指标
└── run_marlcd.py        # 命令行运行入口
```

## 快速运行

```bash
# 12 节点等方差线性高斯（BIC / RL-BIC2 评分）
python marlcd/run_marlcd.py --d 12 --noise_type gaussian --score_type BIC --num_updates 250

# 12 节点不等方差线性高斯（BIC_different_var / RL-BIC 评分）
python marlcd/run_marlcd.py --d 12 --noise_type gaussian --unequal_var --score_type BIC_different_var --num_updates 300
```
