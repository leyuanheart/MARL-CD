# RL-BIC / RL-BIC2（独立 PyTorch 提取版）

本文件夹提取并整理自 `trustworthyAI-master` 中与论文 **Causal Discovery with Reinforcement Learning (ICLR 2020, Zhu et al.)** 相关的 PyTorch 实现及数据生成代码，去除对 `gcastle` 框架的外部依赖，可直接在当前 Python 3.12/3.13 + PyTorch CUDA 环境中独立运行。

## 代码提取来源

| 本目录文件 | 对应原仓库路径 | 说明 |
| :--- | :--- | :--- |
| `rl_bic.py` | `gcastle/castle/algorithms/gradient/rl/torch/rl.py` | 主训练流程与自适应拉格朗日罚项更新（Algorithm 1） |
| `models/encoder/encoder.py` | `gcastle/.../rl/torch/models/encoder/encoder.py` | Transformer / GAT 编码器 |
| `models/decoder/decoder.py` | `gcastle/.../rl/torch/models/decoder/decoder.py` | SingleLayer / Bilinear / NTN / Transformer 解码器 |
| `models/critic.py` | `gcastle/.../rl/torch/models/critic.py` | 两层前馈 ReLU Critic 网络 |
| `models/actor_graph.py` | `gcastle/.../rl/torch/models/actor_graph.py` | Actor-Critic 策略梯度与基线优化 |
| `rewards/reward_bic.py` | `gcastle/.../rl/torch/rewards/Reward_BIC.py` | BIC / BIC_different_var 评分、无环性惩罚与双层缓存 |
| `helpers/analyze_utils.py` | `research/Causal Discovery with RL/src/helpers/analyze_utils.py` & `gcastle` | 线性/二次回归剪枝与 SHD/FDR/TPR/FPR 评估指标 |
| `helpers/lambda_utils.py` | `gcastle/.../rl/torch/helpers/lambda_utils.py` | BIC 上下界估计 $S_L, S_U$ |
| `data_loader/dataset_read_data.py` | `gcastle/.../rl/torch/data_loader/dataset_read_data.py` | 观测样本批采样器 |
| `datasets/synthetic_datasets.py` | `datasets/synthetic_datasets.py` | Section 6.1/6.2 合成数据集生成（线性高斯、LiNGAM、二次模型） |

## 提取过程中修复的原 gCastle PyTorch 移植 Bug

1. **Critic 每轮重复随机初始化**：原 `actor_graph.py` 的 `build_critic()` 每次前向传播都会重新实例化 `self.critic = Critic(...)`，导致 Critic 从未进入优化器更新；已修复为仅初始化一次并由独立优化器持续更新。
2. **多头注意力 Softmax 维度错误**：原 `encoder.py` 与 `decoder.py` 中 `torch.softmax(outputs, dim=0)` 沿 batch 维度归一化；已修复为 `dim=-1`（沿 Key 节点维归一化）。
3. **编码器子层未注册**：原 `TransformerEncoder` 将多头注意力与前馈网络存放在普通 Python `list` 中，参数未纳入 `encoder.parameters()`；已修复为 `nn.ModuleList`。
4. **维度硬编码与高维溢出**：修复了 `BatchNorm1d` 与 `Critic` 误用 `input_dimension` 替代 `hidden_dim` 的问题（确保支持 30 节点实验的 `input_dimension=128, hidden_dim=64`），并使用 Python 任意精度整数位图编码消除高维溢出。
5. **其他小问题**：修复 `if self.dag:` 在 NumPy 数组上报错、`self.l1_grapha_reg` 拼写错误以及 `scikit-learn >= 1.2` 中 `get_feature_names_out()` 兼容性问题。

## 快速运行示例

```bash
# 12 节点线性高斯（RL-BIC2, 等方差假设）
python run_rl_bic.py --d 12 --noise_type gaussian --score_type BIC --nb_epoch 5000

# 12 节点不等方差线性高斯（RL-BIC, BIC_different_var）
python run_rl_bic.py --d 12 --noise_type gaussian --unequal_var --score_type BIC_different_var --nb_epoch 5000
```
