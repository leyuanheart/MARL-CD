# -*- coding: utf-8 -*-
"""
MARL-CD 神经网络架构模块（融合静态数据编码 + 双向动态图 GCN + CTDE Actor-Critic）。

四大子模块：
1. StaticDataEncoder：
   融合 KDD 2019 MARLFS 的变量描述性统计特征（node_stats）与 ICLR 2020 RL-BIC 的
   Transformer 自注意力观测样本编码器，生成富含统计交互先验的变量静态嵌入 Z_data [d, d_e]。
2. BidirectionalDynamicGCN：
   在当前候选有向图 A_t 上执行双向消息传递（分别沿入边聚合父节点、沿出边聚合子节点），
   同时注入入度/出度、节点局部 BIC 得分与节点环负载 h_i(A_t)，输出动态节点嵌入 H_t [B, d, d_h]
   与全局图上下文 g_t [B, 2 * d_h]。
3. SharedNodeActor（去中心化执行）：
   参数共享的成对注意力打分头，融合目标智能体嵌入 h_i、候选父节点嵌入 h_j、交互乘积 h_i * h_j、
   全局上下文 g_t 以及 8 维成对关系特征（当前边、反向边、精确成环预警 R_t[i,j]、NO-OP 标记、
   相关系数、绝对相关系数、偏相关系数、对数方差差），输出 d 维动作分布 pi_theta(a_i | o_i)。
4. CentralizedCritic（中心化训练，CTDE）：
   结合全局图上下文 g_t、节点动态嵌入 h_i、回合进度 t/T 及当前拉格朗日罚项 (lambda1, lambda2)，
   估计各智能体的状态价值 V_phi(s_t, i)，用于 GAE 优势计算。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from .config import MARLCDConfig


class StaticDataEncoder(nn.Module):
    """
    静态观测数据编码器：
    输入：
      - x_view     : [d, data_sample_dim] 标准化观测数据子采样视图（每轮固定以保证 PPO 比率严格一致）
      - node_stats : [d, 10] 变量级描述性统计特征（对数方差、偏度、峰度、分位距、相关/偏相关统计等）
    输出：
      - z_data     : [d, data_embed_dim] 变量静态表征
    """

    def __init__(
        self,
        sample_dim: int,
        node_stat_dim: int,
        embed_dim: int,
        num_layers: int = 2,
        num_heads: int = 4,
    ):
        super().__init__()
        self.sample_proj = nn.Linear(sample_dim, embed_dim)
        self.stat_proj = nn.Sequential(
            nn.Linear(node_stat_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.fuse_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        # 轻量化 Transformer Encoder 捕获多变量高阶统计依赖（继承自 ICLR 2020 编码器思路）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=0.0,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(self, x_view: torch.Tensor, node_stats: torch.Tensor) -> torch.Tensor:
        # x_view: [d, sample_dim], node_stats: [d, 10]
        h_samp = self.sample_proj(x_view)        # [d, d_e]
        h_stat = self.stat_proj(node_stats)      # [d, d_e]
        h = self.fuse_proj(torch.cat([h_samp, h_stat], dim=-1))  # [d, d_e]
        # 增加 batch=1 维度通过 Transformer 自注意力交互
        h = self.transformer(h.unsqueeze(0)).squeeze(0)          # [d, d_e]
        return self.out_norm(h)


class BidirectionalGCNLayer(nn.Module):
    """
    单层双向有向图卷积层：
        H' = LayerNorm(H + GELU(W_self H + A_in_norm H W_in + A_out_norm H W_out))
    - A_in_norm 沿入边聚合父节点信息（了解“我当前有哪些父节点”）
    - A_out_norm 沿出边聚合子节点信息（了解“我当前正在解释哪些子节点”）
    """

    def __init__(self, hidden_dim: int, use_gcn: bool = True, param_matched_mlp: bool = False):
        super().__init__()
        self.use_gcn = bool(use_gcn)
        self.param_matched_mlp = bool(param_matched_mlp) and (not self.use_gcn)
        self.w_self = nn.Linear(hidden_dim, hidden_dim)
        if self.use_gcn or self.param_matched_mlp:
            self.w_in = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.w_out = nn.Linear(hidden_dim, hidden_dim, bias=False)
        else:
            self.w_in = None
            self.w_out = None
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        h: torch.Tensor,
        a_in_norm: torch.Tensor,
        a_out_norm: torch.Tensor,
    ) -> torch.Tensor:
        # h: [B, d, dh], a_in_norm / a_out_norm: [B, d, d]
        msg = self.w_self(h)
        if self.use_gcn:
            msg = msg + torch.bmm(a_in_norm, self.w_in(h)) + torch.bmm(a_out_norm, self.w_out(h))
        elif self.param_matched_mlp:
            msg = msg + self.w_out(F.gelu(self.w_in(h)))
        out = self.norm(h + F.gelu(msg))
        return out


class BidirectionalDynamicGCN(nn.Module):
    """
    双向动态图状态编码器（融合 MARLFS 动态 GCN 思想与因果图有向拓扑特性）。
    """

    def __init__(
        self,
        node_in_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        use_gcn: bool = True,
        param_matched_mlp: bool = False,
    ):
        super().__init__()
        self.use_gcn = bool(use_gcn)
        self.param_matched_mlp = bool(param_matched_mlp) and (not self.use_gcn)
        self.input_proj = nn.Sequential(
            nn.Linear(node_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.layers = nn.ModuleList([
            BidirectionalGCNLayer(
                hidden_dim,
                use_gcn=self.use_gcn,
                param_matched_mlp=self.param_matched_mlp,
            ) for _ in range(num_layers)
        ])

    def forward(self, node_feats: torch.Tensor, adj: torch.Tensor):
        """
        Parameters
        ----------
        node_feats : [B, d, node_in_dim]
        adj        : [B, d, d]，标准约定 adj[b, j, i] = 1 表示 j -> i

        Returns
        -------
        h : [B, d, hidden_dim] 动态节点表征
        g : [B, 2 * hidden_dim] 全局图上下文（均值池化 || 最大池化）
        """
        # A_in[b, i, j] = 1 表示 j -> i（行 i 为节点 i 的父节点）
        a_in = adj.transpose(1, 2)
        in_deg = a_in.sum(dim=-1, keepdim=True).clamp(min=1.0)
        a_in_norm = a_in / in_deg

        # A_out[b, i, k] = 1 表示 i -> k（行 i 为节点 i 的子节点）
        a_out = adj
        out_deg = a_out.sum(dim=-1, keepdim=True).clamp(min=1.0)
        a_out_norm = a_out / out_deg

        h = self.input_proj(node_feats)
        for layer in self.layers:
            h = layer(h, a_in_norm, a_out_norm)

        g_mean = torch.mean(h, dim=1)
        g_max = torch.max(h, dim=1).values
        g = torch.cat([g_mean, g_max], dim=-1)  # [B, 2 * hidden_dim]
        return h, g


class MARLCDPolicyValueNet(nn.Module):
    """
    MARL-CD 完整 CTDE 多智能体策略-价值网络：
    统一封装 StaticDataEncoder、BidirectionalDynamicGCN、SharedNodeActor 与 CentralizedCritic。
    """

    def __init__(
        self,
        d: int,
        node_stat_dim: int,
        pair_stat_dim: int,
        config: MARLCDConfig,
    ):
        super().__init__()
        self.d = d
        self.cfg = config

        de = config.data_embed_dim
        dh = config.gcn_hidden_dim
        da = config.actor_hidden_dim
        dc = config.critic_hidden_dim

        # 1. 静态数据编码器
        self.data_encoder = StaticDataEncoder(
            sample_dim=config.data_sample_dim,
            node_stat_dim=node_stat_dim,
            embed_dim=de,
            num_layers=config.data_transformer_layers,
            num_heads=config.data_transformer_heads,
        )

        # 2. 双向动态图编码器（节点输入 = 静态嵌入 d_e + 5 维动态结构与评分特征）
        # 5 维动态特征：[入度比, 出度比, 局部归一化得分, log(1+h_i), 是否涉环]
        self.dynamic_gcn = BidirectionalDynamicGCN(
            node_in_dim=de + 5,
            hidden_dim=dh,
            num_layers=config.gcn_num_layers,
            use_gcn=config.use_gcn,
            param_matched_mlp=config.gcn_param_matched_mlp,
        )

        # 3. 参数共享的成对动作打分 Actor
        # 边级关系特征维度 = 4 个动态结构特征 (A[j,i], A[i,j], R[i,j], I(j==i)) + pair_stat_dim (4) = 8
        edge_feat_dim = 4 + pair_stat_dim
        self.actor_proj_target = nn.Linear(dh, da)
        self.actor_proj_source = nn.Linear(dh, da)
        self.actor_proj_global = nn.Linear(dh * 2, da)
        self.actor_proj_edge = nn.Sequential(
            nn.Linear(edge_feat_dim, da),
            nn.LayerNorm(da),
            nn.GELU(),
            nn.Linear(da, da),
        )
        self.actor_head = nn.Sequential(
            nn.LayerNorm(da),
            nn.GELU(),
            nn.Linear(da, da // 2),
            nn.GELU(),
            nn.Linear(da // 2, 1),
        )

        # 4. 中心化 Critic（CTDE）：输入 [h_i (dh), g_t (2*dh), step_frac (1), lambda1_norm (1), lambda2_log (1)]
        critic_in_dim = dh + 2 * dh + 3
        self.critic_net = nn.Sequential(
            nn.Linear(critic_in_dim, dc),
            nn.LayerNorm(dc),
            nn.GELU(),
            nn.Linear(dc, dc),
            nn.GELU(),
            nn.Linear(dc, 1),
        )

        # 预注册单位阵缓冲区用于 NO-OP 动作标记
        self.register_buffer('eye_d', torch.eye(d, dtype=torch.float32))

    def encode_static_data(self, x_view: torch.Tensor, node_stats: torch.Tensor) -> torch.Tensor:
        """编码静态观测数据视图，输出 [d, d_e]。"""
        return self.data_encoder(x_view, node_stats)

    def _build_dynamic_embeddings(
        self,
        z_data: torch.Tensor,
        adj: torch.Tensor,
        local_scores: torch.Tensor,
        h_nodes: torch.Tensor,
    ):
        """
        拼接静态变量嵌入与动态图特征，经由双向动态 GCN 得到动态节点嵌入 H_t 与全局上下文 g_t。
        """
        B, d, _ = adj.shape
        denom = float(max(d - 1, 1))

        in_deg_ratio = adj.sum(dim=1) / denom                           # [B, d]
        out_deg_ratio = adj.sum(dim=2) / denom                          # [B, d]
        l_sc_clamped = torch.clamp(local_scores, -10.0, 15.0)           # [B, d]
        log_h = torch.log1p(torch.clamp(h_nodes, min=0.0))              # [B, d]
        in_cyc = (h_nodes > self.cfg.cyc_threshold).float()             # [B, d]

        dyn_feats = torch.stack(
            [in_deg_ratio, out_deg_ratio, l_sc_clamped, log_h, in_cyc], dim=-1
        )  # [B, d, 5]

        z_expand = z_data.unsqueeze(0).expand(B, -1, -1)                # [B, d, d_e]
        node_in = torch.cat([z_expand, dyn_feats], dim=-1)              # [B, d, d_e + 5]
        return self.dynamic_gcn(node_in, adj)

    def _compute_action_logits(
        self,
        h: torch.Tensor,
        g: torch.Tensor,
        adj: torch.Tensor,
        reach: torch.Tensor,
        pair_stats: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算全部 B 个环境、d 个智能体对 d 个候选动作的未归一化对数概率 logits [B, d, d]。
        logits[b, i, j] 表示智能体 i 选择动作 j（j==i 为 NO-OP，j!=i 为翻转边 j -> i）的打分。
        """
        B, d, _ = adj.shape

        # 构造 8 维成对关系特征 E[b, i, j]
        edge_ji = adj.transpose(1, 2)                                   # [B, d, d]：边 j -> i 是否存在
        edge_ij = adj                                                   # [B, d, d]：反向边 i -> j 是否存在
        # 成环预警：仅当边 j -> i 尚不存在且存在路径 i -> ... -> j 时，添加 j -> i 会立即成环
        cyc_risk = reach * (1.0 - edge_ji)                              # [B, d, d]
        noop_flag = self.eye_d.unsqueeze(0).expand(B, -1, -1)           # [B, d, d]
        pair_st = pair_stats.unsqueeze(0).expand(B, -1, -1, -1)         # [B, d, d, 4]

        edge_feats = torch.cat([
            edge_ji.unsqueeze(-1),
            edge_ij.unsqueeze(-1),
            cyc_risk.unsqueeze(-1),
            noop_flag.unsqueeze(-1),
            pair_st,
        ], dim=-1)  # [B, d, d, 8]

        # 因式分解成对打分（低显存高效率，兼顾加性与乘性交互）
        q = self.actor_proj_target(h)                                   # [B, d, da]
        k = self.actor_proj_source(h)                                   # [B, d, da]
        g_proj = self.actor_proj_global(g)                              # [B, da]
        e_proj = self.actor_proj_edge(edge_feats)                       # [B, d, d, da]

        pair_repr = (
            q.unsqueeze(2)
            + k.unsqueeze(1)
            + q.unsqueeze(2) * k.unsqueeze(1)
            + g_proj[:, None, None, :]
            + e_proj
        )  # [B, d, d, da]
        logits = self.actor_head(pair_repr).squeeze(-1)                 # [B, d, d]
        return logits

    def _compute_values(
        self,
        h: torch.Tensor,
        g: torch.Tensor,
        step_frac: torch.Tensor,
        lambda1_norm: float,
        lambda2_log: float,
    ) -> torch.Tensor:
        """
        中心化 Critic 前向传播：输出每个环境、每个智能体的状态价值估计 V_phi(s_t, i) [B, d]。
        """
        B, d, _ = h.shape
        g_expand = g.unsqueeze(1).expand(-1, d, -1)                     # [B, d, 2*dh]
        sf_expand = step_frac.view(B, 1, 1).expand(-1, d, 1)            # [B, d, 1]
        lam_tensor = torch.tensor(
            [lambda1_norm, lambda2_log], dtype=h.dtype, device=h.device
        ).view(1, 1, 2).expand(B, d, 2)

        critic_in = torch.cat([h, g_expand, sf_expand, lam_tensor], dim=-1)
        values = self.critic_net(critic_in).squeeze(-1)                 # [B, d]
        return values

    def forward_act(
        self,
        x_view: torch.Tensor,
        node_stats: torch.Tensor,
        pair_stats: torch.Tensor,
        adj: torch.Tensor,
        local_scores: torch.Tensor,
        h_nodes: torch.Tensor,
        reach: torch.Tensor,
        step_frac: torch.Tensor,
        lambda1_norm: float,
        lambda2_log: float,
        action_mask: torch.Tensor = None,
        deterministic: bool = False,
        z_data: torch.Tensor = None,
    ):
        """
        Rollout 阶段前向推理：返回采样动作、对数概率、熵与 Critic 状态价值。
        若已预先编码静态嵌入 z_data，可直接复用以避免 Rollout 内重复计算 Transformer。
        """
        if z_data is None:
            z_data = self.encode_static_data(x_view, node_stats)
        h, g = self._build_dynamic_embeddings(z_data, adj, local_scores, h_nodes)
        logits = self._compute_action_logits(h, g, adj, reach, pair_stats)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, -1e9)
        dist = Categorical(logits=logits)

        if deterministic:
            actions = torch.argmax(logits, dim=-1)
        else:
            actions = dist.sample()

        log_probs = dist.log_prob(actions)                              # [B, d]
        entropy = dist.entropy()                                        # [B, d]
        values = self._compute_values(h, g, step_frac, lambda1_norm, lambda2_log)
        return actions, log_probs, entropy, values

    def evaluate_actions(
        self,
        x_view: torch.Tensor,
        node_stats: torch.Tensor,
        pair_stats: torch.Tensor,
        adj: torch.Tensor,
        local_scores: torch.Tensor,
        h_nodes: torch.Tensor,
        reach: torch.Tensor,
        step_frac: torch.Tensor,
        actions: torch.Tensor,
        lambda1_norm: float,
        lambda2_log: float,
        action_mask: torch.Tensor = None,
    ):
        """
        MAPPO 更新阶段前向评估：对已有轨迹批量重新计算 log_probs、entropy 与 values。
        """
        z_data = self.encode_static_data(x_view, node_stats)
        h, g = self._build_dynamic_embeddings(z_data, adj, local_scores, h_nodes)
        logits = self._compute_action_logits(h, g, adj, reach, pair_stats)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, -1e9)
        dist = Categorical(logits=logits)

        log_probs = dist.log_prob(actions)                              # [B, d]
        entropy = dist.entropy()                                        # [B, d]
        values = self._compute_values(h, g, step_frac, lambda1_norm, lambda2_log)
        return log_probs, entropy, values

    def evaluate_rectified_batch(
        self,
        x_view: torch.Tensor,
        node_stats: torch.Tensor,
        pair_stats: torch.Tensor,
        adj: torch.Tensor,
        local_scores: torch.Tensor,
        h_nodes: torch.Tensor,
        reach: torch.Tensor,
        agent_indices: torch.Tensor,
        actions: torch.Tensor,
        action_masks: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        针对高质量整流经验池（RectifiedExperienceBuffer）抽取的单智能体样本，
        计算当前策略下对应智能体 agent_indices 执行高质量动作 actions 的对数似然 log pi_theta(a_i | o_i)。
        """
        z_data = self.encode_static_data(x_view, node_stats)
        h, g = self._build_dynamic_embeddings(z_data, adj, local_scores, h_nodes)
        logits = self._compute_action_logits(h, g, adj, reach, pair_stats)  # [N, d, d]

        batch_idx = torch.arange(logits.shape[0], device=logits.device)
        selected_logits = logits[batch_idx, agent_indices, :]               # [N, d]
        if action_masks is not None:
            selected_logits = selected_logits.masked_fill(~action_masks, -1e9)
        log_probs_all = F.log_softmax(selected_logits, dim=-1)
        chosen_log_probs = log_probs_all[batch_idx, actions]                # [N]
        return chosen_log_probs
