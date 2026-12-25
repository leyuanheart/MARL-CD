# -*- coding: utf-8 -*-
"""
MARL-CD 核心训练算法模块（MAPPO + 精英图库热启动 + GMM 整流蒸馏 + 自适应双拉格朗日罚项）。

对应方案文档《MARL_CD_Proposal.md》第 5 节与 Algorithm 1。
对外提供简洁统一的 MARLCD 接口：
    model = MARLCD(config)
    est_dag = model.learn(X, dag=B_true)
"""

import time
import logging
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from .config import MARLCDConfig
from .scoring import NodeDecomposedBICScorer
from .elite_buffer import EliteDAGArchive, RectifiedExperienceBuffer
from .env import VectorizedCausalEnv
from .networks import MARLCDPolicyValueNet
from .utils import (
    set_seed,
    resolve_device,
    prune_dag_by_linear_coef,
    prune_dag_by_quadratic_coef,
    prune_dag_by_greedy_gpr,
    count_accuracy,
    compute_observational_priors,
)


class MARLCD:
    """
    基于节点级多智能体强化学习的因果发现器（MARL-CD）。

    核心特性：
    - d 个节点级智能体协作搜索有向无环图（标准约定：A[j, i] = 1 表示 j -> i）；
    - 节点级局部 BIC + 精确节点环责任分解 h_i(A) = (e^A)_{ii} - 1 + 势能差分奖励塑形；
    - 双向动态图 GCN + 静态统计/Transformer 编码 + CTDE 范式 MAPPO 优化；
    - 借鉴 KDD 2019 MARLFS 的精英 DAG 档案库热启动与 Top-p / GMM 整流经验蒸馏；
    - 输出全搜索历史中 BIC 最优的精确 DAG，并执行标准线性回归系数阈值剪枝（th = 0.3）。
    """

    def __init__(self, config: MARLCDConfig = None, **kwargs):
        if config is None:
            config = MARLCDConfig(**kwargs)
        elif kwargs:
            # 允许在传入 config 的同时通过关键字覆盖部分参数
            cfg_dict = config.to_dict()
            cfg_dict.update(kwargs)
            config = MARLCDConfig(**cfg_dict)

        self.cfg = config
        self.device = resolve_device(config.device_type)

        # 训练结果属性
        self.causal_matrix = None       # 剪枝后的最终估计 DAG (d, d)
        self.raw_causal_matrix = None   # 剪枝前的最优原始 DAG (d, d)
        self.history = []               # 训练全过程收敛曲线记录
        self.elapsed_time = 0.0
        self.num_unique_graphs_ = 0
        self.num_unique_rss_ = 0
        self.best_score_ = float('inf')
        self.best_raw_bic_ = float('inf')
        self.best_cyc_ = 0.0

    def _prune_dag(self, adj: np.ndarray, X_work: np.ndarray) -> np.ndarray:
        """按回归器类型执行与 ICLR 2020 原论文严格一致的后处理剪枝。"""
        if self.cfg.reg_type == 'LR':
            return prune_dag_by_linear_coef(adj, X_work, threshold=self.cfg.prune_threshold)
        elif self.cfg.reg_type == 'QR':
            return prune_dag_by_quadratic_coef(adj, X_work, threshold=self.cfg.prune_threshold)
        elif self.cfg.reg_type == 'GPR':
            return prune_dag_by_greedy_gpr(adj, X_work, device=self.device)
        return (adj > 0.5).astype(np.int32)

    def _sample_data_view(self, X_std: np.ndarray, rng: np.random.RandomState) -> torch.Tensor:
        """
        从标准化观测数据中随机抽取 data_sample_dim 行并转置为 [d, data_sample_dim]，
        在单轮 MAPPO Rollout 与全部 PPO epoch 内保持不变，确保策略比率精确无偏。
        """
        m = X_std.shape[0]
        idx = rng.randint(0, m, size=self.cfg.data_sample_dim)
        x_view = X_std[idx].T.astype(np.float32)  # [d, data_sample_dim]
        return torch.from_numpy(x_view).to(self.device)

    @staticmethod
    def _compute_gae(
        rewards: np.ndarray,
        values: np.ndarray,
        last_values: np.ndarray,
        gamma: float,
        gae_lambda: float,
    ):
        """
        向量化计算多智能体广义优势估计（GAE）与目标回报。

        Parameters
        ----------
        rewards     : [T, B, d]
        values      : [T, B, d]
        last_values : [B, d] 回合末步状态价值 V(s_T)（用于有限时域截断 bootstrap）

        Returns
        -------
        advantages : [T, B, d]
        returns    : [T, B, d]
        """
        T, B, d = rewards.shape
        advantages = np.zeros((T, B, d), dtype=np.float32)
        gae = np.zeros((B, d), dtype=np.float32)

        for t in reversed(range(T)):
            next_val = last_values if t == T - 1 else values[t + 1]
            delta = rewards[t] + gamma * next_val - values[t]
            gae = delta + gamma * gae_lambda * gae
            advantages[t] = gae

        returns = advantages + values
        return advantages, returns

    def learn(self, data: np.ndarray, dag: np.ndarray = None) -> np.ndarray:
        """
        在观测数据 data 上执行 MARL-CD 因果发现。

        Parameters
        ----------
        data : np.ndarray, shape=(m, d)
            观测数据矩阵。
        dag : np.ndarray or None, shape=(d, d)
            可选真实 DAG（仅用于训练日志监控，绝不参与任何训练决策或特征构造）。

        Returns
        -------
        causal_matrix : np.ndarray, shape=(d, d), dtype=int32
            剪枝后的估计因果邻接矩阵（标准约定：causal_matrix[j, i] = 1 表示 j -> i）。
        """
        cfg = self.cfg
        set_seed(cfg.seed)
        rng = np.random.RandomState(cfg.seed)
        logger = logging.getLogger(__name__)

        start_time = time.time()
        self.history = []

        X_raw = np.asarray(data, dtype=np.float64)
        if cfg.normalize:
            X_work = StandardScaler().fit_transform(X_raw)
        else:
            X_work = X_raw.copy()

        m, d = X_work.shape
        # 为静态 Transformer 编码准备零均值单位方差视图（仅用于网络数值稳定，不影响 BIC 计算）
        X_std_view = StandardScaler().fit_transform(X_work).astype(np.float32)

        # 1. 仅基于观测数据计算静态统计先验（完全不触碰 dag）
        priors = compute_observational_priors(X_work)
        node_stats_t = torch.from_numpy(priors['node_stats']).to(self.device)   # [d, 10]
        pair_stats_t = torch.from_numpy(priors['pair_stats']).to(self.device)   # [d, d, 4]

        # 2. 初始化评分器、精英 DAG 库、整流经验池与并行环境
        scorer = NodeDecomposedBICScorer(
            X=X_work,
            score_type=cfg.score_type,
            reg_type=cfg.reg_type,
            score_scale=cfg.score_scale,
            cyc_threshold=cfg.cyc_threshold,
            device=self.device,
        )
        elite_archive = EliteDAGArchive(
            max_size=cfg.elite_archive_size,
            temperature=cfg.elite_sample_temp,
        )
        rectified_buffer = RectifiedExperienceBuffer(
            max_size=cfg.rectified_buffer_size,
            top_p=cfg.rectified_top_p,
            use_gmm=cfg.use_gmm_rectification,
            gmm_components=cfg.gmm_components,
            persist_gmm=cfg.gmm_persist_weights,
        )
        env = VectorizedCausalEnv(
            scorer=scorer,
            elite_archive=elite_archive,
            config=cfg,
            rng=rng,
        )

        # 3. 初始化 CTDE 策略-价值网络与 Adam 优化器
        net = MARLCDPolicyValueNet(
            d=d,
            node_stat_dim=priors['node_stats'].shape[1],
            pair_stat_dim=priors['pair_stats'].shape[2],
            config=cfg,
        ).to(self.device)
        optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr, eps=1e-5)

        # 4. 自适应双拉格朗日无环罚项参数（对齐 ICLR 2020 Algorithm 1）
        lambda1 = float(cfg.lambda1_init)
        lambda1_upper = float(cfg.lambda1_upper_init)
        lambda2 = (
            float(cfg.lambda2_init)
            if cfg.lambda2_init is not None
            else float(1.0 / (10.0 ** np.ceil(d / 3.0)))
        )
        env.set_lambdas(lambda1, lambda2)

        B = cfg.num_envs
        T = cfg.episode_steps

        iterator = range(1, cfg.num_updates + 1)
        if cfg.show_progress:
            iterator = tqdm(iterator, desc=f'MARL-CD ({cfg.score_type})')

        last_pruned_best_key = None

        for update_idx in iterator:
            progress = float(update_idx - 1) / max(cfg.num_updates - 1, 1)

            # 线性调度：熵系数退火 + 精英热启动概率渐增
            ent_coef = cfg.entropy_coef_start + progress * (cfg.entropy_coef_end - cfg.entropy_coef_start)
            elite_init_prob = progress * cfg.elite_init_prob_max

            # 若启用拓扑序宏观重排精英温启动：每当历史最优 DAG 更新时，将其剪枝稀疏版同步登记到稀疏温启动池
            if cfg.use_ordering_elite and cfg.ordering_prune_warmstart and len(elite_archive) > 0:
                best_raw_adj, _ = elite_archive.best()
                if best_raw_adj is not None:
                    best_key = best_raw_adj.astype(np.int8).tobytes()
                    if best_key != last_pruned_best_key:
                        last_pruned_best_key = best_key
                        pruned_seed = self._prune_dag(best_raw_adj, X_work)
                        p_eval = scorer.evaluate_batch(pruned_seed[None, :, :], known_dag=True)
                        elite_archive.add_sparse(
                            pruned_seed,
                            float(p_eval['global_score'][0]),
                            local_scores=p_eval['local_scores'][0],
                        )
                        # 若剪枝后的图在当前 BIC 指标下本身得分更优，也同步纳入主精英库
                        elite_archive.add(
                            pruned_seed,
                            float(p_eval['global_score'][0]),
                            local_scores=p_eval['local_scores'][0],
                        )

            # 归一化罚项条件向量（送入中心化 Critic）
            lam1_norm = lambda1 / max(cfg.score_scale, 1e-6)
            lam2_log = float(np.log10(lambda2 + 1e-8)) / 6.0

            # 本轮固定一个观测采样视图供 Rollout 与 PPO 多轮更新共享
            x_view_t = self._sample_data_view(X_std_view, rng)

            # ==================== 阶段 A：并行多智能体 Rollout ====================
            obs_adjs = np.empty((T, B, d, d), dtype=np.float32)
            obs_local_sc = np.empty((T, B, d), dtype=np.float32)
            obs_h_nodes = np.empty((T, B, d), dtype=np.float32)
            obs_reaches = np.empty((T, B, d, d), dtype=np.float32)
            obs_masks = np.empty((T, B, d, d), dtype=bool)
            obs_step_frac = np.empty((T, B), dtype=np.float32)

            buf_actions = np.empty((T, B, d), dtype=np.int64)
            buf_log_probs = np.empty((T, B, d), dtype=np.float32)
            buf_values = np.empty((T, B, d), dtype=np.float32)
            buf_rewards = np.empty((T, B, d), dtype=np.float32)
            buf_next_is_dag = np.empty((T, B), dtype=bool)

            obs = env.reset(elite_init_prob=elite_init_prob)
            net.eval()
            with torch.no_grad():
                # 整轮 Rollout 内静态数据视图不变，仅编码一次 z_data 避免重复 Transformer 前向开销
                z_data_rollout = net.encode_static_data(x_view_t, node_stats_t)
                for t in range(T):
                    obs_adjs[t] = obs['adj']
                    obs_local_sc[t] = obs['local_scores']
                    obs_h_nodes[t] = obs['h_nodes']
                    obs_reaches[t] = obs['reach']
                    obs_masks[t] = obs['action_mask']
                    obs_step_frac[t] = obs['step_frac']

                    adj_t = torch.from_numpy(obs['adj']).to(self.device)
                    lsc_t = torch.from_numpy(obs['local_scores']).to(self.device)
                    hn_t = torch.from_numpy(obs['h_nodes']).to(self.device)
                    rch_t = torch.from_numpy(obs['reach']).to(self.device)
                    msk_t = torch.from_numpy(obs['action_mask']).to(self.device) if cfg.enforce_dag else None
                    sf_t = torch.full((B,), obs['step_frac'], dtype=torch.float32, device=self.device)

                    actions_t, logp_t, _, val_t = net.forward_act(
                        x_view=x_view_t,
                        node_stats=node_stats_t,
                        pair_stats=pair_stats_t,
                        adj=adj_t,
                        local_scores=lsc_t,
                        h_nodes=hn_t,
                        reach=rch_t,
                        step_frac=sf_t,
                        lambda1_norm=lam1_norm,
                        lambda2_log=lam2_log,
                        action_mask=msk_t,
                        deterministic=False,
                        z_data=z_data_rollout,
                    )

                    act_np = actions_t.cpu().numpy()
                    logp_np = logp_t.cpu().numpy()
                    buf_actions[t] = act_np
                    buf_log_probs[t] = logp_np
                    buf_values[t] = val_t.cpu().numpy()

                    obs, rew_np, _, step_info = env.step(act_np, action_log_probs=logp_np)
                    buf_rewards[t] = rew_np
                    buf_next_is_dag[t] = step_info['next_is_dag']

                # 计算回合末步状态价值 V(s_T) 用于 GAE 截断引导
                last_adj_t = torch.from_numpy(obs['adj']).to(self.device)
                last_lsc_t = torch.from_numpy(obs['local_scores']).to(self.device)
                last_hn_t = torch.from_numpy(obs['h_nodes']).to(self.device)
                last_rch_t = torch.from_numpy(obs['reach']).to(self.device)
                last_msk_t = torch.from_numpy(obs['action_mask']).to(self.device) if cfg.enforce_dag else None
                last_sf_t = torch.full((B,), obs['step_frac'], dtype=torch.float32, device=self.device)
                _, _, _, last_val_t = net.forward_act(
                    x_view=x_view_t,
                    node_stats=node_stats_t,
                    pair_stats=pair_stats_t,
                    adj=last_adj_t,
                    local_scores=last_lsc_t,
                    h_nodes=last_hn_t,
                    reach=last_rch_t,
                    step_frac=last_sf_t,
                    lambda1_norm=lam1_norm,
                    lambda2_log=lam2_log,
                    action_mask=last_msk_t,
                    deterministic=True,
                    z_data=z_data_rollout,
                )
                last_values_np = last_val_t.cpu().numpy()

            # ==================== 阶段 B：GAE 计算与高质量样本入池 ====================
            adv_np, ret_np = self._compute_gae(
                rewards=buf_rewards,
                values=buf_values,
                last_values=last_values_np,
                gamma=cfg.gamma,
                gae_lambda=cfg.gae_lambda,
            )

            # 展平时间与并行环境维：[T, B, ...] -> [N, ...]（N = T * B）
            N = T * B
            flat_adjs = obs_adjs.reshape(N, d, d)
            flat_lsc = obs_local_sc.reshape(N, d)
            flat_hn = obs_h_nodes.reshape(N, d)
            flat_rch = obs_reaches.reshape(N, d, d)
            flat_masks = obs_masks.reshape(N, d, d)
            flat_sf = obs_step_frac.reshape(N)
            flat_act = buf_actions.reshape(N, d)
            flat_old_logp = buf_log_probs.reshape(N, d)
            flat_adv = adv_np.reshape(N, d)
            flat_ret = ret_np.reshape(N, d)
            flat_rew = buf_rewards.reshape(N, d)
            flat_next_dag = buf_next_is_dag.reshape(N)

            # 全局优势标准化（稳定 MAPPO 策略梯度）
            adv_mean = float(np.mean(flat_adv))
            adv_std = float(np.std(flat_adv)) + 1e-8
            flat_adv_norm = (flat_adv - adv_mean) / adv_std

            # 借鉴 MARLFS：仅将后继为无环图（DAG）且 Top-p 高正收益的转移写入整流经验池
            if cfg.rectified_loss_coef > 0.0:
                rectified_buffer.add_top_transitions(
                    adjs=flat_adjs,
                    local_scores=flat_lsc,
                    h_nodes=flat_hn,
                    reaches=flat_rch,
                    action_masks=flat_masks,
                    actions=flat_act,
                    advantages=flat_adv_norm,
                    step_rewards=flat_rew,
                    next_is_dag=flat_next_dag,
                )

            # 转为 GPU 张量进行多轮 PPO 更新
            t_adjs = torch.from_numpy(flat_adjs).to(self.device)
            t_lsc = torch.from_numpy(flat_lsc).to(self.device)
            t_hn = torch.from_numpy(flat_hn).to(self.device)
            t_rch = torch.from_numpy(flat_rch).to(self.device)
            t_masks = torch.from_numpy(flat_masks).to(self.device) if cfg.enforce_dag else None
            t_sf = torch.from_numpy(flat_sf).to(self.device)
            t_act = torch.from_numpy(flat_act).to(self.device)
            t_old_logp = torch.from_numpy(flat_old_logp).to(self.device)
            t_adv = torch.from_numpy(flat_adv_norm).to(self.device)
            t_ret = torch.from_numpy(flat_ret).to(self.device)

            # ==================== 阶段 C：MAPPO + 精英整流蒸馏更新 ====================
            net.train()
            mb_size = min(cfg.ppo_minibatch_size, N)
            for _ in range(cfg.ppo_epochs):
                perm = rng.permutation(N)
                for start in range(0, N, mb_size):
                    mb_idx = perm[start:start + mb_size]
                    mb_idx_t = torch.from_numpy(mb_idx).long().to(self.device)

                    new_logp, entropy, values = net.evaluate_actions(
                        x_view=x_view_t,
                        node_stats=node_stats_t,
                        pair_stats=pair_stats_t,
                        adj=t_adjs[mb_idx_t],
                        local_scores=t_lsc[mb_idx_t],
                        h_nodes=t_hn[mb_idx_t],
                        reach=t_rch[mb_idx_t],
                        step_frac=t_sf[mb_idx_t],
                        actions=t_act[mb_idx_t],
                        lambda1_norm=lam1_norm,
                        lambda2_log=lam2_log,
                        action_mask=t_masks[mb_idx_t] if t_masks is not None else None,
                    )

                    # MAPPO 剪切代理目标
                    ratio = torch.exp(new_logp - t_old_logp[mb_idx_t])
                    surr1 = ratio * t_adv[mb_idx_t]
                    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * t_adv[mb_idx_t]
                    actor_loss = -torch.mean(torch.min(surr1, surr2))

                    # 中心化 Critic MSE 损失
                    critic_loss = 0.5 * torch.mean((values - t_ret[mb_idx_t]) ** 2)

                    # 熵探索正则
                    entropy_loss = -torch.mean(entropy)

                    total_loss = actor_loss + cfg.value_loss_coef * critic_loss + ent_coef * entropy_loss

                    optimizer.zero_grad()
                    total_loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), max_norm=cfg.max_grad_norm)
                    optimizer.step()

                # 每个 PPO epoch 执行一次高质量样本整流蒸馏（大幅提速且梯度稳定）
                if cfg.rectified_loss_coef > 0.0 and len(rectified_buffer) >= cfg.rectified_batch_size:
                    rb = rectified_buffer.sample_batch(cfg.rectified_batch_size, rng)
                    if rb is not None:
                        rb_masks = torch.from_numpy(rb['action_masks']).to(self.device) if cfg.enforce_dag else None
                        rect_logp = net.evaluate_rectified_batch(
                            x_view=x_view_t,
                            node_stats=node_stats_t,
                            pair_stats=pair_stats_t,
                            adj=torch.from_numpy(rb['adjs']).to(self.device),
                            local_scores=torch.from_numpy(rb['local_scores']).to(self.device),
                            h_nodes=torch.from_numpy(rb['h_nodes']).to(self.device),
                            reach=torch.from_numpy(rb['reaches']).to(self.device),
                            agent_indices=torch.from_numpy(rb['agent_indices']).to(self.device),
                            actions=torch.from_numpy(rb['actions']).to(self.device),
                            action_masks=rb_masks,
                        )
                        w_t = torch.from_numpy(rb['weights']).to(self.device)
                        w_t = w_t / (torch.mean(w_t) + 1e-8)
                        rect_loss = -cfg.rectified_loss_coef * torch.mean(w_t * rect_logp)
                        optimizer.zero_grad()
                        rect_loss.backward()
                        nn.utils.clip_grad_norm_(net.parameters(), max_norm=cfg.max_grad_norm)
                        optimizer.step()

            # ==================== 阶段 D：自适应双拉格朗日罚项更新 ====================
            if (not cfg.enforce_dag) and (update_idx % cfg.lambda_update_interval == 0):
                _, _, score_min, cyc_min = scorer.get_best_penalized_graph(lambda1, lambda2)
                if cyc_min < cfg.cyc_threshold:
                    lambda1_upper = min(lambda1_upper, score_min)
                lambda1 = min(lambda1 + cfg.lambda1_add, lambda1_upper)
                lambda2 = min(lambda2 * cfg.lambda2_mul, cfg.lambda2_upper)
                env.set_lambdas(lambda1, lambda2)

            # ==================== 阶段 E：过程指标记录 ====================
            if (update_idx == 1) or (update_idx % cfg.log_interval == 0) or (update_idx == cfg.num_updates):
                curr_best_dag = scorer.best_dag if scorer.best_dag is not None else scorer.best_any_graph
                curr_best_score = scorer.best_dag_score if scorer.best_dag is not None else scorer.best_any_score
                curr_cyc = 0.0 if scorer.best_dag is not None else float(step_info['mean_cyc'])

                record = {
                    'update': update_idx,
                    'total_steps': update_idx * N,
                    'unique_graphs': len(scorer.d_graph),
                    'rss_cache_size': len(scorer.d_RSS),
                    'elapsed_sec': time.time() - start_time,
                    'best_dag_score': float(curr_best_score),
                    'dag_ratio': float(step_info['dag_ratio']),
                    'elite_size': len(elite_archive),
                    'lambda1': float(lambda1),
                    'lambda2': float(lambda2),
                    'cyc': float(curr_cyc),
                }

                if dag is not None and curr_best_dag is not None:
                    acc_raw = count_accuracy(dag, curr_best_dag)
                    # GPR 贪婪剪枝单次耗时较高，仅在最终步或非 GPR 模式下记录中间剪枝指标
                    if cfg.reg_type != 'GPR' or update_idx == cfg.num_updates:
                        pruned_tmp = self._prune_dag(curr_best_dag, X_work)
                        acc_pruned = count_accuracy(dag, pruned_tmp)
                    else:
                        acc_pruned = acc_raw
                    record.update({
                        'raw_shd': acc_raw['shd'],
                        'raw_fdr': acc_raw['fdr'],
                        'raw_tpr': acc_raw['tpr'],
                        'shd': acc_pruned['shd'],
                        'fdr': acc_pruned['fdr'],
                        'tpr': acc_pruned['tpr'],
                    })
                    if cfg.verbose:
                        logger.info(
                            '[upd %d/%d] unique=%d | best_dag_score=%.4f | dag_ratio=%.2f | '
                            'pruned SHD=%d FDR=%.3f TPR=%.3f | lam1=%.2f lam2=%.4f',
                            update_idx, cfg.num_updates, len(scorer.d_graph),
                            curr_best_score, step_info['dag_ratio'],
                            acc_pruned['shd'], acc_pruned['fdr'], acc_pruned['tpr'],
                            lambda1, lambda2,
                        )
                self.history.append(record)

        # ==================== 最终输出与后处理剪枝 ====================
        if scorer.best_dag is not None:
            best_raw = scorer.best_dag.copy()
            self.best_score_ = float(scorer.best_dag_score)
            self.best_raw_bic_ = float(scorer.best_dag_raw_bic)
            self.best_cyc_ = 0.0
        else:
            best_raw, _, sc, cyc = scorer.get_best_penalized_graph(lambda1, lambda2)
            self.best_score_ = float(sc)
            self.best_raw_bic_ = float('nan')
            self.best_cyc_ = float(cyc)

        self.raw_causal_matrix = best_raw.astype(np.int32)
        self.causal_matrix = self._prune_dag(self.raw_causal_matrix, X_work)
        self.elapsed_time = time.time() - start_time
        self.num_unique_graphs_ = len(scorer.d_graph)
        self.num_unique_rss_ = len(scorer.d_RSS)

        return self.causal_matrix
