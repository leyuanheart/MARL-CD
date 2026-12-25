# -*- coding: utf-8 -*-
"""
Core unit tests for MARL-CD (compatible with both unittest and pytest).

Tests:
1. Strict DAG-manifold invariance under adversarial joint actions (mutual additions,
   3-cycles, simultaneous Phase-1 Delete + Phase-2 Reverse, multi-path blocked Reverse).
2. Reachability (repeated Boolean squaring) and valid action mask exactness vs. NetworkX.
3. Exact score decomposition identity sum_i s_i(A) == S(A) under BIC_different_var
   for LR, QR, and GPR (plus multi-target GPR Cholesky cache exactness).
4. Permutation equivariance of MARLCDPolicyValueNet (actor logits and critic values).
5. Exact parameter parity for param-matched MLP ablation flag (once enabled).
"""

import sys
import unittest
from pathlib import Path

import networkx as nx
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from marlcd.config import MARLCDConfig
from marlcd.elite_buffer import EliteDAGArchive
from marlcd.env import VectorizedCausalEnv
from marlcd.networks import MARLCDPolicyValueNet
from marlcd.scoring import NodeDecomposedBICScorer
from marlcd.utils import (
    compute_batch_reachability,
    compute_batch_valid_action_mask,
    compute_observational_priors,
)


def _adj_to_nx(adj: np.ndarray) -> nx.DiGraph:
    """Convert MARL-CD convention adj[j, i]=1 (j -> i) to NetworkX DiGraph."""
    d = adj.shape[0]
    g = nx.DiGraph()
    g.add_nodes_from(range(d))
    us, vs = np.nonzero(adj > 0.5)
    for u, v in zip(us, vs):
        g.add_edge(int(u), int(v))
    return g


def _random_dag(d: int, p: float, rng: np.random.RandomState) -> np.ndarray:
    perm = rng.permutation(d)
    adj = np.zeros((d, d), dtype=np.int32)
    for i in range(d):
        for j in range(i + 1, d):
            if rng.rand() < p:
                adj[perm[i], perm[j]] = 1
    return adj


class TestMARLCDCore(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.RandomState(123)
        torch.manual_seed(123)

    def test_dag_manifold_invariance_adversarial(self):
        """200 adversarial steps across d=12 and d=30 must maintain strict DAGs."""
        for d in (12, 30):
            X = self.rng.randn(120, d).astype(np.float64)
            cfg = MARLCDConfig(
                score_type="BIC",
                reg_type="LR",
                num_envs=4,
                episode_steps=200,
                enforce_dag=True,
                use_reversal=True,
            )
            scorer = NodeDecomposedBICScorer(X=X, score_type="BIC", reg_type="LR", device=torch.device("cpu"))
            archive = EliteDAGArchive(max_size=10)
            env = VectorizedCausalEnv(scorer=scorer, elite_archive=archive, config=cfg, rng=np.random.RandomState(7))
            env.reset(elite_init_prob=0.0)

            for step in range(200):
                actions = np.arange(d, dtype=np.int64)[None, :].repeat(cfg.num_envs, axis=0)
                if step == 0:
                    # Env 0: mutual Add (0->1 and 1->0)
                    actions[0, 1] = 0
                    actions[0, 0] = 1
                    # Env 1: 3-cycle Add (0->1, 1->2, 2->0)
                    actions[1, 1] = 0
                    actions[1, 2] = 1
                    actions[1, 0] = 2
                elif step == 1 and d >= 4:
                    # Force an edge 0->1 and 1->2, then propose Phase-1 Delete(0->1) + Phase-2 Reverse(0->1)
                    adj = np.zeros((d, d), dtype=np.int32)
                    adj[0, 1] = 1
                    adj[1, 2] = 1
                    env.adj[0] = adj
                    env.curr_eval = scorer.evaluate_batch(env.adj, known_dag=True)
                    env.curr_reach = compute_batch_reachability(env.adj)
                    env.curr_mask = compute_batch_valid_action_mask(env.adj, env.curr_reach, use_reversal=True)
                    actions[0, 1] = 0  # Delete 0->1 in Phase 1
                    actions[0, 0] = 1  # Reverse 0->1 => 1->0 in Phase 2 (falls back to Add 1->0)
                else:
                    # Completely unmasked random joint actions (adversarial stress test)
                    for b in range(cfg.num_envs):
                        actions[b] = self.rng.randint(0, d, size=d)

                # Deliberately mix extreme priorities to trigger tie/conflict paths
                logp = self.rng.randn(cfg.num_envs, d).astype(np.float32)
                obs, _, _, info = env.step(actions, action_log_probs=logp)

                self.assertEqual(info["dag_ratio"], 1.0)
                self.assertEqual(info["mean_cyc"], 0.0)
                for b in range(cfg.num_envs):
                    g = _adj_to_nx(env.adj[b])
                    self.assertTrue(nx.is_directed_acyclic_graph(g), f"Cycle detected at d={d}, step={step}, env={b}")
                    self.assertEqual(int(np.trace(env.adj[b])), 0)

    def test_reachability_and_valid_mask_exactness(self):
        """Compare vectorized Boolean squaring & action mask against NetworkX ground truth."""
        d = 12
        B = 20
        adjs = np.stack([_random_dag(d, 0.35, self.rng) for _ in range(B)], axis=0)
        reach = compute_batch_reachability(adjs)
        mask_rev = compute_batch_valid_action_mask(adjs, reach, use_reversal=True)
        mask_norev = compute_batch_valid_action_mask(adjs, reach, use_reversal=False)

        for b in range(B):
            g = _adj_to_nx(adjs[b])
            for u in range(d):
                desc = nx.descendants(g, u)
                for v in range(d):
                    expected_r = 1.0 if (v in desc) else 0.0
                    self.assertEqual(reach[b, u, v], expected_r)

            for i in range(d):
                for j in range(d):
                    # Brute-force check for use_reversal=True
                    if i == j or adjs[b, j, i] == 1:
                        exp_rev = True
                        exp_norev = True
                    elif adjs[b, i, j] == 1:
                        g_tmp = g.copy()
                        g_tmp.remove_edge(i, j)
                        g_tmp.add_edge(j, i)
                        exp_rev = nx.is_directed_acyclic_graph(g_tmp)
                        exp_norev = False
                    else:
                        g_tmp = g.copy()
                        g_tmp.add_edge(j, i)
                        exp_rev = nx.is_directed_acyclic_graph(g_tmp)
                        exp_norev = exp_rev

                    self.assertEqual(bool(mask_rev[b, i, j]), exp_rev, f"mask_rev mismatch b={b}, i={i}, j={j}")
                    self.assertEqual(bool(mask_norev[b, i, j]), exp_norev, f"mask_norev mismatch b={b}, i={i}, j={j}")

    def test_score_decomposition_and_gpr_cache(self):
        """sum_i s_i(A) must equal S(A) under BIC_different_var for LR, QR, and GPR."""
        d = 6
        m = 60
        X = self.rng.randn(m, d).astype(np.float64)
        adjs = np.stack([_random_dag(d, 0.5, self.rng) for _ in range(5)], axis=0)

        for reg_type in ("LR", "QR", "GPR"):
            scorer = NodeDecomposedBICScorer(
                X=X,
                score_type="BIC_different_var",
                reg_type=reg_type,
                device=torch.device("cpu"),
            )
            ev = scorer.evaluate_batch(adjs, known_dag=True)
            sum_local = np.sum(ev["local_scores"], axis=1)
            np.testing.assert_allclose(sum_local, ev["global_score"], rtol=1e-9, atol=1e-9)

            if reg_type == "GPR":
                # Verify multi-target Cholesky cache matches direct single-target Cholesky solve
                parents = np.array([0, 2, 4], dtype=np.int64)
                mask = sum(1 << int(p) for p in parents)
                scorer._populate_gpr_for_parent_set(parents, mask)
                Xp = X[:, parents]
                sq = np.sum(Xp ** 2, axis=1, keepdims=True)
                dist = np.sqrt(np.maximum(sq + sq.T - 2.0 * Xp.dot(Xp.T), 0.0))
                iu = np.triu_indices(m, k=1)
                # torch.median returns the lower median element when count is even
                d_sorted = np.sort(dist[iu])
                med = max(float(d_sorted[(len(d_sorted) - 1) // 2]), 1e-8)
                K0 = np.exp(-0.5 * (dist / med) ** 2)
                K = K0.copy()
                K[np.diag_indices(m)] += 1e-10
                for target in (1, 3, 5):
                    y = X[:, target]
                    pred = K0 @ np.linalg.solve(K, y)
                    rss_ref = float(np.sum((y - pred) ** 2)) + 1.0
                    # Ridge 1e-10 yields cond(K) ~ 1e10, so float64 cholesky_solve vs LU solve agree to ~1e-5
                    self.assertAlmostEqual(scorer.d_RSS[(target, mask)], rss_ref, places=4)

    def test_permutation_equivariance(self):
        """Permuting variables must permute actor logits as Pi L Pi^T and critic values as Pi v."""
        d = 8
        m = 80
        X = self.rng.randn(m, d).astype(np.float64)
        adj = _random_dag(d, 0.4, self.rng).astype(np.float32)
        local_sc = self.rng.randn(d).astype(np.float32)
        h_nodes = np.zeros(d, dtype=np.float32)
        reach = compute_batch_reachability(adj[None, ...])[0]
        perm = self.rng.permutation(d)

        # Standardize view consistently (column permutation preserves standardization)
        X_std = ((X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)).astype(np.float32)
        x_view = X_std[:64].T  # [d, 64]
        priors = compute_observational_priors(X)

        cfg = MARLCDConfig(data_sample_dim=64, device_type="cpu")
        torch.manual_seed(0)
        net = MARLCDPolicyValueNet(
            d=d,
            node_stat_dim=priors["node_stats"].shape[1],
            pair_stat_dim=priors["pair_stats"].shape[2],
            config=cfg,
        )
        net.eval()

        def _forward_all(xv, ns, ps, A, lsc, hn, R):
            with torch.no_grad():
                z = net.encode_static_data(torch.from_numpy(xv), torch.from_numpy(ns))
                h, g = net._build_dynamic_embeddings(
                    z,
                    torch.from_numpy(A[None, ...]),
                    torch.from_numpy(lsc[None, ...]),
                    torch.from_numpy(hn[None, ...]),
                )
                logits = net._compute_action_logits(
                    h, g, torch.from_numpy(A[None, ...]), torch.from_numpy(R[None, ...]), torch.from_numpy(ps)
                )
                vals = net._compute_values(h, g, torch.tensor([0.5]), 0.0, 0.0)
            return logits[0].numpy(), vals[0].numpy()

        logits_1, vals_1 = _forward_all(
            x_view, priors["node_stats"], priors["pair_stats"], adj, local_sc, h_nodes, reach
        )
        Xp = X[:, perm]
        priors_p = compute_observational_priors(Xp)
        x_view_p = x_view[perm]
        adj_p = adj[np.ix_(perm, perm)]
        lsc_p = local_sc[perm]
        hn_p = h_nodes[perm]
        reach_p = reach[np.ix_(perm, perm)]

        logits_2, vals_2 = _forward_all(
            x_view_p, priors_p["node_stats"], priors_p["pair_stats"], adj_p, lsc_p, hn_p, reach_p
        )

        np.testing.assert_allclose(logits_2, logits_1[np.ix_(perm, perm)], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(vals_2, vals_1[perm], rtol=1e-4, atol=1e-4)

    def test_param_count_gcn_flag(self):
        """Sanity check baseline and exact parameter-matched MLP parameter counts at d=12."""
        cfg_gcn = MARLCDConfig(use_gcn=True)
        cfg_mlp = MARLCDConfig(use_gcn=False, gcn_param_matched_mlp=False)
        cfg_mlp_matched = MARLCDConfig(use_gcn=False, gcn_param_matched_mlp=True)
        net_gcn = MARLCDPolicyValueNet(d=12, node_stat_dim=10, pair_stat_dim=4, config=cfg_gcn)
        net_mlp = MARLCDPolicyValueNet(d=12, node_stat_dim=10, pair_stat_dim=4, config=cfg_mlp)
        net_mlp_m = MARLCDPolicyValueNet(d=12, node_stat_dim=10, pair_stat_dim=4, config=cfg_mlp_matched)
        n_gcn = sum(p.numel() for p in net_gcn.parameters())
        n_mlp = sum(p.numel() for p in net_mlp.parameters())
        n_mlp_m = sum(p.numel() for p in net_mlp_m.parameters())
        self.assertEqual(n_gcn, 140722)
        self.assertEqual(n_mlp, 124338)
        self.assertEqual(n_mlp_m, 140722)

    def test_soft_preserve_reversal_semantics(self):
        """Verify soft_preserve_reversal performs Reverse (i->j => j->i) without rejection."""
        d = 4
        X = self.rng.randn(50, d).astype(np.float64)
        cfg = MARLCDConfig(
            score_type="BIC_different_var",
            reg_type="LR",
            num_envs=1,
            episode_steps=5,
            enforce_dag=False,
            use_reversal=True,
            soft_preserve_reversal=True,
            cycle_idle_penalty=0.0,
        )
        scorer = NodeDecomposedBICScorer(X=X, score_type="BIC_different_var", reg_type="LR", device=torch.device("cpu"))
        env = VectorizedCausalEnv(scorer=scorer, elite_archive=EliteDAGArchive(10), config=cfg, rng=np.random.RandomState(0))
        env.reset(elite_init_prob=0.0)
        # Set 0->1 and 1->2
        env.adj[0] = 0
        env.adj[0, 0, 1] = 1
        env.adj[0, 1, 2] = 1
        env.curr_eval = scorer.evaluate_batch(env.adj, known_dag=False)
        env.curr_potentials, env.curr_global_potential = env._compute_potentials(env.curr_eval)
        # Agent 0 proposes action 1 (Reverse 0->1 => 1->0); Agent 2 proposes action 0 (Add 0->2)
        actions = np.array([[1, 1, 0, 3]], dtype=np.int64)
        env.step(actions)
        self.assertEqual(int(env.adj[0, 0, 1]), 0)
        self.assertEqual(int(env.adj[0, 1, 0]), 1)
        self.assertEqual(int(env.adj[0, 0, 2]), 1)


if __name__ == "__main__":
    unittest.main()
