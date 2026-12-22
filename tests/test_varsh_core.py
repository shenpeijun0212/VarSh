"""Unit tests for the `varsh` reference package (Algorithm 1, Theorems 4.3, Prop. 5.1, Lemma A.1)."""

from __future__ import annotations

import unittest

import numpy as np

from maskval_dev.run_assay_v3_dev_supplements import assay_settle, build_sampled_paired_edges
from varsh import (
    CaShDirectCache,
    FullQueryMemoCache,
    balanced_jackknife_blocks,
    combinadic_slot,
    direct_probing_shapley,
    eval_empirical_and_jackknife,
    eval_probability_and_jackknife,
    eval_probed_and_jackknife,
    generate_embedding_gaussian_views,
    generate_tabular_block_views,
    loco_utility_stratum_eb,
    prior_baseline_score,
    sample_paired_edges,
    standard_shapley,
    varsh_payoffs,
    verify_adjustment_bound,
)


class TestVarShCore(unittest.TestCase):
    def test_exact_finite_sample_axioms_and_channel_order_invariance(self) -> None:
        """Verify Theorem 4.3 (Efficiency, Symmetry, Null-Player) and channel permutation invariance."""
        rng = np.random.default_rng(202701)
        m_sellers = 6
        n_coal = (1 << m_sellers) - 1
        n_blocks = 10

        # Sellers 0 and 1 are symmetric; Seller 5 (bit 5) is a pure null seller.
        canonical = rng.uniform(0.15, 0.88, size=(n_blocks, 32))
        canonical_aux1 = 0.85 * canonical + rng.normal(0.03, 0.015, size=(n_blocks, 32))
        canonical_aux2 = 0.92 * canonical + rng.normal(-0.02, 0.01, size=(n_blocks, 32))

        for metric, u0 in [("binary_f1", 0.0), ("accuracy", 0.25)]:
            u_emp = np.full(n_coal, u0, dtype=np.float64)
            u_emp_j = np.full((n_blocks, n_coal), u0, dtype=np.float64)
            u_a1 = np.full(n_coal, u0, dtype=np.float64)
            u_a1_j = np.full((n_blocks, n_coal), u0, dtype=np.float64)
            u_a2 = np.full(n_coal, u0, dtype=np.float64)
            u_a2_j = np.full((n_blocks, n_coal), u0, dtype=np.float64)

            for mask in range(1, n_coal + 1):
                active = mask & 31  # strip null seller bit 5
                if active == 0:
                    continue
                count01 = (active & 1) + ((active >> 1) & 1)
                others = (active >> 2) & 7
                cid = count01 * 8 + others
                u_emp[mask - 1] = float(np.mean(canonical[:, cid]))
                u_emp_j[:, mask - 1] = canonical[:, cid]
                u_a1[mask - 1] = float(np.mean(canonical_aux1[:, cid]))
                u_a1_j[:, mask - 1] = canonical_aux1[:, cid]
                u_a2[mask - 1] = float(np.mean(canonical_aux2[:, cid]))
                u_a2_j[:, mask - 1] = canonical_aux2[:, cid]

            for aux_l, aux_jl in [
                ([], []),
                ([u_a1], [u_a1_j]),
                ([u_a1, u_a2], [u_a1_j, u_a2_j]),
            ]:
                res = varsh_payoffs(
                    u_emp, u_emp_j, aux_l, aux_jl, u0=u0, m_sellers=m_sellers, return_details=True
                )
                phi = res.payoffs
                # 1. Exact Efficiency
                self.assertAlmostEqual(float(np.sum(phi)), float(u_emp[-1] - u0), places=14)
                # 2. Exact Symmetry (Seller 0 == Seller 1)
                self.assertAlmostEqual(float(phi[0]), float(phi[1]), places=14)
                # 3. Exact Null-Player (Seller 5 == 0.0)
                self.assertEqual(float(phi[5]), 0.0)
                self.assertEqual(float(res.activities[5]), 0.0)

            # Channel order invariance: [u_a1, u_a2] vs [u_a2, u_a1]
            phi_12 = varsh_payoffs(u_emp, u_emp_j, [u_a1, u_a2], [u_a1_j, u_a2_j], u0=u0, m_sellers=m_sellers)
            phi_21 = varsh_payoffs(u_emp, u_emp_j, [u_a2, u_a1], [u_a2_j, u_a1_j], u0=u0, m_sellers=m_sellers)
            np.testing.assert_allclose(phi_12, phi_21, atol=1e-14, rtol=0.0)

            # Exact bitwise parity (< 1e-15) with benchmark runner kernel `assay_settle`
            phi_runner = assay_settle(u_emp, [u_a1, u_a2], u_emp_j, [u_a1_j, u_a2_j], u0, m_sellers=m_sellers)
            np.testing.assert_allclose(phi_12, phi_runner, atol=1e-15, rtol=0.0)

    def test_sampled_fairness_and_runner_parity(self) -> None:
        """Verify Proposition 5.1 under PermMC and Stratified-MC on dense and sparse tables."""
        rng = np.random.default_rng(77)
        m_sellers = 8
        n_coal = 255
        u0 = 0.0

        # Seller 7 (bit 7) is null
        base_j = rng.uniform(0.05, 0.9, size=(10, 127))
        u_emp = np.zeros(n_coal, dtype=np.float64)
        u_emp_j = np.zeros((10, n_coal), dtype=np.float64)
        u_aux = np.zeros(n_coal, dtype=np.float64)
        u_aux_j = np.zeros((10, n_coal), dtype=np.float64)
        for m in range(1, 256):
            sub = m & 127
            if sub > 0:
                u_emp[m - 1] = float(np.mean(base_j[:, sub - 1]))
                u_emp_j[:, m - 1] = base_j[:, sub - 1]
                u_aux[m - 1] = float(np.mean(0.88 * base_j[:, sub - 1] + 0.05))
                u_aux_j[:, m - 1] = 0.88 * base_j[:, sub - 1] + 0.05

        for sampler in ("permmc", "stratified"):
            edges, req_masks = sample_paired_edges(m_sellers, n_passes=16, sampler=sampler, seed=314)
            phi_dense = varsh_payoffs(
                u_emp, u_emp_j, [u_aux], [u_aux_j], u0=u0, m_sellers=m_sellers, sampled_edges=edges
            )
            u_emp_d = {msk: float(u_emp[msk - 1]) for msk in req_masks}
            u_emp_jd = {msk: u_emp_j[:, msk - 1] for msk in req_masks}
            u_aux_d = {msk: float(u_aux[msk - 1]) for msk in req_masks}
            u_aux_jd = {msk: u_aux_j[:, msk - 1] for msk in req_masks}
            phi_sparse = varsh_payoffs(
                u_emp_d, u_emp_jd, [u_aux_d], [u_aux_jd], u0=u0, m_sellers=m_sellers, sampled_edges=edges
            )
            np.testing.assert_allclose(phi_dense, phi_sparse, atol=1e-15, rtol=0.0)
            self.assertAlmostEqual(float(np.sum(phi_sparse)), float(u_emp[-1]), places=14)
            self.assertEqual(float(phi_sparse[7]), 0.0)

        # PermMC parity with benchmark runner's build_sampled_paired_edges
        perms = [rng.permutation(m_sellers) for _ in range(12)]
        edges_v, _ = sample_paired_edges(m_sellers, 12, sampler="permmc", permutations=perms)
        edges_r = build_sampled_paired_edges(m_sellers, perms, sampler="permmc")
        phi_v = varsh_payoffs(u_emp, u_emp_j, [u_aux], [u_aux_j], u0=0.0, m_sellers=m_sellers, sampled_edges=edges_v)
        phi_r = assay_settle(u_emp, [u_aux], u_emp_j, [u_aux_j], 0.0, m_sellers=m_sellers, sampled_edges=edges_r)
        np.testing.assert_allclose(phi_v, phi_r, atol=1e-15, rtol=0.0)

    def test_lemma_a1_adjustment_bound(self) -> None:
        """Verify Lemma A.1 across 50 random stratum draws including edge cases."""
        rng = np.random.default_rng(909)
        for _ in range(50):
            x = rng.normal(0.02, 0.12, size=32)
            xj = x[None, :] + rng.normal(0.0, 0.05, size=(10, 32))
            z = rng.uniform(-0.5, 1.4) * x + rng.normal(0.0, 0.04, size=32)
            zj = z[None, :] + rng.normal(0.0, 0.03, size=(10, 32))
            chk = verify_adjustment_bound(x, xj, z, zj)
            self.assertTrue(chk["bound1_holds"])
            self.assertTrue(chk["bound2_holds"])

    def test_cash_combinadic_direct_mapping_bijection(self) -> None:
        """Verify CaShDirectCache slots form a collision-free bijection over boundary strata."""
        m_sellers = 10
        boundary_l = 3
        cache = CaShDirectCache[int](m_sellers=m_sellers, boundary_l=boundary_l)
        seen_slots: set[int] = set()
        for mask in range(1, 1 << m_sellers):
            k = mask.bit_count()
            slot = combinadic_slot(mask, m_sellers, boundary_l)
            if k <= boundary_l or k >= m_sellers - boundary_l:
                self.assertIsNotNone(slot)
                assert slot is not None
                self.assertTrue(0 <= slot < cache.num_slots)
                seen_slots.add(slot)
            else:
                self.assertIsNone(slot)
        self.assertEqual(len(seen_slots), cache.num_slots)

        memo = FullQueryMemoCache[int]()
        for msk in [1, 3, 1, 7, 3]:
            self.assertEqual(cache.get_or_compute(msk, lambda x: x * 10), msk * 10)
            self.assertEqual(memo.get_or_compute(msk, lambda x: x * 10), msk * 10)
        self.assertEqual(cache.hits, 2)
        self.assertEqual(memo.distinct_fits, 3)

    def test_probing_channels_and_view_generators(self) -> None:
        """Verify tabular block masking, Gaussian embedding perturbations, and metric channels."""
        rng = np.random.default_rng(404)
        X_pool = rng.normal(0.0, 2.0, size=(100, 6)).astype(np.float32)
        X_val = rng.normal(0.0, 2.0, size=(20, 6)).astype(np.float32)
        y_val = rng.integers(0, 3, size=20)
        blocks = balanced_jackknife_blocks(20)

        tab_views = generate_tabular_block_views(X_val, X_pool, [[0, 1], [2, 3], [4, 5]], [0, 1, 2, 3, 4, 5], view_budget_k=16)
        self.assertEqual(tab_views.shape, (3, 20, 6))
        emb_views = generate_embedding_gaussian_views(X_val, X_pool, view_budget_k=8)
        self.assertEqual(emb_views.shape, (8, 20, 6))

        hard = rng.integers(0, 3, size=(15, 20))
        probs = rng.dirichlet([1.0, 1.0, 1.0], size=(15, 20))
        vpreds = rng.integers(0, 3, size=(15, 8, 20))
        u0 = prior_baseline_score("macro_f1", n_classes=3)
        self.assertEqual(u0, 0.0)
        u_e, u_ej = eval_empirical_and_jackknife(hard, y_val, blocks, "macro_f1", 3)
        u_p, u_pj = eval_probability_and_jackknife(probs, y_val, blocks, "macro_f1", 3)
        u_v, u_vj = eval_probed_and_jackknife(vpreds, y_val, blocks, "macro_f1", 3)
        phi = varsh_payoffs(u_e, u_ej, [u_v, u_p], [u_vj, u_pj], u0=u0, m_sellers=4)
        self.assertAlmostEqual(float(np.sum(phi)), float(u_e[-1]), places=14)
        self.assertEqual(len(direct_probing_shapley(u_v, u0=u0, m_sellers=4)), 4)
        self.assertEqual(len(loco_utility_stratum_eb(u_e, u_ej, [u_v], [u_vj], u0=u0, m_sellers=4)), 4)
        self.assertEqual(len(standard_shapley(u_e, u0=u0, m_sellers=4)), 4)


if __name__ == "__main__":
    unittest.main()
