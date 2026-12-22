#!/usr/bin/env python3
"""Self-contained quickstart demo of VarSh on a multi-seller data marketplace.

Runs in ~2 seconds using only NumPy and scikit-learn (no dataset downloads needed):
  1. Constructs an 8-seller binary classification market with heterogeneous data
     quality, including a pure null seller.
  2. Trains all 255 nonempty coalition classifiers once and computes the large-sample
     reference Shapley ranking phi^ref on 6,000 target examples.
  3. Evaluates Standard Shapley, Direct Probing, Paired-Shrink, VarSh-0, VarSh-PF,
     and dual-channel VarSh across 20 disjoint small validation sets (n_val = 80).
  4. Demonstrates sampled PermMC + CaSh O(1) combinadic boundary caching (Section 5.1).
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from varsh import (
    CaShDirectCache,
    balanced_jackknife_blocks,
    direct_probing_shapley,
    eval_empirical_and_jackknife,
    eval_probability_and_jackknife,
    eval_probed_and_jackknife,
    generate_tabular_block_views,
    prior_baseline_score,
    sample_paired_edges,
    standard_shapley,
    varsh_payoffs,
)


def make_synthetic_8seller_market(seed: int = 2027):
    rng = np.random.default_rng(seed)
    d = 12
    w_true = np.array([1.3, -1.1, 0.9, -0.8, 0.7, -0.6, 0.5, -0.4, 0.35, -0.3, 0.25, -0.2], dtype=np.float32)

    # 7 active sellers with varying dataset sizes and label noise + 1 pure null seller (#8)
    specs = [
        (140, 0.02),
        (110, 0.06),
        (95, 0.12),
        (80, 0.18),
        (65, 0.25),
        (55, 0.35),
        (45, 0.46),
    ]
    seller_x, seller_y = [], []
    for n_rows, flip_prob in specs:
        x_m = rng.normal(0.0, 1.0, size=(n_rows, d)).astype(np.float32)
        probs = 1.0 / (1.0 + np.exp(-(x_m @ w_true - 0.65)))
        y_m = (rng.random(n_rows) < probs).astype(np.int64)
        flips = rng.random(n_rows) < flip_prob
        y_m[flips] = 1 - y_m[flips]
        seller_x.append(x_m)
        seller_y.append(y_m)

    X_pool = np.vstack(seller_x)
    y_pool = np.concatenate(seller_y)
    offsets = np.r_[0, np.cumsum([len(x) for x in seller_x])]
    seller_rows = [np.arange(offsets[i], offsets[i + 1]) for i in range(7)]

    # Train classifiers for the 127 active subsets; Seller 8 (bit 7) is a pure null seller
    models_7: dict[int, tuple[StandardScaler, LogisticRegression]] = {}
    for mask7 in range(1, 128):
        rows = np.concatenate([seller_rows[j] for j in range(7) if (mask7 >> j) & 1])
        scaler = StandardScaler().fit(X_pool[rows])
        clf = LogisticRegression(C=0.5, max_iter=300, random_state=0).fit(scaler.transform(X_pool[rows]), y_pool[rows])
        models_7[mask7] = (scaler, clf)

    X_target = rng.normal(0.0, 1.0, size=(8000, d)).astype(np.float32)
    p_target = 1.0 / (1.0 + np.exp(-(X_target @ w_true - 0.65)))
    y_target = (rng.random(len(X_target)) < p_target).astype(np.int64)
    return X_pool, models_7, X_target[:6000], y_target[:6000], X_target[6000:], y_target[6000:]


def score_255_coalitions(models_7, X_eval: np.ndarray, views: np.ndarray | None = None):
    n_pts = len(X_eval)
    h7 = np.empty((127, n_pts), dtype=np.int64)
    p7 = np.empty((127, n_pts, 2), dtype=np.float64)
    v7 = None if views is None else np.empty((127, len(views), n_pts), dtype=np.int64)
    flat_views = None if views is None else views.reshape(-1, X_eval.shape[1])

    for m7 in range(1, 128):
        sc, clf = models_7[m7]
        z = sc.transform(X_eval)
        h7[m7 - 1] = clf.predict(z)
        p7[m7 - 1] = clf.predict_proba(z)
        if v7 is not None and flat_views is not None:
            v7[m7 - 1] = clf.predict(sc.transform(flat_views)).reshape(len(views), n_pts)

    # Embed into 8-seller bank (255 nonempty coalitions), where Seller 8 (mask=128) is null
    h8 = np.zeros((255, n_pts), dtype=np.int64)
    p8 = np.zeros((255, n_pts, 2), dtype=np.float64)
    p8[:, :, 0] = 1.0
    v8 = None if v7 is None else np.zeros((255, len(views), n_pts), dtype=np.int64)
    for m8 in range(1, 256):
        sub = m8 & 127
        if sub > 0:
            h8[m8 - 1] = h7[sub - 1]
            p8[m8 - 1] = p7[sub - 1]
            if v8 is not None and v7 is not None:
                v8[m8 - 1] = v7[sub - 1]
    return h8, p8, v8


def main() -> None:
    X_pool, models_7, X_ref, y_ref, X_val_pool, y_val_pool = make_synthetic_8seller_market()
    u0 = prior_baseline_score("binary_f1", n_classes=2)
    attr_blocks = [[2 * g, 2 * g + 1] for g in range(6)]
    cont_cols = list(range(12))

    # Reference Shapley payoffs on 6,000 target examples
    h_ref, _, _ = score_255_coalitions(models_7, X_ref)
    u_ref, _ = eval_empirical_and_jackknife(h_ref, y_ref, balanced_jackknife_blocks(len(y_ref)), "binary_f1", 2)
    phi_ref = standard_shapley(u_ref, u0=u0, m_sellers=8)

    n_draws = 20
    n_val = 80
    blocks = balanced_jackknife_blocks(n_val)
    draws_by_method: dict[str, list[np.ndarray]] = {
        "Standard Shapley": [],
        "Direct Probing": [],
        "Paired-Shrink": [],
        "VarSh-0": [],
        "VarSh-PF": [],
        "VarSh": [],
    }

    for r in range(n_draws):
        sl = slice(r * n_val, (r + 1) * n_val)
        xv, yv = X_val_pool[sl], y_val_pool[sl]
        views = generate_tabular_block_views(xv, X_pool, attr_blocks, cont_cols, view_budget_k=16)
        h8, p8, v8 = score_255_coalitions(models_7, xv, views)

        u_emp, u_emp_j = eval_empirical_and_jackknife(h8, yv, blocks, "binary_f1", 2)
        u_prob, u_prob_j = eval_probability_and_jackknife(p8, yv, blocks, "binary_f1", 2)
        u_prob[127] = 0.0
        u_prob_j[:, 127] = 0.0
        assert v8 is not None
        u_prb, u_prb_j = eval_probed_and_jackknife(v8, yv, blocks, "binary_f1", 2)

        draws_by_method["Standard Shapley"].append(standard_shapley(u_emp, u0=u0, m_sellers=8))
        draws_by_method["Direct Probing"].append(direct_probing_shapley(u_prb, u0=u0, m_sellers=8))
        draws_by_method["Paired-Shrink"].append(varsh_payoffs(u_emp, u_emp_j, (), (), u0=u0, m_sellers=8))
        draws_by_method["VarSh-0"].append(varsh_payoffs(u_emp, u_emp_j, [u_prob], [u_prob_j], u0=u0, m_sellers=8))
        draws_by_method["VarSh-PF"].append(varsh_payoffs(u_emp, u_emp_j, [u_prb], [u_prb_j], u0=u0, m_sellers=8))
        draws_by_method["VarSh"].append(
            varsh_payoffs(u_emp, u_emp_j, [u_prb, u_prob], [u_prb_j, u_prob_j], u0=u0, m_sellers=8)
        )

    print("=== VarSh Quickstart Demo (8 Sellers, Binary F1, n_val = 80, 20 Disjoint Draws) ===")
    print(f"Reference payoffs phi^ref (Sellers 1..8, Seller 8 is null): {np.round(phi_ref, 4)}")
    print(f"{'Estimator':<18} {'Spearman rho':>13} {'Draw Stability':>15} {'Payoff RMSE':>13} {'Max |phi_null|':>15}")
    print("-" * 78)
    for name, mats in draws_by_method.items():
        arr = np.asarray(mats)
        rhos = [float(spearmanr(arr[i], phi_ref).statistic) for i in range(n_draws)]
        pair_rhos = [float(spearmanr(arr[2 * i], arr[2 * i + 1]).statistic) for i in range(n_draws // 2)]
        rmse = float(np.mean(np.sqrt(np.mean((arr - phi_ref[None, :]) ** 2, axis=1))))
        max_null = float(np.max(np.abs(arr[:, 7])))
        print(f"{name:<18} {np.mean(rhos):>13.4f} {np.mean(pair_rhos):>15.4f} {rmse:>13.4f} {max_null:>15.2e}")

    # Demonstrate PermMC + CaSh direct-mapped boundary cache on M = 8 (P = 24 passes)
    edges, req_masks = sample_paired_edges(m_sellers=8, n_passes=24, sampler="permmc", seed=42)
    cash = CaShDirectCache[tuple[float, np.ndarray]](m_sellers=8, boundary_l=2)
    xv0, yv0 = X_val_pool[:n_val], y_val_pool[:n_val]
    views0 = generate_tabular_block_views(xv0, X_pool, attr_blocks, cont_cols, view_budget_k=16)
    h8_0, p8_0, v8_0 = score_255_coalitions(models_7, xv0, views0)
    u_emp0, u_emp_j0 = eval_empirical_and_jackknife(h8_0, yv0, blocks, "binary_f1", 2)
    assert v8_0 is not None
    u_prb0, u_prb_j0 = eval_probed_and_jackknife(v8_0, yv0, blocks, "binary_f1", 2)
    u_prob0, u_prob_j0 = eval_probability_and_jackknife(p8_0, yv0, blocks, "binary_f1", 2)
    u_prob0[127] = 0.0
    u_prob_j0[:, 127] = 0.0

    # Simulate PermMC trajectory lookups through CaSh Direct Mapping
    rng_p = np.random.default_rng(42)
    for _ in range(24):
        s_mask = 0
        for m in rng_p.permutation(8):
            s_mask |= 1 << int(m)
            cash.get_or_compute(s_mask, lambda msk: (float(u_emp0[msk - 1]), u_emp_j0[:, msk - 1]))

    u_emp_dict = {msk: float(u_emp0[msk - 1]) for msk in req_masks}
    u_emp_j_dict = {msk: u_emp_j0[:, msk - 1] for msk in req_masks}
    u_prb_dict = {msk: float(u_prb0[msk - 1]) for msk in req_masks}
    u_prb_j_dict = {msk: u_prb_j0[:, msk - 1] for msk in req_masks}
    u_prob_dict = {msk: float(u_prob0[msk - 1]) for msk in req_masks}
    u_prob_j_dict = {msk: u_prob_j0[:, msk - 1] for msk in req_masks}

    phi_sampled = varsh_payoffs(
        u_emp_dict,
        u_emp_j_dict,
        [u_prb_dict, u_prob_dict],
        [u_prb_j_dict, u_prob_j_dict],
        u0=u0,
        m_sellers=8,
        sampled_edges=edges,
    )
    print("\n=== Sampled PermMC + CaSh Direct Mapping Check (P = 24 passes) ===")
    print(
        f"CaSh boundary slots={cash.num_slots}, cache hits={cash.hits}, "
        f"distinct coalitions={len(req_masks)}/255, sum(phi)={np.sum(phi_sampled):.6f} "
        f"(observed gain={u_emp_dict[255]:.6f}), null seller #8={phi_sampled[7]:.2e}"
    )


if __name__ == "__main__":
    main()
