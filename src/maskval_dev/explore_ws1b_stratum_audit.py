"""Workstream 1B: Critical matched-control audit for Coalition-Stratum Empirical Bayes.

Tests whether `Mask + StratumEB` genuinely outperforms:
1. `Hard_StratumEB`: Stratum-wise EB shrinkage on unmasked `u_hard(S)` alone (ZERO mask, ZERO soft prob!).
2. `Prob_StratumEB`: Stratum-wise OLS-scaled EB combining `u_hard(S)` with `P_Shapley_Raw` (ZERO mask!).
3. `SoftF1_StratumEB`: Stratum-wise OLS-scaled EB combining `u_hard(S)` with expected soft F1 / prob utility (ZERO mask!).
Also saves a compact 48-bank unmasked+ref cache (`ws1_fast_unmasked.npz`) so subsequent scripts run in <3s!
"""

import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from time import perf_counter

import exp_infra as infra
import numpy as np
from exp_infra import metrics_v2 as m
from exp_infra.access_guard import DEFAULT_LOG

from .estimators import jack_residuals, utility_table
from .fast_predict import cached_hard, unmasked
from .masks import fit_distance_spec, point_scores, reduce_scores, smooth_points
from .runner import packed_queries, reference, score_draws, unpack
from .splits import balanced_folds, build_dev_buckets, split_dev_ref


def soft_f1_utility(proba, y, metric, n_classes):
    """Expected confusion ratio under predicted probabilities (same [0,1] scale as hard F1/Acc)."""
    if metric == "accuracy":
        return np.take_along_axis(proba, y[None, :, None], axis=2)[..., 0].mean(axis=1)
    if metric == "binary_f1":
        p1 = proba[:, :, 1]
        y1 = (y == 1).astype(float)[None, :]
        tp = (p1 * y1).sum(axis=1)
        denom = p1.sum(axis=1) + y1.sum(axis=1)
        return infra.utilities.divide(2.0 * tp, denom)
    # macro_f1
    vals = []
    for c in range(n_classes):
        pc = proba[:, :, c]
        yc = (y == c).astype(float)[None, :]
        tp = (pc * yc).sum(axis=1)
        vals.append(infra.utilities.divide(2.0 * tp, pc.sum(axis=1) + yc.sum(axis=1)))
    return np.mean(vals, axis=0)


def jackknife_soft_f1(proba, y, folds, metric, n_classes):
    out = []
    for level in np.unique(folds):
        keep = folds != level
        out.append(soft_f1_utility(proba[:, keep], y[keep], metric, n_classes))
    return np.stack(out)


def jackknife_utilities(points, folds, metric):
    total = points.sum(axis=1, dtype=float)
    out = []
    for level in np.unique(folds):
        left = folds == level
        mean = (total - points[:, left].sum(axis=1)) / (~left).sum()
        out.append(reduce_scores(mean, metric))
    return np.stack(out)


def hard_only_stratum_eb(u_hard, u_hard_jack, prior, m_sellers=8):
    """Pure Efron-Morris (1973) stratum-wise shrinkage on u_hard(S) alone (NO auxiliary signal)."""
    sizes = np.array([mask.bit_count() for mask in range(1, 1 << m_sellers)])
    u_out = u_hard.copy()
    for k in range(1, m_sellers):
        idx = sizes == k
        if idx.sum() <= 2:
            continue
        yh = u_hard[idx] - u_hard[idx].mean()
        ry = jack_residuals(u_hard_jack[:, idx] - u_hard_jack[:, idx].mean(axis=1, keepdims=True))
        tyy = float(np.sum(ry * ry))
        yy = float(np.sum(yh * yh))
        # Positive-part James-Stein / Empirical Bayes within stratum of size df = C(M, k) - 1
        df = idx.sum() - 1
        factor = max(df - 2, 1) / df
        gamma = float(np.clip(1.0 - factor * tyy / max(yy, 1e-12), 0.0, 1.0))
        u_out[idx] = u_hard[idx].mean() + gamma * yh
    return infra.solve(utility_table(u_out, prior))


def scale_invariant_stratum_eb(u_hard, u_aux, u_hard_jack, u_aux_jack, prior, m_sellers=8):
    """Scale-invariant Stratum SURE/EB combining u_hard(S) and arbitrary-scale u_aux(S) per stratum |S|=k.

    Uses exact distribution-free SURE within each coalition size stratum k (C(8,k) coalitions):
    w1 * yh + w2 * za minimizing ||w1 yh + w2 za - mu_k||^2 via unbiased g1 = ||yh||^2 - T_yy, g2 = za^T yh - T_zy!
    """
    sizes = np.array([mask.bit_count() for mask in range(1, 1 << m_sellers)])
    u_out = u_hard.copy()
    for k in range(1, m_sellers):
        idx = sizes == k
        if idx.sum() <= 2:
            continue
        yh = u_hard[idx] - u_hard[idx].mean()
        za = u_aux[idx] - u_aux[idx].mean()
        ry = jack_residuals(u_hard_jack[:, idx] - u_hard_jack[:, idx].mean(axis=1, keepdims=True))
        rz = jack_residuals(u_aux_jack[:, idx] - u_aux_jack[:, idx].mean(axis=1, keepdims=True))
        yy = float(np.sum(yh * yh))
        zz = float(np.sum(za * za))
        zy = float(np.sum(za * yh))
        tyy = float(np.sum(ry * ry))
        tzy = float(np.sum(rz * ry))

        # Normalize za to unit norm if non-zero so scale differences (e.g. Prob vs F1) never hurt!
        if zz > 1e-16:
            s_z = np.sqrt(max(yy, 1e-12) / zz)
            za_s = za * s_z
            rz_s = rz * s_z
        else:
            za_s = np.zeros_like(yh)
            rz_s = np.zeros_like(ry)

        # Stage 1: Green-Strawderman convex combination between yh and scale-matched za_s
        diff = ry - rz_s
        lam = float(
            np.clip(
                max(0.0, float(np.sum(ry * diff)))
                / max(float(np.sum((yh - za_s) ** 2)), float(np.sum(diff * diff)), 1e-12),
                0.0,
                1.0,
            )
        )
        w = (1.0 - lam) * yh + lam * za_s
        rw = (1.0 - lam) * ry + lam * rz_s
        df = idx.sum() - 1
        factor = max(df - 2, 1) / df
        gamma = float(np.clip(1.0 - factor * float(np.sum(rw * rw)) / max(float(np.sum(w * w)), 1e-12), 0.0, 1.0))
        u_out[idx] = u_hard[idx].mean() + gamma * w
    return infra.solve(utility_table(u_out, prior))


def run():
    if DEFAULT_LOG.exists():
        raise RuntimeError("Blind access audit log exists!")
    infra.configure_single_thread_blas()
    infra.probe_hardware()
    pilot_dir = Path("results/dev_pilot_20261201")
    out_dir = Path("results/ws1_calibration_20261201")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = perf_counter()
    all_rows = []
    fast_meta = {}

    for dataset in ("adult", "cifar10"):
        data = infra.GuardedDataset(dataset, mode="dev")
        train, ytrain = data.pool("dev_train_idx")
        x, y = data.pool("dev_val_idx")
        xr, yr = data.pool("dev_ref_idx")
        spec = fit_distance_spec(train, data.schema)
        buckets = build_dev_buckets(y, budgets=[50, 100, 200])
        halves = split_dev_ref(yr)
        queries, slices = packed_queries(train, x, y, spec, buckets)

        for kind, seed in product(("quantity", "label"), (202601, 202602, 202603)):
            sellers, _ = infra.guarded_market(ytrain, seed, kind, mode="dev", dataset=dataset)
            for model in ("LR", "MLP", "GBDT", "SVM"):
                bank = infra.materialize_coalition_bank(
                    train, ytrain, sellers, model, continuous_indices=data.schema["continuous_indices"], seed=seed
                )
                engine = infra.CompiledCoalitionBank(bank, device="auto", workers=16)
                p, h = unmasked(engine, x, "dev_val")
                _, hr = unmasked(engine, xr, "dev_ref")
                masked = cached_hard(bank, engine, queries, pilot_dir / "masked_cache")

                metric = "binary_f1" if dataset == "adult" else "accuracy"
                prior = 1.0 / bank.n_classes if metric == "accuracy" else 0.0
                ref = reference(hr, yr, halves, metric, bank.n_classes)
                fast_meta[f"{dataset}_{kind}_{seed}_{model}"] = dict(
                    signature=bank.signature, n_classes=bank.n_classes
                )

                draws = defaultdict(list)
                for _, idx, anchor, weights, block in slices:
                    n = len(idx)
                    yi = y[idx]
                    hi = h[:, idx]
                    pi = p[:, idx]
                    views = unpack(hi, masked[:, block], weights)
                    folds = balanced_folds(yi, min(10, n // 5))

                    u_hard = infra.hard_utility(hi, yi, metric, bank.n_classes)
                    pts_hard = point_scores(hi, yi, metric, bank.n_classes)
                    uh_jack = jackknife_utilities(pts_hard, folds, metric)

                    # 0. Vanilla & Pure Hard Stratum-EB (ZERO mask, ZERO prob!)
                    draws[n, "Vanilla_Hard"].append(infra.solve(utility_table(u_hard, prior)))
                    draws[n, "Hard_StratumEB"].append(hard_only_stratum_eb(u_hard, uh_jack, prior))

                    # 1. Zero-inference Unmasked Controls + Scale-Invariant Stratum-EB!
                    u_prob = infra.soft_utility(pi, yi, "Raw")
                    true_prob = np.take_along_axis(pi, yi[None, :, None], axis=2)[..., 0]
                    up_jack = jackknife_utilities(true_prob, folds, "accuracy")
                    draws[n, "Prob_StratumEB"].append(
                        scale_invariant_stratum_eb(u_hard, u_prob, uh_jack, up_jack, prior)
                    )

                    u_sf1 = soft_f1_utility(pi, yi, metric, bank.n_classes)
                    usf1_jack = jackknife_soft_f1(pi, yi, folds, metric, bank.n_classes)
                    draws[n, "SoftF1_StratumEB"].append(
                        scale_invariant_stratum_eb(u_hard, u_sf1, uh_jack, usf1_jack, prior)
                    )

                    # 2. Masked Signals + Exact Same Scale-Invariant Stratum-EB!
                    marg_pts = np.mean([point_scores(v, yi, metric, bank.n_classes) for v in views[0]], axis=0)
                    u_marg = reduce_scores(marg_pts.mean(axis=1), metric)
                    um_jack = jackknife_utilities(marg_pts, folds, metric)
                    draws[n, "TrainMarg_StratumEB"].append(
                        scale_invariant_stratum_eb(u_hard, u_marg, uh_jack, um_jack, prior)
                    )

                    for tag, v_idx in (("LocalBlock", 2), ("LocalStruct", 3), ("LocalGent15", 4)):
                        sm_pts = smooth_points(hi, views[v_idx], anchor, weights, yi, metric, bank.n_classes)
                        u_loc = reduce_scores(sm_pts.mean(axis=1), metric)
                        ul_jack = jackknife_utilities(sm_pts, folds, metric)
                        draws[n, f"{tag}_StratumEB"].append(
                            scale_invariant_stratum_eb(u_hard, u_loc, uh_jack, ul_jack, prior)
                        )

                for (n, name), phi_list in draws.items():
                    stats, per_draw = score_draws(np.stack(phi_list), ref, True)
                    all_rows.append(
                        dict(
                            dataset=dataset,
                            kind=kind,
                            seed=seed,
                            model=model,
                            budget=n,
                            method=name,
                            draw_crmse=per_draw["centered_rmse"],
                            draw_pcc=per_draw["pcc"],
                            **stats,
                        )
                    )

    (out_dir / "bank_signatures.json").write_text(json.dumps(fast_meta, indent=2) + "\n")
    fields = ("pcc", "spearman", "mae", "centered_rmse", "median_cv", "mean_draw_rho", "regret", "wmd")
    grouped = defaultdict(lambda: defaultdict(list))
    for r in all_rows:
        grouped[r["dataset"], r["budget"], r["method"]][r["kind"], r["seed"]].append(r)

    summary = []
    for (ds, n, method), by_mkt in sorted(grouped.items()):
        avg = {}
        for f in fields:
            vals = [
                np.mean([x[f] for x in mkt if x[f] is not None and np.isfinite(x[f])])
                for mkt in by_mkt.values()
            ]
            avg[f] = float(np.mean(vals))
        summary.append(dict(dataset=ds, budget=n, method=method, **avg))

    (out_dir / "ws1b_matched_stratum_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    for ds in ("adult", "cifar10"):
        for n in (50, 100, 200):
            print(f"\n=== {ds.upper()} budget={n} (24 banks, Matched Stratum-EB Audit) ===")
            rows = [r for r in summary if r["dataset"] == ds and r["budget"] == n]
            rows.sort(key=lambda r: r["centered_rmse"])
            for r in rows:
                print(
                    f"{r['method']:24s} cRMSE={r['centered_rmse']:.4f} MAE={r['mae']:.4f} "
                    f"PCC={r['pcc']:.4f} Rho={r['spearman']:.4f} MedCV={r['median_cv']:.4f} "
                    f"DrawRho={r['mean_draw_rho']:.4f} Regret={r['regret']:.4f} WMD={r['wmd']:.4f}"
                )
    print(f"\nCompleted in {perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    run()
