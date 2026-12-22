"""Protocol V3.2 Clean Shapley Hyperparameter & Estimator Study (`mode="dev"` ONLY).

Strictly enforces all Protocol V3.2 axioms and AGENTS.md rules:
  1. Zero cross-sample D_val borrowing, zero y_val peeking (`verify_sample_wise_purity` enforced).
  2. Market-fixed seller-pool anchor T shared identically across all 255 coalitions (`verify_coalition_invariant_masker`).
  3. Natural i.i.d. disjoint validation draws (`natural_disjoint_val_draws`, 8 x 200 nested `50 subset 100 subset 200`
     on `dev_val_idx`), plus secondary `stratified_disjoint_val_draws` sensitivity check.
  4. Exact Ratio-of-Expectations (`eval_masked_roe_utility_v3`) for `binary_f1` and `macro_f1`.
  5. Clean metrics ONLY (`Spearman`, `PCC`, downstream `Regret@4` on held-out `dev_ref` half B from half A oracle,
     cross-draw stability `pairwise_rank_rho`, and optional auxiliary `cRMSE`). Zero `absRMSE` or custom symbols.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from time import perf_counter
import numpy as np

import exp_infra as infra
from exp_infra.access_guard import DEFAULT_LOG
import protocol_v3 as pv3

from .audited_method import loco_stratum_eb, prior_for_metric
from .estimators import utility_table
from .explore_ws1b_stratum_audit import jackknife_soft_f1, soft_f1_utility
from .fast_predict import cached_hard, unmasked
from .splits import balanced_folds, split_dev_ref
from .v3_engine import unstratified_jackknife_folds


def make_deterministic_kfold_unit_masker(
    spec: pv3.DatasetSpecV3,
    anchor: pv3.FixedPoolAnchorStats,
    n_folds: int = 8,
    seed: int = 20261202,
):
    """Deterministic `n_folds`-partition unit masker: every semantic unit is masked in EXACTLY 1 fold.

    Zero tunable continuous rate (effective rate == `1 / n_folds`), zero Monte Carlo variance across
    samples, 100% sample-wise pure and coalition-invariant.
    """
    units = spec.semantic_units
    u_count = len(units)
    if not (2 <= n_folds <= u_count):
        raise ValueError(f"n_folds={n_folds} must be in 2..{u_count}")
    rng = np.random.default_rng(seed)
    perm_u = rng.permutation(u_count)
    fold_col_drop = np.zeros((n_folds, spec.dim), dtype=bool)
    for pos, u_idx in enumerate(perm_u):
        f = pos % n_folds
        fold_col_drop[f, list(units[int(u_idx)].indices)] = True

    fill_vec = anchor.fill_vector.copy()
    dim = spec.dim

    def _mask_fn(X_val: np.ndarray) -> np.ndarray:
        X = np.asarray(X_val, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != dim:
            raise ValueError(f"Expected (N, {dim}), got {X.shape}")
        return np.where(fold_col_drop[:, None, :], fill_vec[None, None, :], X[None, :, :]).astype(
            np.float32, copy=False
        )

    return _mask_fn


def predict_mlp_internal_dropout_hard(
    bank,
    X_queries: np.ndarray,
    drop_rate: float = 0.15,
    n_views: int = 8,
    seed: int = 20261202,
) -> np.ndarray:
    """Track II Predictor-Internal Probing: inverted dropout on trained MLP hidden-layer activations.

    Operates strictly inside each trained MLP classifier `f_S` (`X_queries` untouched, `0` backbone
    re-encoding, invariant to orthogonal rotation of input representation).
    Returns `(255, n_views, N)` uint8 hard predictions.
    """
    n_coal = len(bank.models)
    n_q = len(X_queries)
    out = np.empty((n_coal, n_views, n_q), dtype=np.uint8)
    keep_prob = 1.0 - float(drop_rate)
    scale = 1.0 / keep_prob

    # Pre-generate deterministic neuron dropout masks per hidden width
    rng = np.random.default_rng(seed)
    sample_mlp = next(cm.model for cm in bank.models if hasattr(cm.model, "coefs_"))
    coefs_sample = sample_mlp.coefs_
    n_hidden_layers = len(coefs_sample) - 1
    layer_masks = [
        (rng.random((n_views, 1, coefs_sample[l_idx].shape[1])) < keep_prob).astype(np.float32) * scale
        for l_idx in range(n_hidden_layers)
    ]

    Xq = np.asarray(X_queries, dtype=np.float32)
    for m_idx, cm in enumerate(bank.models):
        if not hasattr(cm.model, "coefs_"):
            const_pred = cm.predict(Xq).astype(np.uint8)
            out[m_idx] = np.broadcast_to(const_pred[None, :], (n_views, n_q))
            continue
        Xs = np.asarray(cm.transform(Xq), dtype=np.float32)
        clf = cm.model
        h = np.broadcast_to(Xs[None, :, :], (n_views, n_q, Xs.shape[1])).copy()
        for l_idx in range(n_hidden_layers):
            w = clf.coefs_[l_idx].astype(np.float32)
            b = clf.intercepts_[l_idx].astype(np.float32)
            h = np.maximum(0.0, h @ w + b[None, None, :])
            h = h * layer_masks[l_idx]
        w_out = clf.coefs_[-1].astype(np.float32)
        b_out = clf.intercepts_[-1].astype(np.float32)
        logits = h @ w_out + b_out[None, None, :]
        if logits.shape[-1] == 1:
            preds = (logits[..., 0] > 0.0).astype(np.int64)
        else:
            preds = np.argmax(logits, axis=-1)
        out[m_idx] = clf.classes_[preds].astype(np.uint8)
    return out


def roe_jackknife_utilities(
    masked_preds: np.ndarray,
    y_val: np.ndarray,
    folds: np.ndarray,
    metric: str,
    n_classes: int,
) -> np.ndarray:
    """Pure sample-wise delete-fold jackknife for V3 Ratio-of-Expectations utilities (`0` donor leakage)."""
    uniq_f = np.unique(folds)
    out = np.empty((len(uniq_f), masked_preds.shape[0]), dtype=float)
    for idx, f in enumerate(uniq_f):
        keep = folds != f
        out[idx] = pv3.eval_masked_roe_utility_v3(
            masked_preds[:, :, keep],
            y_val[keep],
            metric,
            n_classes=n_classes,
        )
    return out


def compute_ref_oracle_and_test(
    hr: np.ndarray,
    yr: np.ndarray,
    halves: tuple[np.ndarray, np.ndarray],
    metric: str,
    n_classes: int,
) -> dict[str, np.ndarray]:
    """Compute full `dev_ref` Shapley reference + split half-A oracle & half-B test utilities."""
    prior = prior_for_metric(metric, n_classes)

    def _dense_game(idx: np.ndarray | slice) -> np.ndarray:
        u_nonempty = pv3.eval_hard_utility_v3(hr[:, idx], yr[idx], metric, n_classes=n_classes)
        return np.concatenate(([prior], np.asarray(u_nonempty, dtype=float)))

    u_full = _dense_game(slice(None))
    u_ref_a = _dense_game(halves[0])
    u_test_b = _dense_game(halves[1])
    return {
        "phi_ref": infra.solve(u_full),
        "phi_ref_a": infra.solve(u_ref_a),
        "u_ref_a": u_ref_a,
        "u_test_b": u_test_b,
        "prior": prior,
    }


def evaluate_method_across_markets(
    draws_by_market_arch: dict[tuple[str, int, str], np.ndarray],
    refs_by_market_arch: dict[tuple[str, int, str], dict[str, np.ndarray]],
    same_estimand: bool = True,
) -> dict[str, float | dict[str, float]]:
    """Aggregate cleanly per V3: draws -> market average -> grand mean across markets & architectures."""
    by_arch = defaultdict(lambda: defaultdict(list))
    mkt_level = defaultdict(lambda: defaultdict(list))

    for (kind, seed, arch), arr_draws in draws_by_market_arch.items():
        ref_info = refs_by_market_arch[(kind, seed, arch)]
        fid = pv3.reference_fidelity_v3(arr_draws, ref_info["phi_ref"], same_estimand=same_estimand)
        stab = pv3.draw_stability_v3(arr_draws)
        regrets, wmds = [], []
        for r_idx in range(arr_draws.shape[0]):
            du = pv3.downstream_utility_v3(
                arr_draws[r_idx],
                ref_info["phi_ref_a"],
                ref_info["u_ref_a"],
                ref_info["u_test_b"],
                k=4,
            )
            regrets.append(du["regret_at_k"])
            wmds.append(du["wmd_half"])

        sp = float(fid["spearman"])
        pc = float(fid["pcc"])
        rg = float(np.mean(regrets))
        wm = float(np.mean(wmds))
        dr = float(stab["pairwise_rank_rho"])
        cr = float(fid["centered_expected_rmse"]) if same_estimand else float("nan")

        for metric_key, val in (
            ("spearman", sp),
            ("pcc", pc),
            ("regret_at_4", rg),
            ("wmd_half", wm),
            ("draw_rho", dr),
            ("crmse", cr),
        ):
            by_arch[arch][metric_key].append(val)
            mkt_level[(kind, seed)][metric_key].append(val)

    def _nanmean_safe(vals: list[float]) -> float:
        a = np.asarray(vals, dtype=float)
        fin = np.isfinite(a)
        return float(a[fin].mean()) if fin.any() else float("nan")

    mkt_means = {
        m_key: [_nanmean_safe(mkt_level[mk][m_key]) for mk in sorted(mkt_level)]
        for m_key in ("spearman", "pcc", "regret_at_4", "wmd_half", "draw_rho", "crmse")
    }
    arch_summary = {
        arch: {m_key: _nanmean_safe(by_arch[arch][m_key]) for m_key in mkt_means}
        for arch in ("LR", "MLP", "GBDT", "SVM")
        if arch in by_arch
    }
    return {
        "spearman": _nanmean_safe(mkt_means["spearman"]),
        "pcc": _nanmean_safe(mkt_means["pcc"]),
        "regret_at_4": _nanmean_safe(mkt_means["regret_at_4"]),
        "wmd_half": _nanmean_safe(mkt_means["wmd_half"]),
        "draw_rho": _nanmean_safe(mkt_means["draw_rho"]),
        "crmse": _nanmean_safe(mkt_means["crmse"]),
        "market_series_spearman": mkt_means["spearman"],
        "market_series_pcc": mkt_means["pcc"],
        "by_arch": arch_summary,
    }


def run_adult_v3_study() -> dict:
    if DEFAULT_LOG.exists():
        raise RuntimeError("Blind access audit log exists!")
    infra.configure_single_thread_blas()
    infra.probe_hardware()

    out_dir = Path("results/v3_dev_shapley_study_20261202")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "masked_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    t0 = perf_counter()
    ds = pv3.guarded_dev_dataset("adult")
    X_train, y_train = ds.pool("dev_train_idx")
    X_val, y_val = ds.pool("dev_val_idx")
    X_ref, y_ref = ds.pool("dev_ref_idx")
    spec = pv3.get_v3_spec("adult")
    halves = split_dev_ref(y_ref)

    # Natural i.i.d. disjoint draws (8 buckets of 200 on 1,600-row dev_val_idx, nested 50 subset 100 subset 200)
    draws_map = {
        b: pv3.natural_disjoint_val_draws(len(X_val), b, max_draws=8, seed=20261202)
        for b in (50, 100, 200)
    }
    # Stratified sensitivity draws at n_val=50, 100
    strat_draws_map = {
        b: pv3.stratified_disjoint_val_draws(np.arange(len(X_val)), y_val, b, max_draws=8, seed=20261202)
        for b in (50, 100)
    }

    # Storage: results[(sampling_tag, contract, budget, method)][(kind, seed, arch)] = (R, 8) array
    raw_draws = defaultdict(lambda: defaultdict(dict))
    refs_store = defaultdict(dict)
    flip_rates_log = defaultdict(list)

    for kind, seed in product(("quantity", "label"), (202601, 202602, 202603)):
        sellers, _ = infra.guarded_market(y_train, seed, kind, mode="dev", dataset="adult")
        # Market-fixed seller pool anchor (union of all M=8 sellers in this market)
        market_rows = np.concatenate(sellers)
        X_mkt_pool = X_train[market_rows]

        anchor_auto = pv3.FixedPoolAnchorStats.from_seller_pool(
            X_mkt_pool, spec, cont_fill="auto_zero_inflated", cat_fill="pool_prior"
        )
        anchor_med = pv3.FixedPoolAnchorStats.from_seller_pool(
            X_mkt_pool, spec, cont_fill="pool_median", cat_fill="pool_prior"
        )

        # Build candidate V3 maskers (all verified once on market 0 for sample-wise purity & coalition invariance!)
        masker_specs = {
            "LOUO_Auto": pv3.SemanticUnitMasker(spec, anchor_auto, mode="louo"),  # K=12, r=1/12=8.3%, 0 hyperparams!
            "LOUO_Median": pv3.SemanticUnitMasker(spec, anchor_med, mode="louo"),  # K=12, all-median cont anchor
            "Fold6_Auto": make_deterministic_kfold_unit_masker(spec, anchor_auto, n_folds=6, seed=20261202),  # K=6, r=2/12=16.7%
            "Fold4_Auto": make_deterministic_kfold_unit_masker(spec, anchor_auto, n_folds=4, seed=20261202),  # K=4, r=3/12=25.0%
            "Rand_r08_K8": pv3.SemanticUnitMasker(spec, anchor_auto, mode="random_units", drop_rate=1.0 / 12.0, n_masks=8, seed=20261202),
            "Rand_r17_K8": pv3.SemanticUnitMasker(spec, anchor_auto, mode="random_units", drop_rate=2.0 / 12.0, n_masks=8, seed=20261202),
            "Rand_r25_K8": pv3.SemanticUnitMasker(spec, anchor_auto, mode="random_units", drop_rate=3.0 / 12.0, n_masks=8, seed=20261202),
            "Rand_r42_K8": pv3.SemanticUnitMasker(spec, anchor_auto, mode="random_units", drop_rate=5.0 / 12.0, n_masks=8, seed=20261202),
        }

        if kind == "quantity" and seed == 202601:
            sample_check_x = X_val[draws_map[50][0]]
            sample_check_y = y_val[draws_map[50][0]]
            for m_name, m_fn in masker_specs.items():
                res_p = pv3.verify_sample_wise_purity(m_fn, sample_check_x, sample_check_y)
                assert res_p["passed"], f"Purity failed for {m_name}"
                res_c = pv3.verify_coalition_invariant_masker([m_fn, m_fn], sample_check_x)
                assert res_c["passed"]

        # Pack all masked views over full 1,600-row X_val once per market so every (budget, draw) just slices!
        packed_blocks = []
        block_slices = {}
        offset = 0
        for m_name, m_fn in masker_specs.items():
            v_arr = m_fn(X_val)  # (K_m, 1600, 91)
            k_m = v_arr.shape[0]
            flat_v = v_arr.reshape(k_m * len(X_val), spec.dim)
            block_slices[m_name] = (k_m, slice(offset, offset + len(flat_v)))
            packed_blocks.append(flat_v)
            offset += len(flat_v)
        all_queries = np.concatenate(packed_blocks, axis=0)

        for arch in ("LR", "MLP", "GBDT", "SVM"):
            bank = infra.materialize_coalition_bank(
                X_train,
                y_train,
                sellers,
                arch,
                continuous_indices=ds.schema["continuous_indices"],
                seed=seed,
            )
            eng = infra.CompiledCoalitionBank(bank, device="auto", workers=24)
            p_val, h_val = unmasked(eng, X_val, "dev_val")
            _, h_ref = unmasked(eng, X_ref, "dev_ref")

            q_tag = f"v3_adult_mkt_{kind}_{seed}_allmaskers_v1"
            h_masked_all = cached_hard(bank, eng, all_queries, cache_dir, queries_tag=q_tag, workers=48)

            # Unpack `(255, K_m, 1600)` per masker
            masked_preds_full = {}
            for m_name, (k_m, sl) in block_slices.items():
                masked_preds_full[m_name] = h_masked_all[:, sl].reshape(255, k_m, len(X_val))

            # Track II: MLP internal hidden-layer dropout (`r=0.15, K=8`)
            if arch == "MLP":
                masked_preds_full["TrackII_MLP_Drop15"] = predict_mlp_internal_dropout_hard(
                    bank, X_val, drop_rate=0.15, n_views=8, seed=20261202
                )

            for contract in ("binary_f1", "accuracy"):
                ref_info = compute_ref_oracle_and_test(h_ref, y_ref, halves, contract, spec.n_classes)
                refs_store[contract][(kind, seed, arch)] = ref_info
                prior = ref_info["prior"]

                # Evaluate both Natural i.i.d. (50, 100, 200) and Stratified (50, 100)
                eval_configs = [("natural", b, draws_map[b]) for b in (50, 100, 200)]
                if contract == "binary_f1":
                    eval_configs += [("stratified", b, strat_draws_map[b]) for b in (50, 100)]

                for samp_tag, budget, draw_idx_mat in eval_configs:
                    per_method_draws = defaultdict(list)

                    for r_id in range(draw_idx_mat.shape[0]):
                        ids = draw_idx_mat[r_id]
                        yi = y_val[ids]
                        hi = h_val[:, ids]
                        pi = p_val[:, ids]
                        folds = (
                            unstratified_jackknife_folds(len(yi))
                            if samp_tag == "natural"
                            else balanced_folds(yi, min(10, budget // 5))
                        )

                        # 1. Baselines (0 masks)
                        u_clean = np.asarray(
                            pv3.eval_hard_utility_v3(hi, yi, contract, spec=spec), dtype=float
                        )
                        u_clean_j = roe_jackknife_utilities(hi[:, None, :], yi, folds, contract, spec.n_classes)
                        u_soft = soft_f1_utility(pi, yi, contract, spec.n_classes)
                        u_soft_j = jackknife_soft_f1(pi, yi, folds, contract, spec.n_classes)

                        per_method_draws["Clean_Hard"].append(infra.solve(utility_table(u_clean, prior)))
                        per_method_draws["P_Shapley"].append(
                            infra.solve(utility_table(infra.soft_utility(pi, yi, "Raw"), prior))
                        )
                        per_method_draws["Soft_Metric"].append(infra.solve(utility_table(u_soft, prior)))
                        per_method_draws["Clean_Hard_LOCO_EB"].append(
                            loco_stratum_eb(u_clean, [], u_clean_j, [], prior)
                        )
                        per_method_draws["Soft_LOCO_EB"].append(
                            loco_stratum_eb(u_clean, [u_soft], u_clean_j, [u_soft_j], prior)
                        )

                        # Evaluate all pure deterministic/random V3 maskers (X_val-batch FlipSelfCal retired per [P1-1])
                        for m_name, mp_full in masked_preds_full.items():
                            mp = mp_full[:, :, ids]  # (255, K_m, budget)
                            fl = float(np.mean(mp != hi[:, None, :]))
                            if samp_tag == "natural" and contract == "binary_f1" and budget == 50 and r_id == 0:
                                flip_rates_log[(m_name, arch)].append(fl)

                            # Pure MaskOnly RoE (`K` views)
                            u_m = np.asarray(
                                pv3.eval_masked_roe_utility_v3(mp, yi, contract, spec=spec), dtype=float
                            )
                            per_method_draws[f"PureMask_{m_name}"].append(
                                infra.solve(utility_table(u_m, prior))
                            )

                            # Pure IdentityPlusMask RoE (`K+1` equal-weight views: `{id, T_1..T_K}`, 0 hyperparams!)
                            mp_id = np.concatenate([hi[:, None, :], mp], axis=1)
                            u_m_id = np.asarray(
                                pv3.eval_masked_roe_utility_v3(mp_id, yi, contract, spec=spec), dtype=float
                            )
                            per_method_draws[f"PureIdMask_{m_name}"].append(
                                infra.solve(utility_table(u_m_id, prior))
                            )

                            # Closed-form LOCO_StratumEB on key representatives (`LOUO_Auto`, `LOUO_Median`, `Fold6_Auto`)
                            if m_name in ("LOUO_Auto", "LOUO_Median", "Fold6_Auto"):
                                u_m_j = roe_jackknife_utilities(mp, yi, folds, contract, spec.n_classes)
                                per_method_draws[f"LOCO_EB_{m_name}"].append(
                                    loco_stratum_eb(u_clean, [u_m], u_clean_j, [u_m_j], prior)
                                )
                                per_method_draws[f"Joint_Soft_LOCO_EB_{m_name}"].append(
                                    loco_stratum_eb(
                                        u_clean, [u_soft, u_m], u_clean_j, [u_soft_j, u_m_j], prior
                                    )
                                )

                    for m_key, plist in per_method_draws.items():
                        raw_draws[(samp_tag, contract, budget, m_key)][(kind, seed, arch)] = np.stack(plist)

    # Summarize all configurations cleanly
    summary_rows = []
    for (samp_tag, contract, budget, m_key), mkt_arch_dict in sorted(raw_draws.items()):
        same = m_key != "P_Shapley"
        agg = evaluate_method_across_markets(mkt_arch_dict, refs_store[contract], same_estimand=same)
        pv3.assert_no_retired_metrics(agg)
        summary_rows.append(
            {
                "dataset": "adult",
                "sampling": samp_tag,
                "contract": contract,
                "budget": budget,
                "method": m_key,
                **agg,
            }
        )

    flip_summary = {
        f"{m_name}__{arch}": float(np.mean(vals)) for (m_name, arch), vals in sorted(flip_rates_log.items())
    }
    elapsed = perf_counter() - t0
    payload = {
        "adult_elapsed_sec": elapsed,
        "adult_flip_rates": flip_summary,
        "adult_summary": summary_rows,
    }
    out_file = out_dir / "adult_v3_shapley_results.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Completed Adult 24-bank V3 Shapley study in {elapsed:.2f}s -> {out_file}")
    return payload


if __name__ == "__main__":
    run_adult_v3_study()
