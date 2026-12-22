"""Workstream 4 (Post-Audit Hardened):
Part A — 6 Extreme Stress Sandboxes (`s1..s6`, seeds 202601..202603):
  Tests extreme 10% F1 imbalance, missing validation class, duplicate columns, 0.92 equicorrelated block,
  512d orthogonal rotation Q sensitivity, and single-class degenerate coalition using LOCO Stratum-EB + fold-isolated jackknife.
Part B — 4+1 Adverse / Malicious Seller Counterfactuals (`duplicate`, `random_features`, `shuffle`, `flip`, `redundant`):
  Tests inflation_plus, relconch, detection_auroc, delta_u_clean with V2-prior Data-OOB (`[P0-3]`) and 100% buyer-side MaskVal (`[P2-2]`).
Part C — M=14 Permutation-MC Scaling + CaShCache 4-Cell Matrix & Anytime #Train Pareto Curve:
  Scored against STRICTLY INDEPENDENT high-budget / exact references (`[P0-1]`) + `Shrinkage_Stratum03` stopping control (`[P1-6]`).
"""

from dataclasses import replace as dc_replace
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import exp_infra as infra
import numpy as np
from benchmark_v2.loader import SCENARIOS, load_sandbox
from benchmark_v2.market_synth import counterfactual_market
from exp_infra import metrics_v2 as m
from exp_infra.access_guard import DEFAULT_LOG

from .audited_method import (
    exact_shapley_any_m,
    loco_stratum_eb,
    make_buyer_clean_views,
    masked_utility_and_jackknife,
    prior_for_metric,
    sampled_loco_stratum_eb,
)
from .baselines_g4_g5 import data_oob_valuations, kairos_valuations, volume_valuations
from .estimators import shrinkage_only, utility_table
from .explore_ws1b_stratum_audit import (
    jackknife_soft_f1,
    jackknife_utilities,
    soft_f1_utility,
)
from .fast_predict import predict_hard_only, unmasked
from .masks import fit_distance_spec, point_scores
from .splits import balanced_folds, build_dev_buckets, split_dev_ref


def eval_sandbox_game(x_tr, y_tr, x_v, y_v, x_r, y_r, sellers, model_kind, metric, n_classes, cont_indices, seed, hw):
    """Run one sandbox game with LOCO Stratum-EB + fold-isolated donor jackknife (`[P1-1]`, `[P1-3]`)."""
    bank = infra.materialize_coalition_bank(
        x_tr,
        y_tr,
        sellers,
        model_kind,
        continuous_indices=cont_indices,
        seed=seed,
        workers=min(hw.physical_cores, 24),
        cache_dir=None,
        n_classes=n_classes,
    )
    engine = infra.CompiledCoalitionBank(bank, device="auto", workers=16)
    p_v, h_v = engine.evaluate(x_v)
    _, h_r = engine.evaluate(x_r)

    prior = prior_for_metric(metric, n_classes)
    phi_ref = infra.solve(utility_table(infra.hard_utility(h_r, y_r, metric, n_classes), prior))

    u_hard = infra.hard_utility(h_v, y_v, metric, n_classes)
    folds = balanced_folds(y_v, min(10, max(3, len(y_v) // 5)))
    pts_hard = point_scores(h_v, y_v, metric, n_classes)
    uh_jack = jackknife_utilities(pts_hard, folds, metric)

    u_sf1 = soft_f1_utility(p_v, y_v, metric, n_classes)
    usf1_jack = jackknife_soft_f1(p_v, y_v, folds, metric, n_classes)

    schema_collin = {"continuous_indices": list(cont_indices), "onehot_groups": {}, "channel_blocks": []}
    if not cont_indices and x_tr.shape[1] == 512:
        schema_collin["channel_blocks"] = [[i, i + 32] for i in range(0, 512, 32)]

    # Compare 1) Independent coordinate blocks (corr_thresh > 1) vs 2) Buyer-side Spearman collinear blocks (`corr_thresh=0.70`)
    v_collin, don_c, c_blocks = make_buyer_clean_views(x_v, y_v, schema_collin, k_views=4, rate=0.15, seed=seed)
    # Independent baseline: force singleton blocks by treating each column as its own [c, c+1] block
    schema_indep = {
        "continuous_indices": [],
        "onehot_groups": {},
        "channel_blocks": schema_collin["channel_blocks"] or [[c, c + 1] for c in range(x_v.shape[1])],
    }
    v_indep, don_i, _ = make_buyer_clean_views(x_v, y_v, schema_indep, k_views=4, rate=0.15, seed=seed)

    q_all = np.concatenate([v_indep.reshape(-1, x_v.shape[1]), v_collin.reshape(-1, x_v.shape[1])])
    h_q = predict_hard_only(bank, engine, q_all, workers=24)
    vp_indep, vp_collin = [pt.reshape(len(h_v), 4, len(y_v)).transpose(1, 0, 2) for pt in np.split(h_q, 2, axis=1)]

    um_i, umj_i = masked_utility_and_jackknife(h_v, vp_indep, don_i, y_v, folds, metric, n_classes)
    um_c, umj_c = masked_utility_and_jackknife(h_v, vp_collin, don_c, y_v, folds, metric, n_classes)

    m_cnt = len(sellers)
    out_phi = {
        "Vanilla_Hard": infra.solve(utility_table(u_hard, prior)),
        "Hard_LOCO_StratumEB": loco_stratum_eb(u_hard, [], uh_jack, [], prior, m_sellers=m_cnt),
        "Soft_LOCO_StratumEB": loco_stratum_eb(u_hard, [u_sf1], uh_jack, [usf1_jack], prior, m_sellers=m_cnt),
        "P_Shapley_Raw": infra.solve(utility_table(infra.soft_utility(p_v, y_v, "Raw"), prior)),
        "Mask_IndepSame15_Raw": infra.solve(utility_table(um_i, prior)),
        "Mask_IndepSame15_LOCO_EB": loco_stratum_eb(u_hard, [um_i], uh_jack, [umj_i], prior, m_sellers=m_cnt),
        "Mask_CollinSame15_Raw": infra.solve(utility_table(um_c, prior)),
        "Mask_CollinSame15_LOCO_EB": loco_stratum_eb(u_hard, [um_c], uh_jack, [umj_c], prior, m_sellers=m_cnt),
        "Joint_CollinSame15_LOCO_EB": loco_stratum_eb(
            u_hard, [u_sf1, um_c], uh_jack, [usf1_jack, umj_c], prior, m_sellers=m_cnt
        ),
    }
    return phi_ref, out_phi, c_blocks


def run_part_a_sandboxes(hw):
    print("\n--- Running WS4 Part A: 6 Stress Sandboxes (Audited LOCO + Fold-Isolated Jackknife) ---", flush=True)
    cifar_ds = infra.GuardedDataset("cifar10", mode="dev")
    cifar_tr_x, cifar_tr_y = cifar_ds.pool("dev_train_idx")
    cifar_v_x, _ = cifar_ds.pool("dev_val_idx")
    cifar_r_x, _ = cifar_ds.pool("dev_ref_idx")
    tr_map = {int(r): i for i, r in enumerate(cifar_ds.indices("dev_train_idx"))}
    v_map = {int(r): i for i, r in enumerate(cifar_ds.indices("dev_val_idx"))}
    r_map = {int(r): i for i, r in enumerate(cifar_ds.indices("dev_ref_idx"))}

    rows = []
    rot_diffs = defaultdict(list)

    for scen in SCENARIOS:
        for seed in (202601, 202602, 202603):
            sb = load_sandbox(scen, seed)
            if scen in ("s2_missing_class_fold", "s6_single_class_coalition"):
                x_v = cifar_v_x[[v_map[int(r)] for r in sb["row_val"]]]
                y_v = sb["y_val"]
                x_r = cifar_r_x[[r_map[int(r)] for r in sb["row_ref"]]]
                y_r = sb["y_ref"]
                if scen == "s2_missing_class_fold":
                    x_tr = cifar_tr_x[[tr_map[int(r)] for r in sb["row_train"]]]
                    y_tr = sb["y_train"]
                    sellers, _ = infra.guarded_market(
                        y_tr, seed, "quantity", mode="dev", dataset="synthetic", m=8, per_seller=37, minimum=15
                    )
                else:
                    s0_rows = np.array([tr_map[int(r)] for r in sb["row_train"]])
                    rest_pool = np.setdiff1d(np.arange(len(cifar_tr_y)), s0_rows)
                    sub_sellers, _ = infra.guarded_market(
                        cifar_tr_y[rest_pool], seed, "quantity", mode="dev", dataset="synthetic", m=7, per_seller=60, minimum=20
                    )
                    other_rows = np.concatenate([rest_pool[s] for s in sub_sellers])
                    offsets = [30]
                    for s in sub_sellers:
                        offsets.append(offsets[-1] + len(s))
                    sellers = [np.arange(0, 30)] + [np.arange(offsets[i], offsets[i + 1]) for i in range(7)]
                    x_tr = np.vstack([cifar_tr_x[s0_rows], cifar_tr_x[other_rows]])
                    y_tr = np.r_[sb["y_train"], cifar_tr_y[other_rows]]
                metric, n_classes, cont = "accuracy", 10, []
            else:
                x_tr, y_tr = sb["x_train"], sb["y_train"]
                x_v, y_v = sb["x_val"], sb["y_val"]
                x_r, y_r = sb["x_ref"], sb["y_ref"]
                sellers, _ = infra.guarded_market(
                    y_tr, seed, "quantity", mode="dev", dataset="synthetic", m=8, per_seller=37, minimum=15
                )
                n_classes = 2
                metric = "binary_f1" if scen in ("s1_imbalance10_f1", "s3_duplicate_columns") else "accuracy"
                cont = [] if scen == "s5_orthogonal_rotation" else list(range(x_tr.shape[1]))

            for model_kind in ("LR", "GBDT"):
                phi_ref, out_phi, c_blocks = eval_sandbox_game(
                    x_tr, y_tr, x_v, y_v, x_r, y_r, sellers, model_kind, metric, n_classes, cont, seed, hw
                )
                for mname, phi in out_phi.items():
                    assert np.all(np.isfinite(phi)), f"Non-finite SV in {scen} {seed} {model_kind} {mname}"
                    fid = m.fidelity(phi, phi_ref)
                    rows.append(
                        dict(
                            scenario=scen,
                            seed=seed,
                            model=model_kind,
                            method=mname,
                            collinear_blocks=len(c_blocks),
                            pcc=float(fid["pcc"]) if np.isfinite(fid["pcc"]) else None,
                            spearman=float(fid["spearman"]) if np.isfinite(fid["spearman"]) else None,
                            centered_rmse=None if mname == "P_Shapley_Raw" else float(fid["centered_rmse"]),
                        )
                    )
                if scen == "s5_orthogonal_rotation" and model_kind == "LR":
                    _, orig_phi, _ = eval_sandbox_game(
                        sb["original_train"], y_tr, sb["original_val"], y_v, sb["original_ref"], y_r,
                        sellers, model_kind, metric, n_classes, cont, seed, hw
                    )
                    for mname in out_phi:
                        rot_diffs[mname].append(float(np.linalg.norm(out_phi[mname] - orig_phi[mname])))
        print(f"  Sandbox {scen} completed.", flush=True)

    grp = defaultdict(list)
    for r in rows:
        grp[r["scenario"], r["method"]].append(r)
    sb_summary = [
        dict(
            scenario=sc,
            method=mn,
            centered_rmse=float(np.mean([x["centered_rmse"] for x in items if x["centered_rmse"] is not None]))
            if any(x["centered_rmse"] is not None for x in items)
            else None,
            pcc=float(np.mean([x["pcc"] for x in items if x["pcc"] is not None]))
            if any(x["pcc"] is not None for x in items)
            else None,
            spearman=float(np.mean([x["spearman"] for x in items if x["spearman"] is not None]))
            if any(x["spearman"] is not None for x in items)
            else None,
        )
        for (sc, mn), items in sorted(grp.items())
    ]
    rot_summary = {k: float(np.mean(v)) for k, v in sorted(rot_diffs.items())}
    return sb_summary, rot_summary


def run_part_b_adverse(hw):
    print("\n--- Running WS4 Part B: 4+1 Adverse Seller Counterfactuals (V2-Prior DataOOB + 100% Buyer-Side MaskVal) ---", flush=True)
    adv_rows = []
    for dataset in ("adult", "cifar10"):
        data = infra.GuardedDataset(dataset, mode="dev")
        train, ytrain = data.pool("dev_train_idx")
        x_val_all, y_val_all = data.pool("dev_val_idx")
        xr, yr = data.pool("dev_ref_idx")
        cont = data.schema["continuous_indices"]
        n_classes = len(data.schema["class_counts"])
        metric = "binary_f1" if dataset == "adult" else "accuracy"
        prior = prior_for_metric(metric, n_classes)
        buckets = build_dev_buckets(y_val_all, budgets=[100])
        halves = split_dev_ref(yr)

        attacks = ["duplicate", "random_features", "shuffle", "flip"]
        if dataset == "adult":
            attacks.append("redundant")

        for seed in (202601, 202602):
            sellers, _ = infra.guarded_market(ytrain, seed, "quantity", mode="dev", dataset=dataset)
            for model in ("LR", "GBDT"):
                bank_clean = infra.materialize_coalition_bank(
                    train, ytrain, sellers, model, continuous_indices=cont, seed=seed, workers=hw.physical_cores
                )
                eng_clean = infra.CompiledCoalitionBank(bank_clean, device="auto", workers=16)
                p_v_clean, h_v_clean = unmasked(eng_clean, x_val_all, "dev_val")
                _, h_r_clean = unmasked(eng_clean, xr, "dev_ref")
                u_ref_clean = utility_table(infra.hard_utility(h_r_clean[:, halves[0]], yr[halves[0]], metric, n_classes), prior)
                sv_before_ref = infra.solve(u_ref_clean)

                def eval_market_methods(x_tr_c, y_tr_c, bank_c, eng_c, pv_c, hv_c):
                    # V2-compliant DataOOB with prior baseline b_0 (`[P0-3]`)!
                    oob = data_oob_valuations(
                        x_tr_c, y_tr_c, sellers, cont, n_classes=n_classes, n_trees=150, seed=seed
                    )["DataOOB_Sum"]
                    vol = volume_valuations(x_tr_c, sellers, cont)["Volume_RidgeLogDet"]
                    spec_tm = fit_distance_spec(x_tr_c, data.schema)

                    b_sub = buckets[:4]
                    q_list, meta_list = [], []
                    off = 0
                    for b_id, bkt in enumerate(b_sub):
                        ids = bkt[100]
                        # 1) Seller-donor baseline (`TrainMarginal`) uses `x_tr_c`
                        tm_views = np.stack(
                            list(
                                infra.MaskProber(
                                    x_tr_c,
                                    onehot_groups=spec_tm["onehot_groups"],
                                    channel_blocks=spec_tm["channel_blocks"],
                                    unit_sphere=spec_tm["is_sphere"],
                                    seed=seed + b_id,
                                ).views(x_val_all[ids], k=4, rate=0.15, fill="marginal")
                            )
                        )
                        # 2) 100% Buyer-Side `make_buyer_clean_views`: ZERO `x_tr_c` access even for collinear blocks (`[P2-2]`)!
                        bc_views, bc_don, _ = make_buyer_clean_views(
                            x_val_all[ids], y_val_all[ids], data.schema, k_views=4, rate=0.15, seed=20261202 + b_id
                        )
                        st = off
                        for arr in (tm_views, bc_views):
                            rows_q = arr.reshape(-1, x_val_all.shape[1])
                            q_list.append(rows_q)
                            off += len(rows_q)
                        meta_list.append((b_id, ids, bc_don, slice(st, off)))

                    hq = predict_hard_only(bank_c, eng_c, np.concatenate(q_list), workers=24)
                    acc_phi = defaultdict(list)
                    acc_phi["DataOOB_Sum"] = [oob] * len(b_sub)
                    acc_phi["Volume_RidgeLogDet"] = [vol] * len(b_sub)

                    for b_id, ids, bc_don, sl in meta_list:
                        yi = y_val_all[ids]
                        hi = hv_c[:, ids]
                        pi = pv_c[:, ids]
                        folds = balanced_folds(yi, 10)
                        u_h = infra.hard_utility(hi, yi, metric, n_classes)
                        uh_j = jackknife_utilities(point_scores(hi, yi, metric, n_classes), folds, metric)
                        u_sf = soft_f1_utility(pi, yi, metric, n_classes)
                        usf_j = jackknife_soft_f1(pi, yi, folds, metric, n_classes)

                        pts_2 = [pt.reshape(len(hi), 4, 100).transpose(1, 0, 2) for pt in np.split(hq[:, sl], 2, axis=1)]
                        u_tm = np.mean([infra.hard_utility(v, yi, metric, n_classes) for v in pts_2[0]], axis=0)
                        u_bc, ubc_j = masked_utility_and_jackknife(hi, pts_2[1], bc_don, yi, folds, metric, n_classes)

                        kv = kairos_valuations(
                            x_tr_c, y_tr_c, x_val_all[ids], yi, sellers, n_classes, cont, seed=seed + b_id, with_coalition_sv=False
                        )["KAIROS_Native_Sum"]

                        acc_phi["Vanilla_Hard"].append(infra.solve(utility_table(u_h, prior)))
                        acc_phi["Hard_LOCO_StratumEB"].append(loco_stratum_eb(u_h, [], uh_j, [], prior))
                        acc_phi["Soft_LOCO_StratumEB"].append(loco_stratum_eb(u_h, [u_sf], uh_j, [usf_j], prior))
                        acc_phi["P_Shapley_Raw"].append(infra.solve(utility_table(infra.soft_utility(pi, yi, "Raw"), prior)))
                        acc_phi["KAIROS_Native_Sum"].append(kv)
                        acc_phi["TrainMarginal_Uncal"].append(infra.solve(utility_table(u_tm, prior)))
                        acc_phi["BuyerClean15_Raw"].append(infra.solve(utility_table(u_bc, prior)))
                        acc_phi["BuyerClean15_LOCO_StratumEB"].append(loco_stratum_eb(u_h, [u_bc], uh_j, [ubc_j], prior))
                        acc_phi["Joint_LOCO_StratumEB"].append(
                            loco_stratum_eb(u_h, [u_sf, u_bc], uh_j, [usf_j, ubc_j], prior)
                        )
                    return acc_phi

                orig_draws = eval_market_methods(train, ytrain, bank_clean, eng_clean, p_v_clean, h_v_clean)

                for atk in attacks:
                    redundant_cols = (0, 4) if (atk == "redundant" and dataset == "adult") else ()
                    ref_fn_cache = {}

                    def ref_sv_fn(x_cand, y_cand, s_cand):
                        if x_cand is train and y_cand is ytrain:
                            return sv_before_ref
                        b_tmp = infra.materialize_coalition_bank(
                            x_cand, y_cand, s_cand, model, continuous_indices=cont, seed=seed,
                            workers=hw.physical_cores, cache_dir=None
                        )
                        e_tmp = infra.CompiledCoalitionBank(b_tmp, device="auto", workers=16)
                        _, hr_tmp = e_tmp.evaluate(xr)
                        ref_fn_cache["bank"] = (b_tmp, e_tmp, hr_tmp)
                        return infra.solve(
                            utility_table(infra.hard_utility(hr_tmp[:, halves[0]], yr[halves[0]], metric, n_classes), prior)
                        )

                    x_adv, y_adv, audit = counterfactual_market(
                        train, ytrain, sellers, atk, data.schema, ref_sv_fn, seed=seed + 77, eta=0.3, count=1, redundant=redundant_cols
                    )
                    b_adv, e_adv, hr_adv = ref_fn_cache["bank"]
                    pv_adv, hv_adv = e_adv.evaluate(x_val_all)
                    u_eval_b = utility_table(infra.hard_utility(hr_adv[:, halves[1]], yr[halves[1]], metric, n_classes), prior)
                    adv_draws = eval_market_methods(x_adv, y_adv, b_adv, e_adv, pv_adv, hv_adv)
                    targets = audit["sellers"]
                    ref_shift = float(
                        (audit["sv_after"][targets] - audit["sv_before"][targets])[0]
                        / max(abs(audit["sv_before"][targets][0]), 0.05 * np.mean(abs(audit["sv_before"])))
                    )

                    for mname in orig_draws:
                        per_b = [
                            m.adverse(o_phi, a_phi, targets, u_eval_b)
                            for o_phi, a_phi in zip(orig_draws[mname], adv_draws[mname])
                        ]
                        adv_rows.append(
                            dict(
                                dataset=dataset,
                                seed=seed,
                                model=model,
                                attack=atk,
                                method=mname,
                                true_ref_rel_shift=ref_shift,
                                inflation_plus=float(np.mean([x["inflation_plus"][0] for x in per_b])),
                                relconch=float(np.mean([x["relconch"][0] for x in per_b])),
                                detection_auroc=float(
                                    np.mean([x["detection_auroc"] for x in per_b if np.isfinite(x["detection_auroc"])])
                                ),
                                delta_u_clean=float(np.mean([x["delta_u_clean"] for x in per_b])),
                            )
                        )
                print(f"  Adverse done: {dataset} {seed} {model}", flush=True)

    grp = defaultdict(list)
    for r in adv_rows:
        grp[r["dataset"], r["attack"], r["method"]].append(r)
    return [
        dict(
            dataset=ds,
            attack=atk,
            method=mn,
            true_ref_rel_shift=float(np.mean([x["true_ref_rel_shift"] for x in items])),
            inflation_plus=float(np.mean([x["inflation_plus"] for x in items])),
            relconch=float(np.mean([x["relconch"] for x in items])),
            detection_auroc=float(np.mean([x["detection_auroc"] for x in items])),
            delta_u_clean=float(np.mean([x["delta_u_clean"] for x in items])),
        )
        for (ds, atk, mn), items in sorted(grp.items())
    ]


def make_stratum_shrinkage_control(u_hard_map: dict[int, float], m_sellers: int = 14, alpha: float = 0.30) -> dict[int, float]:
    """V2 `[Blocker-6]` Shrinkage-Only stopping negative control (`[P1-6]`):
    Shrinks interior coalition utilities toward observed stratum means by `alpha` while preserving endpoints `u(0), u(M)`.
    """
    by_k: dict[int, list[int]] = defaultdict(list)
    for s in u_hard_map:
        if 0 < s < (1 << m_sellers):
            by_k[s.bit_count()].append(s)
    out = dict(u_hard_map)
    for k, k_masks in by_k.items():
        mu_k = float(np.mean([u_hard_map[s] for s in k_masks]))
        for s in k_masks:
            out[s] = (1.0 - alpha) * u_hard_map[s] + alpha * mu_k
    return out


def run_part_c_scaling_m14(hw):
    print("\n--- Running WS4 Part C: M=14 Scaling Against STRICTLY INDEPENDENT High-Budget/Exact Reference (`[P0-1]`) ---", flush=True)
    m_sellers = 14
    p_max = 84  # 6 * M candidate permutations
    checkpoints_p = (14, 28, 42, 56, 70, 84)
    pareto_rows = []
    stopping_rows = []
    ref_rel_rows = []

    for dataset in ("adult", "cifar10"):
        data = infra.GuardedDataset(dataset, mode="dev")
        train, ytrain = data.pool("dev_train_idx")
        x_val_all, y_val_all = data.pool("dev_val_idx")
        xr, yr = data.pool("dev_ref_idx")
        cont = data.schema["continuous_indices"]
        n_classes = len(data.schema["class_counts"])
        metric = "binary_f1" if dataset == "adult" else "accuracy"
        prior = prior_for_metric(metric, n_classes)
        buckets = build_dev_buckets(y_val_all, budgets=[50, 100])[:4]
        halves = split_dev_ref(yr)

        for kind, seed in product(("quantity", "label"), (202601, 202602)):
            sellers, _ = infra.guarded_market(
                ytrain, seed, kind, mode="dev", dataset=dataset, m=m_sellers, per_seller=170, minimum=30
            )
            # Candidate stream (`seed + 500`) — NEVER touched by `phi_ref`!
            cand_perms = list(infra.permutation_stream(m_sellers, p_max, seed + 500))
            cand_masks = set()
            for order in cand_perms:
                s = 0
                for j in order:
                    s |= 1 << int(j)
                    cand_masks.add(s)
            cand_masks = sorted(cand_masks)

            # Disjoint high-budget Stratified-MC reference stream (`seed + 99999`, P_ref = 364 = 26 * M, exact multiple of 14!) for GBDT
            ref_perms_gbdt = list(infra.permutation_stream(m_sellers, 364, seed + 99999))
            ref_masks_gbdt = set()
            for p_idx, order in enumerate(ref_perms_gbdt, 1):
                for i in range(m_sellers):
                    k = (p_idx - 1 + i) % m_sellers
                    preds = [int(j) for j in order if j != i][:k]
                    sb_m = sum(1 << j for j in preds)
                    ref_masks_gbdt.add(sb_m)
                    ref_masks_gbdt.add(sb_m | (1 << i))
            ref_masks_gbdt.discard(0)

            for model in ("LR", "GBDT"):
                if model == "LR":
                    # EXACT 2^14 - 1 = 16,383 coalition enumeration on `dev_ref` -> ZERO reference MC variance!
                    all_masks = list(range(1, 1 << m_sellers))
                    bank_full = infra.materialize_coalition_bank(
                        train, ytrain, sellers, "LR", continuous_indices=cont, seed=seed,
                        masks=all_masks, workers=hw.physical_cores, cache_dir=None
                    )
                    eng_full = infra.CompiledCoalitionBank(bank_full, device="auto", workers=24)
                    _, hr_full = eng_full.evaluate(xr)
                    phi_ref = exact_shapley_any_m(
                        utility_table(infra.hard_utility(hr_full, yr, metric, n_classes), prior)
                    )
                    phi_ref_a = exact_shapley_any_m(
                        utility_table(infra.hard_utility(hr_full[:, halves[0]], yr[halves[0]], metric, n_classes), prior)
                    )
                    phi_ref_b = exact_shapley_any_m(
                        utility_table(infra.hard_utility(hr_full[:, halves[1]], yr[halves[1]], metric, n_classes), prior)
                    )
                    ref_rel_rows.append(
                        dict(dataset=dataset, kind=kind, seed=seed, model="LR", ref_mode="exact_16384", split_half_pcc=float(m.pcc(phi_ref_a, phi_ref_b)))
                    )
                    # Extract candidate bank subset for fast validation queries
                    cand_idx = [s - 1 for s in cand_masks]
                    pv_all, hv_all = eng_full.evaluate(x_val_all)
                    pv_all, hv_all = pv_all[cand_idx], hv_all[cand_idx]
                    bank = dc_replace(
                        bank_full,
                        masks=tuple(cand_masks),
                        models=[bank_full.models[i] for i in cand_idx],
                        signature=f"{bank_full.signature}_cand{len(cand_masks)}",
                    )
                    engine = infra.CompiledCoalitionBank(bank, device="auto", workers=24)
                else:
                    # GBDT: union of disjoint `ref_masks_gbdt` and `cand_masks` materialized in one LPT pass,
                    # scored strictly separately (`ref_perms_gbdt` for `phi_ref`, `cand_perms` for candidates)!
                    union_masks = sorted(set(cand_masks) | ref_masks_gbdt)
                    bank_u = infra.materialize_coalition_bank(
                        train, ytrain, sellers, "GBDT", continuous_indices=cont, seed=seed,
                        masks=union_masks, workers=hw.physical_cores, cache_dir=None
                    )
                    eng_u = infra.CompiledCoalitionBank(bank_u, device="auto", workers=24)
                    _, hr_u = eng_u.evaluate(xr)
                    u_ref_all = infra.hard_utility(hr_u, yr, metric, n_classes)
                    u_ref_a = infra.hard_utility(hr_u[:, halves[0]], yr[halves[0]], metric, n_classes)
                    u_ref_b = infra.hard_utility(hr_u[:, halves[1]], yr[halves[1]], metric, n_classes)
                    map_ref = {0: prior, **{s: float(u_ref_all[i]) for i, s in enumerate(bank_u.masks)}}
                    map_a = {0: prior, **{s: float(u_ref_a[i]) for i, s in enumerate(bank_u.masks)}}
                    map_b = {0: prior, **{s: float(u_ref_b[i]) for i, s in enumerate(bank_u.masks)}}
                    phi_ref = infra.sample_game(m_sellers, lambda s: map_ref[s], ref_perms_gbdt, method="stratified")[-1]["phi"]
                    phi_ref_a = infra.sample_game(m_sellers, lambda s: map_a[s], ref_perms_gbdt[:182], method="stratified")[-1]["phi"]
                    phi_ref_b = infra.sample_game(m_sellers, lambda s: map_b[s], ref_perms_gbdt[182:], method="stratified")[-1]["phi"]
                    ref_rel_rows.append(
                        dict(dataset=dataset, kind=kind, seed=seed, model="GBDT", ref_mode="indep_strat364", split_half_pcc=float(m.pcc(phi_ref_a, phi_ref_b)))
                    )
                    u_pos = {s: i for i, s in enumerate(bank_u.masks)}
                    cand_idx = [u_pos[s] for s in cand_masks]
                    bank = dc_replace(
                        bank_u,
                        masks=tuple(cand_masks),
                        models=[bank_u.models[i] for i in cand_idx],
                        signature=f"{bank_u.signature}_cand{len(cand_masks)}",
                    )
                    engine = infra.CompiledCoalitionBank(bank, device="auto", workers=24)
                    pv_all, hv_all = engine.evaluate(x_val_all)

                mask_to_idx = {s: i for i, s in enumerate(bank.masks)}

                for n_bud in (50, 100):
                    for b_id, bkt in enumerate(buckets):
                        ids = bkt[n_bud]
                        yi = y_val_all[ids]
                        hi = hv_all[:, ids]
                        pi = pv_all[:, ids]
                        folds = balanced_folds(yi, min(10, n_bud // 5))

                        bc_views, bc_don, _ = make_buyer_clean_views(
                            x_val_all[ids], yi, data.schema, k_views=4, rate=0.15, seed=20261202 + b_id
                        )
                        hq_bc = predict_hard_only(bank, engine, bc_views.reshape(-1, x_val_all.shape[1]), workers=24)
                        vp_bc = hq_bc.reshape(len(hi), 4, n_bud).transpose(1, 0, 2)

                        u_hard_vec = infra.hard_utility(hi, yi, metric, n_classes)
                        uh_j = jackknife_utilities(point_scores(hi, yi, metric, n_classes), folds, metric)
                        u_mask_vec, um_j = masked_utility_and_jackknife(hi, vp_bc, bc_don, yi, folds, metric, n_classes)
                        u_soft_vec = soft_f1_utility(pi, yi, metric, n_classes)
                        usf_j = jackknife_soft_f1(pi, yi, folds, metric, n_classes)

                        u_hard_map = {0: prior, **{s: float(u_hard_vec[i]) for i, s in enumerate(bank.masks)}}
                        u_mask_map = {0: prior, **{s: float(u_mask_vec[i]) for i, s in enumerate(bank.masks)}}
                        u_soft_map = {0: prior, **{s: float(u_soft_vec[i]) for i, s in enumerate(bank.masks)}}

                        c_hard = infra.sample_game(m_sellers, lambda s: u_hard_map[s], cand_perms)
                        c_mask = infra.sample_game(m_sellers, lambda s: u_mask_map[s], cand_perms)
                        c_soft = infra.sample_game(m_sellers, lambda s: u_soft_map[s], cand_perms)

                        for p_step in checkpoints_p:
                            idx_p = p_step - 1
                            seen_p = set()
                            for order in cand_perms[:p_step]:
                                s = 0
                                for j in order:
                                    s |= 1 << int(j)
                                    seen_p.add(s)
                            uh_sub = {s: u_hard_map[s] for s in seen_p}
                            um_sub = {s: u_mask_map[s] for s in seen_p}
                            us_sub = {s: u_soft_map[s] for s in seen_p}
                            uhj_sub = {s: uh_j[:, mask_to_idx[s]] for s in seen_p}
                            umj_sub = {s: um_j[:, mask_to_idx[s]] for s in seen_p}
                            usj_sub = {s: usf_j[:, mask_to_idx[s]] for s in seen_p}

                            cal_hard = sampled_loco_stratum_eb(uh_sub, [], uhj_sub, [], m_sellers=m_sellers)
                            cal_soft = sampled_loco_stratum_eb(uh_sub, [us_sub], uhj_sub, [usj_sub], m_sellers=m_sellers)
                            cal_mask = sampled_loco_stratum_eb(uh_sub, [um_sub], uhj_sub, [umj_sub], m_sellers=m_sellers)
                            cal_joint = sampled_loco_stratum_eb(
                                uh_sub, [us_sub, um_sub], uhj_sub, [usj_sub, umj_sub], m_sellers=m_sellers
                            )
                            for d_cal in (cal_hard, cal_soft, cal_mask, cal_joint):
                                d_cal[0] = prior

                            candidates = {
                                "Vanilla_Hard_MC": c_hard[idx_p]["phi"],
                                "Shrinkage_02_MC": shrinkage_only(c_hard[idx_p]["phi"], strength=0.2),
                                "Hard_LOCO_StratumEB_MC": infra.sample_game(m_sellers, lambda s: cal_hard[s], cand_perms[:p_step])[-1]["phi"],
                                "Soft_LOCO_StratumEB_MC": infra.sample_game(m_sellers, lambda s: cal_soft[s], cand_perms[:p_step])[-1]["phi"],
                                "Mask_Raw_MC": c_mask[idx_p]["phi"],
                                "Mask_LOCO_StratumEB_MC": infra.sample_game(m_sellers, lambda s: cal_mask[s], cand_perms[:p_step])[-1]["phi"],
                                "Joint_LOCO_StratumEB_MC": infra.sample_game(m_sellers, lambda s: cal_joint[s], cand_perms[:p_step])[-1]["phi"],
                            }
                            for mname, phi_est in candidates.items():
                                fid = m.fidelity(phi_est, phi_ref)
                                pareto_rows.append(
                                    dict(
                                        dataset=dataset,
                                        kind=kind,
                                        seed=seed,
                                        model=model,
                                        budget=n_bud,
                                        permutations=p_step,
                                        unique_train=c_hard[idx_p]["unique_train"],
                                        method=mname,
                                        pcc=float(fid["pcc"]),
                                        spearman=float(fid["spearman"]),
                                        centered_rmse=float(fid["centered_rmse"]),
                                    )
                                )

                        # 2. Online Adaptive Stopping + CaShCache 4-Cell Matrix + Shrinkage-Only Negative Control (`[P1-6]`)
                        if n_bud == 100 and b_id == 0:
                            u_shrink_map = make_stratum_shrinkage_control(u_hard_map, m_sellers=m_sellers, alpha=0.30)
                            for tau in (0.10, 0.08):
                                with TemporaryDirectory() as tmp_c:
                                    cash = infra.CaShCache(Path(tmp_c) / "cash.sqlite")
                                    mat = infra.sample_cache_matrix(
                                        m_sellers,
                                        lambda s: (u_hard_map[s], True),
                                        lambda s: (u_mask_map[s], True),
                                        count=p_max,
                                        seed=seed + 500,
                                        cache=cash,
                                        slice_id=f"{dataset}_{kind}_{seed}_{model}_b{b_id}",
                                        metric=metric,
                                        mask_seed=20261202,
                                        tau_stop=tau,
                                        reference=phi_ref,
                                    )
                                    for (est_name, cache_mode), cell in mat.items():
                                        last = cell["anytime"][-1]
                                        fid = m.fidelity(last["phi"], phi_ref)
                                        stopping_rows.append(
                                            dict(
                                                dataset=dataset,
                                                kind=kind,
                                                seed=seed,
                                                model=model,
                                                tau_stop=tau,
                                                estimator=est_name,
                                                cache_mode=cache_mode,
                                                stopped_perms=last["permutations"],
                                                unique_train=last["unique_train"],
                                                hit_rate=cell["hit_rate"],
                                                realized_pcc=float(fid["pcc"]),
                                                realized_crmse=float(fid["centered_rmse"]),
                                            )
                                        )
                                # Mandatory Shrinkage-Only stopping negative control
                                sh_curve = infra.sample_game(
                                    m_sellers, lambda s: u_shrink_map[s], cand_perms, tau_stop=tau
                                )[-1]
                                fid_sh = m.fidelity(sh_curve["phi"], phi_ref)
                                stopping_rows.append(
                                    dict(
                                        dataset=dataset,
                                        kind=kind,
                                        seed=seed,
                                        model=model,
                                        tau_stop=tau,
                                        estimator="shrinkage_stratum03_control",
                                        cache_mode="no_cache",
                                        stopped_perms=sh_curve["permutations"],
                                        unique_train=sh_curve["unique_train"],
                                        hit_rate=0.0,
                                        realized_pcc=float(fid_sh["pcc"]),
                                        realized_crmse=float(fid_sh["centered_rmse"]),
                                    )
                                )
                print(
                    f"  M=14 Independent-Ref Scaling done: {dataset} {kind} {seed} {model} "
                    f"(split_half_pcc={ref_rel_rows[-1]['split_half_pcc']:.4f})",
                    flush=True,
                )

    p_grp = defaultdict(list)
    for r in pareto_rows:
        p_grp[r["dataset"], r["budget"], r["permutations"], r["method"]].append(r)
    pareto_summary = [
        dict(
            dataset=ds,
            budget=nb,
            permutations=ps,
            mean_unique_train=float(np.mean([x["unique_train"] for x in items])),
            method=mn,
            pcc=float(np.mean([x["pcc"] for x in items])),
            spearman=float(np.mean([x["spearman"] for x in items])),
            centered_rmse=float(np.mean([x["centered_rmse"] for x in items])),
        )
        for (ds, nb, ps, mn), items in sorted(p_grp.items())
    ]

    s_grp = defaultdict(list)
    for r in stopping_rows:
        s_grp[r["dataset"], r["tau_stop"], r["estimator"], r["cache_mode"]].append(r)
    stop_summary = [
        dict(
            dataset=ds,
            tau_stop=tau,
            estimator=est,
            cache_mode=cm,
            stopped_perms=float(np.mean([x["stopped_perms"] for x in items])),
            unique_train=float(np.mean([x["unique_train"] for x in items])),
            hit_rate=float(np.mean([x["hit_rate"] for x in items])),
            realized_pcc=float(np.mean([x["realized_pcc"] for x in items])),
            realized_crmse=float(np.mean([x["realized_crmse"] for x in items])),
        )
        for (ds, tau, est, cm), items in sorted(s_grp.items())
    ]
    return pareto_summary, stop_summary, ref_rel_rows


def run():
    if DEFAULT_LOG.exists():
        raise RuntimeError("Blind access audit log exists before WS4!")
    infra.configure_single_thread_blas()
    hw = infra.probe_hardware()
    out_dir = Path("results/ws4_stress_adverse_scaling_20261201")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = perf_counter()
    sb_summary, rot_summary = run_part_a_sandboxes(hw)
    (out_dir / "part_a_sandboxes.json").write_text(
        json.dumps({"sandboxes": sb_summary, "s5_rotation_l2_diff": rot_summary}, indent=2) + "\n"
    )

    adv_summary = run_part_b_adverse(hw)
    (out_dir / "part_b_adverse.json").write_text(json.dumps(adv_summary, indent=2) + "\n")

    pareto_summary, stop_summary, ref_rel_rows = run_part_c_scaling_m14(hw)
    (out_dir / "part_c_m14_scaling.json").write_text(
        json.dumps(
            {
                "anytime_pareto": pareto_summary,
                "adaptive_stopping": stop_summary,
                "independent_reference_reliability": ref_rel_rows,
            },
            indent=2,
        )
        + "\n"
    )

    if DEFAULT_LOG.exists():
        raise RuntimeError("Blind access audit log exists after WS4!")
    print(f"\nWS4 All Parts Completed in {perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    run()
