"""Step 2 Deep Dive (`mode="dev"` ONLY):
48-Bank (`24 Adult` + `24 CIFAR-10`) Zero-Cherry-Picking Dual-Axis Orthogonal Decomposition,
Cross-Architecture Preference Shift (`CrossArchDiff`), Full G0-G5 V3 Panorama, Pipeline-Aligned
Track I vs. Track II Probing, `s5_orthogonal_rotation` Invariance Proof, and `MiniLM-L6-v2`
Text Track I Throughput Benchmark.

100% compliant with Protocol V3.2 & `AGENTS.md`:
  - Zero `X_val`-coupled `FlipSelfCal`; strictly 1 locked deterministic operator per modality/track.
  - Unstratified sequential delete-block Jackknife folds matching natural i.i.d. validation draws.
  - `50%`-breakdown-point `pool_median` seller-pool anchor.
  - Minimal community-standard metrics (`Spearman`, `PCC`, `Regret@4`, `DeltaU_vs_RefSV@4`,
    `WMD`, `draw_rho`, optional `cRMSE`). Zero `absRMSE` or retired metrics.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import numpy as np

import exp_infra as infra
from exp_infra.access_guard import DEFAULT_LOG
import struct
import unicodedata
from benchmark_v2.loader import load_sandbox
from benchmark_v2.minilm import MiniLMBertModel
from benchmark_v2.representations import SNAP as MINILM_SNAP
import protocol_v3 as pv3

from .audited_method import prior_for_metric
from .baselines_g4_g5 import (
    cosine_gradient_valuation,
    data_oob_valuations,
    kairos_valuations,
    lava_native,
    volume_valuations,
)
from .explore_no_coalition_raw_vs_gap_cifar import load_raw_cifar_for_indices
from .explore_v3_cifar_shapley import encode_chw3072_resnet18_parallel
from .explore_v3_shapley_hyperparams import compute_ref_oracle_and_test
from .fast_predict import unmasked
from .splits import split_dev_ref
from .v3_engine import (
    compute_dual_axis_valuations,
    evaluate_cross_arch_diff,
    evaluate_method_v3_full,
    fast_cached_hard_predictions,
    predict_internal_kfold_hard,
    should_activate_row_probing,
)

_MINILM_WORK: dict = {}
_G4_WORK: dict = {}


def _g4_draw_worker(task: tuple[int, int]) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    bud, r_id = task
    X_tr = _G4_WORK["X_tr"]
    y_tr = _G4_WORK["y_tr"]
    X_val = _G4_WORK["X_val"]
    y_val = _G4_WORK["y_val"]
    sellers = _G4_WORK["sellers"]
    cont = _G4_WORK["cont"]
    n_classes = _G4_WORK["n_classes"]
    seed = _G4_WORK["seed"]
    ids = _G4_WORK["draws_map"][bud][r_id]
    lv = lava_native(X_tr, y_tr, X_val[ids], y_val[ids], sellers, cont, seed=seed + r_id)["LAVA_Native_Sum"]
    kv = kairos_valuations(X_tr, y_tr, X_val[ids], y_val[ids], sellers, n_classes, cont, seed=seed + r_id)
    return bud, r_id, lv, kv["KAIROS_Native_Sum"], kv["KAIROS_Coalition_SV"]


def _compute_g4_g5_parallel(
    dataset_tag: str,
    kind_tag: str,
    out_dir: Path,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    sellers,
    cont,
    n_classes: int,
    seed: int,
    draws_map: dict[int, np.ndarray],
    workers: int = 24,
) -> dict[int, dict[str, np.ndarray]]:
    g4_cache = out_dir / f"g4g5_v3_{dataset_tag}_{kind_tag}_{seed}.npz"
    if g4_cache.exists():
        with np.load(g4_cache, allow_pickle=False) as zf:
            return {
                bud: {
                    k_m: zf[f"b{bud}__{k_m}"]
                    for k_m in ("LAVA_Native_Sum", "KAIROS_Native_Sum", "KAIROS_Coalition_SV", "DataOOB_Sum", "Volume_RidgeLogDet")
                }
                for bud in (50, 100, 200)
            }
    oob_vec = data_oob_valuations(X_tr, y_tr, sellers, cont, n_classes=n_classes, n_trees=200, seed=seed)["DataOOB_Sum"]
    vol_vec = volume_valuations(X_tr, sellers, cont)["Volume_RidgeLogDet"]
    tasks = [(bud, r_id) for bud in (50, 100, 200) for r_id in range(draws_map[bud].shape[0])]
    _G4_WORK.update(
        X_tr=X_tr, y_tr=y_tr, X_val=X_val, y_val=y_val, sellers=sellers,
        cont=cont, n_classes=n_classes, seed=seed, draws_map=draws_map,
    )
    by_bud_res: dict[int, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(list)
    try:
        with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
            for bud, r_id, lv, ks, ksv in pool.map(_g4_draw_worker, tasks, chunksize=1):
                by_bud_res[bud].append((r_id, lv, ks, ksv))
    finally:
        _G4_WORK.clear()

    g4_by_bud = {}
    to_save = {}
    for bud in (50, 100, 200):
        ordered = sorted(by_bud_res[bud], key=lambda t: t[0])
        r_cnt = len(ordered)
        g4_by_bud[bud] = {
            "LAVA_Native_Sum": np.stack([t[1] for t in ordered]),
            "KAIROS_Native_Sum": np.stack([t[2] for t in ordered]),
            "KAIROS_Coalition_SV": np.stack([t[3] for t in ordered]),
            "DataOOB_Sum": np.tile(oob_vec[None, :], (r_cnt, 1)),
            "Volume_RidgeLogDet": np.tile(vol_vec[None, :], (r_cnt, 1)),
        }
        for k_m, arr_m in g4_by_bud[bud].items():
            to_save[f"b{bud}__{k_m}"] = arr_m
    np.savez(g4_cache, **to_save)
    return g4_by_bud


def _jahagirdar_v3(bank, engine, x_train: np.ndarray, y_train: np.ndarray, sellers, metric: str, n_classes: int) -> np.ndarray:
    """Group-isolated seller-internal out-of-coalition CV using exact V3 `eval_hard_utility_v3`."""
    x_bytes = np.ascontiguousarray(x_train, dtype="<f4")
    hashes = [hashlib.sha256(row).digest() for row in x_bytes]
    _, group_id = np.unique(hashes, return_inverse=True)
    _, hard_all = engine.evaluate(x_train)
    m_cnt = len(sellers)
    prior = prior_for_metric(metric, n_classes)
    u_int = np.empty((1 << m_cnt) - 1, dtype=float)
    mask_to_pos = {int(mask): i for i, mask in enumerate(bank.masks)}
    active_market_rows = np.concatenate([np.asarray(s, int) for s in sellers])

    for idx, mask in enumerate(bank.masks):
        in_s = np.concatenate([sellers[i] for i in range(m_cnt) if (mask >> i) & 1])
        in_groups = set(group_id[in_s].tolist())
        out_rows = np.array([r for r in active_market_rows if group_id[r] not in in_groups], dtype=int)
        if len(out_rows) >= 10:
            u_int[idx] = float(
                pv3.eval_hard_utility_v3(hard_all[idx, out_rows], y_train[out_rows], metric, n_classes=n_classes)
            )
        else:
            loso_preds, loso_y = [], []
            for j in range(m_cnt):
                if not ((mask >> j) & 1):
                    continue
                sub_mask = int(mask) ^ (1 << j)
                if sub_mask not in mask_to_pos:
                    continue
                other_rows = np.concatenate([sellers[k] for k in range(m_cnt) if ((sub_mask >> k) & 1)])
                other_groups = set(group_id[other_rows].tolist())
                eval_j = np.array([r for r in sellers[j] if group_id[r] not in other_groups], dtype=int)
                if len(eval_j) > 0:
                    loso_preds.append(hard_all[mask_to_pos[sub_mask], eval_j])
                    loso_y.append(y_train[eval_j])
            if loso_preds:
                u_int[idx] = float(
                    pv3.eval_hard_utility_v3(
                        np.concatenate(loso_preds), np.concatenate(loso_y), metric, n_classes=n_classes
                    )
                )
            else:
                u_int[idx] = prior
    return infra.solve(np.r_[prior, u_int])


def run_adult_panorama_and_dual_axis(
    out_dir: Path, cache_dir: Path, existing_adult: dict | None = None
) -> dict:
    t0 = perf_counter()
    ds = pv3.guarded_dev_dataset("adult")
    X_train, y_train = ds.pool("dev_train_idx")
    X_val, y_val = ds.pool("dev_val_idx")
    X_ref, y_ref = ds.pool("dev_ref_idx")
    spec = pv3.get_v3_spec("adult")
    halves = split_dev_ref(y_ref)

    draws_map = {
        b: pv3.natural_disjoint_val_draws(len(X_val), b, max_draws=8, seed=20261202)
        for b in (50, 100, 200)
    }

    raw_draws = defaultdict(lambda: defaultdict(dict))
    refs_store = defaultdict(dict)
    cost_records = []
    g4_names = {"LAVA_Native_Sum", "KAIROS_Native_Sum", "KAIROS_Coalition_SV", "DataOOB_Sum", "Volume_RidgeLogDet"}
    reuse_g4 = (
        existing_adult is not None
        and any(r["method"] == "LAVA_Native_Sum" for r in existing_adult.get("summary", []))
    )

    for kind, seed in product(("quantity", "label"), (202601, 202602, 202603)):
        sellers, _ = infra.guarded_market(y_train, seed, kind, mode="dev", dataset="adult")
        X_mkt_pool = X_train[np.concatenate(sellers)]
        # Locked default V3 anchor (`pool_median + pool_prior`, 50% breakdown point!)
        anchor_med = pv3.FixedPoolAnchorStats.from_seller_pool(X_mkt_pool, spec)
        assert anchor_med.source == "pool_median+pool_prior"

        # 1) Single Locked Primary Tabular Operator: LOUO_Median (`K=12`, 0 hyperparams, 0 seed!)
        masker_louo = pv3.SemanticUnitMasker(spec, anchor_med, mode="louo")
        # 2) Sensitivity Operator: Fold8_Median (`K=8`)
        masker_fold8 = pv3.SemanticUnitMasker(spec, anchor_med, mode="kfold", n_masks=8, seed=20261202)

        if kind == "quantity" and seed == 202601:
            chk_x, chk_y = X_val[draws_map[50][0]], y_val[draws_map[50][0]]
            for fn in (masker_louo, masker_fold8):
                assert pv3.verify_sample_wise_purity(fn, chk_x, chk_y)["passed"]
                assert pv3.verify_coalition_invariant_masker([fn, fn], chk_x)["passed"]

        views_louo = masker_louo(X_val)  # (12, 1600, 91)
        views_fold8 = masker_fold8(X_val)  # (8, 1600, 91)
        q_louo = views_louo.reshape(-1, spec.dim)
        q_fold8 = views_fold8.reshape(-1, spec.dim)
        all_q = np.concatenate([q_louo, q_fold8], axis=0)

        g4_by_bud = (
            None
            if reuse_g4
            else _compute_g4_g5_parallel(
                "adult", kind, out_dir, X_train, y_train, X_val, y_val, sellers, ds.schema["continuous_indices"], 2, seed, draws_map, workers=24
            )
        )

        for arch in ("LR", "MLP", "GBDT", "SVM"):
            bank = infra.materialize_coalition_bank(
                X_train, y_train, sellers, arch, continuous_indices=ds.schema["continuous_indices"], seed=seed
            )
            eng = infra.CompiledCoalitionBank(bank, device="auto", workers=24)
            p_val, h_val = unmasked(eng, X_val, "dev_val")
            _, h_ref = unmasked(eng, X_ref, "dev_ref")

            t_m0 = perf_counter()
            h_packed = fast_cached_hard_predictions(
                bank, eng, all_q, cache_dir, queries_tag=f"v3_deep_adult_{kind}_{seed}_louo_f8_v2", workers=44
            )
            t_m_el = perf_counter() - t_m0
            mp_louo_all = h_packed[:, : len(q_louo)].reshape(255, 12, len(X_val))
            mp_fold8_all = h_packed[:, len(q_louo) :].reshape(255, 8, len(X_val))

            t_i0 = perf_counter()
            mp_track2_all = predict_internal_kfold_hard(bank, X_val, n_folds=16, seed=20261202, workers=44)
            t_i_el = perf_counter() - t_i0
            cost_records.append(
                {
                    "dataset": "adult",
                    "arch": arch,
                    "val_1600_mask_pred_sec": float(t_m_el),
                    "val_1600_internal_k8_sec": float(t_i_el),
                }
            )

            cos_vec = cosine_gradient_valuation(
                X_train, y_train, sellers, arch, 2, ds.schema["continuous_indices"], seed=seed
            )
            jcv_by_contract = {
                c_name: _jahagirdar_v3(bank, eng, X_train, y_train, sellers, c_name, 2)
                for c_name in ("binary_f1", "accuracy")
            }

            for contract in ("binary_f1", "accuracy"):
                ref_info = compute_ref_oracle_and_test(h_ref, y_ref, halves, contract, 2)
                refs_store[contract][(kind, seed, arch)] = ref_info
                prior = ref_info["prior"]

                for bud in (50, 100, 200):
                    dmat = draws_map[bud]
                    per_m = defaultdict(list)
                    use_probe_single = should_activate_row_probing(
                        contract, arch, calibrate_svm=True, requires_encoder_accounting=False
                    )

                    for r_id in range(dmat.shape[0]):
                        ids = dmat[r_id]
                        yi, hi, pi = y_val[ids], h_val[:, ids], p_val[:, ids]

                        res_louo = compute_dual_axis_valuations(
                            hi, pi, mp_louo_all[:, :, ids], yi, contract, 2, prior
                        )
                        for k_name, phi_v in res_louo.items():
                            per_m[k_name].append(phi_v)
                        per_m["MaskVal_CostAware"].append(
                            res_louo["MaskVal_Dual_Axis"] if use_probe_single else res_louo["Soft_LOCO_EB"]
                        )

                        res_f8 = compute_dual_axis_valuations(
                            hi, pi, mp_fold8_all[:, :, ids], yi, contract, 2, prior
                        )
                        per_m["Row_Only_Fold8_Median"].append(res_f8["Row_Only_Mask_Id"])
                        per_m["MaskVal_Dual_Fold8_Median"].append(res_f8["MaskVal_Dual_Axis"])

                        res_t2 = compute_dual_axis_valuations(
                            hi, pi, mp_track2_all[:, :, ids], yi, contract, 2, prior
                        )
                        per_m["TrackII_Row_Internal_K16"].append(res_t2["Row_Only_Mask_Id"])
                        per_m["TrackII_Dual_Internal_K16"].append(res_t2["MaskVal_Dual_Axis"])

                    for mk, plist in per_m.items():
                        raw_draws[(contract, bud, mk)][(kind, seed, arch)] = np.stack(plist)
                    if g4_by_bud is not None:
                        for g_name, g_arr in g4_by_bud[bud].items():
                            raw_draws[(contract, bud, g_name)][(kind, seed, arch)] = g_arr
                    raw_draws[(contract, bud, "Seller_Internal_CV")][(kind, seed, arch)] = np.tile(
                        jcv_by_contract[contract][None, :], (dmat.shape[0], 1)
                    )
                    if cos_vec is not None:
                        raw_draws[(contract, bud, "CosineGrad")][(kind, seed, arch)] = np.tile(
                            cos_vec[None, :], (dmat.shape[0], 1)
                        )

    non_same_estimand = {
        "P_Shapley",
        "LAVA_Native_Sum",
        "KAIROS_Native_Sum",
        "KAIROS_Coalition_SV",
        "DataOOB_Sum",
        "Volume_RidgeLogDet",
        "Seller_Internal_CV",
        "CosineGrad",
    }
    summary_rows = []
    cross_arch_rows = []
    if reuse_g4 and existing_adult is not None:
        summary_rows.extend(r for r in existing_adult["summary"] if r["method"] in g4_names)
        cross_arch_rows.extend(r for r in existing_adult["cross_arch"] if r["method"] in g4_names)
    for (contract, bud, m_key), mkt_dict in sorted(raw_draws.items()):
        same = m_key not in non_same_estimand
        agg = evaluate_method_v3_full(mkt_dict, refs_store[contract], same_estimand=same)
        pv3.assert_no_retired_metrics(agg)
        summary_rows.append({"dataset": "adult", "contract": contract, "budget": bud, "method": m_key, **agg})

        if m_key != "CosineGrad":
            ca = evaluate_cross_arch_diff(mkt_dict, refs_store[contract], same_estimand=same)
            cross_arch_rows.append({"dataset": "adult", "contract": contract, "budget": bud, "method": m_key, **ca})

    elapsed = perf_counter() - t0
    print(f"[Step 2] Adult 24-bank Panorama + Dual-Axis + CrossArchDiff finished in {elapsed:.2f}s", flush=True)
    return {"elapsed_sec": elapsed, "summary": summary_rows, "cross_arch": cross_arch_rows, "cost_sample": cost_records}


def run_cifar_panorama_and_tracks(out_dir: Path, cache_dir: Path, existing_cifar: dict | None = None) -> dict:
    t0 = perf_counter()
    ds = pv3.guarded_dev_dataset("cifar10")
    X_train_gap, y_train = ds.pool("dev_train_idx")
    X_val_gap, y_val = ds.pool("dev_val_idx")
    X_ref_gap, y_ref = ds.pool("dev_ref_idx")
    spec_frozen = pv3.get_v3_spec("cifar10")
    spec_p8 = pv3.get_v3_spec("cifar10_raw_patch8_reencoded")
    halves = split_dev_ref(y_ref)

    draws_map = {
        b: pv3.natural_disjoint_val_draws(len(X_val_gap), b, max_draws=8, seed=20261202)
        for b in (50, 100, 200)
    }

    splits_npz = np.load("data/benchmark_v2/cifar10/splits.npz")
    X_train_raw = load_raw_cifar_for_indices(splits_npz["dev_train_idx"]).reshape(-1, 3072).astype(np.float32)
    X_val_raw = load_raw_cifar_for_indices(splits_npz["dev_val_idx"]).reshape(-1, 3072).astype(np.float32)

    # 1) Single Locked Vision Track I Operator: SpatialBlurPatchMasker LOUO (`K=16`, 7x7 reflect, 0 seed!)
    blur_louo = pv3.SpatialBlurPatchMasker(spec_p8, mode="louo", blur_kernel=7)
    # 2) Pool-RGB LOUO Reference (`K=16`) to demonstrate sharp-patch conv boundary shift vs local blur
    anc_p8_med = pv3.FixedPoolAnchorStats.from_seller_pool(X_train_raw, spec_p8, cont_fill="pool_median")
    pool_louo = pv3.SemanticUnitMasker(spec_p8, anc_p8_med, mode="louo")

    chk_raw = X_val_raw[draws_map[50][0]]
    for fn in (blur_louo, pool_louo):
        assert pv3.verify_sample_wise_purity(fn, chk_raw, y_val[draws_map[50][0]])["passed"]
        assert pv3.verify_coalition_invariant_masker([fn, fn], chk_raw)["passed"]

    enc_full_cache = out_dir / "cifar_track1_locked_louo_1600_views.npz"
    if enc_full_cache.exists():
        loaded_enc = dict(np.load(enc_full_cache, allow_pickle=False))
        encode_meta = json.loads(str(loaded_enc.pop("__meta__")))
    else:
        loaded_enc = {}
        encode_meta = {}
        for m_name, m_obj in [("TrackI_BlurLOUO_P8", blur_louo), ("TrackI_PoolRGB_LOUO_P8", pool_louo)]:
            ledger = pv3.CostLedgerV3(requires_encoder_accounting=True, n_models_sharing_encoder=255)
            z_views = m_obj.encode_masked_views(X_val_raw, encode_chw3072_resnet18_parallel, ledger)
            ledger.record_masked_forwards(255 * z_views.shape[0] * z_views.shape[1])
            val_ledger = ledger.validate()
            loaded_enc[m_name] = z_views
            encode_meta[m_name] = {
                "k_views": int(z_views.shape[0]),
                "n_val_encoded": int(z_views.shape[1]),
                "t_encode_total_1600_sec": float(val_ledger["t_encode_sec"]),
                "sec_per_val_image_all_views": float(val_ledger["t_encode_sec"] / z_views.shape[1]),
                "sec_at_n50": float(val_ledger["t_encode_sec"] * (50.0 / z_views.shape[1])),
                "sec_at_n100": float(val_ledger["t_encode_sec"] * (100.0 / z_views.shape[1])),
                "sec_at_n200": float(val_ledger["t_encode_sec"] * (200.0 / z_views.shape[1])),
            }
            print(
                f"  Encoded {m_name}: {z_views.shape} in {val_ledger['t_encode_sec']:.2f}s "
                f"(n=50 -> {encode_meta[m_name]['sec_at_n50']:.3f}s)",
                flush=True,
            )
        np.savez(enc_full_cache, __meta__=np.asarray(json.dumps(encode_meta)), **loaded_enc)

    # Diagnostic Negative Control (`512d GAP` coordinate masking, `negative_control=True`, deterministic 8-Fold)
    neg_anc = pv3.FixedPoolAnchorStats.from_seller_pool(X_train_gap, spec_frozen, negative_control=True)
    neg_masker = pv3.SemanticUnitMasker(
        spec_frozen, neg_anc, mode="kfold", n_masks=8, seed=20261202, negative_control=True
    )
    neg_views = neg_masker(X_val_gap)  # (8, 1600, 512)

    q_blur = loaded_enc["TrackI_BlurLOUO_P8"].reshape(-1, 512)
    q_pool = loaded_enc["TrackI_PoolRGB_LOUO_P8"].reshape(-1, 512)
    q_neg = neg_views.reshape(-1, 512)
    all_512_q = np.concatenate([q_blur, q_pool, q_neg], axis=0)
    b1 = len(q_blur)
    b2 = b1 + len(q_pool)

    raw_draws = defaultdict(lambda: defaultdict(dict))
    refs_store = defaultdict(dict)
    flip_rates = defaultdict(list)
    track2_timings = defaultdict(list)

    g4_names = {"LAVA_Native_Sum", "KAIROS_Native_Sum", "KAIROS_Coalition_SV", "DataOOB_Sum", "Volume_RidgeLogDet"}
    reuse_g4 = (
        existing_cifar is not None
        and any(r["method"] == "LAVA_Native_Sum" for r in existing_cifar.get("summary", []))
    )

    for kind, seed in product(("quantity", "label"), (202601, 202602, 202603)):
        sellers, _ = infra.guarded_market(y_train, seed, kind, mode="dev", dataset="cifar10")
        g4_by_bud = (
            None
            if reuse_g4
            else _compute_g4_g5_parallel(
                "cifar10", kind, out_dir, X_train_gap, y_train, X_val_gap, y_val, sellers, (), 10, seed, draws_map, workers=24
            )
        )

        for arch in ("LR", "MLP", "GBDT", "SVM"):
            bank = infra.materialize_coalition_bank(X_train_gap, y_train, sellers, arch, continuous_indices=(), seed=seed)
            eng = infra.CompiledCoalitionBank(bank, device="auto", workers=24)
            p_val, h_val = unmasked(eng, X_val_gap, "dev_val")
            _, h_ref = unmasked(eng, X_ref_gap, "dev_ref")

            h_packed = fast_cached_hard_predictions(
                bank, eng, all_512_q, cache_dir, queries_tag="v3_deep_cifar_blur16_pool16_neg8", workers=44
            )
            mp_blur = h_packed[:, :b1].reshape(255, 16, len(X_val_gap))
            mp_pool = h_packed[:, b1:b2].reshape(255, 16, len(X_val_gap))
            mp_neg = h_packed[:, b2:].reshape(255, 8, len(X_val_gap))

            t_t2 = perf_counter()
            mp_track2 = predict_internal_kfold_hard(bank, X_val_gap, spec_frozen, n_folds=16, seed=20261202, workers=44)
            track2_timings[arch].append(perf_counter() - t_t2)

            flip_rates["TrackI_BlurLOUO_P8"].append(float(np.mean(mp_blur != h_val[:, None, :])))
            flip_rates["TrackI_PoolRGB_LOUO_P8"].append(float(np.mean(mp_pool != h_val[:, None, :])))
            flip_rates["TrackII_Internal_K16"].append(float(np.mean(mp_track2 != h_val[:, None, :])))
            flip_rates["NegControl_GAP512_K8"].append(float(np.mean(mp_neg != h_val[:, None, :])))

            cos_vec = cosine_gradient_valuation(X_train_gap, y_train, sellers, arch, 10, (), seed=seed)
            jcv_by_contract = {
                c_name: _jahagirdar_v3(bank, eng, X_train_gap, y_train, sellers, c_name, 10)
                for c_name in ("accuracy", "macro_f1")
            }

            # Evaluate BOTH accuracy (all 6 markets) AND macro_f1 (all 6 markets + label-skew breakdown in by_skew!)
            for contract in ("accuracy", "macro_f1"):
                ref_info = compute_ref_oracle_and_test(h_ref, y_ref, halves, contract, 10)
                refs_store[contract][(kind, seed, arch)] = ref_info
                prior = ref_info["prior"]
                use_probe_t1 = should_activate_row_probing(
                    contract, arch, calibrate_svm=True, requires_encoder_accounting=True
                )

                for bud in (50, 100, 200):
                    dmat = draws_map[bud]
                    per_m = defaultdict(list)

                    for r_id in range(dmat.shape[0]):
                        ids = dmat[r_id]
                        yi, hi, pi = y_val[ids], h_val[:, ids], p_val[:, ids]

                        # Track I Locked Primary (`TrackI_BlurLOUO_P8`)
                        r_t1 = compute_dual_axis_valuations(hi, pi, mp_blur[:, :, ids], yi, contract, 10, prior)
                        for k_name, phi_v in r_t1.items():
                            per_m[k_name].append(phi_v)
                        per_m["MaskVal_CostAware_TrackI"].append(
                            r_t1["MaskVal_Dual_Axis"] if use_probe_t1 else r_t1["Soft_LOCO_EB"]
                        )

                        # Track II Locked Predictor-Internal (`TrackII_Internal_K16`, 0.00s re-encoding!)
                        r_t2 = compute_dual_axis_valuations(hi, pi, mp_track2[:, :, ids], yi, contract, 10, prior)
                        per_m["TrackII_Row_Internal_K16"].append(r_t2["Row_Only_Mask_Id"])
                        per_m["TrackII_Dual_Internal_K16"].append(r_t2["MaskVal_Dual_Axis"])
                        per_m["MaskVal_CostAware_TrackII"].append(
                            r_t2["MaskVal_Dual_Axis"] if use_probe_t1 else r_t2["Soft_LOCO_EB"]
                        )

                        # Diagnostic comparisons: Sharp PoolRGB Patch (`Flip=31%`) & Negative Control (`GAP512`)
                        r_pool = compute_dual_axis_valuations(hi, pi, mp_pool[:, :, ids], yi, contract, 10, prior)
                        per_m["Diag_Row_PoolRGB_LOUO_P8"].append(r_pool["Row_Only_Mask_Id"])
                        per_m["Diag_Dual_PoolRGB_LOUO_P8"].append(r_pool["MaskVal_Dual_Axis"])

                        r_neg = compute_dual_axis_valuations(hi, pi, mp_neg[:, :, ids], yi, contract, 10, prior)
                        per_m["NegControl_Row_GAP512_K8"].append(r_neg["Row_Only_Mask_Id"])
                        per_m["NegControl_Dual_GAP512_K8"].append(r_neg["MaskVal_Dual_Axis"])

                    for mk, plist in per_m.items():
                        raw_draws[(contract, bud, mk)][(kind, seed, arch)] = np.stack(plist)
                    if g4_by_bud is not None:
                        for g_name, g_arr in g4_by_bud[bud].items():
                            raw_draws[(contract, bud, g_name)][(kind, seed, arch)] = g_arr
                    raw_draws[(contract, bud, "Seller_Internal_CV")][(kind, seed, arch)] = np.tile(
                        jcv_by_contract[contract][None, :], (dmat.shape[0], 1)
                    )
                    if cos_vec is not None:
                        raw_draws[(contract, bud, "CosineGrad")][(kind, seed, arch)] = np.tile(
                            cos_vec[None, :], (dmat.shape[0], 1)
                        )

    non_same_estimand = {
        "P_Shapley",
        "LAVA_Native_Sum",
        "KAIROS_Native_Sum",
        "KAIROS_Coalition_SV",
        "DataOOB_Sum",
        "Volume_RidgeLogDet",
        "Seller_Internal_CV",
        "CosineGrad",
    }
    summary_rows = []
    cross_arch_rows = []
    if reuse_g4 and existing_cifar is not None:
        summary_rows.extend(r for r in existing_cifar["summary"] if r["method"] in g4_names)
        cross_arch_rows.extend(r for r in existing_cifar["cross_arch"] if r["method"] in g4_names)
    for (contract, bud, m_key), mkt_dict in sorted(raw_draws.items()):
        same = m_key not in non_same_estimand
        agg = evaluate_method_v3_full(mkt_dict, refs_store[contract], same_estimand=same)
        pv3.assert_no_retired_metrics(agg)
        summary_rows.append({"dataset": "cifar10", "contract": contract, "budget": bud, "method": m_key, **agg})

        if m_key != "CosineGrad":
            ca = evaluate_cross_arch_diff(mkt_dict, refs_store[contract], same_estimand=same)
            cross_arch_rows.append({"dataset": "cifar10", "contract": contract, "budget": bud, "method": m_key, **ca})

    elapsed = perf_counter() - t0
    print(f"[Step 2] CIFAR-10 24-bank Panorama + Track I/II + CrossArchDiff finished in {elapsed:.2f}s", flush=True)
    return {
        "elapsed_sec": elapsed,
        "encode_ledger": encode_meta,
        "track2_val_1600_sec_by_arch": {k: float(np.mean(v)) for k, v in sorted(track2_timings.items())},
        "flip_rates": {k: float(np.mean(v)) for k, v in sorted(flip_rates.items())},
        "summary": summary_rows,
        "cross_arch": cross_arch_rows,
    }


def run_rotation_invariance_check() -> dict:
    """Prove exact `O(d)` orthogonal-rotation invariance on `s5_orthogonal_rotation` (`LR` & `SVM`)."""
    out = defaultdict(list)
    spec_frozen = pv3.get_v3_spec("cifar10")
    for seed in (202601, 202602, 202603):
        sb = load_sandbox("s5_orthogonal_rotation", seed)
        sellers, _ = infra.guarded_market(
            sb["y_train"], seed, "quantity", mode="dev", dataset="synthetic", m=8, per_seller=37, minimum=15
        )
        for arch in ("LR", "SVM"):
            b_orig = infra.materialize_coalition_bank(
                sb["original_train"], sb["y_train"], sellers, arch, continuous_indices=(), seed=seed, workers=24, cache_dir=None
            )
            b_rot = infra.materialize_coalition_bank(
                sb["x_train"], sb["y_train"], sellers, arch, continuous_indices=(), seed=seed, workers=24, cache_dir=None
            )
            e_orig = infra.CompiledCoalitionBank(b_orig, device="auto", workers=16)
            e_rot = infra.CompiledCoalitionBank(b_rot, device="auto", workers=16)
            po, ho = e_orig.evaluate(sb["original_val"])
            pr, hr = e_rot.evaluate(sb["x_val"])

            mp_t2_o = predict_internal_kfold_hard(b_orig, sb["original_val"], n_folds=16, seed=20261202, workers=16)
            mp_t2_r = predict_internal_kfold_hard(b_rot, sb["x_val"], n_folds=16, seed=20261202, workers=16)

            # Coordinate masking negative control (`512d` / `d`-dim axis-aligned kfold)
            d_dim = sb["x_train"].shape[1]
            fake_spec = pv3.DatasetSpecV3(
                name="s5_rot", modality="vision", feature_space="frozen_dense_embedding",
                dim=d_dim, n_classes=2, semantic_units=(), continuous_indices=(),
                allow_coordinate_feature_masking=False, allow_predictor_internal_probing=True,
                requires_encoder_cost_accounting=False, primary_metrics=("accuracy",),
            )
            anc_o = pv3.FixedPoolAnchorStats.from_seller_pool(sb["original_train"], fake_spec, negative_control=True)
            anc_r = pv3.FixedPoolAnchorStats.from_seller_pool(sb["x_train"], fake_spec, negative_control=True)
            m_coord_o = pv3.SemanticUnitMasker(fake_spec, anc_o, mode="kfold", n_masks=8, seed=20261202, negative_control=True)
            m_coord_r = pv3.SemanticUnitMasker(fake_spec, anc_r, mode="kfold", n_masks=8, seed=20261202, negative_control=True)
            mp_co = fast_cached_hard_predictions(b_orig, e_orig, m_coord_o(sb["original_val"]).reshape(-1, d_dim), None, "co", workers=16).reshape(255, 8, -1)
            mp_cr = fast_cached_hard_predictions(b_rot, e_rot, m_coord_r(sb["x_val"]).reshape(-1, d_dim), None, "cr", workers=16).reshape(255, 8, -1)

            res_t2_o = compute_dual_axis_valuations(ho, po, mp_t2_o, sb["y_val"], "accuracy", 2, 0.5)
            res_t2_r = compute_dual_axis_valuations(hr, pr, mp_t2_r, sb["y_val"], "accuracy", 2, 0.5)
            res_co = compute_dual_axis_valuations(ho, po, mp_co, sb["y_val"], "accuracy", 2, 0.5)
            res_cr = compute_dual_axis_valuations(hr, pr, mp_cr, sb["y_val"], "accuracy", 2, 0.5)

            out[f"{arch}_CleanHard_L2Diff"].append(float(np.linalg.norm(res_t2_o["Clean_Hard"] - res_t2_r["Clean_Hard"])))
            out[f"{arch}_TrackII_Dual_L2Diff"].append(float(np.linalg.norm(res_t2_o["MaskVal_Dual_Axis"] - res_t2_r["MaskVal_Dual_Axis"])))
            out[f"{arch}_NegCoord_Dual_L2Diff"].append(float(np.linalg.norm(res_co["MaskVal_Dual_Axis"] - res_cr["MaskVal_Dual_Axis"])))
    return {k: float(np.mean(v)) for k, v in sorted(out.items())}


def _load_minilm_pure_torch(snapshot: Path):
    """Load exact frozen all-MiniLM-L6-v2 weights (`model.safetensors`) + BERT WordPiece (`vocab.txt`)
    using stdlib `struct` + `numpy` + `torch` (zero external `safetensors` or `tokenizers` package needed).
    """
    import torch

    cfg = json.loads((snapshot / "config.json").read_text())
    sentence = json.loads((snapshot / "sentence_bert_config.json").read_text())
    model = MiniLMBertModel(cfg)

    with open(snapshot / "model.safetensors", "rb") as sf:
        (hdr_len,) = struct.unpack("<Q", sf.read(8))
        header = json.loads(sf.read(hdr_len).decode("utf-8"))
        blob = sf.read()

    dtype_map = {"F32": ("<f4", 4), "I64": ("<i8", 8), "I32": ("<i4", 4), "F16": ("<f2", 2)}
    state = {}
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        np_dt, elem_sz = dtype_map[meta["dtype"]]
        s_off, e_off = meta["data_offsets"]
        arr = np.frombuffer(blob, dtype=np_dt, count=(e_off - s_off) // elem_sz, offset=s_off).reshape(meta["shape"]).copy()
        state[k] = torch.from_numpy(arr)
    assert len(state) == 104 and set(state.keys()) == set(model.state_dict().keys())
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)

    vocab_lines = (snapshot / "vocab.txt").read_text(encoding="utf-8").splitlines()
    vocab_map = {tok_s: idx for idx, tok_s in enumerate(vocab_lines)}
    cls_id = vocab_map["[CLS]"]
    sep_id = vocab_map["[SEP]"]
    mask_id = vocab_map["[MASK]"]
    unk_id = vocab_map["[UNK]"]
    max_len = int(sentence["max_seq_length"])

    def _wordpiece_encode_batch(batch_texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        all_ids = []
        max_b = 2
        for txt in batch_texts:
            ids = [cls_id]
            for word in txt.split():
                if word == "[MASK]":
                    ids.append(mask_id)
                    continue
                w = "".join(
                    ch for ch in unicodedata.normalize("NFD", word.lower()) if unicodedata.category(ch) != "Mn"
                )
                if not w:
                    continue
                if w in vocab_map:
                    ids.append(vocab_map[w])
                else:
                    start = 0
                    sub_ids = []
                    while start < len(w):
                        end = len(w)
                        cur = None
                        while start < end:
                            piece = w[start:end] if start == 0 else "##" + w[start:end]
                            if piece in vocab_map:
                                cur = vocab_map[piece]
                                break
                            end -= 1
                        if cur is None:
                            sub_ids = [unk_id]
                            break
                        sub_ids.append(cur)
                        start = end
                    ids.extend(sub_ids)
                if len(ids) >= max_len - 1:
                    ids = ids[: max_len - 1]
                    break
            ids.append(sep_id)
            all_ids.append(ids)
            if len(ids) > max_b:
                max_b = len(ids)
        id_mat = np.zeros((len(batch_texts), max_b), dtype=np.int64)
        att_mat = np.zeros((len(batch_texts), max_b), dtype=np.int64)
        for i, seq in enumerate(all_ids):
            id_mat[i, : len(seq)] = seq
            att_mat[i, : len(seq)] = 1
        return torch.from_numpy(id_mat), torch.from_numpy(att_mat)

    return model, _wordpiece_encode_batch, {**sentence, "checkpoint_keys": len(state), "mask_token_id": mask_id}


def _init_minilm_worker() -> None:
    import torch

    torch.set_num_threads(2)


def _minilm_shard_worker(bounds: tuple[int, int]) -> tuple[int, np.ndarray]:
    import torch

    st, ed = bounds
    model = _MINILM_WORK["model"]
    tok_fn = _MINILM_WORK["tok_fn"]
    texts = _MINILM_WORK["texts"][st:ed]
    out = np.empty((len(texts), 384), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, len(texts), 32):
            ids, mask = tok_fn(texts[i : i + 32])
            out[i : i + len(ids)] = model(ids, mask).numpy()
    return st, out


def benchmark_minilm_text_track1() -> dict:
    """Benchmark locked `RawTextSpanMasker(mode='kfold', n_masks=8)` + frozen `MiniLM-L6-v2` on synthetic docs.

    Touches ZERO blind dataset files (`ag_news` / `civilcomments` remain 100% sealed).
    """
    import torch

    torch.set_num_threads(1)
    model, tok_fn, cfg = _load_minilm_pure_torch(MINILM_SNAP)
    masker = pv3.RawTextSpanMasker(mode="kfold", n_masks=8, seed=20261202)

    vocab = [
        "market", "valuation", "coalition", "buyer", "contract", "quarter", "earnings",
        "neural", "classifier", "boundary", "decision", "policy", "global", "economy",
        "sports", "championship", "science", "satellite", "launch", "research", "system",
    ]
    rng = np.random.default_rng(20261202)
    synth_docs_200 = [
        " ".join(rng.choice(vocab, size=int(rng.integers(32, 58)), replace=True).tolist())
        for _ in range(200)
    ]
    purity = pv3.verify_text_sample_wise_purity(masker, synth_docs_200[:24])
    assert purity["passed"]

    def _encode_parallel(flat_texts: list[str], workers: int = 32) -> np.ndarray:
        _MINILM_WORK["model"] = model
        _MINILM_WORK["tok_fn"] = tok_fn
        _MINILM_WORK["texts"] = flat_texts
        n = len(flat_texts)
        shard_sz = max(32, (n + workers - 1) // workers)
        shards = [(i, min(i + shard_sz, n)) for i in range(0, n, shard_sz)]
        out = np.empty((n, 384), dtype=np.float32)
        try:
            with ProcessPoolExecutor(workers, mp_context=get_context("fork"), initializer=_init_minilm_worker) as pool:
                for st, blk in pool.map(_minilm_shard_worker, shards):
                    out[st : st + len(blk)] = blk
        finally:
            _MINILM_WORK.clear()
        return out

    # Warm-up 16 docs
    _ = _encode_parallel(synth_docs_200[:16], workers=8)

    timings = {}
    for n_val in (50, 100, 200):
        ledger = pv3.CostLedgerV3(requires_encoder_accounting=True, n_models_sharing_encoder=255)
        emb = masker.encode_masked_texts(synth_docs_200[:n_val], _encode_parallel, ledger)
        assert emb.shape == (8, n_val, 384)
        ledger.record_masked_forwards(255 * 8 * n_val)
        v_led = ledger.validate()
        timings[f"n_val_{n_val}"] = {
            "n_encoded_texts": int(v_led["n_encoder_forwards"]),
            "t_encode_sec": float(v_led["t_encode_sec"]),
            "docs_per_sec": float(v_led["n_encoder_forwards"] / v_led["t_encode_sec"]),
        }
    return {"minilm_config": cfg, "purity_passed": True, "kfold8_timings": timings}


def main() -> None:
    if DEFAULT_LOG.exists():
        raise RuntimeError("Blind access audit log exists before Step 2!")
    infra.configure_single_thread_blas()
    infra.probe_hardware()

    out_dir = Path("results/v3_pvldb_deep_dive_20261202")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "masked_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    out_file = out_dir / "step2_dual_axis_tracks_crossarch.json"
    existing = json.loads(out_file.read_text()) if out_file.exists() else {}
    adult_res = run_adult_panorama_and_dual_axis(out_dir, cache_dir, existing.get("adult"))
    cifar_res = run_cifar_panorama_and_tracks(out_dir, cache_dir, existing.get("cifar10"))
    rot_res = run_rotation_invariance_check()
    print(f"[Step 2] s5_orthogonal_rotation L2 diffs: {rot_res}", flush=True)
    txt_res = existing["text_track1_minilm_benchmark"] if "text_track1_minilm_benchmark" in existing else benchmark_minilm_text_track1()
    print(f"[Step 2] MiniLM Text Track I 8-Fold timings: {txt_res['kfold8_timings']}", flush=True)

    if DEFAULT_LOG.exists():
        raise RuntimeError("Blind access audit log exists after Step 2!")

    payload = {
        "adult": adult_res,
        "cifar10": cifar_res,
        "s5_orthogonal_rotation_l2_diff": rot_res,
        "text_track1_minilm_benchmark": txt_res,
    }
    pv3.assert_no_retired_metrics(payload)
    out_file = out_dir / "step2_dual_axis_tracks_crossarch.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[Step 2] Saved complete results to {out_file}", flush=True)


if __name__ == "__main__":
    main()
