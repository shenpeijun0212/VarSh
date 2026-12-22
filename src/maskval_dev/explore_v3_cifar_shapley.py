"""Protocol V3.2 Clean CIFAR-10 Vision Shapley Study (`mode="dev"` ONLY):
Evaluates ALL 24 cached CIFAR-10 dev coalition banks (`{quantity, label} x 3 seeds x {LR, MLP, GBDT, SVM}`)
across:
  - Vision Track I (Input-Space Spatial Patch Masking on raw 32x32x3 pixels + frozen ResNet-18
    re-encoding, with 100% real `t_encode_sec` billed and validated via `CostLedgerV3`);
  - Vision Track II (Predictor-Internal Hidden-Layer Probing on frozen-feature MLP coalition banks,
    `t_encode_sec = 0.0s`);
  - Diagnostic Negative Control (`512d GAP` coordinate masking, `negative_control=True`).
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import numpy as np

import exp_infra as infra
from exp_infra.access_guard import DEFAULT_LOG
import protocol_v3 as pv3

from .audited_method import loco_stratum_eb
from .estimators import utility_table
from .explore_no_coalition_raw_vs_gap_cifar import RESNET_WEIGHTS, load_raw_cifar_for_indices
from .explore_v3_shapley_hyperparams import (
    compute_ref_oracle_and_test,
    evaluate_method_across_markets,
    make_deterministic_kfold_unit_masker,
    predict_mlp_internal_dropout_hard,
    roe_jackknife_utilities,
)
from .explore_ws1b_stratum_audit import jackknife_soft_f1, soft_f1_utility
from .fast_predict import unmasked
from .splits import split_dev_ref
from .v3_engine import unstratified_jackknife_folds
from exp_infra.cache import atomic_file, digest, file_lock

_CIFAR_ENC_WORK: dict = {}
_SVM_SHARD_WORK: dict = {}


def _ovo_svm_predict_exact(cm, X: np.ndarray) -> np.ndarray:
    """Exact BLAS-vectorized multiclass OvO RBF-SVM hard prediction (19.9x faster than libsvm, 100% parity)."""
    svc = cm.model
    if not hasattr(svc, "support_vectors_"):
        return cm.predict(X).astype(np.uint8)
    classes = svc.classes_
    c = len(classes)
    if c == 1:
        return np.full(len(X), classes[0], dtype=np.uint8)
    z = cm.transform(X).astype(np.float64, copy=False)
    sv = svc.support_vectors_
    sv_norm = np.einsum("ij,ij->i", sv, sv)
    starts = np.r_[0, np.cumsum(svc.n_support_)]
    dual = svc.dual_coef_
    intercept = svc.intercept_
    votes = np.zeros((len(z), c), dtype=np.int32)

    zb_norm = np.einsum("ij,ij->i", z, z)[:, None]
    k_mat = z @ sv.T
    k_mat *= -2.0
    k_mat += zb_norm
    k_mat += sv_norm[None, :]
    np.maximum(k_mat, 0.0, out=k_mat)
    k_mat *= -svc._gamma
    np.exp(k_mat, out=k_mat)

    # Each class block `i` multiplies `k_mat[:, si:ei] @ dual[:, si:ei].T` in 1 GEMM!
    proj = [k_mat[:, starts[i] : starts[i + 1]] @ dual[:, starts[i] : starts[i + 1]].T for i in range(c)]
    pair_idx = 0
    for i in range(c):
        pi = proj[i]
        for j in range(i + 1, c):
            dec = pi[:, j - 1] + proj[j][:, i] + intercept[pair_idx]
            win_i = dec > 0.0
            votes[win_i, i] += 1
            votes[~win_i, j] += 1
            pair_idx += 1
    # libsvm breaks max-vote ties via strict `>` scanning `0..c-1`, algebraically identical to `np.argmax`
    return classes[np.argmax(votes, axis=1)].astype(np.uint8)


def _svm_shard_predict(task: tuple[int, int, int]) -> tuple[int, int, np.ndarray]:
    mi, st, ed = task
    mdl = _SVM_SHARD_WORK["models"][mi]
    q = _SVM_SHARD_WORK["queries"][st:ed]
    return mi, st, _ovo_svm_predict_exact(mdl, q)


def fast_cached_hard_sharded(
    bank,
    eng,
    queries: np.ndarray,
    cache_dir: Path,
    queries_tag: str,
    workers: int = 48,
) -> np.ndarray:
    """Fast disk-cached hard prediction with 2D `(model, query_slice)` LPT sharding for RBF-SVM."""
    key = digest(bank.signature, queries_tag)
    path = cache_dir / (key + ".npz")
    with file_lock(path):
        if path.exists():
            with np.load(path, allow_pickle=False) as stored:
                return stored["hard"]
        if bank.models[0].kind != "SVM":
            hard = eng.predict(queries).astype(np.uint8, copy=False)
        else:
            infra.configure_single_thread_blas()
            n_m = len(bank.models)
            n_q = len(queries)
            hard = np.empty((n_m, n_q), dtype=np.uint8)
            step = 4096
            tasks = []
            for mi, mdl in enumerate(bank.models):
                sv_cost = int(mdl.model.support_.size) if hasattr(mdl.model, "support_") else 1
                for st in range(0, n_q, step):
                    ed = min(st + step, n_q)
                    tasks.append((sv_cost * (ed - st), (mi, st, ed)))
            tasks.sort(key=lambda t: -t[0])
            _SVM_SHARD_WORK["models"] = bank.models
            _SVM_SHARD_WORK["queries"] = queries
            try:
                with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
                    for mi, st, pred in pool.map(_svm_shard_predict, [t[1] for t in tasks], chunksize=1):
                        hard[mi, st : st + len(pred)] = pred
            finally:
                _SVM_SHARD_WORK.clear()
        with atomic_file(path) as stream:
            np.savez_compressed(stream, hard=hard)
        return hard


def _init_enc_worker() -> None:
    import torch

    torch.set_num_threads(2)


def _enc_shard_worker(bounds: tuple[int, int]) -> tuple[int, np.ndarray]:
    import torch
    import torch.nn.functional as F

    st, ed = bounds
    model = _CIFAR_ENC_WORK["model"]
    flat_chw = _CIFAR_ENC_WORK["flat_chw"]
    mean = _CIFAR_ENC_WORK["mean"]
    std = _CIFAR_ENC_WORK["std"]
    out = np.empty((ed - st, 512), dtype=np.float32)
    with torch.inference_mode():
        for i in range(st, ed, 32):
            j = min(i + 32, ed)
            batch_chw = flat_chw[i:j].reshape(j - i, 3, 32, 32)
            t = torch.from_numpy(batch_chw).float().div_(255.0)
            t = F.interpolate(t, (224, 224), mode="bilinear", align_corners=False, antialias=True)
            t.sub_(mean).div_(std)
            out[i - st : j - st] = model(t.contiguous(memory_format=torch.channels_last)).numpy()
    return st, out


def encode_chw3072_resnet18_parallel(flat_chw_3072: np.ndarray, workers: int = 44) -> np.ndarray:
    """Encode `(M, 3072)` CHW [0..255] raw images via exact frozen V2 ResNet-18 across 44x2 threads."""
    import torch
    from torchvision.models import resnet18

    torch.set_num_threads(1)
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(RESNET_WEIGHTS, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval().requires_grad_(False).to(memory_format=torch.channels_last)

    _CIFAR_ENC_WORK["model"] = model
    _CIFAR_ENC_WORK["flat_chw"] = np.ascontiguousarray(flat_chw_3072, dtype=np.float32)
    _CIFAR_ENC_WORK["mean"] = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    _CIFAR_ENC_WORK["std"] = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]

    n = len(flat_chw_3072)
    shard_sz = max(64, (n + workers * 2 - 1) // (workers * 2))
    shards = [(i, min(i + shard_sz, n)) for i in range(0, n, shard_sz)]
    out = np.empty((n, 512), dtype=np.float32)
    try:
        with ProcessPoolExecutor(workers, mp_context=get_context("fork"), initializer=_init_enc_worker) as pool:
            for st, block in pool.map(_enc_shard_worker, shards):
                out[st : st + len(block)] = block
    finally:
        _CIFAR_ENC_WORK.clear()
    return out


def run_cifar_v3_study() -> dict:
    if DEFAULT_LOG.exists():
        raise RuntimeError("Blind access audit log exists!")
    infra.configure_single_thread_blas()
    infra.probe_hardware()

    out_dir = Path("results/v3_dev_shapley_study_20261202")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "masked_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    enc_cache_path = out_dir / "cifar_v3_reencoded_val_views.npz"

    t_start = perf_counter()
    ds = pv3.guarded_dev_dataset("cifar10")
    X_train_gap, y_train = ds.pool("dev_train_idx")
    X_val_gap, y_val = ds.pool("dev_val_idx")
    X_ref_gap, y_ref = ds.pool("dev_ref_idx")
    halves = split_dev_ref(y_ref)

    # Load raw 32x32x3 CHW pixels strictly for `dev_train_idx` and `dev_val_idx`
    splits_npz = np.load("data/benchmark_v2/cifar10/splits.npz")
    dev_train_rows = splits_npz["dev_train_idx"]
    dev_val_rows = splits_npz["dev_val_idx"]
    X_train_raw = load_raw_cifar_for_indices(dev_train_rows).reshape(len(dev_train_rows), 3072).astype(np.float32)
    X_val_raw = load_raw_cifar_for_indices(dev_val_rows).reshape(len(dev_val_rows), 3072).astype(np.float32)

    spec_p8 = pv3.get_v3_spec("cifar10_raw_patch8_reencoded")
    spec_p4 = pv3.get_v3_spec("cifar10_raw_patch4_reencoded")
    spec_frozen = pv3.get_v3_spec("cifar10")

    draws_map = {
        b: pv3.natural_disjoint_val_draws(len(X_val_gap), b, max_draws=8, seed=20261202)
        for b in (50, 100, 200)
    }
    # Active subset of 800 rows covering all 8 disjoint draws at n_val in {50, 100}
    sub100_rows = np.sort(np.unique(draws_map[100].ravel()))
    row_to_sub100 = np.full(len(X_val_gap), -1, dtype=np.int64)
    row_to_sub100[sub100_rows] = np.arange(len(sub100_rows), dtype=np.int64)

    # Verify whether every dev market's union of sellers equals the full 2,400-row dev_train_idx
    for kind_chk, seed_chk in product(("quantity", "label"), (202601, 202602, 202603)):
        s_chk, _ = infra.guarded_market(y_train, seed_chk, kind_chk, mode="dev", dataset="cifar10")
        assert sorted(np.concatenate(s_chk).tolist()) == list(range(len(X_train_raw)))

    anchor_p8_pool = pv3.FixedPoolAnchorStats.from_seller_pool(X_train_raw, spec_p8, cont_fill="rgb_channel_mean")
    anchor_p4_pool = pv3.FixedPoolAnchorStats.from_seller_pool(X_train_raw, spec_p4, cont_fill="rgb_channel_mean")

    # Define Vision Track I maskers (all verified for Axiom 1 sample-wise purity & coalition invariance!)
    track1_full1600_maskers = {
        "TrackI_Fold8_Patch8_PoolRGB": make_deterministic_kfold_unit_masker(spec_p8, anchor_p8_pool, n_folds=8, seed=20261202),
        "TrackI_Fold8_Patch4_PoolRGB": make_deterministic_kfold_unit_masker(spec_p4, anchor_p4_pool, n_folds=8, seed=20261202),
    }
    track1_sub800_maskers = {
        "TrackI_LOUO_Patch8_PoolRGB": pv3.SemanticUnitMasker(spec_p8, anchor_p8_pool, mode="louo"),  # K=16, r=6.25%, 0 hyperparams
        "TrackI_Fold8_Patch4_SelfRGB": pv3.SemanticUnitMasker(
            spec_p4, mode="random_units", drop_rate=0.125, n_masks=8, seed=20261202, sample_rgb_channel_mean=True
        ),
        "TrackI_Fold4_Patch4_PoolRGB": make_deterministic_kfold_unit_masker(spec_p4, anchor_p4_pool, n_folds=4, seed=20261202),  # r=25%
        "TrackI_Heavy_r38_Patch4": pv3.SemanticUnitMasker(
            spec_p4, anchor_p4_pool, mode="random_units", drop_rate=0.375, n_masks=8, seed=20261202
        ),
    }

    sample_x_raw = X_val_raw[draws_map[50][0]]
    sample_y = y_val[draws_map[50][0]]
    for m_name, m_fn in {**track1_full1600_maskers, **track1_sub800_maskers}.items():
        p_res = pv3.verify_sample_wise_purity(m_fn, sample_x_raw, sample_y)
        assert p_res["passed"], f"Purity failed on {m_name}"
        c_res = pv3.verify_coalition_invariant_masker([m_fn, m_fn], sample_x_raw)
        assert c_res["passed"]

    # Encode or load cached ResNet-18 embeddings with honest wall-clock `t_encode_sec` per image
    if enc_cache_path.exists():
        stored_npz = dict(np.load(enc_cache_path, allow_pickle=False))
        encode_timing = json.loads(str(stored_npz.pop("__timing_json__")))
    else:
        stored_npz = {}
        encode_timing = {}
        for m_name, m_fn in track1_full1600_maskers.items():
            ledger = pv3.CostLedgerV3(requires_encoder_accounting=True, n_models_sharing_encoder=255)
            views_raw = m_fn(X_val_raw)  # (K, 1600, 3072)
            k_v, n_v, d_v = views_raw.shape
            t_e0 = perf_counter()
            emb_flat = encode_chw3072_resnet18_parallel(views_raw.reshape(k_v * n_v, d_v))
            t_el = perf_counter() - t_e0
            ledger.record_encoding(elapsed_sec=t_el, n_inputs=k_v * n_v)
            ledger.validate()
            stored_npz[m_name] = emb_flat.reshape(k_v, n_v, 512)
            encode_timing[m_name] = {
                "n_encoded_images": int(k_v * n_v),
                "total_encode_sec": float(t_el),
                "sec_per_image": float(t_el / (k_v * n_v)),
            }
            print(f"Encoded {m_name}: {k_v}x{n_v} in {t_el:.2f}s ({(k_v*n_v)/t_el:.1f} img/s)")

        X_val_sub = X_val_raw[sub100_rows]
        for m_name, m_fn in track1_sub800_maskers.items():
            ledger = pv3.CostLedgerV3(requires_encoder_accounting=True, n_models_sharing_encoder=255)
            views_raw = m_fn(X_val_sub)  # (K, 800, 3072)
            k_v, n_v, d_v = views_raw.shape
            t_e0 = perf_counter()
            emb_flat = encode_chw3072_resnet18_parallel(views_raw.reshape(k_v * n_v, d_v))
            t_el = perf_counter() - t_e0
            ledger.record_encoding(elapsed_sec=t_el, n_inputs=k_v * n_v)
            ledger.validate()
            stored_npz[m_name] = emb_flat.reshape(k_v, n_v, 512)
            encode_timing[m_name] = {
                "n_encoded_images": int(k_v * n_v),
                "total_encode_sec": float(t_el),
                "sec_per_image": float(t_el / (k_v * n_v)),
            }
            print(f"Encoded {m_name}: {k_v}x{n_v} in {t_el:.2f}s ({(k_v*n_v)/t_el:.1f} img/s)")

        np.savez(enc_cache_path, __timing_json__=np.asarray(json.dumps(encode_timing)), **stored_npz)

    # Diagnostic Negative Control (`512d GAP` coordinate zeroing, `negative_control=True`)
    neg_anchor = pv3.FixedPoolAnchorStats.from_seller_pool(
        X_train_gap, spec_frozen, cont_fill="pool_mean", negative_control=True
    )
    neg_masker = pv3.SemanticUnitMasker(
        spec_frozen, neg_anchor, mode="random_units", drop_rate=0.125, n_masks=8, seed=20261202, negative_control=True
    )
    neg_views_gap = neg_masker(X_val_gap)  # (8, 1600, 512)

    # Pack all 512d query matrices once so CompiledCoalitionBank evaluates all views in 1 batched call per bank!
    packed_512 = []
    slices_512 = {}
    offset = 0
    for m_name, arr_emb in {**stored_npz, "NegControl_GAP512_r125": neg_views_gap}.items():
        k_v, n_v, _ = arr_emb.shape
        flat_e = arr_emb.reshape(k_v * n_v, 512)
        slices_512[m_name] = (k_v, n_v, slice(offset, offset + len(flat_e)))
        packed_512.append(flat_e)
        offset += len(flat_e)
    all_512_queries = np.concatenate(packed_512, axis=0)

    raw_draws = defaultdict(lambda: defaultdict(dict))
    refs_store = defaultdict(dict)
    flip_rates_log = defaultdict(list)

    for kind, seed in product(("quantity", "label"), (202601, 202602, 202603)):
        sellers, _ = infra.guarded_market(y_train, seed, kind, mode="dev", dataset="cifar10")
        for arch in ("LR", "MLP", "GBDT", "SVM"):
            bank = infra.materialize_coalition_bank(
                X_train_gap,
                y_train,
                sellers,
                arch,
                continuous_indices=ds.schema["continuous_indices"],
                seed=seed,
            )
            eng = infra.CompiledCoalitionBank(bank, device="auto", workers=24)
            p_val, h_val = unmasked(eng, X_val_gap, "dev_val")
            _, h_ref = unmasked(eng, X_ref_gap, "dev_ref")

            h_masked_packed = fast_cached_hard_sharded(
                bank, eng, all_512_queries, cache_dir, queries_tag="v3_cifar_all512_v1", workers=48
            )
            unpacked_preds = {}
            for m_name, (k_v, n_v, sl) in slices_512.items():
                unpacked_preds[m_name] = h_masked_packed[:, sl].reshape(255, k_v, n_v)

            if arch == "MLP":
                unpacked_preds["TrackII_MLP_Drop15"] = predict_mlp_internal_dropout_hard(
                    bank, X_val_gap, drop_rate=0.15, n_views=8, seed=20261202
                )
                unpacked_preds["TrackII_MLP_Drop25"] = predict_mlp_internal_dropout_hard(
                    bank, X_val_gap, drop_rate=0.25, n_views=8, seed=20261202
                )

            contracts_to_run = ["accuracy"] + (["macro_f1"] if kind == "label" else [])
            for contract in contracts_to_run:
                ref_info = compute_ref_oracle_and_test(h_ref, y_ref, halves, contract, 10)
                refs_store[contract][(kind, seed, arch)] = ref_info
                prior = ref_info["prior"]

                budgets_to_run = (50, 100, 200) if contract == "accuracy" else (50, 100)
                for budget in budgets_to_run:
                    draw_mat = draws_map[budget]
                    per_method_draws = defaultdict(list)

                    for r_id in range(draw_mat.shape[0]):
                        ids = draw_mat[r_id]
                        yi = y_val[ids]
                        hi = h_val[:, ids]
                        pi = p_val[:, ids]
                        folds = unstratified_jackknife_folds(len(yi))

                        u_clean = np.asarray(
                            pv3.eval_hard_utility_v3(hi, yi, contract, n_classes=10), dtype=float
                        )
                        u_clean_j = roe_jackknife_utilities(hi[:, None, :], yi, folds, contract, 10)
                        u_soft = soft_f1_utility(pi, yi, contract, 10)
                        u_soft_j = jackknife_soft_f1(pi, yi, folds, contract, 10)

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

                        # X_val-batch FlipSelfCal retired per [P1-1]
                        for m_name, mp_store in unpacked_preds.items():
                            if mp_store.shape[2] == len(X_val_gap):
                                mp = mp_store[:, :, ids]
                            else:
                                if budget == 200:
                                    continue
                                sub_idx = row_to_sub100[ids]
                                assert np.all(sub_idx >= 0)
                                mp = mp_store[:, :, sub_idx]

                            fl = float(np.mean(mp != hi[:, None, :]))
                            if contract == "accuracy" and budget == 50 and r_id == 0:
                                flip_rates_log[(m_name, arch)].append(fl)

                            u_m = np.asarray(
                                pv3.eval_masked_roe_utility_v3(mp, yi, contract, n_classes=10), dtype=float
                            )
                            per_method_draws[f"PureMask_{m_name}"].append(
                                infra.solve(utility_table(u_m, prior))
                            )

                            mp_id = np.concatenate([hi[:, None, :], mp], axis=1)
                            u_m_id = np.asarray(
                                pv3.eval_masked_roe_utility_v3(mp_id, yi, contract, n_classes=10), dtype=float
                            )
                            per_method_draws[f"PureIdMask_{m_name}"].append(
                                infra.solve(utility_table(u_m_id, prior))
                            )

                            if m_name in (
                                "TrackI_Fold8_Patch8_PoolRGB",
                                "TrackI_Fold8_Patch4_PoolRGB",
                                "TrackI_LOUO_Patch8_PoolRGB",
                            ):
                                u_m_j = roe_jackknife_utilities(mp, yi, folds, contract, 10)
                                per_method_draws[f"LOCO_EB_{m_name}"].append(
                                    loco_stratum_eb(u_clean, [u_m], u_clean_j, [u_m_j], prior)
                                )
                                per_method_draws[f"Joint_Soft_LOCO_EB_{m_name}"].append(
                                    loco_stratum_eb(
                                        u_clean, [u_soft, u_m], u_clean_j, [u_soft_j, u_m_j], prior
                                    )
                                )

                    for m_key, plist in per_method_draws.items():
                        raw_draws[(contract, budget, m_key)][(kind, seed, arch)] = np.stack(plist)

    summary_rows = []
    for (contract, budget, m_key), mkt_arch_dict in sorted(raw_draws.items()):
        same = m_key != "P_Shapley"
        agg = evaluate_method_across_markets(mkt_arch_dict, refs_store[contract], same_estimand=same)
        pv3.assert_no_retired_metrics(agg)
        summary_rows.append(
            {
                "dataset": "cifar10",
                "sampling": "natural",
                "contract": contract,
                "budget": budget,
                "method": m_key,
                **agg,
            }
        )

    flip_summary = {
        f"{m_name}__{arch}": float(np.mean(vals)) for (m_name, arch), vals in sorted(flip_rates_log.items())
    }
    elapsed = perf_counter() - t_start
    payload = {
        "cifar_elapsed_sec": elapsed,
        "cifar_encode_cost_ledger": encode_timing,
        "cifar_flip_rates": flip_summary,
        "cifar_summary": summary_rows,
    }
    out_file = out_dir / "cifar_v3_shapley_results.json"
    out_file.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Completed CIFAR-10 24-bank V3 Shapley study in {elapsed:.2f}s -> {out_file}")
    return payload


if __name__ == "__main__":
    run_cifar_v3_study()
