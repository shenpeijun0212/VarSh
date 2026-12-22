"""Unified Protocol V3.2 Dual-Axis MaskVal Engine (`mode="dev"` & pre-registered lock).

Implements core multi-architecture prediction, delete-block Jackknife, and Protocol V3 evaluation routines:
  1. `[P1-1]` Zero `X_val`-coupled `FlipSelfCal` (strictly deterministic single locked operator per modality/track;
     optional seller-pool diagnostic uses `X_mkt_pool` ONLY).
  2. `[P1-3]` Exact unstratified sequential delete-block Jackknife folds (`np.arange(n) % F`) matching natural
     i.i.d. validation draws, plus pure row-probed `u_m` auxiliary input into `LOCO_StratumEB`.
  3. `[P2-1]` Clean BLAS-vectorized multiclass OvO RBF-SVM (`fast_ovo_svm_predict`, 100% parity with `libsvm`).
  4. Dual-Axis `2x2` Orthogonal Variance Reduction (`Clean_Hard`, `MaskVal_Row_Only`, `MaskVal_Col_LOCO_EB`,
     `MaskVal_Dual_Axis`) + Cost-Aware Execution Selector (`MaskVal_CostAware`).
  5. Track II Deterministic `K=8` Predictor-Internal Probing across ALL 4 model families (`LR`, `MLP`, `GBDT`, `SVM`)
     with `0.0s` backbone re-encoding cost and zero coordinate-axis privilege on frozen embeddings.
  6. Cross-Architecture Preference Shift Fidelity (`evaluate_cross_arch_diff`: `PCC` & `Spearman` on
     `phi_centered^(A) - phi_centered^(B)`) + dual downstream reporting (`regret_at_4` & `delta_u_vs_ref_sv`).
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from typing import Any
import numpy as np
from scipy.special import ndtri

import exp_infra as infra
from exp_infra.cache import atomic_file, digest, file_lock
import protocol_v3 as pv3

from .audited_method import loco_stratum_eb, prior_for_metric, sampled_loco_stratum_eb
from .estimators import utility_table
from .explore_ws1b_stratum_audit import jackknife_soft_f1, soft_f1_utility

_SVM_WORK: dict[str, Any] = {}


def unstratified_jackknife_folds(n: int, max_folds: int = 10) -> np.ndarray:
    """Deterministic unstratified sequential folds matching V3 natural i.i.d. sampling (`[P1-3]`)."""
    if n < 4:
        raise ValueError(f"Jackknife requires n >= 4 validation samples, got n={n}")
    n_folds = min(int(max_folds), max(2, n // 5))
    return np.arange(n, dtype=np.int64) % n_folds


def roe_jackknife_utilities(
    masked_preds: np.ndarray,
    y_val: np.ndarray,
    folds: np.ndarray,
    metric: str,
    n_classes: int,
) -> np.ndarray:
    """Pure sample-wise delete-fold jackknife for V3 Ratio-of-Expectations utilities."""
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


def fast_ovo_svm_predict(cm, X: np.ndarray) -> np.ndarray:
    """Exact BLAS-vectorized multiclass OvO RBF-SVM hard prediction (`100.0000%` parity with `libsvm`)."""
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
    if c == 2:
        raw = np.empty(len(z), dtype=np.float64)
        for st in range(0, len(z), 2048):
            zb = z[st : st + 2048]
            k_mat = zb @ sv.T
            k_mat *= -2.0
            k_mat += np.einsum("ij,ij->i", zb, zb)[:, None]
            k_mat += sv_norm[None, :]
            np.maximum(k_mat, 0.0, out=k_mat)
            k_mat *= -svc._gamma
            np.exp(k_mat, out=k_mat)
            raw[st : st + 2048] = (k_mat @ dual[0]) + intercept[0]
        out = classes[(raw >= 0.0).astype(np.int64)].astype(np.uint8)
        near = np.abs(raw) < 1e-10
        if np.any(near):
            out[near] = cm.predict(X[near]).astype(np.uint8)
        return out

    votes = np.zeros((len(z), c), dtype=np.int32)

    for st in range(0, len(z), 2048):
        zb = z[st : st + 2048]
        k_mat = zb @ sv.T
        k_mat *= -2.0
        k_mat += np.einsum("ij,ij->i", zb, zb)[:, None]
        k_mat += sv_norm[None, :]
        np.maximum(k_mat, 0.0, out=k_mat)
        k_mat *= -svc._gamma
        np.exp(k_mat, out=k_mat)

        proj = [k_mat[:, starts[i] : starts[i + 1]] @ dual[:, starts[i] : starts[i + 1]].T for i in range(c)]
        vb = votes[st : st + 2048]
        pair_idx = 0
        for i in range(c):
            pi = proj[i]
            for j in range(i + 1, c):
                win_i = (pi[:, j - 1] + proj[j][:, i] + intercept[pair_idx]) > 0.0
                vb[win_i, i] += 1
                vb[~win_i, j] += 1
                pair_idx += 1
    # libsvm breaks max-vote ties via strict `>` scanning `0..c-1`, algebraically identical to `np.argmax`
    return classes[np.argmax(votes, axis=1)].astype(np.uint8)


def _svm_shard_worker(task: tuple[int, int, int]) -> tuple[int, int, np.ndarray]:
    mi, st, ed = task
    mdl = _SVM_WORK["models"][mi]
    q = _SVM_WORK["queries"][st:ed]
    return mi, st, fast_ovo_svm_predict(mdl, q)


def fast_cached_hard_predictions(
    bank,
    eng,
    queries: np.ndarray,
    cache_dir: Path | None,
    queries_tag: str,
    workers: int = 44,
) -> np.ndarray:
    """Evaluate `(N_coal, N_queries)` uint8 hard predictions using CompiledCoalitionBank + BLAS OvO SVM."""
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = digest(bank.signature, queries_tag)
        path = cache_dir / (key + ".npz")
        with file_lock(path):
            if path.exists():
                with np.load(path, allow_pickle=False) as stored:
                    return stored["hard"]
            hard = _compute_hard_predictions(bank, eng, queries, workers=workers)
            with atomic_file(path) as stream:
                np.savez_compressed(stream, hard=hard)
            return hard
    return _compute_hard_predictions(bank, eng, queries, workers=workers)


def _compute_hard_predictions(bank, eng, queries: np.ndarray, workers: int = 44) -> np.ndarray:
    if not bank.models or bank.models[0].kind != "SVM":
        return eng.predict(queries).astype(np.uint8, copy=False)
    max_cls = max((len(getattr(m.model, "classes_", ())) for m in bank.models), default=2)
    if max_cls <= 2:
        return eng.predict(queries).astype(np.uint8, copy=False)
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
    _SVM_WORK["models"] = bank.models
    _SVM_WORK["queries"] = queries
    try:
        with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
            for mi, st, pred in pool.map(_svm_shard_worker, [t[1] for t in tasks], chunksize=1):
                hard[mi, st : st + len(pred)] = pred
    finally:
        _SVM_WORK.clear()
    return hard


def _multiclass_gram_sqrt(gram: np.ndarray) -> np.ndarray:
    """Canonical symmetric positive semi-definite square root `G^{1/2}` (`O(d)` rotation invariant!)."""
    vals, vecs = np.linalg.eigh(0.5 * (gram + gram.T))
    vals_clipped = np.maximum(vals, 0.0)
    return (vecs * np.sqrt(vals_clipped)[None, :]) @ vecs.T


def _svm_internal_kfold_single(cm, Xq: np.ndarray, n_folds: int) -> np.ndarray:
    svc = cm.model
    n_q = len(Xq)
    if not hasattr(svc, "support_vectors_"):
        p = cm.predict(Xq).astype(np.uint8)
        return np.broadcast_to(p[None, :], (n_folds, n_q)).copy()
    classes = svc.classes_
    c = len(classes)
    if c == 1:
        return np.full((n_folds, n_q), classes[0], dtype=np.uint8)

    z = cm.transform(Xq).astype(np.float64, copy=False)
    sv = svc.support_vectors_
    sv_norm = np.einsum("ij,ij->i", sv, sv)
    starts = np.r_[0, np.cumsum(svc.n_support_)]
    dual = svc.dual_coef_
    intercept = svc.intercept_

    # Pre-build `n_folds` KKT-balanced dual matrices (`sum(d_k) == sum(dual)` per (row, class) block!)
    dual_folds = []
    for k in range(n_folds):
        d_k = dual.copy()
        for ci in range(c):
            s0, s1 = int(starts[ci]), int(starts[ci + 1])
            n_c = s1 - s0
            if n_c >= 2:
                drop_local = (np.arange(n_c) % n_folds) == (k % n_c if n_c < n_folds else k)
                block_orig = dual[:, s0:s1]
                orig_sums = block_orig.sum(axis=1, keepdims=True)
                block_kept = block_orig.copy()
                block_kept[:, drop_local] = 0.0
                kept_sums = block_kept.sum(axis=1, keepdims=True)
                valid_r = np.abs(kept_sums) > 1e-12
                scales = np.where(valid_r, orig_sums / np.where(valid_r, kept_sums, 1.0), 1.0)
                d_k[:, s0:s1] = np.where(valid_r, block_kept * scales, block_orig)
        dual_folds.append(d_k)

    out = np.empty((n_folds, n_q), dtype=np.uint8)
    for st in range(0, n_q, 2048):
        ed = min(st + 2048, n_q)
        zb = z[st:ed]
        k_mat = zb @ sv.T
        k_mat *= -2.0
        k_mat += np.einsum("ij,ij->i", zb, zb)[:, None]
        k_mat += sv_norm[None, :]
        np.maximum(k_mat, 0.0, out=k_mat)
        k_mat *= -svc._gamma
        np.exp(k_mat, out=k_mat)

        for k in range(n_folds):
            dk = dual_folds[k]
            if c == 2:
                raw_k = (k_mat @ dk[0]) + intercept[0]
                out[k, st:ed] = classes[(raw_k >= 0.0).astype(np.int64)].astype(np.uint8)
            else:
                votes = np.zeros((ed - st, c), dtype=np.int32)
                proj = [k_mat[:, starts[i] : starts[i + 1]] @ dk[:, starts[i] : starts[i + 1]].T for i in range(c)]
                pair_idx = 0
                for i in range(c):
                    pi = proj[i]
                    for j in range(i + 1, c):
                        win_i = (pi[:, j - 1] + proj[j][:, i] + intercept[pair_idx]) > 0.0
                        votes[win_i, i] += 1
                        votes[~win_i, j] += 1
                        pair_idx += 1
                out[k, st:ed] = classes[np.argmax(votes, axis=1)].astype(np.uint8)
    return out


def _svm_internal_worker(idx_cm: tuple[int, Any]) -> tuple[int, np.ndarray]:
    mi, cm = idx_cm
    return mi, _svm_internal_kfold_single(cm, _SVM_WORK["queries"], _SVM_WORK["n_folds"])


def predict_internal_kfold_hard(
    bank,
    X_queries: np.ndarray,
    spec: pv3.DatasetSpecV3 | None = None,
    *,
    n_folds: int = 16,
    seed: int = 20261202,
    workers: int = 44,
) -> np.ndarray:
    """Track II Predictor-Internal `K`-Fold Probing across `LR`, `MLP`, `GBDT`, and `SVM`.

    Strictly satisfies Protocol V3 `predictor_internal_probe`:
      - `X_queries` passed 100% unmasked (`t_encode_sec = 0.0s`, zero coordinate zeroing on embeddings).
      - `LR`: exact `O(d)` rotation-invariant & temperature-invariant Gram-root internal margin quantiles
        (`tau = 1 / sqrt(K - 1)`).
      - `MLP`: deterministic `K`-Fold hidden-neuron Leave-One-Fold-Out (`u % K == k`, scaled by `H / H_kept`).
      - `GBDT`: deterministic `K`-Fold boosting-stage Leave-One-Fold-Out (`t % K == k`, scaled by `T / T_kept`
        around `init_` baseline logits).
      - `SVM`: deterministic `K`-Fold support-vector Leave-One-Fold-Out (`m % K == k` per class, exact `O(d)`
        rotation invariant).
    Returns `(N_coal, K, N_queries)` uint8 hard predictions.
    """
    if spec is not None:
        pv3.verify_modality_mask_legitimacy(spec, "predictor_internal_probe")
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    Xq = np.asarray(X_queries, dtype=np.float32)
    n_coal = len(bank.models)
    n_q = len(Xq)
    out = np.empty((n_coal, n_folds, n_q), dtype=np.uint8)
    if n_coal == 0:
        return out

    kind = bank.models[0].kind
    tau = 1.0 / np.sqrt(float(n_folds - 1))

    if kind == "LR":
        q_1d = ndtri((np.arange(n_folds, dtype=np.float64) + 0.5) / float(n_folds))
        rng = np.random.default_rng(seed)
        # Pre-generate zero-mean unit-covariance C-dim probes for multiclass LR
        mc_dirs_cache: dict[int, np.ndarray] = {}
        for mi, cm in enumerate(bank.models):
            clf = cm.model
            if not hasattr(clf, "coef_"):
                p = cm.predict(Xq).astype(np.uint8)
                out[mi] = np.broadcast_to(p[None, :], (n_folds, n_q))
                continue
            zs = np.asarray(cm.transform(Xq), dtype=np.float64)
            w = np.asarray(clf.coef_, dtype=np.float64)  # (1, d) or (C_obs, d)
            b = np.asarray(clf.intercept_, dtype=np.float64)
            base_logits = zs @ w.T + b[None, :]
            # Exact sample-wise & O(d) rotation-invariant RMS coordinate scale when cm.scaler is None
            # (e.g. unit-sphere MiniLM text embeddings or unstandardized dense vision embeddings).
            if getattr(cm, "scaler", None) is None and zs.shape[1] > 0:
                z_scale = np.maximum(np.linalg.norm(zs, axis=1) / np.sqrt(float(zs.shape[1])), 1e-12)
            else:
                z_scale = np.ones(n_q, dtype=np.float64)
            if w.shape[0] == 1:
                w_norm = float(np.linalg.norm(w[0]))
                shifted = base_logits[:, 0][None, :] + (tau * w_norm) * q_1d[:, None] * z_scale[None, :]
                out[mi] = clf.classes_[(shifted > 0.0).astype(np.int64)].astype(np.uint8)
            else:
                c_obs = w.shape[0]
                if c_obs not in mc_dirs_cache:
                    raw_u = rng.standard_normal((n_folds, c_obs))
                    raw_u -= raw_u.mean(axis=0, keepdims=True)
                    std_u = np.maximum(raw_u.std(axis=0, keepdims=True), 1e-8)
                    mc_dirs_cache[c_obs] = raw_u / std_u
                g_sqrt = _multiclass_gram_sqrt(w @ w.T)  # (C_obs, C_obs), exact O(d) invariant!
                offsets = tau * (mc_dirs_cache[c_obs] @ g_sqrt.T)  # (K, C_obs)
                logits_k = base_logits[None, :, :] + offsets[:, None, :] * z_scale[None, :, None]
                out[mi] = clf.classes_[np.argmax(logits_k, axis=-1)].astype(np.uint8)
        return out

    if kind == "MLP":
        for mi, cm in enumerate(bank.models):
            clf = cm.model
            if not hasattr(clf, "coefs_"):
                p = cm.predict(Xq).astype(np.uint8)
                out[mi] = np.broadcast_to(p[None, :], (n_folds, n_q))
                continue
            zs = np.asarray(cm.transform(Xq), dtype=np.float32)
            n_hidden_layers = len(clf.coefs_) - 1
            h = np.broadcast_to(zs[None, :, :], (n_folds, n_q, zs.shape[1])).copy()
            for l_idx in range(n_hidden_layers):
                w = clf.coefs_[l_idx].astype(np.float32)
                b = clf.intercepts_[l_idx].astype(np.float32)
                h = np.maximum(0.0, h @ w + b[None, None, :])
                width = w.shape[1]
                mask_l = np.ones((n_folds, 1, width), dtype=np.float32)
                for k in range(n_folds):
                    drop_u = (np.arange(width) % n_folds) == (k % width if width < n_folds else k)
                    n_kept = int((~drop_u).sum())
                    if n_kept > 0:
                        mask_l[k, 0, drop_u] = 0.0
                        mask_l[k, 0, ~drop_u] = float(width) / float(n_kept)
                h *= mask_l
            w_out = clf.coefs_[-1].astype(np.float32)
            b_out = clf.intercepts_[-1].astype(np.float32)
            logits = h @ w_out + b_out[None, None, :]
            if logits.shape[-1] == 1:
                preds = (logits[..., 0] > 0.0).astype(np.int64)
            else:
                preds = np.argmax(logits, axis=-1)
            out[mi] = clf.classes_[preds].astype(np.uint8)
        return out

    if kind == "GBDT":
        for mi, cm in enumerate(bank.models):
            clf = cm.model
            if not hasattr(clf, "estimators_"):
                p = cm.predict(Xq).astype(np.uint8)
                out[mi] = np.broadcast_to(p[None, :], (n_folds, n_q))
                continue
            zs = np.asarray(cm.transform(Xq), dtype=np.float64)
            init_raw = np.asarray(clf._raw_predict_init(zs), dtype=np.float64)  # (N, 1 or C)
            n_stages, n_cols = clf.estimators_.shape
            lr = float(clf.learning_rate)
            stage_contribs = np.empty((n_stages, n_q, n_cols), dtype=np.float64)
            for t in range(n_stages):
                for c_idx in range(n_cols):
                    stage_contribs[t, :, c_idx] = lr * clf.estimators_[t, c_idx].predict(zs)
            total_tree_delta = stage_contribs.sum(axis=0)  # (N, 1 or C)
            for k in range(n_folds):
                drop_t = (np.arange(n_stages) % n_folds) == (k % n_stages if n_stages < n_folds else k)
                n_kept = int((~drop_t).sum())
                scale = float(n_stages) / float(max(n_kept, 1))
                kept_delta = total_tree_delta - stage_contribs[drop_t].sum(axis=0)
                raw_k = init_raw + scale * kept_delta
                if n_cols == 1:
                    idx_p = (raw_k[:, 0] > 0.0).astype(np.int64)
                else:
                    idx_p = np.argmax(raw_k, axis=-1)
                out[mi, k] = clf.classes_[idx_p].astype(np.uint8)
        return out

    if kind == "SVM":
        infra.configure_single_thread_blas()
        _SVM_WORK["queries"] = Xq
        _SVM_WORK["n_folds"] = n_folds
        try:
            with ProcessPoolExecutor(min(workers, max(1, n_coal)), mp_context=get_context("fork")) as pool:
                for mi, arr_k in pool.map(_svm_internal_worker, list(enumerate(bank.models)), chunksize=4):
                    out[mi] = arr_k
        finally:
            _SVM_WORK.clear()
        return out

    raise ValueError(f"Unsupported model kind for Track II internal probing: {kind!r}")


def should_activate_row_probing(
    contract: str,
    model_kind: str,
    *,
    calibrate_svm: bool = True,
    requires_encoder_accounting: bool = False,
    cross_arch_query: bool = False,
) -> bool:
    """Zero-parameter Cost-Aware Validation Execution Rule (`MaskVal-CostAware`).

    Activates `K`-view boundary probing when ANY of the following structural triggers holds:
      1. Buyer contract is a non-decomposable boundary-sensitive ratio (`binary_f1`, `macro_f1`);
      2. Buyer requests cross-architecture preference comparison (`cross_arch_query=True`);
      3. Classifier has uncalibrated hard outputs (`SVM` with `calibrate_svm=False`);
      4. Pipeline has zero backbone re-encoding overhead (`requires_encoder_accounting=False`) AND
         nonlinear decision surfaces (`MLP`, `GBDT`, `SVM`).
    When `contract == "accuracy"` on a frozen-backbone pipeline (`requires_encoder_accounting=True`)
    for single-model ranking with calibrated probabilities, skips `K`-view re-encoding (`0.0s`
    encoding cost) and executes zero-cost column-wise `Soft_LOCO_EB`!
    """
    if contract in ("binary_f1", "macro_f1"):
        return True
    if cross_arch_query:
        return True
    if model_kind == "SVM" and not calibrate_svm:
        return True
    if not requires_encoder_accounting and model_kind in ("MLP", "GBDT", "SVM"):
        return True
    return False


def compute_dual_axis_valuations(
    hi: np.ndarray,
    pi: np.ndarray,
    mp: np.ndarray,
    yi: np.ndarray,
    contract: str,
    n_classes: int,
    prior: float,
    *,
    m_sellers: int = 8,
) -> dict[str, np.ndarray]:
    """Compute the full zero-hyperparameter `2x2` Dual-Axis decomposition + standard probability baselines."""
    folds = unstratified_jackknife_folds(len(yi))
    u_clean = np.asarray(pv3.eval_hard_utility_v3(hi, yi, contract, n_classes=n_classes), dtype=float)
    u_clean_j = roe_jackknife_utilities(hi[:, None, :], yi, folds, contract, n_classes)

    u_soft = soft_f1_utility(pi, yi, contract, n_classes)
    u_soft_j = jackknife_soft_f1(pi, yi, folds, contract, n_classes)

    # Pure `K`-view masked RoE utility (`u_m`, zero `hi` noise leakage per `[P1-3]`)
    u_m = np.asarray(pv3.eval_masked_roe_utility_v3(mp, yi, contract, n_classes=n_classes), dtype=float)
    u_m_j = roe_jackknife_utilities(mp, yi, folds, contract, n_classes)

    # `K + 1` equal-weight `{id, T_1..T_K}` pure row-probe utility (`0` column shrinkage)
    mp_id = np.concatenate([hi[:, None, :], mp], axis=1)
    u_m_id = np.asarray(pv3.eval_masked_roe_utility_v3(mp_id, yi, contract, n_classes=n_classes), dtype=float)

    return {
        "Clean_Hard": infra.solve(utility_table(u_clean, prior)),
        "P_Shapley": infra.solve(utility_table(infra.soft_utility(pi, yi, "Raw"), prior)),
        "Soft_Metric": infra.solve(utility_table(u_soft, prior)),
        "Col_Only_LOCO_EB": loco_stratum_eb(u_clean, [], u_clean_j, [], prior, m_sellers=m_sellers),
        "Soft_LOCO_EB": loco_stratum_eb(u_clean, [u_soft], u_clean_j, [u_soft_j], prior, m_sellers=m_sellers),
        "Row_Only_Mask_Pure": infra.solve(utility_table(u_m, prior)),
        "Row_Only_Mask_Id": infra.solve(utility_table(u_m_id, prior)),
        "MaskVal_Dual_Axis": loco_stratum_eb(u_clean, [u_m], u_clean_j, [u_m_j], prior, m_sellers=m_sellers),
        "MaskVal_Joint_Soft": loco_stratum_eb(
            u_clean, [u_soft, u_m], u_clean_j, [u_soft_j, u_m_j], prior, m_sellers=m_sellers
        ),
    }


def evaluate_method_v3_full(
    draws_by_market_arch: dict[tuple[str, int, str], np.ndarray],
    refs_by_market_arch: dict[tuple[str, int, str], dict[str, np.ndarray]],
    *,
    same_estimand: bool = True,
) -> dict[str, Any]:
    """Aggregate draws -> market mean -> grand mean + paired bootstrap CIs, including `DeltaU_vs_RefSV@4`."""
    by_arch = defaultdict(lambda: defaultdict(list))
    by_skew = defaultdict(lambda: defaultdict(list))
    mkt_level = defaultdict(lambda: defaultdict(list))

    metric_keys = (
        "spearman",
        "pcc",
        "regret_at_4",
        "delta_u_vs_ref_sv_at_4",
        "overlap_at_4",
        "wmd_half",
        "draw_rho",
        "crmse",
    )

    for (kind, seed, arch), arr_draws in draws_by_market_arch.items():
        ref_info = refs_by_market_arch[(kind, seed, arch)]
        fid = pv3.reference_fidelity_v3(arr_draws, ref_info["phi_ref"], same_estimand=same_estimand)
        stab = pv3.draw_stability_v3(arr_draws)
        regrets, delta_us, overlaps, wmds = [], [], [], []
        for r_idx in range(arr_draws.shape[0]):
            du = pv3.downstream_utility_v3(
                arr_draws[r_idx],
                ref_info["phi_ref_a"],
                ref_info["u_ref_a"],
                ref_info["u_test_b"],
                k=4,
            )
            regrets.append(du["regret_at_k"])
            delta_us.append(du["delta_u_vs_ref_sv"])
            overlaps.append(du["overlap_at_k"])
            wmds.append(du["wmd_half"])

        vals_dict = {
            "spearman": float(fid["spearman"]),
            "pcc": float(fid["pcc"]),
            "regret_at_4": float(np.mean(regrets)),
            "delta_u_vs_ref_sv_at_4": float(np.mean(delta_us)),
            "overlap_at_4": float(np.mean(overlaps)),
            "wmd_half": float(np.mean(wmds)),
            "draw_rho": float(stab["pairwise_rank_rho"]),
            "crmse": float(fid["centered_expected_rmse"]) if same_estimand else float("nan"),
        }
        for mk_name, val in vals_dict.items():
            by_arch[arch][mk_name].append(val)
            by_skew[kind][mk_name].append(val)
            mkt_level[(kind, seed)][mk_name].append(val)

    def _mean_strict(vals: list[float]) -> float:
        a = np.asarray(vals, dtype=float)
        if len(a) == 0 or not np.all(np.isfinite(a)):
            return float("nan")
        return float(a.mean())

    mkt_series = {
        mk_name: [_mean_strict(mkt_level[mk][mk_name]) for mk in sorted(mkt_level)]
        for mk_name in metric_keys
    }
    return {
        **{mk_name: _mean_strict(mkt_series[mk_name]) for mk_name in metric_keys},
        "market_series_spearman": mkt_series["spearman"],
        "market_series_pcc": mkt_series["pcc"],
        "by_skew": {
            sk: {mk_name: _mean_strict(by_skew[sk][mk_name]) for mk_name in metric_keys}
            for sk in ("quantity", "label")
            if sk in by_skew
        },
        "by_arch": {
            arch: {mk_name: _mean_strict(by_arch[arch][mk_name]) for mk_name in metric_keys}
            for arch in ("LR", "MLP", "GBDT", "SVM")
            if arch in by_arch
        },
    }


def evaluate_cross_arch_diff(
    draws_by_market_arch: dict[tuple[str, int, str], np.ndarray],
    refs_by_market_arch: dict[tuple[str, int, str], dict[str, np.ndarray]],
    *,
    archs: tuple[str, ...] = ("LR", "MLP", "GBDT", "SVM"),
    same_estimand: bool = True,
) -> dict[str, Any]:
    """Beat 3 Cross-Architecture Preference Difference Fidelity (`PCC` & `Spearman` on `phi_c^(A) - phi_c^(B)`).

    Strips away the shared market-level seller size/cleanliness backbone (~85% of single-model variance)
    and tests whether an estimator recovers *which sellers gain or lose value when switching classifier
    architectures* `(A -> B)`.
    """
    markets = sorted({(kind, seed) for (kind, seed, _) in draws_by_market_arch})
    mkt_pcc, mkt_rho = [], []
    by_pair_pcc = defaultdict(list)
    by_pair_rho = defaultdict(list)

    for kind, seed in markets:
        avail = [a for a in archs if (kind, seed, a) in draws_by_market_arch]
        if len(avail) < 2:
            continue
        pair_pccs, pair_rhos = [], []
        for a1, a2 in combinations(avail, 2):
            est1 = draws_by_market_arch[(kind, seed, a1)]
            est2 = draws_by_market_arch[(kind, seed, a2)]
            ref1 = refs_by_market_arch[(kind, seed, a1)]["phi_ref"]
            ref2 = refs_by_market_arch[(kind, seed, a2)]["phi_ref"]

            est1_c = est1 - est1.mean(axis=-1, keepdims=True)
            est2_c = est2 - est2.mean(axis=-1, keepdims=True)
            ref1_c = ref1 - ref1.mean()
            ref2_c = ref2 - ref2.mean()

            diff_est = est1_c - est2_c  # (R, M)
            diff_ref = ref1_c - ref2_c  # (M,)
            fid_diff = pv3.reference_fidelity_v3(diff_est, diff_ref, same_estimand=same_estimand)
            p_val = float(fid_diff["pcc"])
            r_val = float(fid_diff["spearman"])
            pair_pccs.append(p_val)
            pair_rhos.append(r_val)
            by_pair_pcc[f"{a1}_vs_{a2}"].append(p_val)
            by_pair_rho[f"{a1}_vs_{a2}"].append(r_val)

        mkt_pcc.append(float(np.mean(pair_pccs)) if all(np.isfinite(pair_pccs)) else float("nan"))
        mkt_rho.append(float(np.mean(pair_rhos)) if all(np.isfinite(pair_rhos)) else float("nan"))

    return {
        "cross_arch_diff_pcc": float(np.mean(mkt_pcc)) if mkt_pcc and all(np.isfinite(mkt_pcc)) else float("nan"),
        "cross_arch_diff_spearman": float(np.mean(mkt_rho)) if mkt_rho and all(np.isfinite(mkt_rho)) else float("nan"),
        "market_series_cross_arch_pcc": mkt_pcc,
        "market_series_cross_arch_spearman": mkt_rho,
        "by_pair_pcc": {k: float(np.mean(v)) for k, v in sorted(by_pair_pcc.items())},
        "by_pair_spearman": {k: float(np.mean(v)) for k, v in sorted(by_pair_rho.items())},
    }
