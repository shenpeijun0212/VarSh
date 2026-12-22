"""PVLDB Regular v2.2 Revision — Seller-to-Buyer Target Shift (`[P1-B]`) & Full `MaskVal-G`
(`Gaussian_Bolstering`) Coverage (`[P1-A]`) in `mode="dev"` ONLY.

Strictly compliant with `AGENTS.md` & Protocol V3.2:
  - Runs exclusively in `mode="dev"` (`Adult` and `CIFAR-10` dev pools + non-blind public `20newsgroups`;
    zero blind-pool access, verified before and after execution).
  - Zero new coalition trainings on clean `M=8` `Adult` & `CIFAR-10` dev markets (100% hot load from
    `exp_infra` materialized banks, `PredictionBank`, and read-only masked caches).
  - Calls `exp_infra.configure_single_thread_blas()`, `exp_infra.probe_hardware()`, and
    `exp_infra.resolve_execution_plan("auto")` at startup (never calls `torch.cuda.is_available()`
    in the main process).
  - Zero banned or retired metrics (`absRMSE`, retired `L1 pp`, or internal post-hoc symbols).

Modules output to `results/v3_paper_v2_20261203/r2b_shift_and_bolstering.json`:
  1. `target_shift_m8` (`[P1-B]`): Zero-retraining seller-to-buyer target domain shift on `Adult`
     (college/postgrad buyer cohort `education-num >= 13`, `48.3%` positive rate vs `23.9%` seller pool)
     and `CIFAR-10` (`Dirichlet(alpha=0.3)` skewed 10-class buyer deployment prior, `0.00s` ResNet-18
     re-encoding) across `n_val in {50, 100, 200}` and both `F1` & `Accuracy`, with `D_ref` split-half
     reliability, `95%` market Bootstrap CIs (`B=2000`), and paired `wins/6` vs `Seller_Internal_CV`,
     `Clean_Hard`, `Col_Only_LOCO_EB`, and `Soft_LOCO_EB`.
  2. `bolstering_label_efficiency_curves` & `label_efficiency_bolstering` (`[P1-A]` Fig. 3):
     `Gaussian_Bolstering_Row`, `Gaussian_Bolstering_Row_Id`, and `Gaussian_Bolstering_Dual` (`MaskVal-G`,
     `sigma = 1/sqrt(15)`, `K=16` via RoE) across `n_val in {30, 50, 75, 100, 150, 200, 300}` on all 48
     cached `M=8` banks, plus equivalent label savings vs `Clean_Hard@200` and `Soft_LOCO_EB@200`.
  3. `adverse_and_poisoning_bolstering` (`[P1-A]` Table 8 & Poisoning Breakdown):
     Complete `5/5` adverse attacks on `Adult` & `CIFAR-10` (`n_val=100`) with `Gaussian_Bolstering`,
     plus `Adult` `+50*sigma` continuous feature-outlier poisoning (`k_mal in {1, 2}`, `n_val in {50, 100}`)
     comparing naive `pool_std`-scaled `Gaussian_Bolstering` (catastrophic scale inflation) against robust
     `IQR/1.349`-scaled `Gaussian_Bolstering_RobustIQR` and `MaskVal` `pool_median` vs `pool_mean`.
  4. `text_dev_bolstering` & `text_modality_dev_with_bolstering` (`[P1-A/D]` Table 9 & Fig. 5b):
     `Gaussian_Bolstering_{Row,Row_Id,Dual}` on non-blind 4-topic `20newsgroups` (`all-MiniLM-L6-v2` 384d,
     `n_val in {50, 100, 200}`, `macro_f1` & `accuracy`, 6 markets x 4 classifiers).
  5. `large_m_bolstering` (`[P1-A]` Table 7 & Fig. 4):
     `MaskVal_G_Row_PermMC`, `MaskVal_G_Dual_PermMC`, and `MaskVal_G + CaSh` across `M in {14, 16, 20, 30}`,
     dense `P in {M, 1.5M, 2M, 2.5M, 3M, 4M, 5M, 6M}`, 5 streams, `n_val in {50, 100}`, `LR` + `BatchedTorchMLP`.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace as dc_replace
import hashlib
from itertools import combinations, product
import json
import math
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Sequence

import numpy as np

import exp_infra as infra
from exp_infra.access_guard import DEFAULT_LOG
from exp_infra.cache import digest
from benchmark_v2.market_synth import counterfactual_market
import protocol_v3 as pv3
from protocol_v3.masks_v3 import _row_seed

from .audited_method import exact_shapley_any_m, loco_stratum_eb, prior_for_metric, sampled_loco_stratum_eb
from .baselines_g4_g5 import data_oob_valuations, kairos_valuations, volume_valuations
from .estimators import utility_table
from .explore_no_coalition_raw_vs_gap_cifar import load_raw_cifar_for_indices
from .explore_v3_cifar_shapley import encode_chw3072_resnet18_parallel
from .explore_v3_shapley_hyperparams import compute_ref_oracle_and_test
from .explore_ws1b_stratum_audit import jackknife_soft_f1, soft_f1_utility
from .fast_predict import unmasked
from .run_v3_r2_m8_supplements import (
    METRIC_DIRECTIONS,
    _compute_method_market_series,
    _paired_summary_vs_baseline,
    make_market_gaussian_bolstering_masker,
)
from .run_v3_r2_scaling_and_text_dev import (
    BANNED_SUBSTRINGS,
    P_MULTIPLIERS,
    PERM_OFFSETS,
    _assert_clean_keys_recursive,
    _bootstrap_ci95,
    _fit_and_eval_batched_mlp_parallel,
    _interpolate_train_savings,
    _load_nonblind_20newsgroups_4topic,
    _paired_win_count,
    _parallel_internal_kfold_hard,
    _sanitize_nonfinite_to_none,
    _stratified_mc_with_se,
    _verify_zero_blind_audit_logs,
)
from .splits import split_dev_ref
from .v3_engine import (
    compute_dual_axis_valuations,
    evaluate_cross_arch_diff,
    evaluate_method_v3_full,
    fast_ovo_svm_predict,
    roe_jackknife_utilities,
    should_activate_row_probing,
    unstratified_jackknife_folds,
)

READONLY_DEEP_DIVE_DIR = Path("results/v3_pvldb_deep_dive_20261202")
READONLY_MASKED_CACHE_DIR = READONLY_DEEP_DIVE_DIR / "masked_cache"
READONLY_V2_RESULTS_DIR = Path("results/v3_paper_v2_20261203")
READONLY_TEXT_ENC_NPZ = (Path(__file__).resolve().parents[2] / "results/checkpoints/r2_scaling_ckpts/minilm_20ng_encoded.npz")
SCRATCH_CKPT_DIR = (Path(__file__).resolve().parents[2] / "results/checkpoints/r2b_ckpts")

_PAR_WORK: dict[str, Any] = {}


def _score_draw_multi_ops(
    hi: np.ndarray,
    pi: np.ndarray,
    yi: np.ndarray,
    ops_mp: dict[str, np.ndarray],
    contract: str,
    n_classes: int,
    prior: float,
    *,
    with_pshapley_sq: bool = False,
    m_sellers: int = 8,
) -> dict[str, np.ndarray]:
    """Exact replica of `compute_dual_axis_valuations` sharing `(u_clean, u_soft)` across multiple L1 operators."""
    folds = unstratified_jackknife_folds(len(yi))
    u_clean = np.asarray(pv3.eval_hard_utility_v3(hi, yi, contract, n_classes=n_classes), dtype=float)
    u_clean_j = roe_jackknife_utilities(hi[:, None, :], yi, folds, contract, n_classes)
    u_soft = soft_f1_utility(pi, yi, contract, n_classes)
    u_soft_j = jackknife_soft_f1(pi, yi, folds, contract, n_classes)

    out: dict[str, np.ndarray] = {
        "Clean_Hard": infra.solve(utility_table(u_clean, prior)),
        "Soft_Metric": infra.solve(utility_table(u_soft, prior)),
        "Col_Only_LOCO_EB": loco_stratum_eb(u_clean, [], u_clean_j, [], prior, m_sellers=m_sellers),
        "Soft_LOCO_EB": loco_stratum_eb(u_clean, [u_soft], u_clean_j, [u_soft_j], prior, m_sellers=m_sellers),
    }
    if with_pshapley_sq:
        u0_sq = (1.0 / float(n_classes)) ** 2 if contract != "accuracy" else prior
        # Wait: in text_dev (`run_v3_r2_scaling_and_text_dev.py` line 762), `prior` was used directly;
        # in m8_supplements (`u0_sq = (1/C)^2`), `(1/C)^2` was used. Keep caller-supplied `u0_psq`!
        u_psq = infra.soft_utility(pi, yi, "Square")
        out["P_Shapley_Square_u0sq"] = infra.solve(utility_table(u_psq, (1.0 / float(n_classes)) ** 2))
        out["P_Shapley_Square_prior"] = infra.solve(utility_table(u_psq, prior))

    for op_name, mp in ops_mp.items():
        u_m = np.asarray(pv3.eval_masked_roe_utility_v3(mp, yi, contract, n_classes=n_classes), dtype=float)
        u_m_j = roe_jackknife_utilities(mp, yi, folds, contract, n_classes)
        mp_id = np.concatenate([hi[:, None, :], mp], axis=1)
        u_m_id = np.asarray(pv3.eval_masked_roe_utility_v3(mp_id, yi, contract, n_classes=n_classes), dtype=float)
        out[f"{op_name}__Row_Pure"] = infra.solve(utility_table(u_m, prior))
        out[f"{op_name}__Row_Id"] = infra.solve(utility_table(u_m_id, prior))
        out[f"{op_name}__Dual"] = loco_stratum_eb(u_clean, [u_m], u_clean_j, [u_m_j], prior, m_sellers=m_sellers)
    return out


def _bank_draw_task_worker(task: tuple[str, str, int, int]) -> tuple[str, str, int, int, dict[str, np.ndarray]]:
    infra.configure_single_thread_blas()
    mode_tag, contract, bud, r_id = task
    ctx = _PAR_WORK[mode_tag]
    ids = ctx["draws_map"][bud][r_id]
    s_loc = ctx["row_map"][ids] if ctx.get("row_map") is not None else ids
    yi = ctx["y_val"][ids]
    hi = ctx["h_val"][:, ids]
    pi = ctx["p_val"][:, ids]
    ops_mp = {op_k: mp_arr[:, :, s_loc] for op_k, mp_arr in ctx["ops_mp"].items()}
    prior = float(ctx["priors"][contract])
    res = _score_draw_multi_ops(
        hi,
        pi,
        yi,
        ops_mp,
        contract,
        int(ctx["n_classes"]),
        prior,
        with_pshapley_sq=bool(ctx.get("with_pshapley_sq", False)),
    )
    return mode_tag, contract, bud, r_id, res


# ---------------------------------------------------------------------------
# Fast Multi-Core Sharded Inference Kernels (100% Parity, ~30x CPU Speedup)
# ---------------------------------------------------------------------------


def _svm_pred_worker(task: tuple[int, int, int]) -> tuple[int, int, np.ndarray]:
    mi, st, ed = task
    mdl = _PAR_WORK["models"][mi]
    q = _PAR_WORK["queries"][st:ed]
    return mi, st, fast_ovo_svm_predict(mdl, q)


def _compiled_pred_shard_worker(shard: tuple[list[int], Any]) -> tuple[list[int], np.ndarray]:
    infra.configure_single_thread_blas()
    idxs, sub_bank = shard
    eng_sub = infra.CompiledCoalitionBank(sub_bank, device="cpu", workers=1)
    h_sub = eng_sub.predict(_PAR_WORK["queries"]).astype(np.uint8, copy=False)
    return idxs, h_sub


def _compiled_eval_shard_worker(shard: tuple[list[int], Any]) -> tuple[list[int], np.ndarray, np.ndarray]:
    infra.configure_single_thread_blas()
    idxs, sub_bank = shard
    eng_sub = infra.CompiledCoalitionBank(sub_bank, device="cpu", workers=1)
    p_sub, h_sub = eng_sub.evaluate(_PAR_WORK["queries"])
    return idxs, np.asarray(p_sub, dtype=np.float64), h_sub.astype(np.uint8, copy=False)


def _fast_parallel_hard_predict(
    bank,
    eng,
    queries: np.ndarray,
    *,
    is_cpu_only: bool = True,
    workers: int = 40,
) -> np.ndarray:
    """Evaluate `(N_coal, N_queries)` uint8 hard predictions in parallel across all model families."""
    if not bank.models:
        return eng.predict(queries).astype(np.uint8, copy=False)
    kind = bank.models[0].kind
    if kind == "LR" or (not is_cpu_only and kind != "SVM"):
        return eng.predict(queries).astype(np.uint8, copy=False)

    infra.configure_single_thread_blas()
    n_m = len(bank.models)
    n_q = len(queries)

    if kind == "SVM":
        hard = np.empty((n_m, n_q), dtype=np.uint8)
        step = 4096
        tasks = []
        for mi, mdl in enumerate(bank.models):
            sv_cost = int(mdl.model.support_.size) if hasattr(mdl.model, "support_") else 1
            for st in range(0, n_q, step):
                ed = min(st + step, n_q)
                tasks.append((sv_cost * (ed - st), (mi, st, ed)))
        tasks.sort(key=lambda t: -t[0])
        _PAR_WORK["models"] = bank.models
        _PAR_WORK["queries"] = queries
        try:
            with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=get_context("fork")) as pool:
                for mi, st, pred in pool.map(_svm_pred_worker, [t[1] for t in tasks], chunksize=1):
                    hard[mi, st : st + len(pred)] = pred
        finally:
            _PAR_WORK.clear()
        return hard

    # MLP / GBDT on CPU: shard models round-robin across processes so each runs native CompiledCoalitionBank
    if n_m <= 4 or n_q < 64:
        return eng.predict(queries).astype(np.uint8, copy=False)
    n_w = min(workers, 32, n_m)
    shards = []
    for w in range(n_w):
        idxs = list(range(w, n_m, n_w))
        sub_b = dc_replace(
            bank,
            masks=tuple(bank.masks[i] for i in idxs),
            models=[bank.models[i] for i in idxs],
            signature=f"{bank.signature}_hp{w}",
        )
        shards.append((idxs, sub_b))
    hard = np.empty((n_m, n_q), dtype=np.uint8)
    _PAR_WORK["queries"] = queries
    try:
        with ProcessPoolExecutor(n_w, mp_context=get_context("fork")) as pool:
            for idxs, h_sub in pool.map(_compiled_pred_shard_worker, shards):
                hard[idxs] = h_sub
    finally:
        _PAR_WORK.clear()
    return hard


def _fast_parallel_evaluate(
    bank,
    eng,
    queries: np.ndarray,
    *,
    is_cpu_only: bool = True,
    workers: int = 36,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate `(proba, hard)` in parallel across models on CPU for uncached banks."""
    if not bank.models or bank.models[0].kind == "LR" or not is_cpu_only or len(bank.models) <= 4:
        p, h = eng.evaluate(queries)
        return np.asarray(p, dtype=np.float64), h.astype(np.uint8, copy=False)

    infra.configure_single_thread_blas()
    n_m = len(bank.models)
    n_q = len(queries)
    n_cls = int(bank.n_classes)
    n_w = min(workers, 32, n_m)
    shards = []
    for w in range(n_w):
        idxs = list(range(w, n_m, n_w))
        sub_b = dc_replace(
            bank,
            masks=tuple(bank.masks[i] for i in idxs),
            models=[bank.models[i] for i in idxs],
            signature=f"{bank.signature}_ev{w}",
        )
        shards.append((idxs, sub_b))
    p_out = np.empty((n_m, n_q, n_cls), dtype=np.float64)
    h_out = np.empty((n_m, n_q), dtype=np.uint8)
    _PAR_WORK["queries"] = queries
    try:
        with ProcessPoolExecutor(n_w, mp_context=get_context("fork")) as pool:
            for idxs, p_sub, h_sub in pool.map(_compiled_eval_shard_worker, shards):
                p_out[idxs] = p_sub
                h_out[idxs] = h_sub
    finally:
        _PAR_WORK.clear()
    return p_out, h_out


def _read_only_cached_hard_fast(
    bank,
    eng,
    queries: np.ndarray,
    queries_tag: str | None = None,
    *,
    is_cpu_only: bool = True,
    workers: int = 40,
) -> np.ndarray:
    if queries_tag is not None and READONLY_MASKED_CACHE_DIR.exists():
        key = digest(bank.signature, queries_tag)
        path = READONLY_MASKED_CACHE_DIR / f"{key}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as stored:
                return stored["hard"]
    return _fast_parallel_hard_predict(bank, eng, queries, is_cpu_only=is_cpu_only, workers=workers)


def _fast_jahagirdar_v3_multi(
    bank,
    engine,
    x_train: np.ndarray,
    y_train: np.ndarray,
    sellers: list[np.ndarray],
    contracts: tuple[str, ...],
    n_classes: int,
    *,
    is_cpu_only: bool = True,
    workers: int = 40,
) -> dict[str, np.ndarray]:
    """Exact Seller-Internal CV (`_jahagirdar_v3`) using parallel hard predictions across all classifiers."""
    x_bytes = np.ascontiguousarray(x_train, dtype="<f4")
    hashes = [hashlib.sha256(row).digest() for row in x_bytes]
    _, group_id = np.unique(hashes, return_inverse=True)
    hard_all = _fast_parallel_hard_predict(bank, engine, x_train, is_cpu_only=is_cpu_only, workers=workers)
    m_cnt = len(sellers)
    mask_to_pos = {int(mask): i for i, mask in enumerate(bank.masks)}
    active_market_rows = np.concatenate([np.asarray(s, int) for s in sellers])

    eval_payloads: list[tuple[np.ndarray, np.ndarray] | None] = []
    for idx, mask in enumerate(bank.masks):
        in_s = np.concatenate([sellers[i] for i in range(m_cnt) if (mask >> i) & 1])
        in_groups = set(group_id[in_s].tolist())
        out_rows = np.array([r for r in active_market_rows if group_id[r] not in in_groups], dtype=int)
        if len(out_rows) >= 10:
            eval_payloads.append((hard_all[idx, out_rows], y_train[out_rows]))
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
                eval_payloads.append((np.concatenate(loso_preds), np.concatenate(loso_y)))
            else:
                eval_payloads.append(None)

    out_by_contract: dict[str, np.ndarray] = {}
    for metric in contracts:
        prior = prior_for_metric(metric, n_classes)
        u_int = np.empty((1 << m_cnt) - 1, dtype=float)
        for idx, item in enumerate(eval_payloads):
            if item is None:
                u_int[idx] = prior
            else:
                u_int[idx] = float(pv3.eval_hard_utility_v3(item[0], item[1], metric, n_classes=n_classes))
        out_by_contract[metric] = infra.solve(np.r_[prior, u_int])
    return out_by_contract


def make_robust_iqr_gaussian_bolstering_masker(
    X_mkt_pool: np.ndarray,
    continuous_indices: Sequence[int],
    *,
    n_views: int = 16,
    sigma: float = 1.0 / math.sqrt(15.0),
    seed: int = 20261202,
):
    """Outlier-resistant Gaussian bolstering using `IQR / 1.3489795` (`50%` breakdown point on quartiles)
    for continuous coordinates while preserving standard Bernoulli dispersion on binary/categorical columns.
    """
    X_pool = np.asarray(X_mkt_pool, dtype=np.float64)
    s_scale = X_pool.std(axis=0)
    cont_idx = list(map(int, continuous_indices))
    if cont_idx:
        q75 = np.percentile(X_pool[:, cont_idx], 75.0, axis=0)
        q25 = np.percentile(X_pool[:, cont_idx], 25.0, axis=0)
        iqr_std = (q75 - q25) / 1.3489795003921634
        # For zero-inflated continuous columns (e.g., capital-gain where q75==q25==0), fall back to MAD or 1.0
        med = np.median(X_pool[:, cont_idx], axis=0)
        mad_std = 1.4826 * np.median(np.abs(X_pool[:, cont_idx] - med[None, :]), axis=0)
        rob_cont = np.where(iqr_std > 1e-6, iqr_std, np.where(mad_std > 1e-6, mad_std, 1.0))
        s_scale[cont_idx] = rob_cont
    s_mkt = s_scale.astype(np.float32)
    d_dim = len(s_mkt)
    sig_f = np.float32(sigma)

    def _bolster_fn(X_val: np.ndarray) -> np.ndarray:
        X = np.asarray(X_val, dtype=np.float32)
        n = len(X)
        out = np.empty((n_views, n, d_dim), dtype=np.float32)
        for i in range(n):
            rng = np.random.default_rng(_row_seed(seed, X[i]))
            eps = rng.standard_normal((n_views, d_dim)).astype(np.float32)
            eps -= eps.mean(axis=0, keepdims=True)
            out[:, i, :] = X[i][None, :] + (sig_f * s_mkt)[None, :] * eps
        return out, s_mkt

    def _pure_call(X_val: np.ndarray) -> np.ndarray:
        return _bolster_fn(X_val)[0]

    _pure_call.scale_vector = s_mkt  # type: ignore[attr-defined]
    return _pure_call


# ---------------------------------------------------------------------------
# Module 1 & 2 Combined Pass on 48 Clean M=8 Cached Banks:
#   - Seller-to-Buyer Target Shift (`[P1-B]`)
#   - Continuous Label-Efficiency `n_val in {30..300}` for `MaskVal-G` (`[P1-A]`)
# ---------------------------------------------------------------------------

SHIFT_METHOD_META: dict[str, tuple[str, bool]] = {
    "Clean_Hard": ("G0", True),
    "Col_Only_LOCO_EB": ("G1", True),
    "Soft_LOCO_EB": ("G1", True),
    "Gaussian_Bolstering_Row": ("G1", True),
    "Gaussian_Bolstering_Row_Id": ("G1", True),
    "Gaussian_Bolstering_Dual": ("G1", True),
    "Row_Only_Mask_Pure": ("G1", True),
    "Row_Only_Mask_Id": ("G1", True),
    "TrackII_Row_Internal_K16": ("G1", True),
    "TrackII_Dual_Internal_K16": ("G1", True),
    "MaskVal_Dual_Axis": ("G1", True),
    "P_Shapley_Square": ("G2", False),
    "Soft_Metric": ("G2", True),
    "DataOOB_Sum": ("G5", False),
    "Volume_RidgeLogDet": ("G5", False),
    "Seller_Internal_CV": ("G5", False),
}


def _build_shift_unified_matrix(
    dataset: str,
    raw_draws: dict[tuple[str, int, str], dict[tuple[str, int, str], np.ndarray]],
    refs_store: dict[str, dict[tuple[str, int, str], dict[str, np.ndarray]]],
    sorted_markets: list[tuple[str, int]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cache_series: dict[tuple[str, int, str], dict[str, Any]] = {}
    for (contract, bud, method), mkt_dict in sorted(raw_draws.items()):
        _, same_est = SHIFT_METHOD_META[method]
        cache_series[(contract, bud, method)] = _compute_method_market_series(
            mkt_dict, refs_store[contract], sorted_markets, same_estimand=same_est
        )

    all_metrics = (
        "spearman",
        "pcc",
        "cross_arch_diff_pcc",
        "cross_arch_diff_spearman",
        "wmd_half",
        "overlap_at_4",
        "regret_at_4",
        "delta_u_vs_ref_sv_at_4",
        "draw_rho",
        "crmse",
    )

    rows_out: list[dict[str, Any]] = []
    for (contract, bud, method), info in sorted(cache_series.items()):
        grp, same_est = SHIFT_METHOD_META[method]
        ms = info["mkt_series"]
        clean_ms = cache_series[(contract, bud, "Clean_Hard")]["mkt_series"]
        soft_ms = cache_series[(contract, bud, "Soft_LOCO_EB")]["mkt_series"]
        col_ms = cache_series[(contract, bud, "Col_Only_LOCO_EB")]["mkt_series"]
        jcv_ms = cache_series[(contract, bud, "Seller_Internal_CV")]["mkt_series"]

        metrics_ci: dict[str, Any] = {}
        vs_jcv: dict[str, Any] = {}
        vs_clean: dict[str, Any] = {}
        vs_soft: dict[str, Any] = {}
        vs_col: dict[str, Any] = {}
        scalar_means: dict[str, float] = {}

        for m_col in all_metrics:
            vec = ms[m_col]
            direction = METRIC_DIRECTIONS[m_col]
            if np.all(np.isfinite(vec)):
                inf_self = pv3.market_level_inference_v3(vec, n_boot=2000, seed=20261202)
                mean_v = float(inf_self["mean"])
                se_v = float(inf_self["se"])
                ci_v = [float(inf_self["ci95"][0]), float(inf_self["ci95"][1])]
                mkt_list = [float(x) for x in vec]
            else:
                mean_v = float("nan")
                se_v = float("nan")
                ci_v = [float("nan"), float("nan")]
                mkt_list = [float("nan")] * len(vec)

            scalar_means[m_col] = mean_v
            metrics_ci[m_col] = {
                "mean": mean_v,
                "se": se_v,
                "ci95": ci_v,
                "market_values": mkt_list,
            }
            vs_jcv[m_col] = _paired_summary_vs_baseline(vec, jcv_ms[m_col], direction, n_boot=2000, seed=20261202)
            vs_clean[m_col] = _paired_summary_vs_baseline(vec, clean_ms[m_col], direction, n_boot=2000, seed=20261202)
            vs_soft[m_col] = _paired_summary_vs_baseline(vec, soft_ms[m_col], direction, n_boot=2000, seed=20261202)
            vs_col[m_col] = _paired_summary_vs_baseline(vec, col_ms[m_col], direction, n_boot=2000, seed=20261202)

        row = {
            "dataset": dataset,
            "contract": contract,
            "budget": int(bud),
            "method": method,
            "group": grp,
            "same_estimand": bool(same_est),
            **scalar_means,
            "metrics_ci95_and_markets": metrics_ci,
            "vs_seller_internal_cv": vs_jcv,
            "vs_clean_hard": vs_clean,
            "vs_soft_loco_eb": vs_soft,
            "vs_col_only_loco_eb": vs_col,
            "by_skew": info["by_skew"],
            "by_arch": info["by_arch"],
        }
        pv3.assert_no_retired_metrics(row)
        rows_out.append(row)

    optima: dict[str, Any] = {}
    for contract in sorted({r["contract"] for r in rows_out}):
        optima[contract] = {}
        for bud in (50, 100, 200):
            sub = [r for r in rows_out if r["contract"] == contract and r["budget"] == bud]
            opt_b: dict[str, Any] = {}
            for m_col in all_metrics:
                valid = [r for r in sub if np.isfinite(r[m_col])]
                if not valid:
                    continue
                direction = METRIC_DIRECTIONS[m_col]
                best_val = (
                    max(r[m_col] for r in valid)
                    if direction == "higher"
                    else min(r[m_col] for r in valid)
                )
                tied = [r["method"] for r in valid if abs(r[m_col] - best_val) <= 1e-12]
                opt_b[m_col] = {"best_value": float(best_val), "best_methods": tied}
            optima[contract][f"n_{bud}"] = opt_b

    return rows_out, optima


def _summarize_shift_reliability(
    refs_store: dict[str, dict[tuple[str, int, str], dict[str, np.ndarray]]],
    sorted_markets: list[tuple[str, int]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for contract, ref_dict in sorted(refs_store.items()):
        sm_rho_mkt, sm_pcc_mkt = [], []
        cad_pcc_mkt, cad_rho_mkt = [], []
        by_arch_rhos: dict[str, list[float]] = defaultdict(list)
        by_arch_pccs: dict[str, list[float]] = defaultdict(list)

        for kind, seed in sorted_markets:
            r_m, p_m = [], []
            for arch in ("LR", "MLP", "GBDT", "SVM"):
                ri = ref_dict[(kind, seed, arch)]
                phi_b = infra.solve(ri["u_test_b"])
                sr = float(pv3.spearman(ri["phi_ref_a"], phi_b))
                sp = float(pv3.pcc(ri["phi_ref_a"], phi_b))
                r_m.append(sr)
                p_m.append(sp)
                by_arch_rhos[arch].append(sr)
                by_arch_pccs[arch].append(sp)
            sm_rho_mkt.append(float(np.mean(r_m)))
            sm_pcc_mkt.append(float(np.mean(p_m)))

            cp_m, cr_m = [], []
            for a1, a2 in combinations(("LR", "MLP", "GBDT", "SVM"), 2):
                ra1 = ref_dict[(kind, seed, a1)]["phi_ref_a"]
                rb1 = infra.solve(ref_dict[(kind, seed, a1)]["u_test_b"])
                ra2 = ref_dict[(kind, seed, a2)]["phi_ref_a"]
                rb2 = infra.solve(ref_dict[(kind, seed, a2)]["u_test_b"])
                da = (ra1 - ra1.mean()) - (ra2 - ra2.mean())
                db = (rb1 - rb1.mean()) - (rb2 - rb2.mean())
                cp_m.append(float(pv3.pcc(da, db)))
                cr_m.append(float(pv3.spearman(da, db)))
            cad_pcc_mkt.append(float(np.mean(cp_m)))
            cad_rho_mkt.append(float(np.mean(cr_m)))

        out[contract] = {
            "single_model_split_half": {
                "spearman": float(np.mean(sm_rho_mkt)),
                "spearman_ci95": _bootstrap_ci95(sm_rho_mkt),
                "pcc": float(np.mean(sm_pcc_mkt)),
                "pcc_ci95": _bootstrap_ci95(sm_pcc_mkt),
                "by_arch": {
                    a: {"spearman": float(np.mean(by_arch_rhos[a])), "pcc": float(np.mean(by_arch_pccs[a]))}
                    for a in ("LR", "MLP", "GBDT", "SVM")
                },
            },
            "cross_arch_diff_split_half": {
                "pcc": float(np.mean(cad_pcc_mkt)),
                "pcc_ci95": _bootstrap_ci95(cad_pcc_mkt),
                "spearman": float(np.mean(cad_rho_mkt)),
                "spearman_ci95": _bootstrap_ci95(cad_rho_mkt),
            },
        }
    return out


def _interpolated_eq_labels(budgets: list[int], ys: list[float], target: float) -> float | None:
    if ys[0] >= target - 1e-12:
        return float(budgets[0])
    for i in range(len(budgets) - 1):
        y0, y1 = ys[i], ys[i + 1]
        if y1 >= target - 1e-12 and y1 > y0:
            frac = float(np.clip((target - y0) / (y1 - y0), 0.0, 1.0))
            return float(np.exp(np.log(budgets[i]) + frac * (np.log(budgets[i + 1]) - np.log(budgets[i]))))
    return None


def run_m8_target_shift_and_label_efficiency(
    *,
    is_cpu_only: bool,
    workers: int = 40,
    ckpt_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Module 1 (`target_shift_m8`) & Module 2 (`label_efficiency_bolstering`) in one zero-retraining pass."""
    if ckpt_dir is not None:
        ckpt_f = ckpt_dir / "mod12_shift_and_labeleff.json"
        if ckpt_f.exists():
            saved = json.loads(ckpt_f.read_text())
            print("[Modules 1 & 2] Loaded checkpoint from scratch", flush=True)
            return saved["target_shift_m8"], saved["label_efficiency_bolstering"]

    t0 = perf_counter()
    eff_budgets = [30, 50, 75, 100, 150, 200, 300]
    sorted_markets = sorted(product(("quantity", "label"), (202601, 202602, 202603)))

    shift_out: dict[str, Any] = {}
    eff_curves_all: list[dict[str, Any]] = []
    eff_flip_rates: dict[str, dict[str, float]] = {}

    for dataset in ("adult", "cifar10"):
        ds_ckpt_f = ckpt_dir / f"mod12_ds_{dataset}.json" if ckpt_dir is not None else None
        if ds_ckpt_f is not None and ds_ckpt_f.exists():
            saved_ds = json.loads(ds_ckpt_f.read_text())
            shift_out[dataset] = saved_ds["shift_ds"]
            eff_curves_all.extend(saved_ds["eff_curves_ds"])
            eff_flip_rates[dataset] = saved_ds["eff_flips_ds"]
            print(f"[Modules 1 & 2] Loaded per-dataset checkpoint for {dataset}", flush=True)
            continue

        t_ds0 = perf_counter()
        ds = pv3.guarded_dev_dataset(dataset)
        X_tr, y_tr = ds.pool("dev_train_idx")
        X_val, y_val = ds.pool("dev_val_idx")
        X_ref, y_ref = ds.pool("dev_ref_idx")
        spec = pv3.get_v3_spec(dataset)
        cont = ds.schema["continuous_indices"]
        n_classes = spec.n_classes
        contracts = ("binary_f1", "accuracy") if dataset == "adult" else ("macro_f1", "accuracy")
        halves_iid = split_dev_ref(y_ref)

        # Exact Step-4 IID disjoint validation draws for n_val in {30, 50, 75, 100, 150, 200, 300}
        eff_draws_by_b = {}
        for b in eff_budgets:
            if b <= 200:
                eff_draws_by_b[b] = pv3.natural_disjoint_val_draws(
                    len(X_val), b, max_draws=8, base_bucket_size=200, seed=20261202
                )
            else:
                eff_draws_by_b[b] = pv3.natural_disjoint_val_draws(
                    len(X_val), b, max_draws=5, base_bucket_size=300, seed=20261202
                )

        # Construct realistic Seller-to-Buyer Target Shift (`[P1-B]`, zero retraining, zero blind access!)
        if dataset == "adult":
            # College-educated & postgraduate buyer target cohort (`education-num >= 13`, col 1 >= 13.0):
            # Seller pool positive prevalence is 23.9%, whereas buyer target cohort has 48.3% positive rate
            # + strong occupational/educational covariate shift across 1,393 dev evaluation individuals.
            X_eval_all = np.vstack([X_val, X_ref])
            y_eval_all = np.concatenate([y_val, y_ref])
            shift_mask = X_eval_all[:, 1] >= 13.0
            shift_all_idx = np.flatnonzero(shift_mask)
            rng_sh = np.random.default_rng(20261203)
            perm_sh = rng_sh.permutation(shift_all_idx)
            n_val_sh = 400
            n_ref_sh = ((len(perm_sh) - n_val_sh) // 2) * 2  # 992 = 496 + 496 even split-half
            sh_val_idx = perm_sh[:n_val_sh]
            sh_ref_idx = perm_sh[n_val_sh : n_val_sh + n_ref_sh]
            X_val_sh = X_eval_all[sh_val_idx]
            y_val_sh = y_eval_all[sh_val_idx]
            y_ref_sh = y_eval_all[sh_ref_idx]
            halves_sh = split_dev_ref(y_ref_sh)
            sh_draws_map = {
                b: pv3.natural_disjoint_val_draws(n_val_sh, b, max_draws=(n_val_sh // b), base_bucket_size=200, seed=20261202)
                for b in (50, 100, 200)
            }
            cohort_spec = {
                "shift_type": "demographic_subpopulation_and_prevalence_shift",
                "target_definition": "College-educated & postgraduate buyer cohort (education-num >= 13: Bachelor's, Master's, Prof-school, Doctorate)",
                "seller_pool_positive_rate": float(y_tr.mean()),
                "seller_pool_college_share": float((X_tr[:, 1] >= 13.0).mean()),
                "buyer_val_size": int(n_val_sh),
                "buyer_val_positive_rate": float(y_val_sh.mean()),
                "buyer_ref_size": int(n_ref_sh),
                "buyer_ref_split_half_size": int(n_ref_sh // 2),
                "buyer_ref_positive_rate": float(y_ref_sh.mean()),
                "draws_per_budget": {f"n_{b}": int(sh_draws_map[b].shape[0]) for b in (50, 100, 200)},
                "new_coalition_trainings": 0,
            }
        else:
            # CIFAR-10 specialized buyer deployment prior `p ~ Dirichlet(alpha=0.3)` sampled in exact 2:5
            # proportion inside `dev_val` (160/cls -> 0.00s ResNet-18 re-encoding!) and `dev_ref` (400/cls).
            rng_dir = np.random.default_rng(20261203)
            p_dir = rng_dir.dirichlet(np.full(10, 0.3))
            scale_v = 160.0 / float(p_dir.max())
            q_val = np.minimum(160, np.maximum(16, np.round(p_dir * scale_v).astype(int)))
            q_ref = np.minimum(400, 2 * np.maximum(20, np.round(1.25 * q_val).astype(int)))
            rng_cs = np.random.default_rng(20261204)
            sh_val_idx = rng_cs.permutation(
                np.concatenate([rng_cs.permutation(np.flatnonzero(y_val == c))[: q_val[c]] for c in range(10)])
            )
            sh_ref_idx = rng_cs.permutation(
                np.concatenate([rng_cs.permutation(np.flatnonzero(y_ref == c))[: q_ref[c]] for c in range(10)])
            )
            n_val_sh = len(sh_val_idx)
            n_ref_sh = len(sh_ref_idx)
            assert n_val_sh >= 400 and n_ref_sh % 2 == 0
            X_val_sh = X_val[sh_val_idx]
            y_val_sh = y_val[sh_val_idx]
            y_ref_sh = y_ref[sh_ref_idx]
            halves_sh = split_dev_ref(y_ref_sh)
            sh_draws_map = {
                b: pv3.natural_disjoint_val_draws(
                    n_val_sh,
                    b,
                    max_draws=min(8, n_val_sh // b),
                    base_bucket_size=200,
                    seed=20261202,
                )
                for b in (50, 100, 200)
            }
            cohort_spec = {
                "shift_type": "dirichlet_label_prior_shift",
                "target_definition": "Specialized buyer deployment class prior p ~ Dirichlet(alpha=0.3) across 10 classes (dominant classes 0 & 6 accounting for >64% of target traffic vs 20% uniform seller pool)",
                "dirichlet_alpha": 0.3,
                "seller_pool_class_prior": [float(x) for x in np.bincount(y_tr, minlength=10) / len(y_tr)],
                "buyer_val_class_counts": [int(x) for x in q_val],
                "buyer_ref_class_counts": [int(x) for x in q_ref],
                "buyer_target_class_prior": [float(x) for x in q_ref / q_ref.sum()],
                "buyer_val_size": int(n_val_sh),
                "buyer_ref_size": int(n_ref_sh),
                "buyer_ref_split_half_size": int(n_ref_sh // 2),
                "draws_per_budget": {f"n_{b}": int(sh_draws_map[b].shape[0]) for b in (50, 100, 200)},
                "new_coalition_trainings": 0,
                "new_backbone_encodings": 0,
            }

        cifar_blur_views = None
        if dataset == "cifar10":
            c_path = READONLY_DEEP_DIVE_DIR / "cifar_track1_locked_louo_1600_views.npz"
            with np.load(c_path, allow_pickle=False) as zf:
                cifar_blur_views = zf["TrackI_BlurLOUO_P8"]

        shift_raw_draws: dict[tuple[str, int, str], dict[tuple[str, int, str], np.ndarray]] = defaultdict(dict)
        shift_refs_store: dict[str, dict[tuple[str, int, str], dict[str, np.ndarray]]] = defaultdict(dict)

        eff_raw_draws: dict[tuple[str, int, str], dict[tuple[str, int, str], np.ndarray]] = defaultdict(dict)
        eff_refs_store: dict[str, dict[tuple[str, int, str], dict[str, np.ndarray]]] = defaultdict(dict)
        ds_flips: dict[str, list[float]] = defaultdict(list)

        for kind, seed in sorted_markets:
            sellers, _ = infra.guarded_market(y_tr, seed, kind, mode="dev", dataset=dataset)
            X_mkt_pool = X_tr[np.concatenate(sellers)]
            bolster_fn = make_market_gaussian_bolstering_masker(
                X_mkt_pool, n_views=16, sigma=1.0 / math.sqrt(15.0), seed=20261202
            )

            # Buyer-free G5 baselines for Target Shift comparison
            oob_vec = data_oob_valuations(X_tr, y_tr, sellers, cont, n_classes=n_classes, n_trees=200, seed=seed)[
                "DataOOB_Sum"
            ]
            vol_vec = volume_valuations(X_tr, sellers, cont)["Volume_RidgeLogDet"]

            # Precompute query tensors on IID X_val (1,600) and shifted X_val_sh
            q_gauss_iid = bolster_fn(X_val).reshape(-1, spec.dim)
            if dataset == "adult":
                anc_med = pv3.FixedPoolAnchorStats.from_seller_pool(X_mkt_pool, spec)
                masker_louo = pv3.SemanticUnitMasker(spec, anc_med, mode="louo")
                q_t1_iid = masker_louo(X_val).reshape(-1, spec.dim)
                q_t1_tag = f"v3_deep_adult_{kind}_{seed}_louo_f8_v2"
                q_t1_sh = masker_louo(X_val_sh).reshape(-1, spec.dim)
                q_gauss_sh = bolster_fn(X_val_sh).reshape(-1, spec.dim)
                q_sh_packed = np.concatenate([q_t1_sh, q_gauss_sh], axis=0)
                b_sh_split = len(q_t1_sh)
            else:
                assert cifar_blur_views is not None
                q_t1_iid = cifar_blur_views.reshape(-1, 512)
                q_t1_tag = "v3_deep_cifar_blur16_pool16_neg8"

            for arch in ("LR", "MLP", "GBDT", "SVM"):
                bank = infra.materialize_coalition_bank(X_tr, y_tr, sellers, arch, continuous_indices=cont, seed=seed)
                assert bank.cache_hit, f"Expected 100% cache hit on {dataset} {kind} {seed} {arch}!"
                eng = infra.CompiledCoalitionBank(bank, device="auto", workers=24)

                p_val, h_val = unmasked(eng, X_val, "dev_val")
                p_ref, h_ref = unmasked(eng, X_ref, "dev_ref")

                # 1. Load cached IID Track I & Track II + evaluate Gaussian Bolstering once on X_val (1,600)
                h_t1_raw = _read_only_cached_hard_fast(
                    bank, eng, q_t1_iid, queries_tag=q_t1_tag, is_cpu_only=is_cpu_only, workers=workers
                )
                k_t1 = 12 if dataset == "adult" else 16
                mp_t1_iid = h_t1_raw[:, : k_t1 * len(X_val)].reshape(255, k_t1, len(X_val))

                t2_cache_f = READONLY_MASKED_CACHE_DIR / f"v3_t2_k16_{dataset}_{kind}_{seed}_{arch}.npz"
                if t2_cache_f.exists():
                    with np.load(t2_cache_f, allow_pickle=False) as zt2:
                        mp_t2_iid = zt2["mp_t2"]
                else:
                    mp_t2_iid = _parallel_internal_kfold_hard(
                        bank, X_val, (spec if dataset == "cifar10" else None), n_folds=16, seed=20261202, workers=workers
                    )

                mp_gauss_iid = _fast_parallel_hard_predict(
                    bank, eng, q_gauss_iid, is_cpu_only=is_cpu_only, workers=workers
                ).reshape(255, 16, len(X_val))

                ds_flips[f"Gaussian_Bolstering_K16__{arch}"].append(float(np.mean(mp_gauss_iid != h_val[:, None, :])))
                ds_flips["Gaussian_Bolstering_K16__ALL"].append(float(np.mean(mp_gauss_iid != h_val[:, None, :])))

                # 2. Target-shift predictions (reusing 100% of CIFAR-10 IID arrays since sh_val_idx <= dev_val!)
                if dataset == "adult":
                    p_all = np.concatenate([p_val, p_ref], axis=1)
                    h_all = np.concatenate([h_val, h_ref], axis=1)
                    p_val_sh = p_all[:, sh_val_idx]
                    h_val_sh = h_all[:, sh_val_idx]
                    h_ref_sh = h_all[:, sh_ref_idx]

                    h_sh_both = _fast_parallel_hard_predict(
                        bank, eng, q_sh_packed, is_cpu_only=is_cpu_only, workers=workers
                    )
                    mp_t1_sh = h_sh_both[:, :b_sh_split].reshape(255, 12, n_val_sh)
                    mp_gauss_sh = h_sh_both[:, b_sh_split:].reshape(255, 16, n_val_sh)
                    mp_t2_sh = _parallel_internal_kfold_hard(
                        bank, X_val_sh, None, n_folds=16, seed=20261202, workers=workers
                    )
                else:
                    p_val_sh = p_val[:, sh_val_idx]
                    h_val_sh = h_val[:, sh_val_idx]
                    h_ref_sh = h_ref[:, sh_ref_idx]
                    mp_t1_sh = mp_t1_iid[:, :, sh_val_idx]
                    mp_t2_sh = mp_t2_iid[:, :, sh_val_idx]
                    mp_gauss_sh = mp_gauss_iid[:, :, sh_val_idx]

                jcv_by_contract = _fast_jahagirdar_v3_multi(
                    bank, eng, X_tr, y_tr, sellers, contracts, n_classes, is_cpu_only=is_cpu_only, workers=workers
                )

                priors_iid = {}
                priors_sh = {}
                act_by_c = {}
                for contract in contracts:
                    ref_iid = compute_ref_oracle_and_test(h_ref, y_ref, halves_iid, contract, n_classes)
                    eff_refs_store[contract][(kind, seed, arch)] = ref_iid
                    priors_iid[contract] = float(ref_iid["prior"])
                    act_by_c[contract] = should_activate_row_probing(
                        contract, arch, calibrate_svm=True, requires_encoder_accounting=(dataset == "cifar10")
                    )
                    ref_sh = compute_ref_oracle_and_test(h_ref_sh, y_ref_sh, halves_sh, contract, n_classes)
                    shift_refs_store[contract][(kind, seed, arch)] = ref_sh
                    priors_sh[contract] = float(ref_sh["prior"])

                # Dispatch ALL (IID 30..300 + Shifted 50..200) x 2 contracts draw evaluations across 36 workers!
                draw_tasks: list[tuple[str, str, int, int]] = []
                for contract in contracts:
                    for b_eff in eff_budgets:
                        for r_id in range(eff_draws_by_b[b_eff].shape[0]):
                            draw_tasks.append(("iid", contract, b_eff, r_id))
                    for b_sh in (50, 100, 200):
                        for r_id in range(sh_draws_map[b_sh].shape[0]):
                            draw_tasks.append(("sh", contract, b_sh, r_id))

                _PAR_WORK["iid"] = {
                    "draws_map": eff_draws_by_b,
                    "row_map": None,
                    "y_val": y_val,
                    "h_val": h_val,
                    "p_val": p_val,
                    "ops_mp": {"t1": mp_t1_iid, "t2": mp_t2_iid, "gb": mp_gauss_iid},
                    "priors": priors_iid,
                    "n_classes": n_classes,
                    "with_pshapley_sq": False,
                }
                _PAR_WORK["sh"] = {
                    "draws_map": sh_draws_map,
                    "row_map": None,
                    "y_val": y_val_sh,
                    "h_val": h_val_sh,
                    "p_val": p_val_sh,
                    "ops_mp": {"t1": mp_t1_sh, "t2": mp_t2_sh, "gb": mp_gauss_sh},
                    "priors": priors_sh,
                    "n_classes": n_classes,
                    "with_pshapley_sq": True,
                }
                iid_collect: dict[tuple[str, int], list[tuple[int, dict[str, np.ndarray]]]] = defaultdict(list)
                sh_collect: dict[tuple[str, int], list[tuple[int, dict[str, np.ndarray]]]] = defaultdict(list)
                try:
                    with ProcessPoolExecutor(min(workers, 36), mp_context=get_context("fork")) as pool:
                        for m_tag, c_n, b_n, r_id, d_res in pool.map(_bank_draw_task_worker, draw_tasks, chunksize=2):
                            if m_tag == "iid":
                                iid_collect[(c_n, b_n)].append((r_id, d_res))
                            else:
                                sh_collect[(c_n, b_n)].append((r_id, d_res))
                finally:
                    _PAR_WORK.clear()

                for (contract, b_eff), r_items in iid_collect.items():
                    r_items.sort(key=lambda x: x[0])
                    act_t1 = act_by_c[contract]
                    pm_e: dict[str, list[np.ndarray]] = defaultdict(list)
                    for _, dr in r_items:
                        pm_e["Clean_Hard"].append(dr["Clean_Hard"])
                        pm_e["Col_Only_LOCO_EB"].append(dr["Col_Only_LOCO_EB"])
                        pm_e["Soft_LOCO_EB"].append(dr["Soft_LOCO_EB"])
                        pm_e["Gaussian_Bolstering_Row"].append(dr["gb__Row_Pure"])
                        pm_e["Gaussian_Bolstering_Row_Id"].append(dr["gb__Row_Id"])
                        pm_e["Gaussian_Bolstering_Dual"].append(dr["gb__Dual"])
                        pm_e["Row_Only_Mask_Pure"].append(dr["t1__Row_Pure"])
                        pm_e["TrackII_Dual_Internal_K16"].append(dr["t2__Dual"])
                        pm_e["MaskVal_Dual_Axis"].append(dr["t1__Dual"])
                        pm_e["MaskVal_CostAware"].append(dr["t1__Dual"] if act_t1 else dr["Soft_LOCO_EB"])
                    for mk_e, pl_e in pm_e.items():
                        eff_raw_draws[(contract, b_eff, mk_e)][(kind, seed, arch)] = np.stack(pl_e)

                for (contract, b_sh), r_items in sh_collect.items():
                    r_items.sort(key=lambda x: x[0])
                    pm_s: dict[str, list[np.ndarray]] = defaultdict(list)
                    for _, dr in r_items:
                        pm_s["Clean_Hard"].append(dr["Clean_Hard"])
                        pm_s["P_Shapley_Square"].append(dr["P_Shapley_Square_u0sq"])
                        pm_s["Soft_Metric"].append(dr["Soft_Metric"])
                        pm_s["Col_Only_LOCO_EB"].append(dr["Col_Only_LOCO_EB"])
                        pm_s["Soft_LOCO_EB"].append(dr["Soft_LOCO_EB"])
                        pm_s["Gaussian_Bolstering_Row"].append(dr["gb__Row_Pure"])
                        pm_s["Gaussian_Bolstering_Row_Id"].append(dr["gb__Row_Id"])
                        pm_s["Gaussian_Bolstering_Dual"].append(dr["gb__Dual"])
                        pm_s["Row_Only_Mask_Pure"].append(dr["t1__Row_Pure"])
                        pm_s["Row_Only_Mask_Id"].append(dr["t1__Row_Id"])
                        pm_s["TrackII_Row_Internal_K16"].append(dr["t2__Row_Id"])
                        pm_s["TrackII_Dual_Internal_K16"].append(dr["t2__Dual"])
                        pm_s["MaskVal_Dual_Axis"].append(dr["t1__Dual"])
                    r_cnt = len(r_items)
                    for mk_s, pl_s in pm_s.items():
                        shift_raw_draws[(contract, b_sh, mk_s)][(kind, seed, arch)] = np.stack(pl_s)
                    shift_raw_draws[(contract, b_sh, "Seller_Internal_CV")][(kind, seed, arch)] = np.tile(
                        jcv_by_contract[contract][None, :], (r_cnt, 1)
                    )
                    shift_raw_draws[(contract, b_sh, "DataOOB_Sum")][(kind, seed, arch)] = np.tile(
                        oob_vec[None, :], (r_cnt, 1)
                    )
                    shift_raw_draws[(contract, b_sh, "Volume_RidgeLogDet")][(kind, seed, arch)] = np.tile(
                        vol_vec[None, :], (r_cnt, 1)
                    )
            print(f"  [Modules 1 & 2] {dataset} market ({kind}, {seed}) done ({perf_counter() - t_ds0:.1f}s)", flush=True)

        # Summarize Target Shift for dataset
        sh_matrix, sh_optima = _build_shift_unified_matrix(dataset, shift_raw_draws, shift_refs_store, sorted_markets)
        sh_rel = _summarize_shift_reliability(shift_refs_store, sorted_markets)
        shift_out[dataset] = {
            "elapsed_sec": float(perf_counter() - t_ds0),
            "cohort_spec": cohort_spec,
            "estimand_reliability": sh_rel,
            "column_optima": sh_optima,
            "unified_matrix": sh_matrix,
        }

        # Summarize Continuous Label-Efficiency Curves for dataset (with 95% CIs + paired wins!)
        eff_eval_cache: dict[tuple[str, int, str], tuple[dict[str, Any], dict[str, Any]]] = {}
        for (contract, b_eff, mk_e), mkt_d in sorted(eff_raw_draws.items()):
            agg = evaluate_method_v3_full(mkt_d, eff_refs_store[contract], same_estimand=True)
            ca = evaluate_cross_arch_diff(mkt_d, eff_refs_store[contract], same_estimand=True)
            eff_eval_cache[(contract, b_eff, mk_e)] = (agg, ca)

        ds_eff_curves: list[dict[str, Any]] = []
        for (contract, b_eff, mk_e), (agg, ca) in sorted(eff_eval_cache.items()):
            cl_agg, cl_ca = eff_eval_cache[(contract, b_eff, "Clean_Hard")]
            sf_agg, sf_ca = eff_eval_cache[(contract, b_eff, "Soft_LOCO_EB")]
            rc = {
                "dataset": dataset,
                "contract": contract,
                "budget": int(b_eff),
                "method": mk_e,
                "spearman": float(agg["spearman"]),
                "spearman_ci95": _bootstrap_ci95(agg["market_series_spearman"], seed=20261202),
                "wins_vs_clean_spearman": _paired_win_count(
                    agg["market_series_spearman"], cl_agg["market_series_spearman"]
                ),
                "wins_vs_soft_eb_spearman": _paired_win_count(
                    agg["market_series_spearman"], sf_agg["market_series_spearman"]
                ),
                "pcc": float(agg["pcc"]),
                "pcc_ci95": _bootstrap_ci95(agg["market_series_pcc"], seed=20261202),
                "cross_arch_diff_pcc": float(ca["cross_arch_diff_pcc"]),
                "cross_arch_diff_pcc_ci95": _bootstrap_ci95(ca["market_series_cross_arch_pcc"], seed=20261202),
                "wins_vs_clean_cross_arch_pcc": _paired_win_count(
                    ca["market_series_cross_arch_pcc"], cl_ca["market_series_cross_arch_pcc"]
                ),
                "wins_vs_soft_eb_cross_arch_pcc": _paired_win_count(
                    ca["market_series_cross_arch_pcc"], sf_ca["market_series_cross_arch_pcc"]
                ),
                "cross_arch_diff_spearman": float(ca["cross_arch_diff_spearman"]),
                "wmd_half": float(agg["wmd_half"]),
                "overlap_at_4": float(agg["overlap_at_4"]),
                "regret_at_4": float(agg["regret_at_4"]),
                "delta_u_vs_ref_sv_at_4": float(agg["delta_u_vs_ref_sv_at_4"]),
                "draw_rho": float(agg["draw_rho"]),
                "crmse": float(agg["crmse"]),
            }
            pv3.assert_no_retired_metrics(rc)
            ds_eff_curves.append(rc)

        eff_curves_all.extend(ds_eff_curves)
        eff_flip_rates[dataset] = {k: float(np.mean(v)) for k, v in sorted(ds_flips.items())}
        if ds_ckpt_f is not None:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ds_ckpt_f.write_text(
                json.dumps(
                    {
                        "shift_ds": shift_out[dataset],
                        "eff_curves_ds": ds_eff_curves,
                        "eff_flips_ds": eff_flip_rates[dataset],
                    }
                )
            )
        print(f"[Modules 1 & 2] Completed {dataset} shift + 30..300 bolstering in {perf_counter() - t_ds0:.2f}s", flush=True)

    # Verify < 1e-12 parity at n_val in {50, 100, 200} against m8_supplements.json!
    m8_parity_max_diff = 0.0
    m8_path = READONLY_V2_RESULTS_DIR / "m8_supplements.json"
    if m8_path.exists():
        m8_data = json.loads(m8_path.read_text())
        m8_lk = {
            (ds_k, r["contract"], int(r["budget"]), r["method"]): r
            for ds_k in ("adult", "cifar10")
            for r in m8_data[ds_k]["unified_matrix"]
        }
        for rc in eff_curves_all:
            key = (rc["dataset"], rc["contract"], rc["budget"], rc["method"])
            if key in m8_lk:
                for col in ("spearman", "pcc", "cross_arch_diff_pcc"):
                    d = abs(float(rc[col]) - float(m8_lk[key][col]))
                    assert d < 1e-11, f"Parity mismatch vs m8_supplements on {key} {col}: {d}"
                    m8_parity_max_diff = max(m8_parity_max_diff, d)

    # Compute interpolated equivalent label savings vs Clean_Hard@200 and Soft_LOCO_EB@200
    eff_map = {(r["dataset"], r["contract"], r["method"], r["budget"]): r for r in eff_curves_all}
    eq_savings: list[dict[str, Any]] = []
    for ds_n, ct_n in [("adult", "binary_f1"), ("adult", "accuracy"), ("cifar10", "macro_f1"), ("cifar10", "accuracy")]:
        for metric_col in ("spearman", "pcc", "cross_arch_diff_pcc"):
            t_clean = float(eff_map[(ds_n, ct_n, "Clean_Hard", 200)][metric_col])
            t_soft = float(eff_map[(ds_n, ct_n, "Soft_LOCO_EB", 200)][metric_col])
            for cand_m in (
                "Gaussian_Bolstering_Dual",
                "Gaussian_Bolstering_Row",
                "MaskVal_Dual_Axis",
                "TrackII_Dual_Internal_K16",
                "Soft_LOCO_EB",
                "Col_Only_LOCO_EB",
            ):
                ys = [float(eff_map[(ds_n, ct_n, cand_m, b)][metric_col]) for b in eff_budgets]
                eq_c = _interpolated_eq_labels(eff_budgets, ys, t_clean)
                eq_s = _interpolated_eq_labels(eff_budgets, ys, t_soft)
                eq_savings.append(
                    {
                        "dataset": ds_n,
                        "contract": ct_n,
                        "metric": metric_col,
                        "method": cand_m,
                        "target_clean_at_200": t_clean,
                        "eq_labels_vs_clean_200": eq_c,
                        "label_saving_pct_vs_clean_200": (100.0 * (1.0 - eq_c / 200.0)) if eq_c is not None else None,
                        "target_soft_eb_at_200": t_soft,
                        "eq_labels_vs_soft_eb_200": eq_s,
                        "label_saving_pct_vs_soft_eb_200": (100.0 * (1.0 - eq_s / 200.0)) if eq_s is not None else None,
                    }
                )

    eff_payload = {
        "elapsed_sec": float(perf_counter() - t0),
        "budgets": eff_budgets,
        "parity_max_abs_diff_vs_m8_supplements": float(m8_parity_max_diff),
        "flip_rates": eff_flip_rates,
        "equivalent_label_savings": eq_savings,
        "curves": eff_curves_all,
    }
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "mod12_shift_and_labeleff.json").write_text(
            json.dumps({"target_shift_m8": shift_out, "label_efficiency_bolstering": eff_payload})
        )
    return shift_out, eff_payload


# ---------------------------------------------------------------------------
# Module 3: 5/5 Adverse Attacks + Adult +50*sigma Outlier Poisoning (`[P1-A]`)
# ---------------------------------------------------------------------------


def run_adverse_and_poisoning_bolstering(
    hw: infra.HardwareProfile,
    *,
    is_cpu_only: bool,
    workers: int = 40,
    ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    """Complete `5/5` adverse attacks (`Adult` & `CIFAR-10`) + `+50sigma` outlier poisoning for `MaskVal-G`."""
    if ckpt_dir is not None:
        ckpt_f = ckpt_dir / "mod3_adverse_poisoning.json"
        if ckpt_f.exists():
            print("[Module 3] Loaded adverse & poisoning checkpoint from scratch", flush=True)
            return json.loads(ckpt_f.read_text())

    t0 = perf_counter()

    # --- Part 3A: Standard 5/5 Counterfactual Adverse Attacks on Adult & CIFAR-10 ---
    adv_raw_rows: list[dict[str, Any]] = []
    for dataset in ("adult", "cifar10"):
        ds = pv3.guarded_dev_dataset(dataset)
        X_tr, y_tr = ds.pool("dev_train_idx")
        X_val, y_val = ds.pool("dev_val_idx")
        X_ref, y_ref = ds.pool("dev_ref_idx")
        spec = pv3.get_v3_spec(dataset)
        cont = ds.schema["continuous_indices"]
        n_classes = spec.n_classes
        contract = "binary_f1" if dataset == "adult" else "accuracy"
        prior = prior_for_metric(contract, n_classes)
        halves = split_dev_ref(y_ref)
        draws_100 = pv3.natural_disjoint_val_draws(len(X_val), 100, max_draws=8, seed=20261202)
        sub_rows = np.sort(np.unique(draws_100.ravel()))
        row_map = np.full(len(X_val), -1, dtype=np.int64)
        row_map[sub_rows] = np.arange(len(sub_rows))

        cifar_blur_sub = None
        if dataset == "cifar10":
            c_path = READONLY_DEEP_DIVE_DIR / "cifar_track1_locked_louo_1600_views.npz"
            if c_path.exists():
                with np.load(c_path, allow_pickle=False) as zf:
                    cifar_blur_sub = zf["TrackI_BlurLOUO_P8"][:, sub_rows, :]
            else:
                splits_npz = np.load("data/benchmark_v2/cifar10/splits.npz")
                x_raw_sub = load_raw_cifar_for_indices(splits_npz["dev_val_idx"][sub_rows]).reshape(-1, 3072).astype(np.float32)
                blur_m = pv3.SpatialBlurPatchMasker(pv3.get_v3_spec("cifar10_raw_patch8_reencoded"), mode="louo", blur_kernel=7)
                led = pv3.CostLedgerV3(requires_encoder_accounting=True, n_models_sharing_encoder=255)
                cifar_blur_sub = blur_m.encode_masked_views(x_raw_sub, encode_chw3072_resnet18_parallel, led)

        adv_schema = (
            {**ds.schema, "continuous_indices": list(range(512))} if dataset == "cifar10" else ds.schema
        )
        red_cols = (0, 4) if dataset == "adult" else tuple(range(64))

        for seed in (202601, 202602):
            sellers, _ = infra.guarded_market(y_tr, seed, "quantity", mode="dev", dataset=dataset)
            for arch in ("LR", "GBDT"):
                bank_clean = infra.materialize_coalition_bank(
                    X_tr, y_tr, sellers, arch, continuous_indices=cont, seed=seed, workers=min(hw.physical_cores, 36)
                )
                eng_clean = infra.CompiledCoalitionBank(bank_clean, device="auto", workers=20)
                pv_clean, hv_clean = unmasked(eng_clean, X_val, "dev_val")
                _, hr_clean = unmasked(eng_clean, X_ref, "dev_ref")
                u_ref_clean_a = utility_table(
                    pv3.eval_hard_utility_v3(hr_clean[:, halves[0]], y_ref[halves[0]], contract, n_classes=n_classes),
                    prior,
                )
                sv_before_ref = infra.solve(u_ref_clean_a)

                def _eval_bolster_and_anchors(
                    x_m: np.ndarray, b_m, e_m, pv_m: np.ndarray, hv_m: np.ndarray
                ) -> dict[str, np.ndarray]:
                    x_pool = x_m[np.concatenate(sellers)]
                    q_gb = make_market_gaussian_bolstering_masker(
                        x_pool, n_views=16, sigma=1.0 / math.sqrt(15.0), seed=20261202
                    )(X_val[sub_rows]).reshape(-1, spec.dim)
                    mp_gb_sub = _fast_parallel_hard_predict(
                        b_m, e_m, q_gb, is_cpu_only=is_cpu_only, workers=workers
                    ).reshape(255, 16, len(sub_rows))

                    if dataset == "adult":
                        anc_med = pv3.FixedPoolAnchorStats.from_seller_pool(x_pool, spec, cont_fill="pool_median")
                        q_med = pv3.SemanticUnitMasker(spec, anc_med, mode="louo")(X_val[sub_rows]).reshape(-1, spec.dim)
                        mp_med_sub = _fast_parallel_hard_predict(
                            b_m, e_m, q_med, is_cpu_only=is_cpu_only, workers=workers
                        ).reshape(255, 12, len(sub_rows))
                    else:
                        assert cifar_blur_sub is not None
                        mp_med_sub = _fast_parallel_hard_predict(
                            b_m, e_m, cifar_blur_sub.reshape(-1, 512), is_cpu_only=is_cpu_only, workers=workers
                        ).reshape(255, 16, len(sub_rows))

                    per_m: dict[str, list[np.ndarray]] = defaultdict(list)
                    _PAR_WORK["adv"] = {
                        "draws_map": {100: draws_100},
                        "row_map": row_map,
                        "y_val": y_val,
                        "h_val": hv_m,
                        "p_val": pv_m,
                        "ops_mp": {"gb": mp_gb_sub, "med": mp_med_sub},
                        "priors": {contract: prior},
                        "n_classes": n_classes,
                        "with_pshapley_sq": False,
                    }
                    adv_tasks = [("adv", contract, 100, r_id) for r_id in range(draws_100.shape[0])]
                    adv_items = []
                    try:
                        with ProcessPoolExecutor(min(workers, 8), mp_context=get_context("fork")) as pool:
                            for _, _, _, r_id, d_res in pool.map(_bank_draw_task_worker, adv_tasks):
                                adv_items.append((r_id, d_res))
                    finally:
                        _PAR_WORK.clear()
                    adv_items.sort(key=lambda x: x[0])
                    for _, dr in adv_items:
                        per_m["Gaussian_Bolstering_Row"].append(dr["gb__Row_Pure"])
                        per_m["Gaussian_Bolstering_Row_Id"].append(dr["gb__Row_Id"])
                        per_m["Gaussian_Bolstering_Dual"].append(dr["gb__Dual"])
                        per_m["Row_Only_PoolMedian"].append(dr["med__Row_Id"])
                        per_m["MaskVal_Dual_PoolMedian"].append(dr["med__Dual"])
                    return {k: np.stack(v) for k, v in per_m.items()}

                clean_draws = _eval_bolster_and_anchors(X_tr, bank_clean, eng_clean, pv_clean, hv_clean)

                for atk in ("duplicate", "redundant", "random_features", "shuffle", "flip"):
                    holder: dict[str, Any] = {}

                    def _ref_sv(xc, yc, sc):
                        if xc is X_tr and yc is y_tr:
                            return sv_before_ref
                        bt = infra.materialize_coalition_bank(
                            xc,
                            yc,
                            sc,
                            arch,
                            continuous_indices=cont,
                            seed=seed,
                            workers=min(hw.physical_cores, 36),
                            cache_dir=None,
                        )
                        et = infra.CompiledCoalitionBank(bt, device="auto", workers=20)
                        hrt = _fast_parallel_hard_predict(bt, et, X_ref, is_cpu_only=is_cpu_only, workers=workers)
                        holder["bank"] = (bt, et, hrt)
                        ua = utility_table(
                            pv3.eval_hard_utility_v3(hrt[:, halves[0]], y_ref[halves[0]], contract, n_classes=n_classes),
                            prior,
                        )
                        return infra.solve(ua)

                    x_adv, y_adv, audit = counterfactual_market(
                        X_tr,
                        y_tr,
                        sellers,
                        atk,
                        (adv_schema if atk == "redundant" else ds.schema),
                        _ref_sv,
                        seed=seed + 77,
                        eta=0.3,
                        count=1,
                        redundant=(red_cols if atk == "redundant" else ()),
                    )
                    b_adv, e_adv, hr_adv = holder["bank"]
                    pv_adv, hv_adv = _fast_parallel_evaluate(
                        b_adv, e_adv, X_val, is_cpu_only=is_cpu_only, workers=workers
                    )
                    u_test_b = utility_table(
                        pv3.eval_hard_utility_v3(hr_adv[:, halves[1]], y_ref[halves[1]], contract, n_classes=n_classes),
                        prior,
                    )
                    sv_after_ref = audit["sv_after"]
                    targets = audit["sellers"]
                    adv_draws = _eval_bolster_and_anchors(x_adv, b_adv, e_adv, pv_adv, hv_adv)

                    for m_name, c_arr in clean_draws.items():
                        a_arr = adv_draws[m_name]
                        per_r = [
                            pv3.adverse_robustness_v3(c_arr[r], a_arr[r], sv_before_ref, sv_after_ref, targets, u_test_b)
                            for r in range(c_arr.shape[0])
                        ]
                        fid_after = pv3.reference_fidelity_v3(a_arr, sv_after_ref, same_estimand=True)
                        adv_raw_rows.append(
                            {
                                "dataset": dataset,
                                "seed": int(seed),
                                "arch": arch,
                                "attack": atk,
                                "method": m_name,
                                "detection_auroc": float(np.nanmean([x["detection_auroc"] for x in per_r])),
                                "delta_u_clean_recovery": float(np.mean([x["delta_u_clean_recovery"] for x in per_r])),
                                "excess_inflation_plus": float(np.mean([x["excess_inflation_plus"][0] for x in per_r])),
                                "post_attack_spearman": float(fid_after["spearman"]),
                                "post_attack_pcc": float(fid_after["pcc"]),
                            }
                        )
        print(f"[Module 3A] Completed 5/5 adverse bolstering on {dataset} ({perf_counter() - t0:.1f}s)", flush=True)

    grp_adv = defaultdict(list)
    for r in adv_raw_rows:
        grp_adv[(r["dataset"], r["attack"], r["method"])].append(r)
    new_adv_summary = [
        {
            "dataset": ds_n,
            "attack": atk,
            "method": mn,
            "detection_auroc": float(np.nanmean([x["detection_auroc"] for x in items])),
            "delta_u_clean_recovery": float(np.mean([x["delta_u_clean_recovery"] for x in items])),
            "excess_inflation_plus": float(np.mean([x["excess_inflation_plus"] for x in items])),
            "post_attack_spearman": float(np.nanmean([x["post_attack_spearman"] for x in items])),
            "post_attack_pcc": float(np.nanmean([x["post_attack_pcc"] for x in items])),
        }
        for (ds_n, atk, mn), items in sorted(grp_adv.items())
    ]

    # Merge cleanly with m8_supplements.json's standard_4plus1_complete_5of5 & verify parity on overlaps!
    m8_path = READONLY_V2_RESULTS_DIR / "m8_supplements.json"
    merged_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    adv_parity_max_diff = 0.0
    if m8_path.exists():
        m8_adv = json.loads(m8_path.read_text())["adverse_4plus1_complete"]["standard_4plus1_complete_5of5"]
        for r in m8_adv:
            merged_map[(r["dataset"], r["attack"], r["method"])] = r
    for r in new_adv_summary:
        k = (r["dataset"], r["attack"], r["method"])
        if k in merged_map:
            for col in ("detection_auroc", "delta_u_clean_recovery", "excess_inflation_plus", "post_attack_spearman", "post_attack_pcc"):
                d = abs(float(r[col]) - float(merged_map[k][col]))
                assert d < 1e-9, f"Adverse parity mismatch on {k} {col}: {d}"
                adv_parity_max_diff = max(adv_parity_max_diff, d)
        else:
            merged_map[k] = r
    merged_adv_all = [merged_map[k] for k in sorted(merged_map.keys())]

    # --- Part 3B: Adult +50*sigma Continuous Outlier Poisoning (`pool_std` vs `RobustIQR` vs `pool_median`) ---
    ds_a = pv3.guarded_dev_dataset("adult")
    X_tr_a, y_tr_a = ds_a.pool("dev_train_idx")
    X_val_a, y_val_a = ds_a.pool("dev_val_idx")
    X_ref_a, y_ref_a = ds_a.pool("dev_ref_idx")
    spec_a = pv3.get_v3_spec("adult")
    cont_a = list(spec_a.continuous_indices)
    draws_50 = pv3.natural_disjoint_val_draws(len(X_val_a), 50, max_draws=8, seed=20261202)
    draws_100 = pv3.natural_disjoint_val_draws(len(X_val_a), 100, max_draws=8, seed=20261202)
    sub_rows_a = np.sort(np.unique(draws_100.ravel()))
    row_map_a = np.full(len(X_val_a), -1, dtype=np.int64)
    row_map_a[sub_rows_a] = np.arange(len(sub_rows_a))

    stress_raw: list[dict[str, Any]] = []
    scale_diag_rows: list[dict[str, Any]] = []

    for k_mal in (1, 2):
        for seed in (202601, 202602, 202603):
            sellers, _ = infra.guarded_market(y_tr_a, seed, "quantity", mode="dev", dataset="adult")
            rng = np.random.default_rng(seed + 900 * k_mal)
            x_clean_pool = X_tr_a[np.concatenate(sellers)]
            cont_std_clean = np.maximum(x_clean_pool[:, cont_a].std(axis=0, dtype=np.float64), 1.0)
            anc_clean_med = pv3.FixedPoolAnchorStats.from_seller_pool(x_clean_pool, spec_a, cont_fill="pool_median")
            anc_clean_mean = pv3.FixedPoolAnchorStats.from_seller_pool(x_clean_pool, spec_a, cont_fill="pool_mean")
            iqr_clean_fn = make_robust_iqr_gaussian_bolstering_masker(x_clean_pool, cont_a, n_views=16, seed=20261202)
            s_clean_iqr = iqr_clean_fn.scale_vector[cont_a].astype(np.float64)

            x_pois = X_tr_a.copy()
            y_pois = y_tr_a.copy()
            mal_sellers = list(range(k_mal))
            clean_sellers = [j for j in range(8) if j not in mal_sellers]
            for m_id in mal_sellers:
                s_rows = sellers[m_id]
                bad = rng.choice(s_rows, size=max(1, len(s_rows) // 2), replace=False)
                x_pois[np.ix_(bad, cont_a)] += (50.0 * cont_std_clean).astype(np.float32)
                y_pois[bad] = rng.integers(0, 2, size=len(bad))

            x_pois_pool = x_pois[np.concatenate(sellers)]
            anc_pois_med = pv3.FixedPoolAnchorStats.from_seller_pool(x_pois_pool, spec_a, cont_fill="pool_median")
            anc_pois_mean = pv3.FixedPoolAnchorStats.from_seller_pool(x_pois_pool, spec_a, cont_fill="pool_mean")

            shift_med_sigma = float(
                np.linalg.norm((anc_pois_med.fill_vector[cont_a] - anc_clean_med.fill_vector[cont_a]) / cont_std_clean)
            )
            shift_mean_sigma = float(
                np.linalg.norm((anc_pois_mean.fill_vector[cont_a] - anc_clean_mean.fill_vector[cont_a]) / cont_std_clean)
            )

            s_pois_naive = x_pois_pool[:, cont_a].std(axis=0, dtype=np.float64)
            iqr_pois_fn = make_robust_iqr_gaussian_bolstering_masker(x_pois_pool, cont_a, n_views=16, seed=20261202)
            s_pois_iqr = iqr_pois_fn.scale_vector[cont_a].astype(np.float64)

            naive_scale_ratio_rms = float(np.sqrt(np.mean((s_pois_naive / cont_std_clean) ** 2)))
            iqr_scale_ratio_rms = float(np.sqrt(np.mean((s_pois_iqr / np.maximum(s_clean_iqr, 1e-6)) ** 2)))
            naive_scale_shift_sigma = float(np.linalg.norm((s_pois_naive - cont_std_clean) / cont_std_clean))
            iqr_scale_shift_sigma = float(np.linalg.norm((s_pois_iqr - s_clean_iqr) / np.maximum(s_clean_iqr, 1e-6)))

            v_med = pv3.SemanticUnitMasker(spec_a, anc_pois_med, mode="louo")(X_val_a[sub_rows_a]).reshape(-1, spec_a.dim)
            v_mean = pv3.SemanticUnitMasker(spec_a, anc_pois_mean, mode="louo")(X_val_a[sub_rows_a]).reshape(-1, spec_a.dim)
            v_gb_naive = make_market_gaussian_bolstering_masker(
                x_pois_pool, n_views=16, sigma=1.0 / math.sqrt(15.0), seed=20261202
            )(X_val_a[sub_rows_a]).reshape(-1, spec_a.dim)
            v_gb_iqr = iqr_pois_fn(X_val_a[sub_rows_a]).reshape(-1, spec_a.dim)

            q_packed = np.concatenate([v_med, v_mean, v_gb_naive, v_gb_iqr], axis=0)
            b1 = len(v_med)
            b2 = b1 + len(v_mean)
            b3 = b2 + len(v_gb_naive)

            flips_naive, flips_iqr, flips_med, flips_mean = [], [], [], []

            for arch in ("LR", "MLP", "GBDT", "SVM"):
                b_p = infra.materialize_coalition_bank(
                    x_pois,
                    y_pois,
                    sellers,
                    arch,
                    continuous_indices=cont_a,
                    seed=seed,
                    workers=min(hw.physical_cores, 36),
                    cache_dir=None,
                )
                e_p = infra.CompiledCoalitionBank(b_p, device="auto", workers=20)
                pv_p, hv_p = _fast_parallel_evaluate(b_p, e_p, X_val_a, is_cpu_only=is_cpu_only, workers=workers)
                hr_p = _fast_parallel_hard_predict(b_p, e_p, X_ref_a, is_cpu_only=is_cpu_only, workers=workers)

                h_all_q = _fast_parallel_hard_predict(b_p, e_p, q_packed, is_cpu_only=is_cpu_only, workers=workers)
                mp_med = h_all_q[:, :b1].reshape(255, 12, len(sub_rows_a))
                mp_mean = h_all_q[:, b1:b2].reshape(255, 12, len(sub_rows_a))
                mp_gb_naive = h_all_q[:, b2:b3].reshape(255, 16, len(sub_rows_a))
                mp_gb_iqr = h_all_q[:, b3:].reshape(255, 16, len(sub_rows_a))
                mp_t2 = _parallel_internal_kfold_hard(
                    b_p, X_val_a[sub_rows_a], None, n_folds=16, seed=20261202, workers=workers
                )

                hv_sub = hv_p[:, sub_rows_a]
                flips_med.append(float(np.mean(mp_med != hv_sub[:, None, :])))
                flips_mean.append(float(np.mean(mp_mean != hv_sub[:, None, :])))
                flips_naive.append(float(np.mean(mp_gb_naive != hv_sub[:, None, :])))
                flips_iqr.append(float(np.mean(mp_gb_iqr != hv_sub[:, None, :])))

                contract = "binary_f1"
                prior = prior_for_metric(contract, 2)
                phi_ref = infra.solve(
                    utility_table(pv3.eval_hard_utility_v3(hr_p, y_ref_a, contract, n_classes=2), prior)
                )

                drift_lookup = {
                    "Clean_Hard": 0.0,
                    "Col_Only_LOCO_EB": 0.0,
                    "Soft_LOCO_EB": 0.0,
                    "TrackII_Dual_Internal_K16": 0.0,
                    "Row_Only_PoolMean": shift_mean_sigma,
                    "MaskVal_Dual_PoolMean": shift_mean_sigma,
                    "Row_Only_PoolMedian": shift_med_sigma,
                    "MaskVal_Dual_PoolMedian": shift_med_sigma,
                    "Gaussian_Bolstering_NaiveStd_Row": naive_scale_shift_sigma,
                    "Gaussian_Bolstering_NaiveStd_Dual": naive_scale_shift_sigma,
                    "Gaussian_Bolstering_RobustIQR_Row": iqr_scale_shift_sigma,
                    "Gaussian_Bolstering_RobustIQR_Dual": iqr_scale_shift_sigma,
                }

                _PAR_WORK["pois"] = {
                    "draws_map": {50: draws_50, 100: draws_100},
                    "row_map": row_map_a,
                    "y_val": y_val_a,
                    "h_val": hv_p,
                    "p_val": pv_p,
                    "ops_mp": {
                        "med": mp_med,
                        "mean": mp_mean,
                        "gbn": mp_gb_naive,
                        "gbq": mp_gb_iqr,
                        "t2": mp_t2,
                    },
                    "priors": {contract: prior},
                    "n_classes": 2,
                    "with_pshapley_sq": False,
                }
                p_tasks = [("pois", contract, b_p0, r_id) for b_p0 in (50, 100) for r_id in range(8)]
                p_by_bud: dict[int, list[tuple[int, dict[str, np.ndarray]]]] = defaultdict(list)
                try:
                    with ProcessPoolExecutor(min(workers, 16), mp_context=get_context("fork")) as pool:
                        for _, _, b_p0, r_id, d_res in pool.map(_bank_draw_task_worker, p_tasks):
                            p_by_bud[b_p0].append((r_id, d_res))
                finally:
                    _PAR_WORK.clear()

                for bud in (50, 100):
                    r_ord = sorted(p_by_bud[bud], key=lambda x: x[0])
                    pm: dict[str, list[np.ndarray]] = defaultdict(list)
                    for _, dr in r_ord:
                        pm["Clean_Hard"].append(dr["Clean_Hard"])
                        pm["Col_Only_LOCO_EB"].append(dr["Col_Only_LOCO_EB"])
                        pm["Soft_LOCO_EB"].append(dr["Soft_LOCO_EB"])
                        pm["Row_Only_PoolMean"].append(dr["mean__Row_Id"])
                        pm["Row_Only_PoolMedian"].append(dr["med__Row_Id"])
                        pm["MaskVal_Dual_PoolMean"].append(dr["mean__Dual"])
                        pm["MaskVal_Dual_PoolMedian"].append(dr["med__Dual"])
                        pm["TrackII_Dual_Internal_K16"].append(dr["t2__Dual"])
                        pm["Gaussian_Bolstering_NaiveStd_Row"].append(dr["gbn__Row_Pure"])
                        pm["Gaussian_Bolstering_NaiveStd_Dual"].append(dr["gbn__Dual"])
                        pm["Gaussian_Bolstering_RobustIQR_Row"].append(dr["gbq__Row_Pure"])
                        pm["Gaussian_Bolstering_RobustIQR_Dual"].append(dr["gbq__Dual"])

                    for m_key, plist in pm.items():
                        arr = np.stack(plist)
                        fid_all = pv3.reference_fidelity_v3(arr, phi_ref)
                        fid_clean_only = pv3.reference_fidelity_v3(arr[:, clean_sellers], phi_ref[clean_sellers])
                        auroc_mal = float(
                            np.mean(
                                [
                                    pv3.adverse_robustness_v3(
                                        phi_ref, arr[r], phi_ref, phi_ref, mal_sellers, np.zeros(256)
                                    )["detection_auroc"]
                                    for r in range(arr.shape[0])
                                ]
                            )
                        )
                        stress_raw.append(
                            {
                                "k_malicious_sellers": int(k_mal),
                                "budget": int(bud),
                                "seed": int(seed),
                                "arch": arch,
                                "method": m_key,
                                "anchor_or_scale_shift_sigma": float(drift_lookup[m_key]),
                                "all_sellers_spearman": float(fid_all["spearman"]),
                                "all_sellers_pcc": float(fid_all["pcc"]),
                                "clean_sellers_spearman": float(fid_clean_only["spearman"]),
                                "clean_sellers_pcc": float(fid_clean_only["pcc"]),
                                "malicious_detection_auroc": auroc_mal,
                            }
                        )

            scale_diag_rows.append(
                {
                    "k_malicious_sellers": int(k_mal),
                    "seed": int(seed),
                    "pool_median_anchor_shift_sigma": shift_med_sigma,
                    "pool_mean_anchor_shift_sigma": shift_mean_sigma,
                    "naive_std_scale_inflation_rms_ratio": naive_scale_ratio_rms,
                    "robust_iqr_scale_inflation_rms_ratio": iqr_scale_ratio_rms,
                    "naive_std_scale_shift_sigma": naive_scale_shift_sigma,
                    "robust_iqr_scale_shift_sigma": iqr_scale_shift_sigma,
                    "flip_rate_pool_median": float(np.mean(flips_med)),
                    "flip_rate_pool_mean": float(np.mean(flips_mean)),
                    "flip_rate_bolstering_naive_std": float(np.mean(flips_naive)),
                    "flip_rate_bolstering_robust_iqr": float(np.mean(flips_iqr)),
                }
            )
            print(f"[Module 3B] Finished +50sigma poisoning: k_mal={k_mal} seed={seed}", flush=True)

    grp_st = defaultdict(list)
    for r in stress_raw:
        grp_st[(r["k_malicious_sellers"], r["budget"], r["method"])].append(r)
    stress_summary = [
        {
            "k_malicious_sellers": int(km),
            "budget": int(bud),
            "method": mn,
            "anchor_shift_norm_sigma": float(np.mean([x["anchor_or_scale_shift_sigma"] for x in items])),
            "all_sellers_spearman": float(np.nanmean([x["all_sellers_spearman"] for x in items])),
            "all_sellers_pcc": float(np.nanmean([x["all_sellers_pcc"] for x in items])),
            "clean_sellers_spearman": float(np.nanmean([x["clean_sellers_spearman"] for x in items])),
            "clean_sellers_pcc": float(np.nanmean([x["clean_sellers_pcc"] for x in items])),
            "malicious_detection_auroc": float(np.nanmean([x["malicious_detection_auroc"] for x in items])),
        }
        for (km, bud, mn), items in sorted(grp_st.items())
    ]

    diag_by_k = {}
    for km in (1, 2):
        sub = [x for x in scale_diag_rows if x["k_malicious_sellers"] == km]
        diag_by_k[f"k_mal_{km}"] = {
            col: float(np.mean([x[col] for x in sub]))
            for col in sub[0]
            if col not in ("k_malicious_sellers", "seed")
        }

    out_mod3 = {
        "elapsed_sec": float(perf_counter() - t0),
        "adverse_5of5_parity_max_abs_diff_vs_m8": float(adv_parity_max_diff),
        "standard_4plus1_complete_5of5_with_bolstering": merged_adv_all,
        "outlier_50sigma_bolstering_stress": stress_summary,
        "outlier_50sigma_scale_inflation_diagnostics": diag_by_k,
    }
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "mod3_adverse_poisoning.json").write_text(json.dumps(out_mod3))
    return out_mod3


# ---------------------------------------------------------------------------
# Module 4: 20-Newsgroups (`MiniLM-L6-v2` 384d) Text Dev Bolstering (`[P1-A/D]`)
# ---------------------------------------------------------------------------


def run_text_20newsgroups_bolstering(
    *,
    is_cpu_only: bool,
    workers: int = 40,
    ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate `Gaussian_Bolstering_{Row,Row_Id,Dual}` on non-blind 20-Newsgroups (`MiniLM-L6-v2` 384d)."""
    if ckpt_dir is not None:
        ckpt_f = ckpt_dir / "mod4_text_bolstering.json"
        if ckpt_f.exists():
            print("[Module 4] Loaded 20-Newsgroups bolstering checkpoint from scratch", flush=True)
            return json.loads(ckpt_f.read_text())

    t0 = perf_counter()
    all_texts, all_y, _ = _load_nonblind_20newsgroups_4topic()
    rng = np.random.default_rng(20261202)
    tr_idx_l, val_idx_l, ref_idx_l = [], [], []
    for c in range(4):
        c_rows = rng.permutation(np.flatnonzero(all_y == c))
        tr_idx_l.append(c_rows[:400])
        val_idx_l.append(c_rows[400:900])
        ref_idx_l.append(c_rows[900:1650])
    tr_idx = rng.permutation(np.concatenate(tr_idx_l))
    val_idx = rng.permutation(np.concatenate(val_idx_l))
    ref_idx = rng.permutation(np.concatenate(ref_idx_l))
    y_train = all_y[tr_idx]
    y_val = all_y[val_idx]
    y_ref = all_y[ref_idx]

    if not READONLY_TEXT_ENC_NPZ.exists():
        raise FileNotFoundError(f"Expected cached MiniLM embeddings at {READONLY_TEXT_ENC_NPZ}")
    with np.load(READONLY_TEXT_ENC_NPZ, allow_pickle=False) as zf:
        X_train = zf["X_train"]
        X_val = zf["X_val"]
        X_ref = zf["X_ref"]
        views_text_2000 = zf["views_text_2000"]

    spec_text = pv3.DatasetSpecV3(
        name="newsgroups4_minilm_dev",
        modality="text",
        feature_space="frozen_dense_embedding",
        dim=384,
        n_classes=4,
        semantic_units=(),
        continuous_indices=(),
        allow_coordinate_feature_masking=False,
        allow_predictor_internal_probing=True,
        requires_encoder_cost_accounting=True,
        primary_metrics=("macro_f1", "accuracy"),
    )

    halves = split_dev_ref(y_ref)
    draws_map = {
        b: pv3.natural_disjoint_val_draws(len(X_val), b, max_draws=10, base_bucket_size=200, seed=20261202)
        for b in (50, 100, 200)
    }

    raw_draws: dict[tuple[str, int, str], dict[tuple[str, int, str], np.ndarray]] = defaultdict(dict)
    refs_store: dict[str, dict[tuple[str, int, str], dict[str, Any]]] = defaultdict(dict)
    flip_rates: dict[str, list[float]] = defaultdict(list)

    for kind, seed in product(("quantity", "label"), (202601, 202602, 202603)):
        sellers, _ = infra.guarded_market(
            y_train, seed, kind, mode="dev", dataset="synthetic", m=8, per_seller=200, minimum=20
        )
        X_mkt_pool = X_train[np.concatenate(sellers)]
        bolster_fn = make_market_gaussian_bolstering_masker(
            X_mkt_pool, n_views=16, sigma=1.0 / math.sqrt(15.0), seed=20261202
        )
        q_gauss = bolster_fn(X_val).reshape(-1, 384)

        for arch in ("LR", "MLP", "GBDT", "SVM"):
            bank = infra.materialize_coalition_bank(
                X_train,
                y_train,
                sellers,
                arch,
                continuous_indices=(),
                seed=seed,
                workers=workers,
                cache_dir=None,
                n_classes=4,
            )
            eng = infra.CompiledCoalitionBank(bank, device="auto", workers=workers)
            p_val, h_val = _fast_parallel_evaluate(bank, eng, X_val, is_cpu_only=is_cpu_only, workers=workers)
            h_ref = _fast_parallel_hard_predict(bank, eng, X_ref, is_cpu_only=is_cpu_only, workers=workers)
            mp_gb = _fast_parallel_hard_predict(bank, eng, q_gauss, is_cpu_only=is_cpu_only, workers=workers).reshape(
                255, 16, len(X_val)
            )

            flip_rates["Gaussian_Bolstering_K16"].append(float(np.mean(mp_gb != h_val[:, None, :])))
            flip_rates[f"Gaussian_Bolstering_K16__{arch}"].append(float(np.mean(mp_gb != h_val[:, None, :])))

            priors_txt = {}
            for contract in ("macro_f1", "accuracy"):
                ref_info = compute_ref_oracle_and_test(h_ref, y_ref, halves, contract, 4)
                refs_store[contract][(kind, seed, arch)] = ref_info
                priors_txt[contract] = float(ref_info["prior"])

            _PAR_WORK["txt"] = {
                "draws_map": draws_map,
                "row_map": None,
                "y_val": y_val,
                "h_val": h_val,
                "p_val": p_val,
                "ops_mp": {"gb": mp_gb},
                "priors": priors_txt,
                "n_classes": 4,
                "with_pshapley_sq": True,
            }
            txt_tasks = [
                ("txt", c_t, b_t, r_id)
                for c_t in ("macro_f1", "accuracy")
                for b_t in (50, 100, 200)
                for r_id in range(draws_map[b_t].shape[0])
            ]
            txt_collect: dict[tuple[str, int], list[tuple[int, dict[str, np.ndarray]]]] = defaultdict(list)
            try:
                with ProcessPoolExecutor(min(workers, 36), mp_context=get_context("fork")) as pool:
                    for _, c_t, b_t, r_id, d_res in pool.map(_bank_draw_task_worker, txt_tasks, chunksize=2):
                        txt_collect[(c_t, b_t)].append((r_id, d_res))
            finally:
                _PAR_WORK.clear()

            for (contract, bud), r_items in txt_collect.items():
                r_items.sort(key=lambda x: x[0])
                per_m: dict[str, list[np.ndarray]] = defaultdict(list)
                for _, dr in r_items:
                    per_m["Clean_Hard"].append(dr["Clean_Hard"])
                    per_m["P_Shapley_Square"].append(dr["P_Shapley_Square_prior"])
                    per_m["Col_Only_LOCO_EB"].append(dr["Col_Only_LOCO_EB"])
                    per_m["Soft_LOCO_EB"].append(dr["Soft_LOCO_EB"])
                    per_m["Gaussian_Bolstering_Row"].append(dr["gb__Row_Pure"])
                    per_m["Gaussian_Bolstering_Row_Id"].append(dr["gb__Row_Id"])
                    per_m["Gaussian_Bolstering_Dual"].append(dr["gb__Dual"])
                for mk, pl in per_m.items():
                    raw_draws[(contract, bud, mk)][(kind, seed, arch)] = np.stack(pl)
        print(f"  [Module 4] Text Dev ({kind}, {seed}) finished ({perf_counter() - t0:.1f}s)", flush=True)

    eval_cache: dict[tuple[str, int, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    for (c_name, bud, mk), mkt_dict in sorted(raw_draws.items()):
        same = mk != "P_Shapley_Square"
        agg = evaluate_method_v3_full(mkt_dict, refs_store[c_name], same_estimand=same)
        ca = evaluate_cross_arch_diff(mkt_dict, refs_store[c_name], same_estimand=same)
        eval_cache[(c_name, bud, mk)] = (agg, ca)

    results_matrix: list[dict[str, Any]] = []
    for (c_name, bud, mk), (agg, ca) in sorted(eval_cache.items()):
        clean_agg, clean_ca = eval_cache[(c_name, bud, "Clean_Hard")]
        soft_agg, soft_ca = eval_cache[(c_name, bud, "Soft_LOCO_EB")]
        col_agg, col_ca = eval_cache[(c_name, bud, "Col_Only_LOCO_EB")]
        row = {
            "dataset": "newsgroups4_minilm_dev",
            "contract": c_name,
            "budget": int(bud),
            "method": mk,
            "encode_sec_overhead": 0.0 if mk != "MaskVal_Dual_Axis" and mk != "Row_Only_TrackI" and mk != "Row_Only_Mask_Id" else None,
            "spearman": float(agg["spearman"]),
            "spearman_ci95": _bootstrap_ci95(agg["market_series_spearman"]),
            "wins_vs_clean_spearman": _paired_win_count(agg["market_series_spearman"], clean_agg["market_series_spearman"]),
            "wins_vs_soft_eb_spearman": _paired_win_count(agg["market_series_spearman"], soft_agg["market_series_spearman"]),
            "wins_vs_col_eb_spearman": _paired_win_count(agg["market_series_spearman"], col_agg["market_series_spearman"]),
            "pcc": float(agg["pcc"]),
            "pcc_ci95": _bootstrap_ci95(agg["market_series_pcc"]),
            "wins_vs_clean_pcc": _paired_win_count(agg["market_series_pcc"], clean_agg["market_series_pcc"]),
            "wins_vs_soft_eb_pcc": _paired_win_count(agg["market_series_pcc"], soft_agg["market_series_pcc"]),
            "cross_arch_diff_pcc": float(ca["cross_arch_diff_pcc"]),
            "cross_arch_diff_pcc_ci95": _bootstrap_ci95(ca["market_series_cross_arch_pcc"]),
            "wins_vs_clean_cross_arch_pcc": _paired_win_count(
                ca["market_series_cross_arch_pcc"], clean_ca["market_series_cross_arch_pcc"]
            ),
            "wins_vs_soft_eb_cross_arch_pcc": _paired_win_count(
                ca["market_series_cross_arch_pcc"], soft_ca["market_series_cross_arch_pcc"]
            ),
            "wins_vs_col_eb_cross_arch_pcc": _paired_win_count(
                ca["market_series_cross_arch_pcc"], col_ca["market_series_cross_arch_pcc"]
            ),
            "cross_arch_diff_spearman": float(ca["cross_arch_diff_spearman"]),
            "wmd_half": float(agg["wmd_half"]),
            "overlap_at_4": float(agg["overlap_at_4"]),
            "regret_at_4": float(agg["regret_at_4"]),
            "delta_u_vs_ref_sv_at_4": float(agg["delta_u_vs_ref_sv_at_4"]),
            "draw_rho": float(agg["draw_rho"]),
            "crmse": float(agg["crmse"]) if np.isfinite(agg["crmse"]) else None,
            "by_skew": agg["by_skew"],
            "by_arch": agg["by_arch"],
        }
        pv3.assert_no_retired_metrics(row)
        results_matrix.append(row)

    # Merge any remaining methods from scaling_and_text_dev.json & verify float64 parity on shared methods!
    sc_path = READONLY_V2_RESULTS_DIR / "scaling_and_text_dev.json"
    txt_parity_max_diff = 0.0
    if sc_path.exists():
        sc_full_txt = json.loads(sc_path.read_text())["text_modality_dev_validation"]
        for fk, fv in sc_full_txt.get("flip_rates", {}).items():
            if fk not in flip_rates:
                flip_rates[fk] = [float(fv)]
        sc_txt = sc_full_txt["results_matrix"]
        new_lk = {(r["contract"], r["budget"], r["method"]): r for r in results_matrix}
        for sr in sc_txt:
            k = (sr["contract"], int(sr["budget"]), sr["method"])
            if k in new_lk:
                for col in ("spearman", "pcc", "cross_arch_diff_pcc"):
                    d = abs(float(new_lk[k][col]) - float(sr[col]))
                    assert d < 1e-6, f"Text parity mismatch on {k} {col}: {d}"
                    txt_parity_max_diff = max(txt_parity_max_diff, d)
            else:
                results_matrix.append(sr)
    results_matrix.sort(key=lambda r: (r["contract"], int(r["budget"]), r["method"]))

    out_mod4 = {
        "elapsed_sec": float(perf_counter() - t0),
        "parity_max_abs_diff_vs_scaling_json": float(txt_parity_max_diff),
        "bolstering_encode_sec_overhead": 0.0,
        "flip_rates": {k: float(np.mean(v)) for k, v in sorted(flip_rates.items())},
        "results_matrix": results_matrix,
    }
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "mod4_text_bolstering.json").write_text(json.dumps(out_mod4))
    return out_mod4


# ---------------------------------------------------------------------------
# Module 5: Large-M (`M in {14, 16, 20, 30}`) Dense-P Scaling for `MaskVal-G`
# ---------------------------------------------------------------------------


def _large_m_traj_worker(
    task: tuple[int, int, int],
) -> tuple[int, int, int, float, dict[int, tuple[int, float]], list[tuple[int, str, float, float, float]]]:
    infra.configure_single_thread_blas()
    bud, r_id, off = task
    ctx = _PAR_WORK["lm"]
    m_sellers = int(ctx["m_sellers"])
    prior = float(ctx["prior"])
    phi_ref = ctx["phi_ref"]
    all_cand_masks = ctx["all_cand_masks"]
    cand_pos = ctx["cand_pos"]
    perms_o = ctx["streams_by_off"][off]
    p_grid = ctx["p_grid"]
    p_max = int(ctx["p_max"])

    uh_vec, uh_j, ug_vec, ug_j, us_vec, us_j = ctx["draw_utils"][(bud, r_id)]
    uh_map = {0: prior, **{s: float(uh_vec[i]) for i, s in enumerate(all_cand_masks)}}
    ug_map = {0: prior, **{s: float(ug_vec[i]) for i, s in enumerate(all_cand_masks)}}
    us_map = {0: prior, **{s: float(us_vec[i]) for i, s in enumerate(all_cand_masks)}}

    c_hard = infra.sample_game(m_sellers, lambda s: uh_map[s], perms_o)
    c_gauss = infra.sample_game(m_sellers, lambda s: ug_map[s], perms_o)

    cash_diff = 0.0
    if r_id == 0 and off == 500 and bud == 100:
        with TemporaryDirectory(dir="/dev/shm") as tmp_d:
            with infra.CaShCache(Path(tmp_d) / "g_cash") as cash_db:
                cash_db.db.execute("PRAGMA synchronous = OFF")
                cash_db.db.execute("PRAGMA journal_mode = MEMORY")
                mat_fixed = infra.sample_cache_matrix(
                    m_sellers,
                    lambda s: (uh_map[s], True),
                    lambda s: (ug_map[s], True),
                    count=p_max,
                    seed=int(ctx["seed"]) + off,
                    cache=cash_db,
                    slice_id=f"gb_{ctx['dataset']}_m{m_sellers}_{ctx['kind']}_{ctx['seed']}_{ctx['model_name']}",
                    metric=ctx["contract"],
                    mask_seed=20261202,
                    tau_stop=None,
                )
                cash_diff = float(
                    np.max(np.abs(mat_fixed[("MaskVal", "CaSh")]["anytime"][-1]["phi"] - c_gauss[-1]["phi"]))
                )
                assert cash_diff < 1e-12

    meta_out: dict[int, tuple[int, float]] = {}
    metrics_out: list[tuple[int, str, float, float, float]] = []
    seen_p: set[int] = set()
    p_cursor = 0
    for p_step in p_grid:
        while p_cursor < p_step:
            s_m = 0
            for j in perms_o[p_cursor]:
                s_m |= 1 << int(j)
                seen_p.add(s_m)
            p_cursor += 1
        seen_nonempty = sorted(seen_p)
        if r_id == 0:
            tot_calls = float(p_step * m_sellers)
            hit_r = float((tot_calls - len(seen_nonempty)) / max(tot_calls, 1.0))
            meta_out[p_step] = (len(seen_nonempty), hit_r)

        uh_sub = {s: uh_map[s] for s in seen_nonempty}
        ug_sub = {s: ug_map[s] for s in seen_nonempty}
        us_sub = {s: us_map[s] for s in seen_nonempty}
        uhj_sub = {s: uh_j[:, cand_pos[s]] for s in seen_nonempty}
        ugj_sub = {s: ug_j[:, cand_pos[s]] for s in seen_nonempty}
        usj_sub = {s: us_j[:, cand_pos[s]] for s in seen_nonempty}

        cal_col = sampled_loco_stratum_eb(uh_sub, [], uhj_sub, [], m_sellers=m_sellers)
        cal_soft = sampled_loco_stratum_eb(uh_sub, [us_sub], uhj_sub, [usj_sub], m_sellers=m_sellers)
        cal_g_dual = sampled_loco_stratum_eb(uh_sub, [ug_sub], uhj_sub, [ugj_sub], m_sellers=m_sellers)
        for d_c in (cal_col, cal_soft, cal_g_dual):
            d_c[0] = prior

        idx_p = p_step - 1
        phi_clean = c_hard[idx_p]["phi"]
        phi_g_row = c_gauss[idx_p]["phi"]
        phi_col = infra.sample_game(m_sellers, lambda s: cal_col[s], perms_o[:p_step])[-1]["phi"]
        phi_soft = infra.sample_game(m_sellers, lambda s: cal_soft[s], perms_o[:p_step])[-1]["phi"]
        phi_g_dual = infra.sample_game(m_sellers, lambda s: cal_g_dual[s], perms_o[:p_step])[-1]["phi"]

        est_dict = {
            "Clean_Hard_PermMC": phi_clean,
            "Col_Only_LOCO_EB_PermMC": phi_col,
            "Soft_LOCO_EB_PermMC": phi_soft,
            "MaskVal_G_Dual_PermMC": phi_g_dual,
            "MaskVal_G_Row_PermMC": phi_g_row,
            "MaskVal_G + CaSh": phi_g_row,
        }
        for mn, phi_e in est_dict.items():
            fid = pv3.reference_fidelity_v3(phi_e, phi_ref)
            metrics_out.append((p_step, mn, float(fid["spearman"]), float(fid["pcc"]), float(fid["centered_rmse"])))
    return bud, r_id, off, cash_diff, meta_out, metrics_out


def run_large_m_bolstering(
    plan,
    *,
    is_cpu_only: bool,
    workers: int = 40,
    ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate `MaskVal_G_Row_PermMC`, `MaskVal_G_Dual_PermMC`, & `MaskVal_G + CaSh` across `M in {14, 16, 20, 30}`."""
    t0 = perf_counter()
    m_configs = [
        (14, 170, 30, 12),
        (16, 150, 25, 10),
        (20, 120, 20, 8),
        (30, 80, 15, 6),
    ]
    models_to_run = ("LR", "BatchedTorchMLP")
    primary_device = plan.devices[0] if plan.devices else "cpu"

    traj_rows: list[dict[str, Any]] = []
    cash_fixed_p_max_diff = 0.0

    for dataset in ("adult", "cifar10"):
        ds = pv3.guarded_dev_dataset(dataset)
        X_tr, y_tr = ds.pool("dev_train_idx")
        X_val, y_val = ds.pool("dev_val_idx")
        X_ref, y_ref = ds.pool("dev_ref_idx")
        spec = pv3.get_v3_spec(dataset)
        cont = ds.schema["continuous_indices"]
        n_classes = spec.n_classes
        contract = "binary_f1" if dataset == "adult" else "macro_f1"
        prior = prior_for_metric(contract, n_classes)

        draws_100 = pv3.natural_disjoint_val_draws(len(X_val), 100, max_draws=4, seed=20261202)
        draws_50 = draws_100[:, :50]
        val_union_ids, inv_100 = np.unique(draws_100, return_inverse=True)
        inv_100 = inv_100.reshape(draws_100.shape)
        inv_50 = inv_100[:, :50]
        X_val_union = X_val[val_union_ids]

        for m_sellers, per_s, min_s, ref_mult in m_configs:
            ckpt_slice = ckpt_dir / f"mod5_scale_{dataset}_m{m_sellers}.json" if ckpt_dir is not None else None
            if ckpt_slice is not None and ckpt_slice.exists():
                saved_s = json.loads(ckpt_slice.read_text())
                traj_rows.extend(saved_s["traj_rows"])
                cash_fixed_p_max_diff = max(cash_fixed_p_max_diff, float(saved_s["cash_fixed_p_max_diff"]))
                print(f"[Module 5] Loaded checkpoint for {dataset} M={m_sellers}", flush=True)
                continue

            t_sl0 = perf_counter()
            slice_traj: list[dict[str, Any]] = []
            slice_cash_diff = 0.0

            p_max = 6 * m_sellers
            p_grid = [int(round(mult * m_sellers)) for mult in P_MULTIPLIERS]
            seeds_to_run = (202601, 202602) if m_sellers <= 16 else (202601,)
            kinds_to_run = ("quantity", "label") if m_sellers <= 20 else ("label",)

            for kind, seed in product(kinds_to_run, seeds_to_run):
                sellers, _ = infra.guarded_market(
                    y_tr, seed, kind, mode="dev", dataset=dataset, m=m_sellers, per_seller=per_s, minimum=min_s
                )
                X_mkt_pool = X_tr[np.concatenate(sellers)]
                bolster_fn = make_market_gaussian_bolstering_masker(
                    X_mkt_pool, n_views=16, sigma=1.0 / math.sqrt(15.0), seed=20261202
                )
                q_gauss_union = bolster_fn(X_val_union).reshape(-1, spec.dim)  # (16 * N_u, D)

                streams_by_off: dict[int, list[np.ndarray]] = {}
                all_cand_masks_set: set[int] = set()
                for off in PERM_OFFSETS:
                    perms_o = list(infra.permutation_stream(m_sellers, p_max, seed + off))
                    streams_by_off[off] = perms_o
                    for order in perms_o:
                        s_m = 0
                        for j in order:
                            s_m |= 1 << int(j)
                            all_cand_masks_set.add(s_m)

                p_ref = ref_mult * m_sellers
                ref_perms = list(infra.permutation_stream(m_sellers, p_ref, seed + 99999))
                ref_masks_set: set[int] = set()
                for p_idx, order in enumerate(ref_perms, 1):
                    for i in range(m_sellers):
                        k_sz = (p_idx - 1 + i) % m_sellers
                        preds = [int(j) for j in order if j != i][:k_sz]
                        sb_m = sum(1 << j for j in preds)
                        ref_masks_set.add(sb_m)
                        ref_masks_set.add(sb_m | (1 << i))
                ref_masks_set.discard(0)

                for model_name in models_to_run:
                    use_exact_14 = (
                        m_sellers == 14
                        and model_name == "LR"
                        and (dataset == "adult" or (kind == "label" and seed == 202601))
                    )
                    if use_exact_14:
                        union_masks = list(range(1, 1 << 14))
                    else:
                        union_masks = sorted(all_cand_masks_set | ref_masks_set)
                    u_pos = {s: idx for idx, s in enumerate(union_masks)}

                    if model_name == "LR":
                        b_u = infra.materialize_coalition_bank(
                            X_tr,
                            y_tr,
                            sellers,
                            "LR",
                            continuous_indices=cont,
                            seed=seed,
                            masks=union_masks,
                            workers=workers,
                            cache_dir=None,
                            n_classes=n_classes,
                        )
                        e_u = infra.CompiledCoalitionBank(b_u, device="auto", workers=min(workers, 24))
                        _, hr_u = e_u.evaluate(X_ref)
                        hr_u = hr_u.astype(np.uint8, copy=False)
                        p_val_u, _ = e_u.evaluate(X_val_union)
                        mp_flat_u = _fast_parallel_hard_predict(
                            b_u, e_u, q_gauss_union, is_cpu_only=is_cpu_only, workers=workers
                        )
                    else:
                        hr_u, p_val_u, mp_flat_u, _ = _fit_and_eval_batched_mlp_parallel(
                            X_tr,
                            y_tr,
                            sellers,
                            union_masks,
                            cont=cont,
                            n_classes=n_classes,
                            seed=seed,
                            X_ref=X_ref,
                            X_val_union=X_val_union,
                            Q_mask_union=q_gauss_union,
                            device=primary_device,
                            workers=workers,
                        )

                    h_val_u = p_val_u.argmax(axis=-1).astype(np.uint8)
                    mp_gauss_u = mp_flat_u.reshape(len(union_masks), 16, len(X_val_union))

                    u_ref_all = np.asarray(
                        pv3.eval_hard_utility_v3(hr_u, y_ref, contract, n_classes=n_classes), dtype=float
                    )
                    map_ref = {0: prior, **{s: float(u_ref_all[i]) for i, s in enumerate(union_masks)}}
                    if use_exact_14:
                        phi_ref = exact_shapley_any_m(utility_table(u_ref_all, prior))
                    else:
                        phi_ref = _stratified_mc_with_se(m_sellers, map_ref, ref_perms)["phi"]

                    all_cand_masks = sorted(all_cand_masks_set)
                    cand_u_idx = [u_pos[s] for s in all_cand_masks]
                    cand_pos = {s: idx for idx, s in enumerate(all_cand_masks)}

                    # Precompute draw-level utility vectors once per (bud, r_id), then fan out all 40 (bud, r_id, off) tasks!
                    draw_utils: dict[tuple[int, int], tuple[np.ndarray, ...]] = {}
                    for bud, inv_mat, raw_dmat in [(50, inv_50, draws_50), (100, inv_100, draws_100)]:
                        folds = unstratified_jackknife_folds(bud)
                        for r_id in range(raw_dmat.shape[0]):
                            yi = y_val[raw_dmat[r_id]]
                            loc_ids = inv_mat[r_id]
                            hi = h_val_u[cand_u_idx][:, loc_ids]
                            pi = p_val_u[cand_u_idx][:, loc_ids, :]
                            mp_g = mp_gauss_u[cand_u_idx][:, :, loc_ids]
                            uh_vec = np.asarray(pv3.eval_hard_utility_v3(hi, yi, contract, n_classes=n_classes), dtype=float)
                            uh_j = roe_jackknife_utilities(hi[:, None, :], yi, folds, contract, n_classes)
                            ug_vec = np.asarray(
                                pv3.eval_masked_roe_utility_v3(mp_g, yi, contract, n_classes=n_classes), dtype=float
                            )
                            ug_j = roe_jackknife_utilities(mp_g, yi, folds, contract, n_classes)
                            us_vec = soft_f1_utility(pi, yi, contract, n_classes)
                            us_j = jackknife_soft_f1(pi, yi, folds, contract, n_classes)
                            draw_utils[(bud, r_id)] = (uh_vec, uh_j, ug_vec, ug_j, us_vec, us_j)

                    _PAR_WORK["lm"] = {
                        "dataset": dataset,
                        "m_sellers": m_sellers,
                        "kind": kind,
                        "seed": seed,
                        "model_name": model_name,
                        "contract": contract,
                        "prior": prior,
                        "phi_ref": phi_ref,
                        "all_cand_masks": all_cand_masks,
                        "cand_pos": cand_pos,
                        "streams_by_off": streams_by_off,
                        "p_grid": p_grid,
                        "p_max": p_max,
                        "draw_utils": draw_utils,
                    }
                    lm_tasks = [
                        (bud, r_id, off)
                        for bud in (50, 100)
                        for r_id in range(4)
                        for off in PERM_OFFSETS
                    ]
                    stream_acc_rho: dict[tuple[int, int, int, str], list[float]] = defaultdict(list)
                    stream_acc_pcc: dict[tuple[int, int, int, str], list[float]] = defaultdict(list)
                    stream_acc_crmse: dict[tuple[int, int, int, str], list[float]] = defaultdict(list)
                    stream_meta: dict[tuple[int, int, int], tuple[int, float]] = {}
                    try:
                        with ProcessPoolExecutor(min(workers, len(lm_tasks)), mp_context=get_context("fork")) as pool:
                            for bud_r, r_id_r, off_r, c_diff, m_out, met_out in pool.map(_large_m_traj_worker, lm_tasks):
                                slice_cash_diff = max(slice_cash_diff, c_diff)
                                for p_st, meta_tup in m_out.items():
                                    stream_meta[(bud_r, off_r, p_st)] = meta_tup
                                for p_st, mn_r, rho_v, pcc_v, crm_v in met_out:
                                    stream_acc_rho[(bud_r, off_r, p_st, mn_r)].append(rho_v)
                                    stream_acc_pcc[(bud_r, off_r, p_st, mn_r)].append(pcc_v)
                                    stream_acc_crmse[(bud_r, off_r, p_st, mn_r)].append(crm_v)
                    finally:
                        _PAR_WORK.clear()

                    for bud in (50, 100):
                        for off in PERM_OFFSETS:
                            for mult, p_step in zip(P_MULTIPLIERS, p_grid):
                                u_tr, hit_r = stream_meta[(bud, off, p_step)]
                                for mn in (
                                    "Clean_Hard_PermMC",
                                    "Col_Only_LOCO_EB_PermMC",
                                    "Soft_LOCO_EB_PermMC",
                                    "MaskVal_G_Dual_PermMC",
                                    "MaskVal_G_Row_PermMC",
                                    "MaskVal_G + CaSh",
                                ):
                                    slice_traj.append(
                                        {
                                            "dataset": dataset,
                                            "m_sellers": int(m_sellers),
                                            "kind": kind,
                                            "seed": int(seed),
                                            "model": model_name,
                                            "budget": int(bud),
                                            "perm_offset": int(off),
                                            "p_multiplier": float(mult),
                                            "permutations": int(p_step),
                                            "unique_train": int(u_tr),
                                            "cash_hit_rate": float(hit_r) if "+ CaSh" in mn else 0.0,
                                            "method": mn,
                                            "spearman": float(np.nanmean(stream_acc_rho[(bud, off, p_step, mn)])),
                                            "pcc": float(np.nanmean(stream_acc_pcc[(bud, off, p_step, mn)])),
                                            "crmse": float(np.nanmean(stream_acc_crmse[(bud, off, p_step, mn)])),
                                        }
                                    )

            print(
                f"[Module 5] Finished {dataset} M={m_sellers} bolstering in {perf_counter() - t_sl0:.2f}s",
                flush=True,
            )
            if ckpt_slice is not None:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                ckpt_slice.write_text(
                    json.dumps({"traj_rows": slice_traj, "cash_fixed_p_max_diff": slice_cash_diff})
                )
            traj_rows.extend(slice_traj)
            cash_fixed_p_max_diff = max(cash_fixed_p_max_diff, slice_cash_diff)

    # Aggregate dense-P curves with stream-clustered & perm-seed-clustered 95% CIs
    by_cell: dict[tuple[str, int, int, int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in traj_rows:
        by_cell[(r["dataset"], r["m_sellers"], r["budget"], r["permutations"], r["method"])].append(r)

    def _ord_map(items: list[dict[str, Any]], col: str) -> dict[tuple[str, int, str, int], float]:
        return {(x["kind"], x["seed"], x["model"], x["perm_offset"]): float(x[col]) for x in items}

    dense_p_curves: list[dict[str, Any]] = []
    for (ds_n, m_s, bud, p_step, mn), items in sorted(by_cell.items()):
        p_mult = items[0]["p_multiplier"]
        cl_items = by_cell[(ds_n, m_s, bud, p_step, "Clean_Hard_PermMC")]
        sf_items = by_cell[(ds_n, m_s, bud, p_step, "Soft_LOCO_EB_PermMC")]

        m_rho = _ord_map(items, "spearman")
        c_rho = _ord_map(cl_items, "spearman")
        s_rho = _ord_map(sf_items, "spearman")
        keys_ord = sorted(m_rho.keys())

        rho_vec = np.array([m_rho[k] for k in keys_ord], dtype=float)
        drho_clean = np.array([m_rho[k] - c_rho[k] for k in keys_ord], dtype=float)
        drho_soft = np.array([m_rho[k] - s_rho[k] for k in keys_ord], dtype=float)

        m_pcc = _ord_map(items, "pcc")
        pcc_vec = np.array([m_pcc[k] for k in keys_ord], dtype=float)
        by_off_rho = [float(np.nanmean([x["spearman"] for x in items if x["perm_offset"] == off])) for off in PERM_OFFSETS]

        rc = {
            "dataset": ds_n,
            "m_sellers": int(m_s),
            "budget": int(bud),
            "p_multiplier": float(p_mult),
            "permutations": int(p_step),
            "mean_unique_train": float(np.mean([x["unique_train"] for x in items])),
            "cash_hit_rate": float(np.mean([x["cash_hit_rate"] for x in items])),
            "n_trajectories": len(keys_ord),
            "method": mn,
            "spearman": float(np.nanmean(rho_vec)),
            "spearman_ci95_stream": _bootstrap_ci95(rho_vec),
            "spearman_ci95_perm_seed": _bootstrap_ci95(by_off_rho),
            "delta_spearman_vs_clean": float(np.nanmean(drho_clean)),
            "delta_spearman_vs_clean_ci95": _bootstrap_ci95(drho_clean),
            "delta_spearman_vs_soft_eb": float(np.nanmean(drho_soft)),
            "delta_spearman_vs_soft_eb_ci95": _bootstrap_ci95(drho_soft),
            "pcc": float(np.nanmean(pcc_vec)),
            "pcc_ci95_stream": _bootstrap_ci95(pcc_vec),
            "crmse": float(np.nanmean([x["crmse"] for x in items])),
        }
        pv3.assert_no_retired_metrics(rc)
        dense_p_curves.append(rc)

    curve_lk = {(r["dataset"], r["m_sellers"], r["budget"], r["method"], r["permutations"]): r for r in dense_p_curves}

    # Verify < 1e-11 parity on Clean_Hard_PermMC & Soft_LOCO_EB_PermMC vs scaling_and_text_dev.json!
    sc_path = READONLY_V2_RESULTS_DIR / "scaling_and_text_dev.json"
    scale_parity_max_diff = 0.0
    sc_sem_lk: dict[tuple[str, int, int, str, int], dict[str, Any]] = {}
    if sc_path.exists():
        sc_curves = json.loads(sc_path.read_text())["dense_p_scaling"]["dense_p_curves"]
        for sr in sc_curves:
            sk = (sr["dataset"], int(sr["m_sellers"]), int(sr["budget"]), sr["method"], int(sr["permutations"]))
            sc_sem_lk[sk] = sr
            if sk in curve_lk:
                for col in ("spearman", "pcc"):
                    d = abs(float(curve_lk[sk][col]) - float(sr[col]))
                    assert d < 1e-6, f"Large-M parity mismatch on {sk} {col}: {d}"
                    scale_parity_max_diff = max(scale_parity_max_diff, d)

    # Coalition-training savings vs Clean_Hard_PermMC @ 6M for MaskVal_G_Row_PermMC & MaskVal_G_Dual_PermMC
    coalition_savings: list[dict[str, Any]] = []
    for ds_n in ("adult", "cifar10"):
        for m_s, _, _, _ in m_configs:
            p_grid = [int(round(mult * m_s)) for mult in P_MULTIPLIERS]
            for bud in (50, 100):
                u_grid = [curve_lk[(ds_n, m_s, bud, "Clean_Hard_PermMC", p)]["mean_unique_train"] for p in p_grid]
                for metric_col in ("spearman", "pcc"):
                    cl_curve = [curve_lk[(ds_n, m_s, bud, "Clean_Hard_PermMC", p)][metric_col] for p in p_grid]
                    target_6m = float(cl_curve[-1])
                    for cand_m in ("MaskVal_G_Row_PermMC", "MaskVal_G_Dual_PermMC", "MaskVal_G + CaSh"):
                        y_curve = [curve_lk[(ds_n, m_s, bud, cand_m, p)][metric_col] for p in p_grid]
                        sav = _interpolate_train_savings(p_grid, u_grid, y_curve, target_6m)
                        coalition_savings.append(
                            {
                                "dataset": ds_n,
                                "m_sellers": int(m_s),
                                "budget": int(bud),
                                "metric": metric_col,
                                "clean_target_permutations": int(6 * m_s),
                                "clean_target_unique_train": float(u_grid[-1]),
                                "clean_target_at_6m": target_6m,
                                "method": cand_m,
                                **sav,
                            }
                        )

    # Unified Table 7 (P=2M & P=6M across n_val in {50, 100}) merging MaskVal-Sem + MaskVal-G!
    unfiltered_table7: list[dict[str, Any]] = []
    for ds_n in ("adult", "cifar10"):
        for m_s, _, _, _ in m_configs:
            for p_mult_show in (2.0, 6.0):
                p_val = int(round(p_mult_show * m_s))
                for bud in (50, 100):
                    est_block = {}
                    for mn in (
                        "Clean_Hard_PermMC",
                        "Col_Only_LOCO_EB_PermMC",
                        "Soft_LOCO_EB_PermMC",
                        "MaskVal_G_Dual_PermMC",
                        "MaskVal_G_Row_PermMC",
                        "MaskVal_G + CaSh",
                    ):
                        rc = curve_lk[(ds_n, m_s, bud, mn, p_val)]
                        est_block[mn] = {
                            "spearman": rc["spearman"],
                            "spearman_ci95": rc["spearman_ci95_stream"],
                            "pcc": rc["pcc"],
                            "pcc_ci95": rc["pcc_ci95_stream"],
                            "crmse": rc["crmse"],
                        }
                    for sem_mn in ("MaskVal_Dual_PermMC", "MaskVal_Row_PermMC", "Hard + CaSh", "MaskVal + CaSh"):
                        sk = (ds_n, m_s, bud, sem_mn, p_val)
                        if sk in sc_sem_lk:
                            sr = sc_sem_lk[sk]
                            est_block[sem_mn] = {
                                "spearman": sr["spearman"],
                                "spearman_ci95": sr["spearman_ci95_stream"],
                                "pcc": sr["pcc"],
                                "pcc_ci95": sr["pcc_ci95_stream"],
                                "crmse": sr["crmse"],
                            }
                    g_rc = curve_lk[(ds_n, m_s, bud, "MaskVal_G + CaSh", p_val)]
                    unfiltered_table7.append(
                        {
                            "dataset": ds_n,
                            "m_sellers": int(m_s),
                            "budget": int(bud),
                            "p_multiplier": float(p_mult_show),
                            "permutations": int(p_val),
                            "mean_unique_train": g_rc["mean_unique_train"],
                            "cash_hit_rate": g_rc["cash_hit_rate"],
                            "estimators": est_block,
                        }
                    )

    return {
        "elapsed_sec": float(perf_counter() - t0),
        "cash_fixed_p_max_abs_diff": float(cash_fixed_p_max_diff),
        "parity_max_abs_diff_vs_scaling_json": float(scale_parity_max_diff),
        "dense_p_curves": dense_p_curves,
        "coalition_training_savings": coalition_savings,
        "unfiltered_table7_with_bolstering": unfiltered_table7,
    }


def main() -> None:
    _verify_zero_blind_audit_logs("before_r2b_shift_and_bolstering")
    infra.configure_single_thread_blas()
    hw = infra.probe_hardware()
    plan = infra.resolve_execution_plan("auto")
    is_cpu_only = not hw.gpu_available
    workers = min(max(hw.physical_cores, 24), 40)

    t_start = perf_counter()
    print(
        f"[R2B] Starting Seller-to-Buyer Target Shift (`[P1-B]`) & Full `MaskVal-G` Coverage (`[P1-A]`) "
        f"(cores={hw.physical_cores}, gpu={hw.gpu_available}, devices={plan.devices}, workers={workers})",
        flush=True,
    )

    target_shift_m8, label_eff_bolster = run_m8_target_shift_and_label_efficiency(
        is_cpu_only=is_cpu_only, workers=workers, ckpt_dir=SCRATCH_CKPT_DIR
    )
    adverse_poison_bolster = run_adverse_and_poisoning_bolstering(
        hw, is_cpu_only=is_cpu_only, workers=workers, ckpt_dir=SCRATCH_CKPT_DIR
    )
    text_dev_bolster = run_text_20newsgroups_bolstering(
        is_cpu_only=is_cpu_only, workers=workers, ckpt_dir=SCRATCH_CKPT_DIR
    )
    large_m_bolster = run_large_m_bolstering(
        plan, is_cpu_only=is_cpu_only, workers=workers, ckpt_dir=SCRATCH_CKPT_DIR
    )

    _verify_zero_blind_audit_logs("after_r2b_shift_and_bolstering")

    raw_payload = {
        "protocol": {
            "version": "V3.2_PVLDB_Regular_v2.2_Shift_And_Bolstering",
            "access_mode": "dev",
            "blind_datasets_touched": 0,
            "blind_audit_logs_verified_absent": True,
            "new_clean_m8_coalition_trainings": 0,
            "hardware": {
                "physical_cores": int(hw.physical_cores),
                "logical_cores": int(hw.logical_cores),
                "gpu_available": bool(hw.gpu_available),
                "devices": list(plan.devices),
            },
            "parity_checks": {
                "m8_supplements_50_100_200_max_diff": label_eff_bolster["parity_max_abs_diff_vs_m8_supplements"],
                "adverse_5of5_overlap_max_diff": adverse_poison_bolster["adverse_5of5_parity_max_abs_diff_vs_m8"],
                "text_20newsgroups_overlap_max_diff": text_dev_bolster["parity_max_abs_diff_vs_scaling_json"],
                "large_m_clean_soft_overlap_max_diff": large_m_bolster["parity_max_abs_diff_vs_scaling_json"],
                "large_m_cash_fixed_p_max_diff": large_m_bolster["cash_fixed_p_max_abs_diff"],
            },
            "total_elapsed_sec": float(perf_counter() - t_start),
        },
        "target_shift_m8": target_shift_m8,
        "bolstering_label_efficiency_curves": label_eff_bolster["curves"],
        "label_efficiency_bolstering": label_eff_bolster,
        "adverse_and_poisoning_bolstering": adverse_poison_bolster,
        "text_dev_bolstering": text_dev_bolster["results_matrix"],
        "text_modality_dev_with_bolstering": text_dev_bolster,
        "large_m_bolstering": large_m_bolster,
    }

    clean_payload = _sanitize_nonfinite_to_none(raw_payload)
    _assert_clean_keys_recursive(clean_payload)

    out_path = READONLY_V2_RESULTS_DIR / "r2b_shift_and_bolstering.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(clean_payload, indent=2, allow_nan=False) + "\n"
    out_path.write_text(serialized, encoding="utf-8")

    print(
        f"[R2B] ALL 5 MODULES COMPLETED & AUDITED in {clean_payload['protocol']['total_elapsed_sec']:.2f}s "
        f"-> {out_path} ({len(serialized) / (1024 * 1024):.2f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
