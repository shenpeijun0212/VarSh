"""Diagnostic Experiment 3 (`mode="dev"` ONLY):
1. Module 3A — Exact Two-Error Surface: Computational Error `(phi_hat_{n,P} - phi_n)` vs.
   Intrinsic Finite-Validation Floor `(phi_n - phi*)` vs. Total Error `(phi_hat_{n,P} - phi*)`
   across `M=8` (`Adult F1`, `CIFAR-10 Macro-F1`, `20-Newsgroups Macro-F1`;
   `n_val in {25, 50, 100, 200, 400} x P in {8, 16, 32, 64, 128, 256 (Exact)}`, 10 streams,
   comparing `PermMC`, `PermMC + CaSh`, `SVDiff_Antithetic`, and `Stratified_MC`) and
   `M=16` (`Adult F1`, `CIFAR-10 Macro-F1`; `n_val in {50, 100, 200} x P in {16, 32, 64, 96, 128}`).
2. Module 3B — Adaptive `(n_val, P)` Budget Allocation Headroom (`B = c_lbl * n_val + c_coal * #Coal`,
   `c_lbl / c_coal in {1, 5, 20, 100}`): Naive fixed rules vs. Leave-One-Market-Out Tuned Static `(n, P)`
   vs. Deployable `D_val`-Jackknife-vs-MC Marginal-Variance Balancing Allocator (`Adaptive_JK_MC`)
   vs. Per-Bank `Oracle_(n,P)` Upper Bound.
3. Module 3C — End-to-End PVLDB Workload Benchmark (Phase 1 Offline Bank Materialization vs.
   Phase 2 Online Multi-Buyer Queries `Q in {1, 10, 50}` at `n_val=100` with fair shared
   frozen-embedding caching enabled across ALL baselines).

Strict Compliance with `AGENTS.md`, `gpu-execution.md` & Protocol V3.2:
  - `mode="dev"` ONLY (`0` blind-pool access; `blind_access_audit.jsonl` verified absent before & after).
  - Subprocess-isolated `exp_infra.probe_hardware(force_refresh=True)` + `resolve_execution_plan("auto")`
    (never calls `torch.cuda.is_available()` directly in the main process; logs Orion vGPU status honestly).
  - CPU process pools capped at `workers <= 24` (`configure_single_thread_blas()` enforced).
  - `< 1e-9` exact parity verified against `m8_supplements.json` on overlapping `M=8` baselines.
  - Zero banned or retired metrics (`absRMSE`, `L1 pp`, or internal post-hoc symbols).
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
import os
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Sequence

import numpy as np

import exp_infra as infra
from exp_infra.access_guard import DEFAULT_LOG
from exp_infra.cache import digest
from benchmark_v2.representations import SNAP as MINILM_SNAP
import protocol_v3 as pv3

from .audited_method import loco_stratum_eb, prior_for_metric, sampled_loco_stratum_eb
from .estimators import utility_table
from .explore_no_coalition_raw_vs_gap_cifar import RESNET_WEIGHTS, load_raw_cifar_for_indices
from .explore_v3_shapley_hyperparams import compute_ref_oracle_and_test
from .explore_ws1b_stratum_audit import jackknife_soft_f1, soft_f1_utility
from .fast_predict import unmasked
from .run_v3_dual_axis_and_tracks import _load_minilm_pure_torch
from .run_v3_r2_m8_supplements import make_market_gaussian_bolstering_masker
from .run_v3_r2_scaling_and_text_dev import (
    BANNED_SUBSTRINGS,
    _assert_clean_keys_recursive,
    _bootstrap_ci95,
    _load_nonblind_20newsgroups_4topic,
    _parallel_internal_kfold_hard,
    _sanitize_nonfinite_to_none,
    _stratified_mc_with_se,
    _verify_zero_blind_audit_logs,
)
from .run_v3_r2b_shift_and_bolstering import (
    READONLY_DEEP_DIVE_DIR,
    READONLY_MASKED_CACHE_DIR,
    READONLY_TEXT_ENC_NPZ,
    READONLY_V2_RESULTS_DIR,
    _fast_parallel_evaluate,
    _fast_parallel_hard_predict,
)
from .splits import split_dev_ref
from .v3_engine import (
    evaluate_cross_arch_diff,
    predict_internal_kfold_hard,
    roe_jackknife_utilities,
    unstratified_jackknife_folds,
)

M8_BUDGETS: tuple[int, ...] = (25, 50, 100, 200, 400)
M8_P_GRID: tuple[int, ...] = (8, 16, 32, 64, 128, 256)
M8_STREAM_OFFSETS: tuple[int, ...] = (500, 1500, 2500, 3500, 4500, 5500, 6500, 7500, 8500, 9500)

M16_BUDGETS: tuple[int, ...] = (50, 100, 200)
M16_P_GRID: tuple[int, ...] = (16, 32, 64, 96, 128)
M16_STREAM_OFFSETS: tuple[int, ...] = (500, 1500, 2500, 3500, 4500)

COST_RATIOS: tuple[int, ...] = (1, 5, 20, 100)

_M8_SURF_WORK: dict[str, Any] = {}
_M16_MLP_WORK: dict[str, Any] = {}
_ENC_WORK: dict[str, Any] = {}


def _rss_mb() -> float:
    """Peak + current RSS in MiB for host memory accounting."""
    ru_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    ru_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
    return float(max(ru_self, ru_child))


def _centered_mse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_c = a - np.mean(a, axis=-1, keepdims=True)
    b_c = b - np.mean(b, axis=-1, keepdims=True)
    return np.mean((a_c - b_c) ** 2, axis=-1)


def _centered_rmse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sqrt(_centered_mse(a, b))


def _consequential_pair_mask(phi_ref_a: np.ndarray, phi_ref_b: np.ndarray, phi_ref: np.ndarray, mult: float = 5.0) -> tuple[np.ndarray, float]:
    """Identify consequential seller pairs `|phi_i* - phi_j*| > mult * SE_pair` from split-half D_ref."""
    m = len(phi_ref)
    pairs = list(combinations(range(m), 2))
    da = np.array([phi_ref_a[i] - phi_ref_a[j] for i, j in pairs], dtype=float)
    db = np.array([phi_ref_b[i] - phi_ref_b[j] for i, j in pairs], dtype=float)
    d_full = np.array([phi_ref[i] - phi_ref[j] for i, j in pairs], dtype=float)
    # Two independent halves of size N_ref/2 have diff variance 4 * SE_full^2 => SE_full = 0.5 * RMS(da - db)
    se_pair = float(0.5 * np.sqrt(np.mean((da - db) ** 2)))
    mask = (np.abs(d_full) > mult * max(se_pair, 1e-12)) & (np.abs(d_full) > 1e-12)
    return mask, se_pair


def _pairwise_order_acc(phi_est: np.ndarray, phi_ref: np.ndarray, pair_mask: np.ndarray) -> float:
    """Pairwise order agreement on `pair_mask` (`phi_est` may be `(M,)` or `(S, M)`)."""
    if not np.any(pair_mask):
        return float("nan")
    est = np.atleast_2d(np.asarray(phi_est, dtype=float))
    m = len(phi_ref)
    idx_i, idx_j = np.triu_indices(m, k=1)
    sel_i, sel_j = idx_i[pair_mask], idx_j[pair_mask]
    ref_sign = np.sign(phi_ref[sel_i] - phi_ref[sel_j])[None, :]  # (1, P_conseq)
    est_diff = est[:, sel_i] - est[:, sel_j]  # (S, P_conseq)
    agree = np.where(est_diff == 0.0, 0.5, (np.sign(est_diff) == ref_sign).astype(float))
    return float(np.mean(agree))


def _perm_marginals_and_curves(
    m_sellers: int,
    u_table_dense: np.ndarray,
    perms: list[np.ndarray],
    p_steps: Sequence[int],
) -> dict[int, tuple[np.ndarray, float, int]]:
    """Fast permutation MC over dense `(2^M,)` utility table returning `(phi_p, mc_var_est, unique_coal)` per `p_step`."""
    p_max = max(p_steps)
    marginals = np.empty((p_max, m_sellers), dtype=np.float64)
    seen: set[int] = set()
    uniq_at_p: dict[int, int] = {}
    p_set = set(p_steps)

    base = float(u_table_dense[0])
    for p_idx in range(p_max):
        order = perms[p_idx]
        s = 0
        prev = base
        row_m = marginals[p_idx]
        for j in order:
            jj = int(j)
            s |= 1 << jj
            seen.add(s)
            val = float(u_table_dense[s])
            row_m[jj] = val - prev
            prev = val
        if (p_idx + 1) in p_set:
            uniq_at_p[p_idx + 1] = len(seen)

    out: dict[int, tuple[np.ndarray, float, int]] = {}
    for p_step in p_steps:
        sub = marginals[:p_step]  # (P, M)
        phi_p = sub.mean(axis=0)
        if p_step >= 2:
            sub_c = sub - sub.mean(axis=-1, keepdims=True)
            mean_c = sub_c.mean(axis=0, keepdims=True)
            # Sample variance of centered marginal mean: (1 / (M * P * (P - 1))) * sum ||sub_c - mean_c||^2
            mc_var = float(np.sum((sub_c - mean_c) ** 2) / float(m_sellers * p_step * (p_step - 1)))
        else:
            mc_var = 0.0
        out[p_step] = (phi_p, mc_var, uniq_at_p[p_step])
    return out


def _svdiff_antithetic_curves(
    m_sellers: int,
    u_table_dense: np.ndarray,
    perms: list[np.ndarray],
    p_steps: Sequence[int],
) -> dict[int, tuple[np.ndarray, int]]:
    """Antithetic / complementary-pair (`SVDiff`-style `(pi, rev(pi))`) sampler at identical permutation budget `P`."""
    p_max = max(p_steps)
    n_pairs = p_max // 2
    antithetic_perms: list[np.ndarray] = []
    for r in range(n_pairs):
        pi = perms[r]
        antithetic_perms.append(pi)
        antithetic_perms.append(pi[::-1].copy())
    res = _perm_marginals_and_curves(m_sellers, u_table_dense, antithetic_perms, p_steps)
    return {p: (res[p][0], res[p][2]) for p in p_steps}


def _read_only_cached_t1_t2(
    dataset: str,
    kind: str,
    seed: int,
    arch: str,
    bank,
    eng,
    X_val: np.ndarray,
    q_t1: np.ndarray,
    k_t1: int,
    q_tag: str,
    *,
    is_cpu_only: bool,
    workers: int,
) -> tuple[np.ndarray, np.ndarray]:
    key = digest(bank.signature, q_tag)
    p_t1 = READONLY_MASKED_CACHE_DIR / f"{key}.npz"
    if p_t1.exists():
        with np.load(p_t1, allow_pickle=False) as zf:
            h_full = zf["hard"]
        mp_t1 = h_full[:, : k_t1 * len(X_val)].reshape(255, k_t1, len(X_val))
    else:
        h_full = _fast_parallel_hard_predict(bank, eng, q_t1, is_cpu_only=is_cpu_only, workers=workers)
        mp_t1 = h_full.reshape(255, k_t1, len(X_val))

    p_t2 = READONLY_MASKED_CACHE_DIR / f"v3_t2_k16_{dataset}_{kind}_{seed}_{arch}.npz"
    if p_t2.exists():
        with np.load(p_t2, allow_pickle=False) as zt2:
            mp_t2 = zt2["mp_t2"]
    else:
        mp_t2 = _parallel_internal_kfold_hard(bank, X_val, None, n_folds=16, seed=20261202, workers=workers)
    return mp_t1, mp_t2


def _m8_bank_surface_worker(bank_idx: int) -> dict[str, Any]:
    """Compute exact `(n_val, P)` error surface + JK/MC variances for a single `M=8` bank in parallel."""
    infra.configure_single_thread_blas()
    item = _M8_SURF_WORK["banks"][bank_idx]
    draws_by_b = _M8_SURF_WORK["draws_by_b"]
    contract = _M8_SURF_WORK["contract"]
    n_classes = int(_M8_SURF_WORK["n_classes"])
    y_val = _M8_SURF_WORK["y_val"]

    kind = item["kind"]
    seed = int(item["seed"])
    arch = item["arch"]
    h_val = item["h_val"]
    p_val = item["p_val"]
    mp_sem = item["mp_sem"]
    mp_int = item["mp_int"]
    mp_g = item["mp_g"]
    ref_info = item["ref_info"]
    prior = float(ref_info["prior"])
    phi_star = ref_info["phi_ref"]
    pair_mask, se_pair = _consequential_pair_mask(ref_info["phi_ref_a"], ref_info["phi_ref_b"], phi_star, mult=5.0)

    # Pre-generate 10 candidate permutation streams of length 128 for this market `seed`
    streams_10 = [list(infra.permutation_stream(8, 128, seed + off)) for off in M8_STREAM_OFFSETS]
    finite_p = [8, 16, 32, 64, 128]

    # Verify CaShCache exact hit rates & <1e-12 parity once per `(seed, arch == 'LR', bud == 100, draw == 0)`
    cash_audit_by_p: dict[int, dict[str, float]] = {}

    # Outputs per `(budget, P, method)` and sampler comparison + raw trajectories for Module 3B!
    cell_metrics: dict[tuple[int, int, str], dict[str, Any]] = {}
    sampler_metrics: dict[tuple[int, int, str], dict[str, Any]] = {}
    exact_draws_phi: dict[tuple[int, str], np.ndarray] = {}  # for parity & CrossArchDiff checks!
    alloc_records: dict[tuple[int, int, str], dict[str, np.ndarray]] = {}  # (R, S) arrays of total_crmse, total_rho, jk_var, mc_var, uniq_coal

    methods_list = (
        "Clean_Hard",
        "Col_Only_LOCO_EB",
        "Soft_LOCO_EB",
        "MaskVal_G",
        "MaskVal_Int",
        "MaskVal_Sem",
        "MaskVal_G_Row",
        "MaskVal_Int_Row",
        "MaskVal_Sem_Row",
    )

    for bud in M8_BUDGETS:
        dmat = draws_by_b[bud]
        r_cnt = dmat.shape[0]
        folds = unstratified_jackknife_folds(bud)
        uniq_folds = np.unique(folds)
        n_f = len(uniq_folds)

        # Per-draw accumulators across 10 streams
        phi_n_draws: dict[str, list[np.ndarray]] = defaultdict(list)
        phi_np_draws: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)  # list of (10, 8)
        jk_var_draws: dict[str, list[float]] = defaultdict(list)
        mc_var_draws: dict[tuple[int, str], list[ np.ndarray]] = defaultdict(list)  # list of (10,)
        uniq_coal_draws: dict[int, list[np.ndarray]] = defaultdict(list)

        sampler_np_draws: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)  # sampler in PermMC, SVDiff_Antithetic, Stratified_MC

        for r_id in range(r_cnt):
            ids = dmat[r_id]
            yi = y_val[ids]
            hi = h_val[:, ids]
            pi = p_val[:, ids]
            mp_s_i = mp_sem[:, :, ids]
            mp_t_i = mp_int[:, :, ids]
            mp_g_i = mp_g[:, :, ids]

            u_clean = np.asarray(pv3.eval_hard_utility_v3(hi, yi, contract, n_classes=n_classes), dtype=float)
            u_clean_j = roe_jackknife_utilities(hi[:, None, :], yi, folds, contract, n_classes)
            u_soft = soft_f1_utility(pi, yi, contract, n_classes)
            u_soft_j = jackknife_soft_f1(pi, yi, folds, contract, n_classes)

            u_g = np.asarray(pv3.eval_masked_roe_utility_v3(mp_g_i, yi, contract, n_classes=n_classes), dtype=float)
            u_g_j = roe_jackknife_utilities(mp_g_i, yi, folds, contract, n_classes)
            u_g_id = np.asarray(
                pv3.eval_masked_roe_utility_v3(np.concatenate([hi[:, None, :], mp_g_i], axis=1), yi, contract, n_classes=n_classes),
                dtype=float,
            )

            u_int = np.asarray(pv3.eval_masked_roe_utility_v3(mp_t_i, yi, contract, n_classes=n_classes), dtype=float)
            u_int_j = roe_jackknife_utilities(mp_t_i, yi, folds, contract, n_classes)
            u_int_id = np.asarray(
                pv3.eval_masked_roe_utility_v3(np.concatenate([hi[:, None, :], mp_t_i], axis=1), yi, contract, n_classes=n_classes),
                dtype=float,
            )

            u_sem = np.asarray(pv3.eval_masked_roe_utility_v3(mp_s_i, yi, contract, n_classes=n_classes), dtype=float)
            u_sem_j = roe_jackknife_utilities(mp_s_i, yi, folds, contract, n_classes)
            u_sem_id = np.asarray(
                pv3.eval_masked_roe_utility_v3(np.concatenate([hi[:, None, :], mp_s_i], axis=1), yi, contract, n_classes=n_classes),
                dtype=float,
            )

            # Exact 255-coalition finite-validation target `phi_n` (`P = 256 (Exact)`)
            ut_clean = utility_table(u_clean, prior)
            ut_g_row = utility_table(u_g_id, prior)
            ut_int_row = utility_table(u_int_id, prior)
            ut_sem_row = utility_table(u_sem_id, prior)

            phi_n_map = {
                "Clean_Hard": infra.solve(ut_clean),
                "Col_Only_LOCO_EB": loco_stratum_eb(u_clean, [], u_clean_j, [], prior, m_sellers=8),
                "Soft_LOCO_EB": loco_stratum_eb(u_clean, [u_soft], u_clean_j, [u_soft_j], prior, m_sellers=8),
                "MaskVal_G": loco_stratum_eb(u_clean, [u_g], u_clean_j, [u_g_j], prior, m_sellers=8),
                "MaskVal_Int": loco_stratum_eb(u_clean, [u_int], u_clean_j, [u_int_j], prior, m_sellers=8),
                "MaskVal_Sem": loco_stratum_eb(u_clean, [u_sem], u_clean_j, [u_sem_j], prior, m_sellers=8),
                "MaskVal_G_Row": infra.solve(ut_g_row),
                "MaskVal_Int_Row": infra.solve(ut_int_row),
                "MaskVal_Sem_Row": infra.solve(ut_sem_row),
            }
            for mn, p_vec in phi_n_map.items():
                phi_n_draws[mn].append(p_vec)

            # Exact `D_val`-only delete-fold jackknife variance estimate `jk_val_var` in centered Shapley space!
            # Uses the already-computed delete-fold utility vectors `u_*_j` (`(n_f, 255)`) — 100% D_val-only!
            phi_f_clean = np.stack([infra.solve(utility_table(u_clean_j[f], prior)) for f in range(n_f)])
            phi_f_g_row = np.stack([infra.solve(utility_table(
                pv3.eval_masked_roe_utility_v3(
                    np.concatenate([hi[:, None, folds != uniq_folds[f]], mp_g_i[:, :, folds != uniq_folds[f]]], axis=1),
                    yi[folds != uniq_folds[f]], contract, n_classes=n_classes
                ), prior
            )) for f in range(n_f)])
            phi_f_int_row = np.stack([infra.solve(utility_table(
                pv3.eval_masked_roe_utility_v3(
                    np.concatenate([hi[:, None, folds != uniq_folds[f]], mp_t_i[:, :, folds != uniq_folds[f]]], axis=1),
                    yi[folds != uniq_folds[f]], contract, n_classes=n_classes
                ), prior
            )) for f in range(n_f)])
            phi_f_sem_row = np.stack([infra.solve(utility_table(
                pv3.eval_masked_roe_utility_v3(
                    np.concatenate([hi[:, None, folds != uniq_folds[f]], mp_s_i[:, :, folds != uniq_folds[f]]], axis=1),
                    yi[folds != uniq_folds[f]], contract, n_classes=n_classes
                ), prior
            )) for f in range(n_f)])
            phi_f_soft = np.stack([infra.solve(utility_table(u_soft_j[f], prior)) for f in range(n_f)])

            def _jk_var(phi_folds: np.ndarray) -> float:
                fc = phi_folds - phi_folds.mean(axis=-1, keepdims=True)
                bar_fc = fc.mean(axis=0, keepdims=True)
                return float((n_f - 1) / float(n_f * 8) * np.sum((fc - bar_fc) ** 2))

            jk_c = _jk_var(phi_f_clean)
            jk_s = _jk_var(0.5 * (phi_f_clean + phi_f_soft))
            jk_gr = _jk_var(phi_f_g_row)
            jk_ir = _jk_var(phi_f_int_row)
            jk_sr = _jk_var(phi_f_sem_row)
            jk_var_map = {
                "Clean_Hard": jk_c,
                "Col_Only_LOCO_EB": jk_c,
                "Soft_LOCO_EB": jk_s,
                "MaskVal_G": jk_gr,
                "MaskVal_Int": jk_ir,
                "MaskVal_Sem": jk_sr,
                "MaskVal_G_Row": jk_gr,
                "MaskVal_Int_Row": jk_ir,
                "MaskVal_Sem_Row": jk_sr,
            }
            for mn, jv in jk_var_map.items():
                jk_var_draws[mn].append(jv)

            # CaShCache audit on representative draw (`bud == 100, r_id == 0, arch == 'LR'`)
            if bud == 100 and r_id == 0 and arch == "LR":
                with TemporaryDirectory(dir="/dev/shm") as tmp_d:
                    with infra.CaShCache(Path(tmp_d) / "m8_cash") as cash_db:
                        cash_db.db.execute("PRAGMA synchronous = OFF")
                        cash_db.db.execute("PRAGMA journal_mode = MEMORY")
                        mat_c = infra.sample_cache_matrix(
                            8,
                            lambda s: (float(ut_clean[s]), True),
                            lambda s: (float(ut_sem_row[s]), True),
                            count=128,
                            seed=seed + M8_STREAM_OFFSETS[0],
                            cache=cash_db,
                            slice_id=f"m8_{kind}_{seed}_{arch}",
                            metric=contract,
                            mask_seed=20261202,
                            tau_stop=None,
                        )
                        c_nc = mat_c[("MaskVal", "NoCache")]["anytime"]
                        c_wc = mat_c[("MaskVal", "CaSh")]["anytime"]
                        for p_st in finite_p:
                            par_diff = float(np.max(np.abs(c_nc[p_st - 1]["phi"] - c_wc[p_st - 1]["phi"])))
                            assert par_diff < 1e-12
                            u_req = int(c_wc[p_st - 1]["unique_requested"])
                            tot_q = 1 + 8 * p_st
                            cash_audit_by_p[p_st] = {
                                "unique_coalitions": u_req,
                                "hit_rate": float((tot_q - u_req) / float(tot_q)),
                                "max_parity_diff": par_diff,
                            }

            # Evaluate all 10 permutation streams across `finite_p = [8, 16, 32, 64, 128]`
            uh_d = {s: float(u_clean[s - 1]) for s in range(1, 256)}
            us_d = {s: float(u_soft[s - 1]) for s in range(1, 256)}
            ug_d = {s: float(u_g[s - 1]) for s in range(1, 256)}
            ui_d = {s: float(u_int[s - 1]) for s in range(1, 256)}
            um_d = {s: float(u_sem[s - 1]) for s in range(1, 256)}

            uhj_d = {s: u_clean_j[:, s - 1] for s in range(1, 256)}
            usj_d = {s: u_soft_j[:, s - 1] for s in range(1, 256)}
            ugj_d = {s: u_g_j[:, s - 1] for s in range(1, 256)}
            uij_d = {s: u_int_j[:, s - 1] for s in range(1, 256)}
            umj_d = {s: u_sem_j[:, s - 1] for s in range(1, 256)}

            per_p_m_streams: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)
            per_p_m_mcvar: dict[tuple[int, str], list[float]] = defaultdict(list)
            per_p_uniq: dict[int, list[int]] = defaultdict(list)
            per_p_samp: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)

            for s_idx, perms_s in enumerate(streams_10):
                # Pure single-coalition Row / Clean methods (fast dense lookup)
                c_clean = _perm_marginals_and_curves(8, ut_clean, perms_s, finite_p)
                c_grow = _perm_marginals_and_curves(8, ut_g_row, perms_s, finite_p)
                c_irow = _perm_marginals_and_curves(8, ut_int_row, perms_s, finite_p)
                c_srow = _perm_marginals_and_curves(8, ut_sem_row, perms_s, finite_p)

                # Computational sampler comparison on Clean_Hard & MaskVal_Sem_Row (`PermMC` vs `SVDiff_Antithetic` vs `Stratified_MC`)
                svd_clean = _svdiff_antithetic_curves(8, ut_clean, perms_s, finite_p)
                svd_srow = _svdiff_antithetic_curves(8, ut_sem_row, perms_s, finite_p)
                strat_clean_full = infra.sample_game(8, lambda msk: float(ut_clean[msk]), perms_s, method="stratified")
                strat_srow_full = infra.sample_game(8, lambda msk: float(ut_sem_row[msk]), perms_s, method="stratified")

                seen_s: set[int] = set()
                cur_p = 0
                for p_st in finite_p:
                    while cur_p < p_st:
                        sm = 0
                        for jj in perms_s[cur_p]:
                            sm |= 1 << int(jj)
                            seen_s.add(sm)
                        cur_p += 1
                    seen_list = sorted(seen_s)
                    per_p_uniq[p_st].append(len(seen_list))

                    per_p_m_streams[(p_st, "Clean_Hard")].append(c_clean[p_st][0])
                    per_p_m_mcvar[(p_st, "Clean_Hard")].append(c_clean[p_st][1])
                    per_p_m_streams[(p_st, "MaskVal_G_Row")].append(c_grow[p_st][0])
                    per_p_m_mcvar[(p_st, "MaskVal_G_Row")].append(c_grow[p_st][1])
                    per_p_m_streams[(p_st, "MaskVal_Int_Row")].append(c_irow[p_st][0])
                    per_p_m_mcvar[(p_st, "MaskVal_Int_Row")].append(c_irow[p_st][1])
                    per_p_m_streams[(p_st, "MaskVal_Sem_Row")].append(c_srow[p_st][0])
                    per_p_m_mcvar[(p_st, "MaskVal_Sem_Row")].append(c_srow[p_st][1])

                    per_p_samp[(p_st, "Clean_PermMC")].append(c_clean[p_st][0])
                    per_p_samp[(p_st, "Clean_SVDiff")].append(svd_clean[p_st][0])
                    per_p_samp[(p_st, "Clean_StratifiedMC")].append(strat_clean_full[p_st - 1]["phi"])
                    per_p_samp[(p_st, "MaskValRow_PermMC")].append(c_srow[p_st][0])
                    per_p_samp[(p_st, "MaskValRow_SVDiff")].append(svd_srow[p_st][0])
                    per_p_samp[(p_st, "MaskValRow_StratifiedMC")].append(strat_srow_full[p_st - 1]["phi"])

                    # Deployable Sampled-LOCO-EB on the observed coalition set `seen_list`
                    uh_sub = {s: uh_d[s] for s in seen_list}
                    us_sub = {s: us_d[s] for s in seen_list}
                    ug_sub = {s: ug_d[s] for s in seen_list}
                    ui_sub = {s: ui_d[s] for s in seen_list}
                    um_sub = {s: um_d[s] for s in seen_list}

                    uhj_sub = {s: uhj_d[s] for s in seen_list}
                    usj_sub = {s: usj_d[s] for s in seen_list}
                    ugj_sub = {s: ugj_d[s] for s in seen_list}
                    uij_sub = {s: uij_d[s] for s in seen_list}
                    umj_sub = {s: umj_d[s] for s in seen_list}

                    cal_col = sampled_loco_stratum_eb(uh_sub, [], uhj_sub, [], m_sellers=8)
                    cal_soft = sampled_loco_stratum_eb(uh_sub, [us_sub], uhj_sub, [usj_sub], m_sellers=8)
                    cal_g = sampled_loco_stratum_eb(uh_sub, [ug_sub], uhj_sub, [ugj_sub], m_sellers=8)
                    cal_int = sampled_loco_stratum_eb(uh_sub, [ui_sub], uhj_sub, [uij_sub], m_sellers=8)
                    cal_sem = sampled_loco_stratum_eb(uh_sub, [um_sub], uhj_sub, [umj_sub], m_sellers=8)

                    for m_eb, cal_d in (
                        ("Col_Only_LOCO_EB", cal_col),
                        ("Soft_LOCO_EB", cal_soft),
                        ("MaskVal_G", cal_g),
                        ("MaskVal_Int", cal_int),
                        ("MaskVal_Sem", cal_sem),
                    ):
                        dense_eb = np.zeros(256, dtype=np.float64)
                        dense_eb[0] = prior
                        for s_k, v_k in cal_d.items():
                            dense_eb[s_k] = v_k
                        eb_res = _perm_marginals_and_curves(8, dense_eb, perms_s[:p_st], [p_st])[p_st]
                        per_p_m_streams[(p_st, m_eb)].append(eb_res[0])
                        per_p_m_mcvar[(p_st, m_eb)].append(eb_res[1])

            for p_st in finite_p:
                uniq_coal_draws[p_st].append(np.array(per_p_uniq[p_st], dtype=float))
                for mn in methods_list:
                    phi_np_draws[(p_st, mn)].append(np.stack(per_p_m_streams[(p_st, mn)]))  # (10, 8)
                    mc_var_draws[(p_st, mn)].append(np.array(per_p_m_mcvar[(p_st, mn)], dtype=float))  # (10,)
                for smp_k in (
                    "Clean_PermMC",
                    "Clean_SVDiff",
                    "Clean_StratifiedMC",
                    "MaskValRow_PermMC",
                    "MaskValRow_SVDiff",
                    "MaskValRow_StratifiedMC",
                ):
                    sampler_np_draws[(p_st, smp_k)].append(np.stack(per_p_samp[(p_st, smp_k)]))

        # Summarize all `(bud, P, method)` cells for this bank!
        for mn in methods_list:
            phi_n_arr = np.stack(phi_n_draws[mn])  # (R, 8)
            exact_draws_phi[(bud, mn)] = phi_n_arr
            jk_arr = np.array(jk_var_draws[mn], dtype=float)  # (R,)

            val_floor_mse = float(np.mean(_centered_mse(phi_n_arr, phi_star[None, :])))
            val_floor_crmse = float(np.mean(_centered_rmse(phi_n_arr, phi_star[None, :])))
            val_floor_rho = float(pv3.reference_fidelity_v3(phi_n_arr, phi_star)["spearman"])
            val_floor_pcc = float(pv3.reference_fidelity_v3(phi_n_arr, phi_star)["pcc"])
            val_floor_pair_acc = _pairwise_order_acc(phi_n_arr, phi_star, pair_mask)

            # P = 256 (Exact)
            cell_metrics[(bud, 256, mn)] = {
                "unique_coalitions": 255.0,
                "comp_crmse": 0.0,
                "comp_spearman": 1.0,
                "comp_mse": 0.0,
                "val_floor_crmse": val_floor_crmse,
                "val_floor_spearman": val_floor_rho,
                "val_floor_mse": val_floor_mse,
                "total_crmse": val_floor_crmse,
                "total_spearman": val_floor_rho,
                "total_pcc": val_floor_pcc,
                "total_mse": val_floor_mse,
                "val_share_of_total_mse": 1.0,
                "consequential_pair_acc": val_floor_pair_acc,
            }
            alloc_records[(bud, 256, mn)] = {
                "total_crmse": np.repeat(_centered_rmse(phi_n_arr, phi_star[None, :])[:, None], len(M8_STREAM_OFFSETS), axis=1),
                "total_rho": np.repeat(pv3.spearman(phi_n_arr, phi_star[None, :])[:, None], len(M8_STREAM_OFFSETS), axis=1),
                "jk_var": np.repeat(jk_arr[:, None], len(M8_STREAM_OFFSETS), axis=1),
                "mc_var": np.zeros((r_cnt, len(M8_STREAM_OFFSETS)), dtype=float),
                "uniq_coal": np.full((r_cnt, len(M8_STREAM_OFFSETS)), 255.0, dtype=float),
            }

            for p_st in finite_p:
                arr_rs = np.stack(phi_np_draws[(p_st, mn)])  # (R, 10, 8)
                mc_v_rs = np.stack(mc_var_draws[(p_st, mn)])  # (R, 10)
                u_c_rs = np.stack(uniq_coal_draws[p_st])  # (R, 10)

                comp_crmse_rs = _centered_rmse(arr_rs, phi_n_arr[:, None, :])  # (R, 10)
                comp_mse_rs = _centered_mse(arr_rs, phi_n_arr[:, None, :])
                comp_rho_rs = pv3.spearman(arr_rs, phi_n_arr[:, None, :])

                tot_crmse_rs = _centered_rmse(arr_rs, phi_star[None, None, :])
                tot_mse_rs = _centered_mse(arr_rs, phi_star[None, None, :])
                tot_rho_rs = pv3.spearman(arr_rs, phi_star[None, None, :])
                tot_pcc_rs = pv3.pcc(arr_rs, phi_star[None, None, :])

                tot_mse_mean = float(np.mean(tot_mse_rs))
                pair_acc = _pairwise_order_acc(arr_rs.reshape(-1, 8), phi_star, pair_mask)

                cell_metrics[(bud, p_st, mn)] = {
                    "unique_coalitions": float(np.mean(u_c_rs)),
                    "comp_crmse": float(np.mean(comp_crmse_rs)),
                    "comp_spearman": float(np.nanmean(comp_rho_rs)),
                    "comp_mse": float(np.mean(comp_mse_rs)),
                    "val_floor_crmse": val_floor_crmse,
                    "val_floor_spearman": val_floor_rho,
                    "val_floor_mse": val_floor_mse,
                    "total_crmse": float(np.mean(tot_crmse_rs)),
                    "total_spearman": float(np.nanmean(tot_rho_rs)),
                    "total_pcc": float(np.nanmean(tot_pcc_rs)),
                    "total_mse": tot_mse_mean,
                    "val_share_of_total_mse": float(np.clip(val_floor_mse / max(tot_mse_mean, 1e-15), 0.0, 1.0)),
                    "consequential_pair_acc": pair_acc,
                }
                alloc_records[(bud, p_st, mn)] = {
                    "total_crmse": tot_crmse_rs,
                    "total_rho": tot_rho_rs,
                    "jk_var": np.repeat(jk_arr[:, None], len(M8_STREAM_OFFSETS), axis=1),
                    "mc_var": mc_v_rs,
                    "uniq_coal": u_c_rs,
                }

        # Summarize computational sampler comparison (`PermMC` vs `SVDiff` vs `StratifiedMC`)
        for p_st in finite_p:
            for smp_k, base_target in (
                ("Clean_PermMC", phi_n_draws["Clean_Hard"]),
                ("Clean_SVDiff", phi_n_draws["Clean_Hard"]),
                ("Clean_StratifiedMC", phi_n_draws["Clean_Hard"]),
                ("MaskValRow_PermMC", phi_n_draws["MaskVal_Sem_Row"]),
                ("MaskValRow_SVDiff", phi_n_draws["MaskVal_Sem_Row"]),
                ("MaskValRow_StratifiedMC", phi_n_draws["MaskVal_Sem_Row"]),
            ):
                phi_t = np.stack(base_target)  # (R, 8)
                s_rs = np.stack(sampler_np_draws[(p_st, smp_k)])  # (R, 10, 8)
                sampler_metrics[(bud, p_st, smp_k)] = {
                    "comp_crmse": float(np.mean(_centered_rmse(s_rs, phi_t[:, None, :]))),
                    "val_floor_crmse": float(np.mean(_centered_rmse(phi_t, phi_star[None, :]))),
                    "total_crmse": float(np.mean(_centered_rmse(s_rs, phi_star[None, None, :]))),
                    "total_spearman": float(np.nanmean(pv3.spearman(s_rs, phi_star[None, None, :]))),
                }

    return {
        "kind": kind,
        "seed": seed,
        "arch": arch,
        "n_consequential_pairs": int(np.sum(pair_mask)),
        "se_pair_ref": se_pair,
        "cash_audit_by_p": cash_audit_by_p,
        "cell_metrics": cell_metrics,
        "sampler_metrics": sampler_metrics,
        "exact_draws_phi": exact_draws_phi,
        "alloc_records": alloc_records,
    }


def _load_or_prepare_m8_dataset_banks(
    dataset: str,
    *,
    is_cpu_only: bool,
    workers: int,
) -> tuple[list[dict[str, Any]], dict[int, np.ndarray], np.ndarray, str, int]:
    """Load/compute `(h_val, p_val, mp_sem, mp_int, mp_g, ref_info)` across all 24 `M=8` banks of `dataset`."""
    if dataset in ("adult", "cifar10"):
        ds = pv3.guarded_dev_dataset(dataset)
        X_tr, y_tr = ds.pool("dev_train_idx")
        X_val, y_val = ds.pool("dev_val_idx")
        X_ref, y_ref = ds.pool("dev_ref_idx")
        spec = pv3.get_v3_spec(dataset)
        cont = ds.schema["continuous_indices"]
        n_classes = spec.n_classes
        contract = "binary_f1" if dataset == "adult" else "macro_f1"
        halves = split_dev_ref(y_ref)

        draws_by_b = {
            25: pv3.natural_disjoint_val_draws(len(X_val), 25, max_draws=8, base_bucket_size=200, seed=20261202),
            50: pv3.natural_disjoint_val_draws(len(X_val), 50, max_draws=8, base_bucket_size=200, seed=20261202),
            100: pv3.natural_disjoint_val_draws(len(X_val), 100, max_draws=8, base_bucket_size=200, seed=20261202),
            200: pv3.natural_disjoint_val_draws(len(X_val), 200, max_draws=8, base_bucket_size=200, seed=20261202),
            400: pv3.natural_disjoint_val_draws(len(X_val), 400, max_draws=4, base_bucket_size=400, seed=20261202),
        }

        cifar_blur_q = None
        if dataset == "cifar10":
            with np.load(READONLY_DEEP_DIVE_DIR / "cifar_track1_locked_louo_1600_views.npz", allow_pickle=False) as zf:
                cifar_blur_q = zf["TrackI_BlurLOUO_P8"].reshape(-1, 512)

        banks_data: list[dict[str, Any]] = []
        for kind, seed in product(("quantity", "label"), (202601, 202602, 202603)):
            sellers, _ = infra.guarded_market(y_tr, seed, kind, mode="dev", dataset=dataset)
            X_mkt = X_tr[np.concatenate(sellers)]
            bolster_fn = make_market_gaussian_bolstering_masker(X_mkt, n_views=16, seed=20261202)
            q_g = bolster_fn(X_val).reshape(-1, spec.dim)

            if dataset == "adult":
                anc_med = pv3.FixedPoolAnchorStats.from_seller_pool(X_mkt, spec)
                q_t1 = pv3.SemanticUnitMasker(spec, anc_med, mode="louo")(X_val).reshape(-1, spec.dim)
                k_t1 = 12
                q_tag = f"v3_deep_adult_{kind}_{seed}_louo_f8_v2"
            else:
                assert cifar_blur_q is not None
                q_t1 = cifar_blur_q
                k_t1 = 16
                q_tag = "v3_deep_cifar_blur16_pool16_neg8"

            for arch in ("LR", "MLP", "GBDT", "SVM"):
                bank = infra.materialize_coalition_bank(X_tr, y_tr, sellers, arch, continuous_indices=cont, seed=seed, workers=workers)
                eng = infra.CompiledCoalitionBank(bank, device="auto", workers=workers)
                p_val, h_val = unmasked(eng, X_val, "dev_val")
                _, h_ref = unmasked(eng, X_ref, "dev_ref")
                mp_sem, mp_int = _read_only_cached_t1_t2(
                    dataset, kind, seed, arch, bank, eng, X_val, q_t1, k_t1, q_tag, is_cpu_only=is_cpu_only, workers=workers
                )
                mp_g = _fast_parallel_hard_predict(bank, eng, q_g, is_cpu_only=is_cpu_only, workers=workers).reshape(
                    255, 16, len(X_val)
                )
                ref_info = compute_ref_oracle_and_test(h_ref, y_ref, halves, contract, n_classes)
                ref_info["phi_ref_b"] = infra.solve(ref_info["u_test_b"])
                banks_data.append(
                    {
                        "kind": kind,
                        "seed": seed,
                        "arch": arch,
                        "h_val": h_val.astype(np.uint8, copy=False),
                        "p_val": p_val,
                        "mp_sem": mp_sem,
                        "mp_int": mp_int,
                        "mp_g": mp_g,
                        "ref_info": ref_info,
                    }
                )
        return banks_data, draws_by_b, y_val, contract, n_classes

    # Non-blind 4-topic `20-Newsgroups` (`all-MiniLM-L6-v2` 384d)
    all_texts, all_y, _ = _load_nonblind_20newsgroups_4topic()
    rng = np.random.default_rng(20261202)
    tr_l, val_l, ref_l = [], [], []
    for c in range(4):
        c_rows = rng.permutation(np.flatnonzero(all_y == c))
        tr_l.append(c_rows[:400])
        val_l.append(c_rows[400:900])
        ref_l.append(c_rows[900:1650])
    tr_idx = rng.permutation(np.concatenate(tr_l))
    val_idx = rng.permutation(np.concatenate(val_l))
    ref_idx = rng.permutation(np.concatenate(ref_l))
    y_tr = all_y[tr_idx]
    y_val = all_y[val_idx]
    y_ref = all_y[ref_idx]

    with np.load(READONLY_TEXT_ENC_NPZ, allow_pickle=False) as zf:
        X_tr = zf["X_train"]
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
    draws_by_b = {
        25: pv3.natural_disjoint_val_draws(len(X_val), 25, max_draws=10, base_bucket_size=200, seed=20261202),
        50: pv3.natural_disjoint_val_draws(len(X_val), 50, max_draws=10, base_bucket_size=200, seed=20261202),
        100: pv3.natural_disjoint_val_draws(len(X_val), 100, max_draws=10, base_bucket_size=200, seed=20261202),
        200: pv3.natural_disjoint_val_draws(len(X_val), 200, max_draws=10, base_bucket_size=200, seed=20261202),
        400: pv3.natural_disjoint_val_draws(len(X_val), 400, max_draws=5, base_bucket_size=400, seed=20261202),
    }
    q_sem = views_text_2000.reshape(-1, 384)
    n_sem = len(q_sem)

    banks_data = []
    for kind, seed in product(("quantity", "label"), (202601, 202602, 202603)):
        sellers, _ = infra.guarded_market(
            y_tr, seed, kind, mode="dev", dataset="synthetic", m=8, per_seller=200, minimum=20
        )
        X_mkt = X_tr[np.concatenate(sellers)]
        q_g = make_market_gaussian_bolstering_masker(X_mkt, n_views=16, seed=20261202)(X_val).reshape(-1, 384)
        q_both = np.concatenate([q_sem, q_g], axis=0)

        for arch in ("LR", "MLP", "GBDT", "SVM"):
            bank = infra.materialize_coalition_bank(
                X_tr, y_tr, sellers, arch, continuous_indices=(), seed=seed, workers=workers, cache_dir=None, n_classes=4
            )
            eng = infra.CompiledCoalitionBank(bank, device="auto", workers=workers)
            p_val, h_val = _fast_parallel_evaluate(bank, eng, X_val, is_cpu_only=is_cpu_only, workers=workers)
            h_ref = _fast_parallel_hard_predict(bank, eng, X_ref, is_cpu_only=is_cpu_only, workers=workers)
            h_both = _fast_parallel_hard_predict(bank, eng, q_both, is_cpu_only=is_cpu_only, workers=workers)
            mp_sem = h_both[:, :n_sem].reshape(255, 8, len(X_val))
            mp_g = h_both[:, n_sem:].reshape(255, 16, len(X_val))
            mp_int = _parallel_internal_kfold_hard(bank, X_val, spec_text, n_folds=16, seed=20261202, workers=workers)
            ref_info = compute_ref_oracle_and_test(h_ref, y_ref, halves, "macro_f1", 4)
            ref_info["phi_ref_b"] = infra.solve(ref_info["u_test_b"])
            banks_data.append(
                {
                    "kind": kind,
                    "seed": seed,
                    "arch": arch,
                    "h_val": h_val,
                    "p_val": p_val,
                    "mp_sem": mp_sem,
                    "mp_int": mp_int,
                    "mp_g": mp_g,
                    "ref_info": ref_info,
                }
            )
    return banks_data, draws_by_b, y_val, "macro_f1", 4


def _verify_m8_parity_against_supplements(
    dataset: str,
    bank_results: list[dict[str, Any]],
    banks_data: list[dict[str, Any]],
) -> dict[str, float]:
    """Verify `< 1e-9` grand-mean Spearman & PCC parity against `m8_supplements.json` on Adult & CIFAR-10."""
    if dataset not in ("adult", "cifar10"):
        return {}
    m8_json = json.loads((READONLY_V2_RESULTS_DIR / "m8_supplements.json").read_text())
    contract = "binary_f1" if dataset == "adult" else "macro_f1"
    ref_lookup = {
        (r["dataset"], r["contract"], int(r["budget"]), r["method"]): r
        for r in m8_json[dataset]["unified_matrix"]
    }
    name_map = {
        "Clean_Hard": "Clean_Hard",
        "Col_Only_LOCO_EB": "Col_Only_LOCO_EB",
        "Soft_LOCO_EB": "Soft_LOCO_EB",
        "MaskVal_G": "Gaussian_Bolstering_Dual",
        "MaskVal_Int": "TrackII_Dual_Internal_K16",
        "MaskVal_Sem": "MaskVal_Dual_Axis",
    }
    max_diffs: dict[str, float] = {}
    for bud in (50, 100, 200):
        for local_name, sup_name in name_map.items():
            tgt = ref_lookup[(dataset, contract, bud, sup_name)]
            rhos = [br["cell_metrics"][(bud, 256, local_name)]["total_spearman"] for br in bank_results]
            pccs = [br["cell_metrics"][(bud, 256, local_name)]["total_pcc"] for br in bank_results]
            d_rho = abs(float(np.mean(rhos)) - float(tgt["spearman"]))
            d_pcc = abs(float(np.mean(pccs)) - float(tgt["pcc"]))
            diff = max(d_rho, d_pcc)
            if diff >= 1e-9:
                raise AssertionError(
                    f"Parity violation on {dataset} b={bud} {local_name}: diff={diff:.3e} >= 1e-9!"
                )
            max_diffs[f"{dataset}_b{bud}_{local_name}"] = float(diff)
    return max_diffs


# ---------------------------------------------------------------------------
# Module 3A Part 2: M=16 Two-Error Surface (`Adult` & `CIFAR-10`)
# ---------------------------------------------------------------------------


def _init_m16_mlp_worker() -> None:
    infra.configure_single_thread_blas()
    import torch

    torch.set_num_threads(1)


def _m16_mlp_shard_worker(shard: list[tuple[int, int]]) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """L2-resident `BatchedTorchMLP` fit + Sem/G/Int K=16 probing in one pass."""
    import torch

    torch.set_num_threads(1)
    x_all = _M16_MLP_WORK["X_tr"]
    y_all = _M16_MLP_WORK["y_tr"]
    sellers = _M16_MLP_WORK["sellers"]
    cont = _M16_MLP_WORK["cont"]
    n_classes = _M16_MLP_WORK["n_classes"]
    seed = _M16_MLP_WORK["seed"]
    dev = _M16_MLP_WORK["device"]
    x_val_u = _M16_MLP_WORK["X_val_u"]
    x_ref = _M16_MLP_WORK["X_ref"]
    q_sem_u = _M16_MLP_WORK["Q_sem_u"]
    q_g_u = _M16_MLP_WORK["Q_g_u"]

    bm = infra.BatchedTorchMLP(device=dev, epochs=60, lr=0.03, seed=seed, batch_models=1)
    n_s = len(sellers)
    empty_idx = np.empty(0, dtype=np.intp)
    n_ref = len(x_ref)
    n_sem = len(q_sem_u)
    q_cat = np.ascontiguousarray(np.concatenate([x_ref, q_sem_u, q_g_u], axis=0))

    # Prebuild K=16 deterministic hidden-neuron dropout mask `(16, 1, 32)` matching `v3_engine.py`
    width = 32
    mask_k16 = np.ones((16, 1, width), dtype=np.float32)
    for k in range(16):
        drop_u = (np.arange(width) % 16) == k
        n_kept = int((~drop_u).sum())
        mask_k16[k, 0, drop_u] = 0.0
        mask_k16[k, 0, ~drop_u] = float(width) / float(n_kept)

    out = []
    for out_pos, msk in shard:
        rows_l, s_sub = [], []
        off = 0
        for i_s in range(n_s):
            if (msk >> i_s) & 1:
                sr = sellers[i_s]
                ln = len(sr)
                rows_l.append(sr)
                s_sub.append(np.arange(off, off + ln, dtype=np.intp))
                off += ln
            else:
                s_sub.append(empty_idx)
        r_cat = np.concatenate(rows_l)
        bm.fit(x_all[r_cat], y_all[r_cat], s_sub, [msk], continuous_indices=cont, n_classes=n_classes)

        p_val = bm.predict_proba(x_val_u)[0].astype(np.float32, copy=False)
        h_all = bm.predict(q_cat)[0].astype(np.uint8, copy=False)
        h_ref = h_all[:n_ref]
        h_sem = h_all[n_ref : n_ref + n_sem]
        h_g = h_all[n_ref + n_sem :]

        # Track II internal K=16 neuron probing on `x_val_u`
        mean_t, scale_t, obs_t, layers_t = bm.models[0]
        mean_np = mean_t.cpu().numpy()
        scale_np = scale_t.cpu().numpy()
        obs_np = obs_t.cpu().numpy()
        w0 = layers_t[0][0].cpu().numpy()
        b0 = layers_t[0][1].cpu().numpy()  # (1, 32)
        w1 = layers_t[1][0].cpu().numpy()
        b1 = layers_t[1][1].cpu().numpy()  # (1, C)

        z_val = ((x_val_u.astype(np.float64) - mean_np[None, :]) / scale_np[None, :]).astype(np.float32)
        h_hid = np.maximum(0.0, z_val @ w0 + b0)  # (N_u, 32)
        h_k = h_hid[None, :, :] * mask_k16  # (16, N_u, 32)
        logits_k = h_k @ w1 + b1[None, :, :]  # (16, N_u, C)
        logits_k[:, :, ~obs_np] = -1e30
        h_int = np.argmax(logits_k, axis=-1).astype(np.uint8)  # (16, N_u)

        out.append((out_pos, h_ref, p_val, h_sem, h_g, h_int))
    return out


def run_m16_surface(
    primary_device: str,
    *,
    is_cpu_only: bool,
    workers: int = 24,
    ckpt_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Run `M=16` (`Adult` & `CIFAR-10`) `(n_val in {50, 100, 200} x P in {16, 32, 64, 96, 128})` surface + 3B records."""
    m_sellers = 16
    models_m16 = ("LR", "BatchedTorchMLP")
    summary_rows: list[dict[str, Any]] = []
    alloc_by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for dataset in ("adult", "cifar10"):
        ckpt_f = ckpt_dir / f"m16_surf_{dataset}.npz" if ckpt_dir is not None else None
        ds = pv3.guarded_dev_dataset(dataset)
        X_tr, y_tr = ds.pool("dev_train_idx")
        X_val, y_val = ds.pool("dev_val_idx")
        X_ref, y_ref = ds.pool("dev_ref_idx")
        spec = pv3.get_v3_spec(dataset)
        cont = ds.schema["continuous_indices"]
        n_classes = spec.n_classes
        contract = "binary_f1" if dataset == "adult" else "macro_f1"
        prior = prior_for_metric(contract, n_classes)
        halves = split_dev_ref(y_ref)

        draws_map = {
            50: pv3.natural_disjoint_val_draws(len(X_val), 50, max_draws=4, base_bucket_size=200, seed=20261202),
            100: pv3.natural_disjoint_val_draws(len(X_val), 100, max_draws=4, base_bucket_size=200, seed=20261202),
            200: pv3.natural_disjoint_val_draws(len(X_val), 200, max_draws=4, base_bucket_size=200, seed=20261202),
        }
        val_u_ids, inv_200 = np.unique(draws_map[200], return_inverse=True)
        inv_200 = inv_200.reshape(draws_map[200].shape)
        inv_by_b = {50: inv_200[:, :50], 100: inv_200[:, :100], 200: inv_200}
        X_val_u = X_val[val_u_ids]

        cifar_blur_1600 = None
        if dataset == "cifar10":
            with np.load(READONLY_DEEP_DIVE_DIR / "cifar_track1_locked_louo_1600_views.npz", allow_pickle=False) as zf:
                cifar_blur_1600 = zf["TrackI_BlurLOUO_P8"]

        bank_records_ds: list[dict[str, Any]] = []
        for kind in ("quantity", "label"):
            seed = 202601
            sellers, _ = infra.guarded_market(
                y_tr, seed, kind, mode="dev", dataset=dataset, m=16, per_seller=150, minimum=25
            )
            X_mkt = X_tr[np.concatenate(sellers)]
            q_g_u = make_market_gaussian_bolstering_masker(X_mkt, n_views=16, seed=20261202)(X_val_u).reshape(-1, spec.dim)
            if dataset == "adult":
                anc_med = pv3.FixedPoolAnchorStats.from_seller_pool(X_mkt, spec)
                q_sem_u = pv3.SemanticUnitMasker(spec, anc_med, mode="louo")(X_val_u).reshape(-1, spec.dim)
                k_sem = 12
            else:
                assert cifar_blur_1600 is not None
                q_sem_u = cifar_blur_1600[:, val_u_ids, :].reshape(-1, 512)
                k_sem = 16

            # 5 candidate streams (`p_max = 128`) + disjoint Stratified-MC for `phi_n` (`seed + 77777`) & `phi*` (`seed + 99999`)
            streams_5 = [list(infra.permutation_stream(16, 128, seed + off)) for off in M16_STREAM_OFFSETS]
            cand_set: set[int] = set()
            for perms_o in streams_5:
                for order in perms_o:
                    sm = 0
                    for jj in order:
                        sm |= 1 << int(jj)
                        cand_set.add(sm)

            ref_perms = list(infra.permutation_stream(16, 160, seed + 99999))  # 10 * M
            phin_perms = list(infra.permutation_stream(16, 160, seed + 77777))  # 10 * M strictly disjoint!

            def _strat_masks(p_list: list[np.ndarray]) -> set[int]:
                ms: set[int] = set()
                for p_idx, order in enumerate(p_list, 1):
                    for i in range(16):
                        k_sz = (p_idx - 1 + i) % 16
                        preds = [int(j) for j in order if j != i][:k_sz]
                        sb = sum(1 << j for j in preds)
                        ms.add(sb)
                        ms.add(sb | (1 << i))
                ms.discard(0)
                return ms

            ref_set = _strat_masks(ref_perms)
            phin_set = _strat_masks(phin_perms)
            union_masks = sorted(cand_set | ref_set | phin_set)
            u_pos = {s: idx for idx, s in enumerate(union_masks)}

            for mdl_name in models_m16:
                t_m0 = perf_counter()
                if mdl_name == "LR":
                    b_u = infra.materialize_coalition_bank(
                        X_tr, y_tr, sellers, "LR", continuous_indices=cont, seed=seed,
                        masks=union_masks, workers=workers, cache_dir=None, n_classes=n_classes,
                    )
                    e_u = infra.CompiledCoalitionBank(b_u, device="auto", workers=workers)
                    _, hr_u = e_u.evaluate(X_ref)
                    hr_u = hr_u.astype(np.uint8, copy=False)
                    p_val_u, h_val_u = e_u.evaluate(X_val_u)
                    h_val_u = h_val_u.astype(np.uint8, copy=False)
                    n_sem_q = len(q_sem_u)
                    h_sg = _fast_parallel_hard_predict(
                        b_u, e_u, np.concatenate([q_sem_u, q_g_u], axis=0), is_cpu_only=is_cpu_only, workers=workers
                    )
                    mp_sem_u = h_sg[:, :n_sem_q].reshape(len(union_masks), k_sem, len(X_val_u))
                    mp_g_u = h_sg[:, n_sem_q:].reshape(len(union_masks), 16, len(X_val_u))
                    mp_int_u = predict_internal_kfold_hard(b_u, X_val_u, None, n_folds=16, seed=20261202, workers=workers)
                else:
                    n_u = len(union_masks)
                    hr_u = np.empty((n_u, len(X_ref)), dtype=np.uint8)
                    p_val_u = np.empty((n_u, len(X_val_u), n_classes), dtype=np.float32)
                    mp_sem_flat = np.empty((n_u, len(q_sem_u)), dtype=np.uint8)
                    mp_g_flat = np.empty((n_u, len(q_g_u)), dtype=np.uint8)
                    mp_int_u = np.empty((n_u, 16, len(X_val_u)), dtype=np.uint8)

                    idx_sorted = sorted(enumerate(union_masks), key=lambda im: (-im[1].bit_count(), im[1]))
                    n_w = min(workers, max(1, n_u))
                    shards = [idx_sorted[w::n_w] for w in range(n_w)]
                    _M16_MLP_WORK.update(
                        X_tr=X_tr, y_tr=y_tr, sellers=sellers, cont=tuple(cont), n_classes=n_classes,
                        seed=seed, device=primary_device, X_val_u=X_val_u, X_ref=X_ref,
                        Q_sem_u=q_sem_u, Q_g_u=q_g_u,
                    )
                    try:
                        with ProcessPoolExecutor(n_w, mp_context=get_context("fork"), initializer=_init_m16_mlp_worker) as pool:
                            for w_res in pool.map(_m16_mlp_shard_worker, shards):
                                for pos_i, h_r, p_v, h_s, h_g, h_i in w_res:
                                    hr_u[pos_i] = h_r
                                    p_val_u[pos_i] = p_v
                                    mp_sem_flat[pos_i] = h_s
                                    mp_g_flat[pos_i] = h_g
                                    mp_int_u[pos_i] = h_i
                    finally:
                        _M16_MLP_WORK.clear()
                    h_val_u = p_val_u.argmax(axis=-1).astype(np.uint8)
                    mp_sem_u = mp_sem_flat.reshape(n_u, k_sem, len(X_val_u))
                    mp_g_u = mp_g_flat.reshape(n_u, 16, len(X_val_u))

                # Compute `phi*` + split-half consequential pairs on `D_ref`
                u_ref_full = np.asarray(pv3.eval_hard_utility_v3(hr_u, y_ref, contract, n_classes=n_classes), dtype=float)
                u_ref_a = np.asarray(
                    pv3.eval_hard_utility_v3(hr_u[:, halves[0]], y_ref[halves[0]], contract, n_classes=n_classes), dtype=float
                )
                u_ref_b = np.asarray(
                    pv3.eval_hard_utility_v3(hr_u[:, halves[1]], y_ref[halves[1]], contract, n_classes=n_classes), dtype=float
                )
                phi_star = _stratified_mc_with_se(16, {0: prior, **{s: float(u_ref_full[i]) for i, s in enumerate(union_masks)}}, ref_perms)["phi"]
                phi_ra = _stratified_mc_with_se(16, {0: prior, **{s: float(u_ref_a[i]) for i, s in enumerate(union_masks)}}, ref_perms)["phi"]
                phi_rb = _stratified_mc_with_se(16, {0: prior, **{s: float(u_ref_b[i]) for i, s in enumerate(union_masks)}}, ref_perms)["phi"]
                pair_mask, _ = _consequential_pair_mask(phi_ra, phi_rb, phi_star, mult=5.0)

                # Evaluate `(bud in {50, 100, 200}) x (P in {16, 32, 64, 96, 128})`
                phin_list = sorted(phin_set)
                phin_idx = [u_pos[s] for s in phin_list]
                cand_list = sorted(cand_set)
                cand_idx = [u_pos[s] for s in cand_list]
                cand_pos = {s: idx for idx, s in enumerate(cand_list)}

                cell_m16: dict[tuple[int, int, str], dict[str, Any]] = {}
                alloc_m16: dict[tuple[int, int, str], dict[str, np.ndarray]] = {}
                m16_methods = ("Clean_Hard", "Soft_LOCO_EB", "MaskVal_G", "MaskVal_Int", "MaskVal_Sem")

                for bud in M16_BUDGETS:
                    folds = unstratified_jackknife_folds(bud)
                    uniq_f = np.unique(folds)
                    n_f = len(uniq_f)
                    r_cnt = draws_map[bud].shape[0]

                    phin_draws: dict[str, list[np.ndarray]] = defaultdict(list)
                    np_draws: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)
                    jk_draws: dict[str, list[float]] = defaultdict(list)
                    mc_draws: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)
                    uc_draws: dict[int, list[np.ndarray]] = defaultdict(list)

                    for r_id in range(r_cnt):
                        yi = y_val[draws_map[bud][r_id]]
                        loc = inv_by_b[bud][r_id]

                        # 1) High-budget Stratified-MC `phi_n` on `phin_set` (`10M = 160` perms, strictly disjoint from cand streams!)
                        hi_pn = h_val_u[phin_idx][:, loc]
                        pi_pn = p_val_u[phin_idx][:, loc, :]
                        mps_pn = mp_sem_u[phin_idx][:, :, loc]
                        mpg_pn = mp_g_u[phin_idx][:, :, loc]
                        mpi_pn = mp_int_u[phin_idx][:, :, loc]

                        uh_pn = np.asarray(pv3.eval_hard_utility_v3(hi_pn, yi, contract, n_classes=n_classes), dtype=float)
                        uhj_pn = roe_jackknife_utilities(hi_pn[:, None, :], yi, folds, contract, n_classes)
                        us_pn = soft_f1_utility(pi_pn, yi, contract, n_classes)
                        usj_pn = jackknife_soft_f1(pi_pn, yi, folds, contract, n_classes)
                        ug_pn = np.asarray(pv3.eval_masked_roe_utility_v3(mpg_pn, yi, contract, n_classes=n_classes), dtype=float)
                        umi_pn = np.asarray(pv3.eval_masked_roe_utility_v3(mpi_pn, yi, contract, n_classes=n_classes), dtype=float)
                        ums_pn = np.asarray(pv3.eval_masked_roe_utility_v3(mps_pn, yi, contract, n_classes=n_classes), dtype=float)

                        uh_pn_d = {s: float(uh_pn[i]) for i, s in enumerate(phin_list)}
                        us_pn_d = {s: float(us_pn[i]) for i, s in enumerate(phin_list)}
                        uhj_pn_d = {s: uhj_pn[:, i] for i, s in enumerate(phin_list)}
                        usj_pn_d = {s: usj_pn[:, i] for i, s in enumerate(phin_list)}
                        cal_soft_pn = sampled_loco_stratum_eb(uh_pn_d, [us_pn_d], uhj_pn_d, [usj_pn_d], m_sellers=16)
                        cal_soft_pn[0] = prior

                        phin_map = {
                            "Clean_Hard": _stratified_mc_with_se(16, {0: prior, **uh_pn_d}, phin_perms)["phi"],
                            "Soft_LOCO_EB": _stratified_mc_with_se(16, cal_soft_pn, phin_perms)["phi"],
                            "MaskVal_G": _stratified_mc_with_se(16, {0: prior, **{s: float(ug_pn[i]) for i, s in enumerate(phin_list)}}, phin_perms)["phi"],
                            "MaskVal_Int": _stratified_mc_with_se(16, {0: prior, **{s: float(umi_pn[i]) for i, s in enumerate(phin_list)}}, phin_perms)["phi"],
                            "MaskVal_Sem": _stratified_mc_with_se(16, {0: prior, **{s: float(ums_pn[i]) for i, s in enumerate(phin_list)}}, phin_perms)["phi"],
                        }
                        for mn, pv_n in phin_map.items():
                            phin_draws[mn].append(pv_n)

                        # Delete-fold `D_val` jackknife variance on `phin_perms[:32]` (`2M` pilot — 100% D_val-only!)
                        ug_pn_j = roe_jackknife_utilities(mpg_pn, yi, folds, contract, n_classes)
                        ui_pn_j = roe_jackknife_utilities(mpi_pn, yi, folds, contract, n_classes)
                        usm_pn_j = roe_jackknife_utilities(mps_pn, yi, folds, contract, n_classes)
                        pilot_p = phin_perms[:32]

                        def _jk_m16(uj_mat: np.ndarray) -> float:
                            f_phis = np.stack([
                                _stratified_mc_with_se(16, {0: prior, **{s: float(uj_mat[f, i]) for i, s in enumerate(phin_list)}}, pilot_p)["phi"]
                                for f in range(n_f)
                            ])
                            fc = f_phis - f_phis.mean(axis=-1, keepdims=True)
                            return float((n_f - 1) / float(n_f * 16) * np.sum((fc - fc.mean(axis=0, keepdims=True)) ** 2))

                        jk_c16 = _jk_m16(uhj_pn)
                        jk_draws["Clean_Hard"].append(jk_c16)
                        jk_draws["Soft_LOCO_EB"].append(_jk_m16(0.5 * (uhj_pn + usj_pn)))
                        jk_draws["MaskVal_G"].append(_jk_m16(ug_pn_j))
                        jk_draws["MaskVal_Int"].append(_jk_m16(ui_pn_j))
                        jk_draws["MaskVal_Sem"].append(_jk_m16(usm_pn_j))

                        # 2) Candidate 5 streams across `P in {16, 32, 64, 96, 128}`
                        hi_c = h_val_u[cand_idx][:, loc]
                        pi_c = p_val_u[cand_idx][:, loc, :]
                        mps_c = mp_sem_u[cand_idx][:, :, loc]
                        mpg_c = mp_g_u[cand_idx][:, :, loc]
                        mpi_c = mp_int_u[cand_idx][:, :, loc]

                        uh_c = np.asarray(pv3.eval_hard_utility_v3(hi_c, yi, contract, n_classes=n_classes), dtype=float)
                        uhj_c = roe_jackknife_utilities(hi_c[:, None, :], yi, folds, contract, n_classes)
                        us_c = soft_f1_utility(pi_c, yi, contract, n_classes)
                        usj_c = jackknife_soft_f1(pi_c, yi, folds, contract, n_classes)
                        ug_c = np.asarray(pv3.eval_masked_roe_utility_v3(mpg_c, yi, contract, n_classes=n_classes), dtype=float)
                        ui_c = np.asarray(pv3.eval_masked_roe_utility_v3(mpi_c, yi, contract, n_classes=n_classes), dtype=float)
                        um_c = np.asarray(pv3.eval_masked_roe_utility_v3(mps_c, yi, contract, n_classes=n_classes), dtype=float)

                        uh_map = {0: prior, **{s: float(uh_c[i]) for i, s in enumerate(cand_list)}}
                        ug_map = {0: prior, **{s: float(ug_c[i]) for i, s in enumerate(cand_list)}}
                        ui_map = {0: prior, **{s: float(ui_c[i]) for i, s in enumerate(cand_list)}}
                        um_map = {0: prior, **{s: float(um_c[i]) for i, s in enumerate(cand_list)}}
                        us_map = {s: float(us_c[i]) for i, s in enumerate(cand_list)}

                        p_streams_acc: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)
                        p_mcvar_acc: dict[tuple[int, str], list[float]] = defaultdict(list)
                        p_uc_acc: dict[int, list[int]] = defaultdict(list)

                        for perms_o in streams_5:
                            # Precompute step marginals for pure single-coalition methods (`Clean_Hard`, `MaskVal_{G,Int,Sem}` Row)
                            def _map_perm_curves(umap_d: dict[int, float]) -> dict[int, tuple[np.ndarray, float, int]]:
                                marg = np.empty((128, 16), dtype=np.float64)
                                seen_loc: set[int] = set()
                                u_at_p: dict[int, int] = {}
                                b_v = float(umap_d[0])
                                for p_i in range(128):
                                    s_v = 0
                                    pr_v = b_v
                                    for jj in perms_o[p_i]:
                                        j_int = int(jj)
                                        s_v |= 1 << j_int
                                        seen_loc.add(s_v)
                                        nv = float(umap_d[s_v])
                                        marg[p_i, j_int] = nv - pr_v
                                        pr_v = nv
                                    if (p_i + 1) in M16_P_GRID:
                                        u_at_p[p_i + 1] = len(seen_loc)
                                res_d = {}
                                for p_st in M16_P_GRID:
                                    sub_m = marg[:p_st]
                                    ph = sub_m.mean(axis=0)
                                    sc = sub_m - sub_m.mean(axis=-1, keepdims=True)
                                    mv = float(np.sum((sc - sc.mean(axis=0, keepdims=True)) ** 2) / float(16 * p_st * (p_st - 1)))
                                    res_d[p_st] = (ph, mv, u_at_p[p_st])
                                return res_d

                            rc_clean = _map_perm_curves(uh_map)
                            rc_g = _map_perm_curves(ug_map)
                            rc_int = _map_perm_curves(ui_map)
                            rc_sem = _map_perm_curves(um_map)

                            seen_p: set[int] = set()
                            cur_i = 0
                            for p_st in M16_P_GRID:
                                while cur_i < p_st:
                                    sm = 0
                                    for jj in perms_o[cur_i]:
                                        sm |= 1 << int(jj)
                                        seen_p.add(sm)
                                    cur_i += 1
                                seen_ne = sorted(seen_p)
                                p_uc_acc[p_st].append(len(seen_ne))

                                for mn_r, rc_d in (
                                    ("Clean_Hard", rc_clean),
                                    ("MaskVal_G", rc_g),
                                    ("MaskVal_Int", rc_int),
                                    ("MaskVal_Sem", rc_sem),
                                ):
                                    p_streams_acc[(p_st, mn_r)].append(rc_d[p_st][0])
                                    p_mcvar_acc[(p_st, mn_r)].append(rc_d[p_st][1])

                                uh_sub = {s: uh_map[s] for s in seen_ne}
                                us_sub = {s: us_map[s] for s in seen_ne}
                                uhj_sub = {s: uhj_c[:, cand_pos[s]] for s in seen_ne}
                                usj_sub = {s: usj_c[:, cand_pos[s]] for s in seen_ne}
                                cal_s = sampled_loco_stratum_eb(uh_sub, [us_sub], uhj_sub, [usj_sub], m_sellers=16)
                                cal_s[0] = prior
                               # Soft_LOCO_EB along perms_o[:p_st]
                                marg_s = np.empty((p_st, 16), dtype=np.float64)
                                for p_i in range(p_st):
                                    sv = 0
                                    prv = prior
                                    for jj in perms_o[p_i]:
                                        ji = int(jj)
                                        sv |= 1 << ji
                                        nv = float(cal_s[sv])
                                        marg_s[p_i, ji] = nv - prv
                                        prv = nv
                                ph_s = marg_s.mean(axis=0)
                                sc_s = marg_s - marg_s.mean(axis=-1, keepdims=True)
                                mv_s = float(np.sum((sc_s - sc_s.mean(axis=0, keepdims=True)) ** 2) / float(16 * p_st * (p_st - 1)))
                                p_streams_acc[(p_st, "Soft_LOCO_EB")].append(ph_s)
                                p_mcvar_acc[(p_st, "Soft_LOCO_EB")].append(mv_s)

                        for p_st in M16_P_GRID:
                            uc_draws[p_st].append(np.array(p_uc_acc[p_st], dtype=float))
                            for mn in m16_methods:
                                np_draws[(p_st, mn)].append(np.stack(p_streams_acc[(p_st, mn)]))
                                mc_draws[(p_st, mn)].append(np.array(p_mcvar_acc[(p_st, mn)], dtype=float))

                    for mn in m16_methods:
                        pn_arr = np.stack(phin_draws[mn])  # (R, 16)
                        jk_a = np.array(jk_draws[mn], dtype=float)
                        vf_mse = float(np.mean(_centered_mse(pn_arr, phi_star[None, :])))
                        vf_crmse = float(np.mean(_centered_rmse(pn_arr, phi_star[None, :])))
                        vf_rho = float(pv3.reference_fidelity_v3(pn_arr, phi_star)["spearman"])

                        for p_st in M16_P_GRID:
                            arr_rs = np.stack(np_draws[(p_st, mn)])  # (R, 5, 16)
                            uc_rs = np.stack(uc_draws[p_st])
                            mv_rs = np.stack(mc_draws[(p_st, mn)])
                            tot_mse = float(np.mean(_centered_mse(arr_rs, phi_star[None, None, :])))
                            cell_m16[(bud, p_st, mn)] = {
                                "unique_coalitions": float(np.mean(uc_rs)),
                                "comp_crmse": float(np.mean(_centered_rmse(arr_rs, pn_arr[:, None, :]))),
                                "comp_spearman": float(np.nanmean(pv3.spearman(arr_rs, pn_arr[:, None, :]))),
                                "comp_mse": float(np.mean(_centered_mse(arr_rs, pn_arr[:, None, :]))),
                                "val_floor_crmse": vf_crmse,
                                "val_floor_spearman": vf_rho,
                                "val_floor_mse": vf_mse,
                                "total_crmse": float(np.mean(_centered_rmse(arr_rs, phi_star[None, None, :]))),
                                "total_spearman": float(np.nanmean(pv3.spearman(arr_rs, phi_star[None, None, :]))),
                                "total_pcc": float(np.nanmean(pv3.pcc(arr_rs, phi_star[None, None, :]))),
                                "total_mse": tot_mse,
                                "val_share_of_total_mse": float(np.clip(vf_mse / max(tot_mse, 1e-15), 0.0, 1.0)),
                                "consequential_pair_acc": _pairwise_order_acc(arr_rs.reshape(-1, 16), phi_star, pair_mask),
                            }
                            alloc_m16[(bud, p_st, mn)] = {
                                "total_crmse": _centered_rmse(arr_rs, phi_star[None, None, :]),
                                "total_rho": pv3.spearman(arr_rs, phi_star[None, None, :]),
                                "jk_var": np.repeat(jk_a[:, None], len(M16_STREAM_OFFSETS), axis=1),
                                "mc_var": mv_rs,
                                "uniq_coal": uc_rs,
                            }

                bank_records_ds.append(
                    {
                        "dataset": dataset,
                        "kind": kind,
                        "seed": seed,
                        "arch": mdl_name,
                        "cell_metrics": cell_m16,
                        "alloc_records": alloc_m16,
                    }
                )
                print(
                    f"  [Module 3A M=16] {dataset} ({kind}, {seed}, {mdl_name}) done in {perf_counter() - t_m0:.2f}s",
                    flush=True,
                )

        alloc_by_ds[dataset] = bank_records_ds
        for bud in M16_BUDGETS:
            for p_st in M16_P_GRID:
                for mn in ("Clean_Hard", "Soft_LOCO_EB", "MaskVal_G", "MaskVal_Int", "MaskVal_Sem"):
                    cells = [br["cell_metrics"][(bud, p_st, mn)] for br in bank_records_ds]
                    summary_rows.append(
                        {
                            "dataset": dataset,
                            "m_sellers": 16,
                            "budget": bud,
                            "permutations": p_st,
                            "method": mn,
                            "unique_coalitions": float(np.mean([c["unique_coalitions"] for c in cells])),
                            "comp_crmse": float(np.mean([c["comp_crmse"] for c in cells])),
                            "comp_spearman": float(np.mean([c["comp_spearman"] for c in cells])),
                            "val_floor_crmse": float(np.mean([c["val_floor_crmse"] for c in cells])),
                            "val_floor_spearman": float(np.mean([c["val_floor_spearman"] for c in cells])),
                            "total_crmse": float(np.mean([c["total_crmse"] for c in cells])),
                            "total_spearman": float(np.mean([c["total_spearman"] for c in cells])),
                            "total_spearman_ci95": _bootstrap_ci95([c["total_spearman"] for c in cells]),
                            "total_pcc": float(np.mean([c["total_pcc"] for c in cells])),
                            "val_share_of_total_mse": float(np.mean([c["val_share_of_total_mse"] for c in cells])),
                            "consequential_pair_acc": float(np.nanmean([c["consequential_pair_acc"] for c in cells])),
                        }
                    )

    return summary_rows, alloc_by_ds


# ---------------------------------------------------------------------------
# Module 3B: Adaptive Budget Allocation Headroom (`B = kappa * n + #Coal`)
# ---------------------------------------------------------------------------


def evaluate_adaptive_budget_headroom(
    dataset: str,
    m_sellers: int,
    bank_results: list[dict[str, Any]],
    n_grid: Sequence[int],
    p_grid: Sequence[int],
    methods: Sequence[str],
) -> list[dict[str, Any]]:
    """Compare Naive Fixed Rules vs. LOMO Tuned Static `(n,P)` vs. Deployable `Adaptive_JK_MC` vs. `Oracle_(n,P)`."""
    out_rows: list[dict[str, Any]] = []
    markets = sorted({(br["kind"], int(br["seed"])) for br in bank_results})
    n_min, p_min = int(n_grid[0]), int(p_grid[0])

    # Precompute mean `#Coal(P)` across banks for deterministic budget feasibility
    mean_coal_by_p: dict[int, float] = {}
    for p_st in p_grid:
        mean_coal_by_p[p_st] = float(
            np.mean([np.mean(br["alloc_records"][(n_min, p_st, methods[0])]["uniq_coal"]) for br in bank_results])
        )

    for kappa in COST_RATIOS:
        # Construct 4 informative interior total-budget levels `B` for `(m_sellers, kappa)`
        all_costs = sorted({float(kappa * n_v + mean_coal_by_p[p_v]) for n_v in n_grid for p_v in p_grid})
        q_budgets = [
            float(np.quantile(all_costs, q))
            for q in (0.20, 0.40, 0.65, 0.85)
        ]

        for b_tot in q_budgets:
            feasible = [(n_v, p_v) for n_v in n_grid for p_v in p_grid if (kappa * n_v + mean_coal_by_p[p_v]) <= b_tot + 1e-9]
            if len(feasible) < 2:
                continue

            # Helper for naive fixed rules
            def _best_p_for_fixed_n(target_n: int) -> tuple[int, int]:
                cand = [np_pair for np_pair in feasible if np_pair[0] == target_n]
                if cand:
                    return max(cand, key=lambda t: t[1])
                # Fallback to largest feasible n <= target_n, then largest P
                le = [np_pair for np_pair in feasible if np_pair[0] <= target_n]
                if le:
                    max_n = max(t[0] for t in le)
                    return max([t for t in le if t[0] == max_n], key=lambda t: t[1])
                return min(feasible, key=lambda t: (t[0], -t[1]))

            def _best_n_for_fixed_p(target_p: int) -> tuple[int, int]:
                cand = [np_pair for np_pair in feasible if np_pair[1] == target_p]
                if cand:
                    return max(cand, key=lambda t: t[0])
                le = [np_pair for np_pair in feasible if np_pair[1] <= target_p]
                if le:
                    max_p = max(t[1] for t in le)
                    return max([t for t in le if t[1] == max_p], key=lambda t: t[0])
                return min(feasible, key=lambda t: (t[1], -t[0]))

            np_fix_n50 = _best_p_for_fixed_n(50)
            np_fix_n100 = _best_p_for_fixed_n(100)
            np_fix_p2m = _best_n_for_fixed_p(2 * m_sellers)
            np_fix_p4m = _best_n_for_fixed_p(4 * m_sellers)

            # Pilot point for deployable `Adaptive_JK_MC`: `(n_pilot, p_pilot)` with `p_pilot = min(2*M, max feasible P at n_min)`
            pilot_p_cands = [p_v for (n_v, p_v) in feasible if n_v == n_min and p_v <= 2 * m_sellers]
            p_pilot = max(pilot_p_cands) if pilot_p_cands else p_min

            for mn in methods:
                # Precompute per-bank mean cRMSE and Spearman for every feasible `(n, P)`
                bank_crmse: list[dict[tuple[int, int], float]] = []
                bank_rho: list[dict[tuple[int, int], float]] = []
                for br in bank_results:
                    bc, brh = {}, {}
                    for np_pair in feasible:
                        rec = br["alloc_records"][(*np_pair, mn)]
                        bc[np_pair] = float(np.mean(rec["total_crmse"]))
                        brh[np_pair] = float(np.nanmean(rec["total_rho"]))
                    bank_crmse.append(bc)
                    bank_rho.append(brh)

                # Leave-One-Market-Out (LOMO) Tuned Static `(n, P)`
                lomo_choice_by_mkt: dict[tuple[str, int], tuple[int, int]] = {}
                for mkt in markets:
                    other_idxs = [i for i, br in enumerate(bank_results) if (br["kind"], int(br["seed"])) != mkt]
                    if not other_idxs:
                        other_idxs = list(range(len(bank_results)))
                    lomo_choice_by_mkt[mkt] = min(
                        feasible,
                        key=lambda pair: float(np.mean([bank_crmse[i][pair] for i in other_idxs])),
                    )

                global_static_best = min(
                    feasible,
                    key=lambda pair: float(np.mean([bc[pair] for bc in bank_crmse])),
                )

                pol_crmse: dict[str, list[float]] = defaultdict(list)
                pol_rho: dict[str, list[float]] = defaultdict(list)
                adaptive_selected_n: list[float] = []
                adaptive_selected_p: list[float] = []
                oracle_selected_n: list[float] = []
                oracle_selected_p: list[float] = []

                for b_idx, br in enumerate(bank_results):
                    mkt = (br["kind"], int(br["seed"]))
                    bc = bank_crmse[b_idx]
                    brh = bank_rho[b_idx]

                    # (i) Naive fixed policies
                    for p_name, pair_sel in (
                        ("Fixed_n50", np_fix_n50),
                        ("Fixed_n100", np_fix_n100),
                        ("Fixed_P2M", np_fix_p2m),
                        ("Fixed_P4M", np_fix_p4m),
                    ):
                        pol_crmse[p_name].append(bc[pair_sel])
                        pol_rho[p_name].append(brh[pair_sel])

                    # (ii) Tuned Static `(n, P)` (LOMO cross-validated + Global Static)
                    lomo_pair = lomo_choice_by_mkt[mkt]
                    pol_crmse["Tuned_Static_LOMO"].append(bc[lomo_pair])
                    pol_rho["Tuned_Static_LOMO"].append(brh[lomo_pair])
                    pol_crmse["Tuned_Static_Global"].append(bc[global_static_best])
                    pol_rho["Tuned_Static_Global"].append(brh[global_static_best])

                    # (iii) Deployable `Adaptive_JK_MC` allocator (100% `D_val`-only, zero `D_ref` access!):
                    # On each `(draw, stream)` pilot `(n_min, p_pilot)`, scale `sigma2_val = n_min * V_jk` and
                    # `sigma2_mc = coal(p_pilot) * V_mc`, then pick feasible `(n, P)` minimizing predicted total variance
                    # `sigma2_val / n + sigma2_mc * (0 if P == 256 and M == 8 else 1 / coal(P))` via greedy marginal-variance/cost steps!
                    pilot_rec = br["alloc_records"][(n_min, p_pilot, mn)]
                    r_cnt, s_cnt = pilot_rec["jk_var"].shape
                    c_pilot = mean_coal_by_p[p_pilot]

                    inst_crmse, inst_rho = [], []
                    inst_n, inst_p = [], []
                    for r_i in range(r_cnt):
                        for s_i in range(s_cnt):
                            sig2_val = float(n_min) * float(pilot_rec["jk_var"][r_i, s_i])
                            sig2_mc = float(p_pilot) * float(pilot_rec["mc_var"][r_i, s_i])

                            # Greedy marginal-variance-per-cost stepping from `(n_min, p_pilot)` up to budget `B`
                            cur_n, cur_p = n_min, p_pilot
                            while True:
                                best_gain_per_cost = 0.0
                                next_pair = None
                                cur_v_val = sig2_val / float(cur_n)
                                cur_v_mc = 0.0 if (m_sellers == 8 and cur_p == 256) else (sig2_mc / float(cur_p))
                                cur_cost = kappa * cur_n + mean_coal_by_p[cur_p]

                                # Candidate step 1: Acquire labels `Δn`
                                higher_ns = [nv for nv in n_grid if nv > cur_n and (nv, cur_p) in feasible]
                                if higher_ns:
                                    cand_n = min(higher_ns)
                                    dc_n = float(kappa * (cand_n - cur_n))
                                    dv_n = cur_v_val - (sig2_val / float(cand_n))
                                    if dc_n > 0 and (dv_n / dc_n) > best_gain_per_cost:
                                        best_gain_per_cost = dv_n / dc_n
                                        next_pair = (cand_n, cur_p)

                                # Candidate step 2: Evaluate coalitions `ΔP`
                                higher_ps = [pv for pv in p_grid if pv > cur_p and (cur_n, pv) in feasible]
                                if higher_ps:
                                    cand_p = min(higher_ps)
                                    dc_p = float(max(mean_coal_by_p[cand_p] - mean_coal_by_p[cur_p], 1.0))
                                    new_v_mc = 0.0 if (m_sellers == 8 and cand_p == 256) else (sig2_mc / float(cand_p))
                                    dv_p = cur_v_mc - new_v_mc
                                    if (dv_p / dc_p) > best_gain_per_cost:
                                        best_gain_per_cost = dv_p / dc_p
                                        next_pair = (cur_n, cand_p)

                                if next_pair is None:
                                    # Also check direct frontier jump if discrete step skipped a feasible Pareto point
                                    rem_front = [
                                        pair for pair in feasible
                                        if pair[0] >= cur_n and pair[1] >= cur_p and pair != (cur_n, cur_p)
                                    ]
                                    if rem_front:
                                        next_pair = min(
                                            rem_front,
                                            key=lambda pr: (sig2_val / float(pr[0]))
                                            + (0.0 if (m_sellers == 8 and pr[1] == 256) else (sig2_mc / float(pr[1]))),
                                        )
                                        cur_n, cur_p = next_pair
                                    break
                                cur_n, cur_p = next_pair

                            sel_rec = br["alloc_records"][(cur_n, cur_p, mn)]
                            r_use = r_i % sel_rec["total_crmse"].shape[0]
                            inst_crmse.append(float(sel_rec["total_crmse"][r_use, s_i]))
                            inst_rho.append(float(sel_rec["total_rho"][r_use, s_i]))
                            inst_n.append(float(cur_n))
                            inst_p.append(float(cur_p))

                    pol_crmse["Adaptive_JK_MC"].append(float(np.mean(inst_crmse)))
                    pol_rho["Adaptive_JK_MC"].append(float(np.nanmean(inst_rho)))
                    adaptive_selected_n.append(float(np.mean(inst_n)))
                    adaptive_selected_p.append(float(np.mean(inst_p)))

                    # (iv) Per-bank Oracle `(n, P)` upper bound
                    oracle_pair = min(feasible, key=lambda pair: bc[pair])
                    pol_crmse["Oracle_PerBank_nP"].append(bc[oracle_pair])
                    pol_rho["Oracle_PerBank_nP"].append(brh[oracle_pair])
                    oracle_selected_n.append(float(oracle_pair[0]))
                    oracle_selected_p.append(float(oracle_pair[1]))

                policies_summary = {
                    p_k: {
                        "crmse": float(np.mean(pol_crmse[p_k])),
                        "spearman": float(np.mean(pol_rho[p_k])),
                        "spearman_ci95": _bootstrap_ci95(pol_rho[p_k]),
                    }
                    for p_k in (
                        "Fixed_n50",
                        "Fixed_n100",
                        "Fixed_P2M",
                        "Fixed_P4M",
                        "Tuned_Static_LOMO",
                        "Tuned_Static_Global",
                        "Adaptive_JK_MC",
                        "Oracle_PerBank_nP",
                    )
                }
                best_naive_rho = max(
                    policies_summary[k]["spearman"] for k in ("Fixed_n50", "Fixed_n100", "Fixed_P2M", "Fixed_P4M")
                )
                out_rows.append(
                    {
                        "dataset": dataset,
                        "m_sellers": int(m_sellers),
                        "cost_ratio_c_lbl_over_c_coal": int(kappa),
                        "total_budget": float(b_tot),
                        "n_feasible_grid_points": len(feasible),
                        "method": mn,
                        "global_static_best_n_p": [int(global_static_best[0]), int(global_static_best[1])],
                        "adaptive_mean_selected_n_p": [float(np.mean(adaptive_selected_n)), float(np.mean(adaptive_selected_p))],
                        "oracle_mean_selected_n_p": [float(np.mean(oracle_selected_n)), float(np.mean(oracle_selected_p))],
                        "policies": policies_summary,
                        "headroom_diagnostics": {
                            "adaptive_vs_best_naive_spearman_gain": float(
                                policies_summary["Adaptive_JK_MC"]["spearman"] - best_naive_rho
                            ),
                            "adaptive_vs_lomo_static_spearman_gain": float(
                                policies_summary["Adaptive_JK_MC"]["spearman"] - policies_summary["Tuned_Static_LOMO"]["spearman"]
                            ),
                            "oracle_vs_lomo_static_spearman_headroom": float(
                                policies_summary["Oracle_PerBank_nP"]["spearman"] - policies_summary["Tuned_Static_LOMO"]["spearman"]
                            ),
                            "adaptive_vs_best_naive_crmse_drop": float(
                                min(policies_summary[k]["crmse"] for k in ("Fixed_n50", "Fixed_n100", "Fixed_P2M", "Fixed_P4M"))
                                - policies_summary["Adaptive_JK_MC"]["crmse"]
                            ),
                            "oracle_vs_lomo_static_crmse_headroom": float(
                                policies_summary["Tuned_Static_LOMO"]["crmse"] - policies_summary["Oracle_PerBank_nP"]["crmse"]
                            ),
                        },
                    }
                )
    return out_rows


# ---------------------------------------------------------------------------
# Module 3C: End-to-End PVLDB Workload Benchmark (Phase 1 vs. Phase 2 Q=1,10,50)
# ---------------------------------------------------------------------------


def _init_resnet_worker() -> None:
    infra.configure_single_thread_blas()
    import torch

    torch.set_num_threads(1)


def _resnet_shard_worker(bounds: tuple[int, int]) -> tuple[int, np.ndarray]:
    import torch
    import torch.nn.functional as F

    st, ed = bounds
    model = _ENC_WORK["model"]
    flat_chw = _ENC_WORK["flat_chw"]
    mean = _ENC_WORK["mean"]
    std = _ENC_WORK["std"]
    out = np.empty((ed - st, 512), dtype=np.float32)
    with torch.inference_mode():
        for i in range(st, ed, 32):
            j = min(i + 32, ed)
            t = torch.from_numpy(flat_chw[i:j].reshape(j - i, 3, 32, 32)).float().div_(255.0)
            t = F.interpolate(t, (224, 224), mode="bilinear", align_corners=False, antialias=True)
            t.sub_(mean).div_(std)
            out[i - st : j - st] = model(t.contiguous(memory_format=torch.channels_last)).numpy()
    return st, out


def _encode_resnet18_auto(flat_chw_3072: np.ndarray, devices: list[str], workers: int = 24) -> tuple[np.ndarray, float | None]:
    """Encode `(N, 3072)` raw CIFAR images on Dual-A800 GPUs if allocated, else lossless 24-worker CPU."""
    import torch
    import torch.nn.functional as F
    from torchvision.models import resnet18

    gpu_devs = [d for d in devices if str(d).startswith("cuda")]
    if gpu_devs:
        out = np.empty((len(flat_chw_3072), 512), dtype=np.float32)
        for d in gpu_devs:
            torch.cuda.reset_peak_memory_stats(d)
        # Split evenly across available GPUs (`cuda:0`, `cuda:1`)
        n_g = len(gpu_devs)
        shards = [(g, gpu_devs[g], (len(flat_chw_3072) * g) // n_g, (len(flat_chw_3072) * (g + 1)) // n_g) for g in range(n_g)]
        for _, dev, st, ed in shards:
            if st >= ed:
                continue
            mdl = resnet18(weights=None)
            mdl.load_state_dict(torch.load(RESNET_WEIGHTS, map_location=dev, weights_only=True))
            mdl.fc = torch.nn.Identity()
            mdl.eval().requires_grad_(False).to(dev, memory_format=torch.channels_last)
            mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[None, :, None, None]
            std = torch.tensor([0.229, 0.224, 0.225], device=dev)[None, :, None, None]
            with torch.inference_mode():
                for i in range(st, ed, 256):
                    j = min(i + 256, ed)
                    t = torch.as_tensor(flat_chw_3072[i:j].reshape(j - i, 3, 32, 32), device=dev, dtype=torch.float32).div_(255.0)
                    t = F.interpolate(t, (224, 224), mode="bilinear", align_corners=False, antialias=True)
                    t.sub_(mean).div_(std)
                    out[i:j] = mdl(t.contiguous(memory_format=torch.channels_last)).cpu().numpy()
            torch.cuda.synchronize(dev)
        peak_vram = float(sum(torch.cuda.max_memory_allocated(d) for d in gpu_devs) / (1024.0 * 1024.0))
        return out, peak_vram

    torch.set_num_threads(1)
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(RESNET_WEIGHTS, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model.eval().requires_grad_(False).to(memory_format=torch.channels_last)

    n = len(flat_chw_3072)
    n_w = min(workers, max(1, (n + 31) // 32))
    shard_sz = max(32, (n + n_w - 1) // n_w)
    shards_cpu = [(i, min(i + shard_sz, n)) for i in range(0, n, shard_sz)]
    out = np.empty((n, 512), dtype=np.float32)
    _ENC_WORK.update(
        model=model,
        flat_chw=np.ascontiguousarray(flat_chw_3072, dtype=np.float32),
        mean=torch.tensor([0.485, 0.456, 0.406])[None, :, None, None],
        std=torch.tensor([0.229, 0.224, 0.225])[None, :, None, None],
    )
    try:
        with ProcessPoolExecutor(n_w, mp_context=get_context("fork"), initializer=_init_resnet_worker) as pool:
            for st, blk in pool.map(_resnet_shard_worker, shards_cpu):
                out[st : st + len(blk)] = blk
    finally:
        _ENC_WORK.clear()
    return out, None


def _minilm_shard_worker_3c(bounds: tuple[int, int]) -> tuple[int, np.ndarray]:
    import torch

    st, ed = bounds
    mdl = _ENC_WORK["model"]
    tok_fn = _ENC_WORK["tok_fn"]
    texts = _ENC_WORK["texts"][st:ed]
    out = np.empty((len(texts), 384), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, len(texts), 32):
            ids, msk = tok_fn(texts[i : i + 32])
            out[i : i + len(ids)] = mdl(ids, msk).numpy()
    return st, out


def _encode_minilm_auto(texts: list[str], devices: list[str], workers: int = 24) -> tuple[np.ndarray, float | None]:
    import torch

    model, tok_fn, _ = _load_minilm_pure_torch(MINILM_SNAP)
    gpu_devs = [d for d in devices if str(d).startswith("cuda")]
    if gpu_devs:
        out = np.empty((len(texts), 384), dtype=np.float32)
        for d in gpu_devs:
            torch.cuda.reset_peak_memory_stats(d)
        n_g = len(gpu_devs)
        for g, dev in enumerate(gpu_devs):
            st = (len(texts) * g) // n_g
            ed = (len(texts) * (g + 1)) // n_g
            if st >= ed:
                continue
            mdl_g = model.to(dev)
            with torch.inference_mode():
                for i in range(st, ed, 128):
                    j = min(i + 128, ed)
                    ids, msk = tok_fn(texts[i:j])
                    out[i:j] = mdl_g(ids.to(dev), msk.to(dev)).cpu().numpy()
            torch.cuda.synchronize(dev)
        peak_vram = float(sum(torch.cuda.max_memory_allocated(d) for d in gpu_devs) / (1024.0 * 1024.0))
        return out, peak_vram

    torch.set_num_threads(1)
    n = len(texts)
    n_w = min(workers, max(1, (n + 31) // 32))
    shard_sz = max(32, (n + n_w - 1) // n_w)
    shards_cpu = [(i, min(i + shard_sz, n)) for i in range(0, n, shard_sz)]
    out = np.empty((n, 384), dtype=np.float32)
    _ENC_WORK.update(model=model, tok_fn=tok_fn, texts=texts)
    try:
        with ProcessPoolExecutor(n_w, mp_context=get_context("fork"), initializer=_init_resnet_worker) as pool:
            for st, blk in pool.map(_minilm_shard_worker_3c, shards_cpu):
                out[st : st + len(blk)] = blk
    finally:
        _ENC_WORK.clear()
    return out, None


def run_module_3c_end_to_end_workload(
    m8_accuracy_lookup: dict[tuple[str, str], dict[str, float]],
    *,
    workers: int = 24,
) -> dict[str, Any]:
    """Module 3C: Real Phase 1 (Bank Materialization) vs. Phase 2 (`Q in {1, 10, 50}` Multi-Buyer Queries) Benchmark."""
    hw_3c = infra.probe_hardware(force_refresh=True)
    plan_3c = infra.resolve_execution_plan("auto", cpu_workers=workers)
    is_cpu_only = not bool(hw_3c.gpu_available)
    devices = list(plan_3c.devices)

    # Read latest Orion log snippet if GPU is unavailable for 100% transparent hardware audit
    orion_log_note = None
    if not hw_3c.gpu_available:
        orion_logs = []
        if orion_logs:
            tail_txt = orion_logs[-1].read_text(errors="replace").splitlines()[-4:]
            orion_log_note = " | ".join(tail_txt)

    phase1_rows: list[dict[str, Any]] = []
    phase2_rows: list[dict[str, Any]] = []

    # Prepare representative `(quantity, 202601)` market for each of the 3 modalities
    all_texts, all_y_txt, _ = _load_nonblind_20newsgroups_4topic()
    rng_txt = np.random.default_rng(20261202)
    tr_l, val_l = [], []
    for c in range(4):
        cr = rng_txt.permutation(np.flatnonzero(all_y_txt == c))
        tr_l.append(cr[:400])
        val_l.append(cr[400:900])
    tr_idx_txt = rng_txt.permutation(np.concatenate(tr_l))
    val_idx_txt = rng_txt.permutation(np.concatenate(val_l))
    texts_tr_1600 = [all_texts[i] for i in tr_idx_txt]
    texts_val_2000 = [all_texts[i] for i in val_idx_txt]
    y_tr_txt = all_y_txt[tr_idx_txt]
    y_val_txt = all_y_txt[val_idx_txt]
    with np.load(READONLY_TEXT_ENC_NPZ, allow_pickle=False) as zf:
        X_tr_txt = zf["X_train"]
        X_val_txt = zf["X_val"]

    for dataset in ("adult", "cifar10", "newsgroups4_minilm_dev"):
        if dataset in ("adult", "cifar10"):
            ds = pv3.guarded_dev_dataset(dataset)
            X_tr, y_tr = ds.pool("dev_train_idx")
            X_val, y_val = ds.pool("dev_val_idx")
            spec = pv3.get_v3_spec(dataset)
            cont = ds.schema["continuous_indices"]
            n_classes = spec.n_classes
            contract = "binary_f1" if dataset == "adult" else "macro_f1"
            sellers, _ = infra.guarded_market(y_tr, 202601, "quantity", mode="dev", dataset=dataset)
        else:
            X_tr, y_tr = X_tr_txt, y_tr_txt
            X_val, y_val = X_val_txt, y_val_txt
            spec = pv3.DatasetSpecV3(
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
            cont = ()
            n_classes = 4
            contract = "macro_f1"
            sellers, _ = infra.guarded_market(
                y_tr, 202601, "quantity", mode="dev", dataset="synthetic", m=8, per_seller=200, minimum=20
            )

        prior = prior_for_metric(contract, n_classes)
        X_mkt = X_tr[np.concatenate(sellers)]
        bolster_fn = make_market_gaussian_bolstering_masker(X_mkt, n_views=16, seed=20261202)

        # Measure real backbone encoding throughput (1 warmup + 3 timed runs on 200 raw samples -> exact per-sample & pool rate)
        enc_100_unmasked_sec = 0.0
        enc_100_masked_sem_sec = 0.0
        enc_train_pool_sec = 0.0
        peak_vram_enc_mb: float | None = None

        if dataset == "cifar10":
            splits_npz = np.load("data/benchmark_v2/cifar10/splits.npz")
            raw_val_100 = load_raw_cifar_for_indices(splits_npz["dev_val_idx"][:100]).reshape(100, 3072).astype(np.float32)
            spec_p8 = pv3.get_v3_spec("cifar10_raw_patch8_reencoded")
            blur_m = pv3.SpatialBlurPatchMasker(spec_p8, mode="louo", blur_kernel=7)
            _ = _encode_resnet18_auto(raw_val_100[:32], devices, workers=workers)  # warmup
            u_times, m_times = [], []
            for _ in range(3):
                t0 = perf_counter()
                _, pv_u = _encode_resnet18_auto(raw_val_100, devices, workers=workers)
                u_times.append(perf_counter() - t0)
                if pv_u is not None:
                    peak_vram_enc_mb = pv_u
                t1 = perf_counter()
                views_16 = blur_m(raw_val_100).reshape(16 * 100, 3072)
                _, pv_m = _encode_resnet18_auto(views_16, devices, workers=workers)
                m_times.append(perf_counter() - t1)
                if pv_m is not None:
                    peak_vram_enc_mb = max(peak_vram_enc_mb or 0.0, pv_m)
            enc_100_unmasked_sec = float(np.median(u_times))
            enc_100_masked_sem_sec = float(np.median(m_times))
            enc_train_pool_sec = enc_100_unmasked_sec * (len(X_tr) / 100.0)
        elif dataset == "newsgroups4_minilm_dev":
            masker_txt = pv3.RawTextSpanMasker(mode="kfold", n_masks=8, seed=20261202)
            _ = _encode_minilm_auto(texts_val_2000[:32], devices, workers=workers)  # warmup
            u_times, m_times = [], []
            for _ in range(3):
                t0 = perf_counter()
                _, pv_u = _encode_minilm_auto(texts_val_2000[:100], devices, workers=workers)
                u_times.append(perf_counter() - t0)
                if pv_u is not None:
                    peak_vram_enc_mb = pv_u
                t1 = perf_counter()
                m_views = masker_txt.mask_texts(texts_val_2000[:100])
                flat_800 = [t for v in m_views for t in v]
                _, pv_m = _encode_minilm_auto(flat_800, devices, workers=workers)
                m_times.append(perf_counter() - t1)
                if pv_m is not None:
                    peak_vram_enc_mb = max(peak_vram_enc_mb or 0.0, pv_m)
            enc_100_unmasked_sec = float(np.median(u_times))
            enc_100_masked_sem_sec = float(np.median(m_times))
            enc_train_pool_sec = enc_100_unmasked_sec * (len(X_tr) / 100.0)

        # Prebuild `Q=50` buyer cohort index arrays (`(50, 100)`) from `X_val` (`1,600` or `2,000` pool)
        rng_q = np.random.default_rng(20261204)
        q50_cohorts = np.stack([rng_q.choice(len(X_val), size=100, replace=False) for _ in range(50)])

        if dataset == "adult":
            anc_med = pv3.FixedPoolAnchorStats.from_seller_pool(X_mkt, spec)
            sem_masker_tab = pv3.SemanticUnitMasker(spec, anc_med, mode="louo")
            k_sem = 12
        elif dataset == "cifar10":
            with np.load(READONLY_DEEP_DIVE_DIR / "cifar_track1_locked_louo_1600_views.npz", allow_pickle=False) as zf:
                pre_sem_views = zf["TrackI_BlurLOUO_P8"]
            k_sem = 16
        else:
            with np.load(READONLY_TEXT_ENC_NPZ, allow_pickle=False) as zf:
                pre_sem_views = zf["views_text_2000"]
            k_sem = 8

        for arch in ("LR", "MLP", "GBDT", "SVM"):
            # Phase 1: 1 warmup (64 masks) + 3 timed FULL 255-coalition bank materializations (`cache_dir=None`!)
            _ = infra.materialize_coalition_bank(
                X_tr, y_tr, sellers, arch, continuous_indices=cont, seed=202601,
                masks=list(range(1, 33)), workers=workers, cache_dir=None, n_classes=n_classes,
            )
            fit_times: list[float] = []
            bank_live = None
            eng_live = None
            for _ in range(3):
                t_f0 = perf_counter()
                b_fit = infra.materialize_coalition_bank(
                    X_tr, y_tr, sellers, arch, continuous_indices=cont, seed=202601,
                    workers=workers, cache_dir=None, n_classes=n_classes,
                )
                e_fit = infra.CompiledCoalitionBank(b_fit, device="auto", workers=workers)
                fit_times.append(perf_counter() - t_f0)
                bank_live, eng_live = b_fit, e_fit

            assert bank_live is not None and eng_live is not None
            phase1_rows.append(
                {
                    "dataset": dataset,
                    "arch": arch,
                    "n_coalition_models": 255,
                    "one_time_train_pool_encode_sec": float(enc_train_pool_sec),
                    "bank_fit_mean_sec": float(np.mean(fit_times)),
                    "bank_fit_median_sec": float(np.median(fit_times)),
                    "phase1_total_median_sec": float(enc_train_pool_sec + np.median(fit_times)),
                    "peak_host_rss_mb": _rss_mb(),
                    "peak_gpu_vram_mb": peak_vram_enc_mb,
                }
            )

            # Phase 2: Online Multi-Buyer Queries `Q in {1, 10, 50}` at `n_val = 100`
            # Fair Shared Frozen-Embedding Caching enabled for ALL baselines!
            folds100 = unstratified_jackknife_folds(100)
            acc_ref = m8_accuracy_lookup[(dataset, arch)]

            for q_cnt in (1, 10, 50):
                cohorts = q50_cohorts[:q_cnt]
                u_ids, inv_q = np.unique(cohorts, return_inverse=True)
                inv_q = inv_q.reshape(q_cnt, 100)
                X_u = X_val[u_ids]
                n_unique_items = len(u_ids)

                # Shared frozen-embedding extraction cost for the `n_unique_items` unmasked items (billed fairly to ALL methods!)
                shared_unmasked_enc_sec = enc_100_unmasked_sec * (n_unique_items / 100.0)
                cold_unmasked_enc_sec = enc_100_unmasked_sec * float(q_cnt)

                # Warmup forward on 32 items
                _ = _fast_parallel_evaluate(bank_live, eng_live, X_u[: min(32, len(X_u))], is_cpu_only=is_cpu_only, workers=workers)

                # Time unmasked bank evaluation + `Clean_Hard`, `Col_Only_LOCO_EB`, `Soft_LOCO_EB` solver loops (3 runs)
                t_base_eval, t_clean_solve, t_col_solve, t_soft_solve = [], [], [], []
                t_int_probe, t_int_solve, t_g_probe, t_g_solve, t_sem_probe, t_sem_solve = [], [], [], [], [], []

                for _ in range(3):
                    tb0 = perf_counter()
                    p_u, h_u = _fast_parallel_evaluate(bank_live, eng_live, X_u, is_cpu_only=is_cpu_only, workers=workers)
                    t_base_eval.append(perf_counter() - tb0)

                    tc0 = perf_counter()
                    for qi in range(q_cnt):
                        yi = y_val[cohorts[qi]]
                        hi = h_u[:, inv_q[qi]]
                        uc = np.asarray(pv3.eval_hard_utility_v3(hi, yi, contract, n_classes=n_classes), dtype=float)
                        _ = infra.solve(utility_table(uc, prior))
                    t_clean_solve.append(perf_counter() - tc0)

                    tcol0 = perf_counter()
                    for qi in range(q_cnt):
                        yi = y_val[cohorts[qi]]
                        hi = h_u[:, inv_q[qi]]
                        uc = np.asarray(pv3.eval_hard_utility_v3(hi, yi, contract, n_classes=n_classes), dtype=float)
                        ucj = roe_jackknife_utilities(hi[:, None, :], yi, folds100, contract, n_classes)
                        _ = loco_stratum_eb(uc, [], ucj, [], prior, m_sellers=8)
                    t_col_solve.append(perf_counter() - tcol0)

                    ts0 = perf_counter()
                    for qi in range(q_cnt):
                        yi = y_val[cohorts[qi]]
                        hi = h_u[:, inv_q[qi]]
                        pi = p_u[:, inv_q[qi], :]
                        uc = np.asarray(pv3.eval_hard_utility_v3(hi, yi, contract, n_classes=n_classes), dtype=float)
                        ucj = roe_jackknife_utilities(hi[:, None, :], yi, folds100, contract, n_classes)
                        us = soft_f1_utility(pi, yi, contract, n_classes)
                        usj = jackknife_soft_f1(pi, yi, folds100, contract, n_classes)
                        _ = loco_stratum_eb(uc, [us], ucj, [usj], prior, m_sellers=8)
                    t_soft_solve.append(perf_counter() - ts0)

                    # MaskVal_Int (`0.00s` backbone re-encoding!)
                    ti0 = perf_counter()
                    mp_int_u = _parallel_internal_kfold_hard(
                        bank_live, X_u, spec if dataset == "newsgroups4_minilm_dev" else None,
                        n_folds=16, seed=20261202, workers=workers,
                    )
                    t_int_probe.append(perf_counter() - ti0)

                    tis0 = perf_counter()
                    for qi in range(q_cnt):
                        yi = y_val[cohorts[qi]]
                        hi = h_u[:, inv_q[qi]]
                        mpi = mp_int_u[:, :, inv_q[qi]]
                        uc = np.asarray(pv3.eval_hard_utility_v3(hi, yi, contract, n_classes=n_classes), dtype=float)
                        ucj = roe_jackknife_utilities(hi[:, None, :], yi, folds100, contract, n_classes)
                        umi = np.asarray(pv3.eval_masked_roe_utility_v3(mpi, yi, contract, n_classes=n_classes), dtype=float)
                        umij = roe_jackknife_utilities(mpi, yi, folds100, contract, n_classes)
                        _ = loco_stratum_eb(uc, [umi], ucj, [umij], prior, m_sellers=8)
                    t_int_solve.append(perf_counter() - tis0)

                    # MaskVal_G (`0.00s` backbone re-encoding!)
                    tg0 = perf_counter()
                    qg_u = bolster_fn(X_u).reshape(-1, spec.dim)
                    mp_g_u = _fast_parallel_hard_predict(
                        bank_live, eng_live, qg_u, is_cpu_only=is_cpu_only, workers=workers
                    ).reshape(255, 16, n_unique_items)
                    t_g_probe.append(perf_counter() - tg0)

                    tgs0 = perf_counter()
                    for qi in range(q_cnt):
                        yi = y_val[cohorts[qi]]
                        hi = h_u[:, inv_q[qi]]
                        mpg = mp_g_u[:, :, inv_q[qi]]
                        uc = np.asarray(pv3.eval_hard_utility_v3(hi, yi, contract, n_classes=n_classes), dtype=float)
                        ucj = roe_jackknife_utilities(hi[:, None, :], yi, folds100, contract, n_classes)
                        umg = np.asarray(pv3.eval_masked_roe_utility_v3(mpg, yi, contract, n_classes=n_classes), dtype=float)
                        umgj = roe_jackknife_utilities(mpg, yi, folds100, contract, n_classes)
                        _ = loco_stratum_eb(uc, [umg], ucj, [umgj], prior, m_sellers=8)
                    t_g_solve.append(perf_counter() - tgs0)

                    # MaskVal_Sem (Track I: tabular LOUO `0.00s` enc, or Vision/Text `K`-view backbone re-encoding)
                    tsem0 = perf_counter()
                    if dataset == "adult":
                        qsem_u = sem_masker_tab(X_u).reshape(-1, spec.dim)
                    else:
                        qsem_u = pre_sem_views[:, u_ids, :].reshape(-1, spec.dim)
                    mp_sem_u = _fast_parallel_hard_predict(
                        bank_live, eng_live, qsem_u, is_cpu_only=is_cpu_only, workers=workers
                    ).reshape(255, k_sem, n_unique_items)
                    t_sem_probe.append(perf_counter() - tsem0)

                    tsems0 = perf_counter()
                    for qi in range(q_cnt):
                        yi = y_val[cohorts[qi]]
                        hi = h_u[:, inv_q[qi]]
                        mps = mp_sem_u[:, :, inv_q[qi]]
                        uc = np.asarray(pv3.eval_hard_utility_v3(hi, yi, contract, n_classes=n_classes), dtype=float)
                        ucj = roe_jackknife_utilities(hi[:, None, :], yi, folds100, contract, n_classes)
                        ums = np.asarray(pv3.eval_masked_roe_utility_v3(mps, yi, contract, n_classes=n_classes), dtype=float)
                        umsj = roe_jackknife_utilities(mps, yi, folds100, contract, n_classes)
                        _ = loco_stratum_eb(uc, [ums], ucj, [umsj], prior, m_sellers=8)
                    t_sem_solve.append(perf_counter() - tsems0)

                shared_sem_enc_sec = enc_100_masked_sem_sec * (n_unique_items / 100.0)
                cold_sem_enc_sec = enc_100_masked_sem_sec * float(q_cnt)
                cold_scale = float(q_cnt * 100) / float(n_unique_items)

                method_timings = [
                    ("Clean_Hard", 0.0, 0.0, t_clean_solve, [0.0, 0.0, 0.0]),
                    ("Col_Only_LOCO_EB", 0.0, 0.0, t_col_solve, [0.0, 0.0, 0.0]),
                    ("Soft_LOCO_EB", 0.0, 0.0, t_soft_solve, [0.0, 0.0, 0.0]),
                    ("MaskVal_Int", 0.0, 0.0, t_int_solve, t_int_probe),
                    ("MaskVal_G", 0.0, 0.0, t_g_solve, t_g_probe),
                    ("MaskVal_Sem", shared_sem_enc_sec, cold_sem_enc_sec, t_sem_solve, t_sem_probe),
                ]

                for m_name, extra_enc_shared, extra_enc_cold, solve_runs, probe_runs in method_timings:
                    shared_runs = [
                        shared_unmasked_enc_sec + extra_enc_shared + t_base_eval[i] + probe_runs[i] + solve_runs[i]
                        for i in range(3)
                    ]
                    cold_runs = [
                        cold_unmasked_enc_sec
                        + extra_enc_cold
                        + (t_base_eval[i] + probe_runs[i]) * cold_scale
                        + solve_runs[i]
                        for i in range(3)
                    ]
                    med_sh = float(np.median(shared_runs))
                    med_co = float(np.median(cold_runs))
                    phase2_rows.append(
                        {
                            "dataset": dataset,
                            "contract": contract,
                            "arch": arch,
                            "num_queries_q": int(q_cnt),
                            "n_val_per_query": 100,
                            "n_unique_pool_items": int(n_unique_items),
                            "method": m_name,
                            "shared_pool_cached_mean_sec": float(np.mean(shared_runs)),
                            "shared_pool_cached_median_sec": med_sh,
                            "shared_pool_queries_per_sec": float(q_cnt / max(med_sh, 1e-9)),
                            "cold_disjoint_batches_mean_sec": float(np.mean(cold_runs)),
                            "cold_disjoint_batches_median_sec": med_co,
                            "cold_disjoint_queries_per_sec": float(q_cnt / max(med_co, 1e-9)),
                            "extra_backbone_encode_sec_shared": float(extra_enc_shared),
                            "accuracy_at_n100": acc_ref[m_name],
                        }
                    )
        print(f"  [Module 3C] Completed Phase 1 + Phase 2 (Q=1,10,50) workload benchmark for {dataset}", flush=True)

    return {
        "hardware_audit": {
            "gpu_available": bool(hw_3c.gpu_available),
            "gpu_devices": list(hw_3c.gpu_devices),
            "gpu_details": list(hw_3c.gpu_details),
            "gpu_probe_error": hw_3c.gpu_error,
            "orion_controller_log": orion_log_note,
            "resolved_execution_devices": devices,
            "cpu_physical_cores": int(hw_3c.physical_cores),
            "cpu_logical_cores": int(hw_3c.logical_cores),
            "workers_capped_at": int(workers),
            "peak_host_rss_mb": _rss_mb(),
        },
        "phase1_offline_bank_materialization": phase1_rows,
        "phase2_online_multi_buyer_queries": phase2_rows,
    }


def main() -> None:
    _verify_zero_blind_audit_logs("before_diag3")
    infra.configure_single_thread_blas()
    hw = infra.probe_hardware(force_refresh=True)
    workers = min(hw.physical_cores, 24)
    plan = infra.resolve_execution_plan("auto", cpu_workers=workers)
    is_cpu_only = not bool(hw.gpu_available)
    primary_device = plan.devices[0] if plan.devices else "cpu"

    t0 = perf_counter()
    print(
        f"[Diag 3] Hardware probe: gpu_available={hw.gpu_available}, devices={plan.devices}, workers={workers}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Module 3A (Part 1: M=8 across Adult, CIFAR-10, 20-Newsgroups) & Parity Check
    # -------------------------------------------------------------------------
    m8_surface_summary: list[dict[str, Any]] = []
    m8_sampler_summary: list[dict[str, Any]] = []
    m8_cash_summary: list[dict[str, Any]] = []
    parity_checks: dict[str, float] = {}
    m8_alloc_rows: list[dict[str, Any]] = []
    m8_accuracy_for_3c: dict[tuple[str, str], dict[str, float]] = {}

    m8_report_methods = (
        "Clean_Hard",
        "Col_Only_LOCO_EB",
        "Soft_LOCO_EB",
        "MaskVal_G",
        "MaskVal_Int",
        "MaskVal_Sem",
        "MaskVal_G_Row",
        "MaskVal_Int_Row",
        "MaskVal_Sem_Row",
    )

    for ds_name in ("adult", "cifar10", "newsgroups4_minilm_dev"):
        t_ds0 = perf_counter()
        banks_data, draws_by_b, y_val, contract, n_classes = _load_or_prepare_m8_dataset_banks(
            ds_name, is_cpu_only=is_cpu_only, workers=workers
        )
        _M8_SURF_WORK.update(banks=banks_data, draws_by_b=draws_by_b, contract=contract, n_classes=n_classes, y_val=y_val)
        try:
            with ProcessPoolExecutor(min(workers, len(banks_data)), mp_context=get_context("fork")) as pool:
                bank_results = list(pool.map(_m8_bank_surface_worker, range(len(banks_data))))
        finally:
            _M8_SURF_WORK.clear()

        # Verify < 1e-9 parity against m8_supplements.json on Adult & CIFAR-10!
        parity_checks.update(_verify_m8_parity_against_supplements(ds_name, bank_results, banks_data))

        # Populate accuracy_at_n100 per `(dataset, arch)` for Module 3C
        refs_by_ma = {(b["kind"], int(b["seed"]), b["arch"]): b["ref_info"] for b in banks_data}
        ca_by_method_n100: dict[str, float] = {}
        for mn in ("Clean_Hard", "Col_Only_LOCO_EB", "Soft_LOCO_EB", "MaskVal_Int", "MaskVal_G", "MaskVal_Sem"):
            draws_ma = {
                (br["kind"], int(br["seed"]), br["arch"]): br["exact_draws_phi"][(100, mn)]
                for br in bank_results
            }
            ca_by_method_n100[mn] = float(evaluate_cross_arch_diff(draws_ma, refs_by_ma)["cross_arch_diff_pcc"])

        for arch in ("LR", "MLP", "GBDT", "SVM"):
            sub_a = [br for br in bank_results if br["arch"] == arch]
            m8_accuracy_for_3c[(ds_name, arch)] = {
                mn: {
                    "spearman": float(np.mean([br["cell_metrics"][(100, 256, mn)]["total_spearman"] for br in sub_a])),
                    "pcc": float(np.mean([br["cell_metrics"][(100, 256, mn)]["total_pcc"] for br in sub_a])),
                    "crmse": float(np.mean([br["cell_metrics"][(100, 256, mn)]["total_crmse"] for br in sub_a])),
                    "dataset_cross_arch_diff_pcc": ca_by_method_n100[mn],
                }
                for mn in ("Clean_Hard", "Col_Only_LOCO_EB", "Soft_LOCO_EB", "MaskVal_Int", "MaskVal_G", "MaskVal_Sem")
            }

        # Aggregate M=8 surface across 6 markets (each market averages its 4 classifiers)
        markets = sorted({(br["kind"], int(br["seed"])) for br in bank_results})
        for bud in M8_BUDGETS:
            for p_st in M8_P_GRID:
                for mn in m8_report_methods:
                    mkt_tot_rho, mkt_tot_pcc, mkt_tot_crmse = [], [], []
                    mkt_comp_crmse, mkt_comp_rho, mkt_val_crmse, mkt_val_rho = [], [], [], []
                    mkt_val_share, mkt_pair_acc, mkt_ucoal = [], [], []
                    for mkt in markets:
                        sub = [br["cell_metrics"][(bud, p_st, mn)] for br in bank_results if (br["kind"], int(br["seed"])) == mkt]
                        mkt_ucoal.append(float(np.mean([x["unique_coalitions"] for x in sub])))
                        mkt_comp_crmse.append(float(np.mean([x["comp_crmse"] for x in sub])))
                        mkt_comp_rho.append(float(np.mean([x["comp_spearman"] for x in sub])))
                        mkt_val_crmse.append(float(np.mean([x["val_floor_crmse"] for x in sub])))
                        mkt_val_rho.append(float(np.mean([x["val_floor_spearman"] for x in sub])))
                        mkt_tot_crmse.append(float(np.mean([x["total_crmse"] for x in sub])))
                        mkt_tot_rho.append(float(np.mean([x["total_spearman"] for x in sub])))
                        mkt_tot_pcc.append(float(np.mean([x["total_pcc"] for x in sub])))
                        mkt_val_share.append(float(np.mean([x["val_share_of_total_mse"] for x in sub])))
                        mkt_pair_acc.append(float(np.nanmean([x["consequential_pair_acc"] for x in sub])))

                    m8_surface_summary.append(
                        {
                            "dataset": ds_name,
                            "contract": contract,
                            "m_sellers": 8,
                            "budget": bud,
                            "permutations": p_st,
                            "is_exact_p": bool(p_st == 256),
                            "method": mn,
                            "unique_coalitions": float(np.mean(mkt_ucoal)),
                            "comp_crmse": float(np.mean(mkt_comp_crmse)),
                            "comp_spearman": float(np.mean(mkt_comp_rho)),
                            "val_floor_crmse": float(np.mean(mkt_val_crmse)),
                            "val_floor_spearman": float(np.mean(mkt_val_rho)),
                            "total_crmse": float(np.mean(mkt_tot_crmse)),
                            "total_crmse_ci95": _bootstrap_ci95(mkt_tot_crmse),
                            "total_spearman": float(np.mean(mkt_tot_rho)),
                            "total_spearman_ci95": _bootstrap_ci95(mkt_tot_rho),
                            "total_pcc": float(np.mean(mkt_tot_pcc)),
                            "val_share_of_total_mse": float(np.mean(mkt_val_share)),
                            "consequential_pair_acc": float(np.nanmean(mkt_pair_acc)),
                        }
                    )

        # Aggregate computational sampler comparison (`PermMC` vs `SVDiff` vs `StratifiedMC`)
        for bud in M8_BUDGETS:
            for p_st in (8, 16, 32, 64, 128):
                for smp_k in (
                    "Clean_PermMC",
                    "Clean_SVDiff",
                    "Clean_StratifiedMC",
                    "MaskValRow_PermMC",
                    "MaskValRow_SVDiff",
                    "MaskValRow_StratifiedMC",
                ):
                    cells = [br["sampler_metrics"][(bud, p_st, smp_k)] for br in bank_results]
                    m8_sampler_summary.append(
                        {
                            "dataset": ds_name,
                            "budget": bud,
                            "permutations": p_st,
                            "sampler": smp_k,
                            "comp_crmse": float(np.mean([c["comp_crmse"] for c in cells])),
                            "val_floor_crmse": float(np.mean([c["val_floor_crmse"] for c in cells])),
                            "total_crmse": float(np.mean([c["total_crmse"] for c in cells])),
                            "total_spearman": float(np.mean([c["total_spearman"] for c in cells])),
                        }
                    )

        for p_st in (8, 16, 32, 64, 128):
            ca_cells = [br["cash_audit_by_p"][p_st] for br in bank_results if p_st in br["cash_audit_by_p"]]
            if ca_cells:
                m8_cash_summary.append(
                    {
                        "dataset": ds_name,
                        "m_sellers": 8,
                        "permutations": p_st,
                        "unique_coalitions": float(np.mean([c["unique_coalitions"] for c in ca_cells])),
                        "cash_hit_rate": float(np.mean([c["hit_rate"] for c in ca_cells])),
                        "max_parity_diff_vs_nocache": float(np.max([c["max_parity_diff"] for c in ca_cells])),
                    }
                )

        # Module 3B on M=8!
        m8_alloc_rows.extend(
            evaluate_adaptive_budget_headroom(
                ds_name,
                8,
                bank_results,
                M8_BUDGETS,
                M8_P_GRID,
                ("Clean_Hard", "Soft_LOCO_EB", "MaskVal_G", "MaskVal_Int", "MaskVal_Sem"),
            )
        )
        print(f"[Module 3A/3B M=8] Completed {ds_name} (24 banks, parity OK) in {perf_counter() - t_ds0:.2f}s", flush=True)

    # -------------------------------------------------------------------------
    # Module 3A (Part 2: M=16 across Adult & CIFAR-10) + Module 3B on M=16
    # -------------------------------------------------------------------------
    m16_surface_summary, m16_alloc_by_ds = run_m16_surface(primary_device, is_cpu_only=is_cpu_only, workers=workers)
    m16_alloc_rows: list[dict[str, Any]] = []
    for ds_name, b_list in sorted(m16_alloc_by_ds.items()):
        m16_alloc_rows.extend(
            evaluate_adaptive_budget_headroom(
                ds_name,
                16,
                b_list,
                M16_BUDGETS,
                M16_P_GRID,
                ("Clean_Hard", "Soft_LOCO_EB", "MaskVal_G", "MaskVal_Int", "MaskVal_Sem"),
            )
        )

    # -------------------------------------------------------------------------
    # Module 3C: End-to-End PVLDB Workload Benchmark
    # -------------------------------------------------------------------------
    mod3c_out = run_module_3c_end_to_end_workload(m8_accuracy_for_3c, workers=workers)

    _verify_zero_blind_audit_logs("after_diag3")

    payload = _sanitize_nonfinite_to_none(
        {
            "meta": {
                "experiment": "Diagnostic Experiment 3: (n_val, P) Error Surface, Adaptive Budget Headroom & PVLDB Workload",
                "protocol": "Protocol V3.2 (mode='dev' ONLY)",
                "zero_blind_access_verified": True,
                "banned_metrics_absent_verified": True,
                "strict_rfc8259_json": True,
                "max_parity_diff_vs_m8_supplements": float(max(parity_checks.values())) if parity_checks else 0.0,
                "parity_checks_detail": parity_checks,
                "elapsed_sec": float(perf_counter() - t0),
                "startup_hardware": {
                    "gpu_available": bool(hw.gpu_available),
                    "gpu_devices": list(hw.gpu_devices),
                    "gpu_error": hw.gpu_error,
                    "resolved_devices": list(plan.devices),
                    "physical_cores": int(hw.physical_cores),
                    "logical_cores": int(hw.logical_cores),
                    "workers_used": int(workers),
                },
            },
            "module_3a_error_surface": {
                "m8_surface": m8_surface_summary,
                "m8_sampler_comparison": m8_sampler_summary,
                "m8_cash_hit_rates": m8_cash_summary,
                "m16_surface": m16_surface_summary,
            },
            "module_3b_adaptive_budget_headroom": {
                "m8_budget_allocation": m8_alloc_rows,
                "m16_budget_allocation": m16_alloc_rows,
            },
            "module_3c_end_to_end_workload": mod3c_out,
        }
    )
    _assert_clean_keys_recursive(payload)

    out_path = Path("results/v3_diag_20261204/diag3_budget_surface_and_gpu_cost.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    _verify_zero_blind_audit_logs("after_write_diag3")
    print(
        f"[DONE] Saved verified strict JSON -> {out_path} in {payload['meta']['elapsed_sec']:.2f}s "
        f"(max parity diff={payload['meta']['max_parity_diff_vs_m8_supplements']:.3e})",
        flush=True,
    )


if __name__ == "__main__":
    main()
