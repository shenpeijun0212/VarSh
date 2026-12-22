"""Diagnostic Experiment 1 (`diag1_oracle_and_wspace`):
Oracle Headroom (Module 1A), Deployable `W Sigma W^T` Shapley-Targeted Estimation (Module 1B),
and $F_1$ Mechanism Isolation: Boundary Probing vs. Confusion-Matrix Regularization (Module 1C).

Strict Compliance with `AGENTS.md`, `gpu-execution.md`, and Protocol V3.2:
  - Runs exclusively in `mode="dev"` (`Adult`, `CIFAR-10`, and non-blind `20-Newsgroups` dev pools;
    zero blind-pool touches, verified before and after execution).
  - Subprocess-isolated hardware probe via `exp_infra.probe_hardware(force_refresh=True)` and
    `exp_infra.resolve_execution_plan("auto")` (never calls `torch.cuda.is_available()` bare in main).
    Uses `CompiledCoalitionBank(..., device="auto")` when Dual-A800 GPUs are allocated, or truthfully
    logs Orion controller vGPU status and falls back seamlessly to multi-core CPU (`workers <= 24`).
  - Architectural separation between deployable `D_val`-only estimators (`_score_deployable_draw`,
    which receives ZERO `D_ref` / `phi_ref` / cross-draw arguments) and post-hoc research Oracles
    (`_compute_oracle_bounds`, explicitly prefixed `Oracle_*` and tagged `is_oracle=True`).
  - Zero banned or retired metrics (`absRMSE`, `L1 pp`, `beta_pop`, `rho_pop`, `R2_eff`, `SNR_al`).
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace as dc_replace
from itertools import combinations, product
import json
import math
from math import comb
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

import exp_infra as infra
from exp_infra.access_guard import DEFAULT_LOG
from exp_infra.cache import digest
import protocol_v3 as pv3

from .audited_method import loco_stratum_eb, prior_for_metric, soft_point_statistics
from .estimators import jack_residuals, utility_table
from .explore_v3_shapley_hyperparams import compute_ref_oracle_and_test
from .explore_ws1b_stratum_audit import jackknife_soft_f1, soft_f1_utility
from .fast_predict import unmasked
from .masks import point_scores, reduce_scores
from .run_v3_r2_m8_supplements import make_market_gaussian_bolstering_masker
from .run_v3_r2_scaling_and_text_dev import (
    BANNED_SUBSTRINGS,
    _assert_clean_keys_recursive,
    _bootstrap_ci95,
    _load_nonblind_20newsgroups_4topic,
    _paired_win_count,
    _parallel_internal_kfold_hard,
    _sanitize_nonfinite_to_none,
    _verify_zero_blind_audit_logs,
)
from .splits import split_dev_ref
from .v3_engine import (
    fast_ovo_svm_predict,
    roe_jackknife_utilities,
    unstratified_jackknife_folds,
)

READONLY_DEEP_DIVE_DIR = Path("results/v3_pvldb_deep_dive_20261202")
READONLY_MASKED_CACHE_DIR = READONLY_DEEP_DIVE_DIR / "masked_cache"
READONLY_V2_RESULTS_DIR = Path("results/v3_paper_v2_20261203")
READONLY_TEXT_ENC_NPZ = (Path(__file__).resolve().parents[2] / "results/checkpoints/r2_scaling_ckpts/minilm_20ng_encoded.npz")
SCRATCH_CKPT_DIR = (Path(__file__).resolve().parents[2] / "results/checkpoints/diag1_ckpts")
OUT_DIR = Path("results/v3_diag_20261204")

M_SELLERS = 8
W8: np.ndarray = infra.solvers.weights(M_SELLERS, "shapley")  # (8, 256)
W8_NONEMPTY: np.ndarray = W8[:, 1:]  # (8, 255)
P_PERP: np.ndarray = np.eye(M_SELLERS) - np.ones((M_SELLERS, M_SELLERS)) / float(M_SELLERS)
PW_NONEMPTY: np.ndarray = P_PERP @ W8_NONEMPTY  # (8, 255)
COALITION_SIZES: np.ndarray = np.array([m.bit_count() for m in range(1, 1 << M_SELLERS)], dtype=np.int64)

# Precomputed marginal-increment tables for M=8: for each k in 0..7, (seller_id, mask_with_m, mask_without_m, weight)
MARGINAL_STRATA: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]] = []
for _k in range(M_SELLERS):
    _s_ids, _w_in, _w_out = [], [], []
    for _m in range(M_SELLERS):
        for _mask in range(1 << M_SELLERS):
            if (_mask & (1 << _m)) == 0 and _mask.bit_count() == _k:
                _s_ids.append(_m)
                _w_in.append(_mask | (1 << _m))
                _w_out.append(_mask)
    MARGINAL_STRATA.append(
        (
            _k,
            np.asarray(_s_ids, dtype=np.int64),
            np.asarray(_w_in, dtype=np.int64),
            np.asarray(_w_out, dtype=np.int64),
            1.0 / (M_SELLERS * comb(M_SELLERS - 1, _k)),
        )
    )

_WORK: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Method Registry (Explicitly Separating Deployable vs. Post-Hoc Oracles)
# ---------------------------------------------------------------------------

METHOD_REGISTRY: dict[str, tuple[str, bool]] = {
    # Baselines (Deployable)
    "Clean_Hard": ("Baseline_Deployable", False),
    "Soft_Metric": ("Baseline_Deployable", False),
    "Col_Only_LOCO_EB": ("Baseline_Deployable", False),
    "Soft_LOCO_EB": ("Baseline_Deployable", False),
    "MaskVal_Sem_Row": ("Baseline_Deployable", False),
    "MaskVal_G_Row": ("Baseline_Deployable", False),
    "MaskVal_Int_Row": ("Baseline_Deployable", False),
    "MaskVal_Sem_Dual": ("Baseline_Deployable", False),
    "MaskVal_G_Dual": ("Baseline_Deployable", False),
    "MaskVal_Int_Dual": ("Baseline_Deployable", False),
    "MaskVal_Joint_Soft": ("Baseline_Deployable", False),
    "MaskVal_Joint_Soft_G": ("Baseline_Deployable", False),
    "MaskVal_Joint_Soft_AllProbes": ("Baseline_Deployable", False),
    # Module 1B: Deployable W*Sigma*W^T Shapley-Targeted Estimators (100% D_val-only)
    "Direct_Phi_EB": ("Module1B_WSpace_Deployable", False),
    "W_Space_CV_Soft": ("Module1B_WSpace_Deployable", False),
    "W_Space_CV_Probe": ("Module1B_WSpace_Deployable", False),
    "W_Space_CV_G": ("Module1B_WSpace_Deployable", False),
    "W_Space_CV_Joint": ("Module1B_WSpace_Deployable", False),
    "W_Space_EB_Joint": ("Module1B_WSpace_Deployable", False),
    "Stratum_Ak_LOCO_EB_Joint": ("Module1B_WSpace_Deployable", False),
    "Marginal_W_LOCO_EB_Clean": ("Module1B_WSpace_Deployable", False),
    "Marginal_W_LOCO_EB_Soft": ("Module1B_WSpace_Deployable", False),
    "Marginal_W_LOCO_EB_Probe": ("Module1B_WSpace_Deployable", False),
    "Marginal_W_LOCO_EB_G": ("Module1B_WSpace_Deployable", False),
    "Marginal_W_LOCO_EB_Joint": ("Module1B_WSpace_Deployable", False),
    # Module 1C: Mechanism Isolation — Probing vs. Confusion-Matrix Regularization (100% D_val-only)
    "Clean_F1_JackBC": ("Module1C_Mechanism_Deployable", False),
    "Confusion_EB_Clean": ("Module1C_Mechanism_Deployable", False),
    "Confusion_EB_Soft": ("Module1C_Mechanism_Deployable", False),
    "Confusion_EB_Probe": ("Module1C_Mechanism_Deployable", False),
    "Confusion_EB_G": ("Module1C_Mechanism_Deployable", False),
    "Confusion_EB_Joint": ("Module1C_Mechanism_Deployable", False),
    "Confusion_Marginal_W_Joint": ("Module1C_Mechanism_Deployable", False),
    # Module 1A: Research-Only Oracle Upper Bounds (Uses u_ref / phi_ref ONLY here)
    "Oracle_Stratum_BankFixed_CleanOnly": ("Module1A_Research_Oracle", True),
    "Oracle_Stratum_BankFixed_CleanSoft": ("Module1A_Research_Oracle", True),
    "Oracle_Stratum_BankFixed_CleanProbe": ("Module1A_Research_Oracle", True),
    "Oracle_Stratum_BankFixed_All5": ("Module1A_Research_Oracle", True),
    "Oracle_Stratum_PerDraw_All5": ("Module1A_Research_Oracle", True),
    "Oracle_Shapley_BankFixed_CleanOnly": ("Module1A_Research_Oracle", True),
    "Oracle_Shapley_BankFixed_CleanSoft": ("Module1A_Research_Oracle", True),
    "Oracle_Shapley_BankFixed_CleanProbe": ("Module1A_Research_Oracle", True),
    "Oracle_Shapley_BankFixed_All5": ("Module1A_Research_Oracle", True),
    "Oracle_Shapley_PerDraw_All5": ("Module1A_Research_Oracle", True),
    "Oracle_Marginal_BankFixed_CleanSoft": ("Module1A_Research_Oracle", True),
    "Oracle_Marginal_BankFixed_CleanProbe": ("Module1A_Research_Oracle", True),
    "Oracle_Marginal_BankFixed_All5": ("Module1A_Research_Oracle", True),
    "Oracle_Marginal_PerDraw_All5": ("Module1A_Research_Oracle", True),
}


# ---------------------------------------------------------------------------
# Fast GPU / Multi-Core CPU Inference Helpers (`workers <= 24`)
# ---------------------------------------------------------------------------


def _svm_pred_worker(task: tuple[int, int, int]) -> tuple[int, int, np.ndarray]:
    mi, st, ed = task
    mdl = _WORK["models"][mi]
    q = _WORK["queries"][st:ed]
    return mi, st, fast_ovo_svm_predict(mdl, q)


def _compiled_pred_shard_worker(shard: tuple[list[int], Any]) -> tuple[list[int], np.ndarray]:
    infra.configure_single_thread_blas()
    idxs, sub_bank = shard
    eng_sub = infra.CompiledCoalitionBank(sub_bank, device="cpu", workers=1)
    return idxs, eng_sub.predict(_WORK["queries"]).astype(np.uint8, copy=False)


def _compiled_eval_shard_worker(shard: tuple[list[int], Any]) -> tuple[list[int], np.ndarray, np.ndarray]:
    infra.configure_single_thread_blas()
    idxs, sub_bank = shard
    eng_sub = infra.CompiledCoalitionBank(sub_bank, device="cpu", workers=1)
    p_sub, h_sub = eng_sub.evaluate(_WORK["queries"])
    return idxs, np.asarray(p_sub, dtype=np.float64), h_sub.astype(np.uint8, copy=False)


def _fast_hard_predict(
    bank,
    eng,
    queries: np.ndarray,
    *,
    is_cpu_only: bool,
    workers: int = 24,
) -> np.ndarray:
    if not bank.models:
        return eng.predict(queries).astype(np.uint8, copy=False)
    kind = bank.models[0].kind
    if kind == "LR" or (not is_cpu_only and kind != "SVM"):
        return eng.predict(queries).astype(np.uint8, copy=False)

    infra.configure_single_thread_blas()
    n_m, n_q = len(bank.models), len(queries)
    if kind == "SVM":
        if not is_cpu_only and max((len(getattr(m.model, "classes_", ())) for m in bank.models), default=2) <= 2:
            return eng.predict(queries).astype(np.uint8, copy=False)
        hard = np.empty((n_m, n_q), dtype=np.uint8)
        step = 4096
        tasks = []
        for mi, mdl in enumerate(bank.models):
            sv_cost = int(mdl.model.support_.size) if hasattr(mdl.model, "support_") else 1
            for st in range(0, n_q, step):
                ed = min(st + step, n_q)
                tasks.append((sv_cost * (ed - st), (mi, st, ed)))
        tasks.sort(key=lambda t: -t[0])
        _WORK["models"] = bank.models
        _WORK["queries"] = queries
        try:
            with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=get_context("fork")) as pool:
                for mi, st, pred in pool.map(_svm_pred_worker, [t[1] for t in tasks], chunksize=1):
                    hard[mi, st : st + len(pred)] = pred
        finally:
            _WORK.clear()
        return hard

    if n_m <= 4 or n_q < 64:
        return eng.predict(queries).astype(np.uint8, copy=False)
    n_w = min(workers, n_m)
    shards = []
    for w in range(n_w):
        idxs = list(range(w, n_m, n_w))
        sub_b = dc_replace(
            bank,
            masks=tuple(bank.masks[i] for i in idxs),
            models=[bank.models[i] for i in idxs],
            signature=f"{bank.signature}_p{w}",
        )
        shards.append((idxs, sub_b))
    hard = np.empty((n_m, n_q), dtype=np.uint8)
    _WORK["queries"] = queries
    try:
        with ProcessPoolExecutor(n_w, mp_context=get_context("fork")) as pool:
            for idxs, h_sub in pool.map(_compiled_pred_shard_worker, shards):
                hard[idxs] = h_sub
    finally:
        _WORK.clear()
    return hard


def _fast_evaluate(
    bank,
    eng,
    queries: np.ndarray,
    *,
    is_cpu_only: bool,
    workers: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    if not bank.models or bank.models[0].kind == "LR" or not is_cpu_only or len(bank.models) <= 4:
        p, h = eng.evaluate(queries)
        return np.asarray(p, dtype=np.float64), h.astype(np.uint8, copy=False)

    infra.configure_single_thread_blas()
    n_m, n_q, n_cls = len(bank.models), len(queries), int(bank.n_classes)
    n_w = min(workers, n_m)
    shards = []
    for w in range(n_w):
        idxs = list(range(w, n_m, n_w))
        sub_b = dc_replace(
            bank,
            masks=tuple(bank.masks[i] for i in idxs),
            models=[bank.models[i] for i in idxs],
            signature=f"{bank.signature}_e{w}",
        )
        shards.append((idxs, sub_b))
    p_out = np.empty((n_m, n_q, n_cls), dtype=np.float64)
    h_out = np.empty((n_m, n_q), dtype=np.uint8)
    _WORK["queries"] = queries
    try:
        with ProcessPoolExecutor(n_w, mp_context=get_context("fork")) as pool:
            for idxs, p_sub, h_sub in pool.map(_compiled_eval_shard_worker, shards):
                p_out[idxs] = p_sub
                h_out[idxs] = h_sub
    finally:
        _WORK.clear()
    return p_out, h_out


# ---------------------------------------------------------------------------
# Module 1B: Deployable W*Sigma*W^T Shapley-Targeted Estimators (D_val ONLY)
# ---------------------------------------------------------------------------


def direct_phi_eb(u_clean: np.ndarray, u_clean_jack: np.ndarray, prior: float) -> np.ndarray:
    """Direct James-Stein / Empirical-Bayes shrinkage in centered Shapley space via tr(Pi_perp W Sigma_jk W^T)."""
    phi_c = W8 @ np.r_[prior, u_clean]
    mu_c = float(phi_c.mean())
    y = phi_c - mu_c
    ry = jack_residuals(u_clean_jack) @ PW_NONEMPTY.T  # (F, 8)
    ss = float(np.sum(y * y))
    tt = float(np.sum(ry * ry))
    df = M_SELLERS - 1
    factor = max(df - 2, 1) / float(df)
    gamma = float(np.clip(1.0 - factor * tt / max(ss, 1e-12), 0.0, 1.0)) if ss > 1e-16 else 0.0
    if gamma == 0.0 and ss > 1e-16:
        gamma = ss / max(ss + factor * tt, 1e-12)
    return mu_c + gamma * y


def w_space_control_variate(
    u_clean: np.ndarray,
    u_aux_list: Sequence[np.ndarray],
    u_clean_jack: np.ndarray,
    u_aux_jack_list: Sequence[np.ndarray],
    prior: float,
    *,
    apply_eb_shrinkage: bool = False,
) -> np.ndarray:
    """Leave-One-Seller-Out (LOSO) jackknife control-variate / GLS combination directly in M-dim Shapley space."""
    phi_c = W8 @ np.r_[prior, u_clean]
    mu_c = float(phi_c.mean())
    y = phi_c - mu_c
    ry = jack_residuals(u_clean_jack) @ PW_NONEMPTY.T  # (F, 8)

    z_aligned: list[np.ndarray] = []
    rz_aligned: list[np.ndarray] = []
    for ua, uaj in zip(u_aux_list, u_aux_jack_list):
        pa = W8 @ np.r_[prior, ua]
        zk = pa - pa.mean()
        rzk = jack_residuals(uaj) @ PW_NONEMPTY.T
        zz = float(np.sum(zk * zk))
        if zz <= 1e-16:
            continue
        # Exact Sherman-Morrison Leave-One-Seller-Out non-negative ridge alignment in R^M
        ridge = 0.05 * zz + 1e-12
        denom = zz + ridge
        beta_f = float(np.sum(zk * y)) / denom
        h_lev = (zk * zk) / denom
        resid = y - zk * beta_f
        b_loso = np.maximum(beta_f - (zk / denom) * (resid / np.maximum(1.0 - h_lev, 1e-8)), 0.0)
        zh = zk * b_loso
        zh -= zh.mean()
        rzh = rzk * b_loso[None, :]
        rzh -= rzh.mean(axis=1, keepdims=True)
        if float(np.sum(zh * y) - np.sum(rzh * ry)) > 0.0 and float(np.sum(zh * zh)) > 1e-16:
            z_aligned.append(zh)
            rz_aligned.append(rzh)

    w_vec, rw_mat = y, ry
    if len(z_aligned) == 1:
        zh, rzh = z_aligned[0], rz_aligned[0]
        diff_r = ry - rzh
        cov_yd = float(np.sum(ry * diff_r))
        d2 = float(np.sum((y - zh) ** 2))
        td = float(np.sum(diff_r * diff_r))
        lam = float(np.clip(max(0.0, cov_yd) / max(d2, td, 1e-12), 0.0, 1.0))
        w_vec = (1.0 - lam) * y + lam * zh
        rw_mat = (1.0 - lam) * ry + lam * rzh
    elif len(z_aligned) >= 2:
        p_cnt = len(z_aligned)
        deltas = np.column_stack([y - zh for zh in z_aligned])
        r_deltas = [ry - rzh for rzh in rz_aligned]
        c_vec = np.array([max(0.0, float(np.sum(ry * rd))) for rd in r_deltas], dtype=float)
        q_emp = deltas.T @ deltas
        q_jk = np.array(
            [[float(np.sum(r_deltas[i] * r_deltas[j])) for j in range(p_cnt)] for i in range(p_cnt)],
            dtype=float,
        )
        q_mat = 0.5 * (q_emp + q_jk)
        for i in range(p_cnt):
            q_mat[i, i] = max(float(q_emp[i, i]), float(q_jk[i, i]), 1e-12)
        theta = np.maximum(np.linalg.solve(q_mat + 1e-10 * np.eye(p_cnt), c_vec), 0.0)
        if float(theta.sum()) > 1.0:
            theta /= float(theta.sum())
        w_vec = y - deltas @ theta
        rw_mat = ry - sum(theta[i] * r_deltas[i] for i in range(p_cnt))

    if apply_eb_shrinkage:
        df = M_SELLERS - 1
        factor = max(df - 2, 1) / float(df)
        ww = float(np.sum(w_vec * w_vec))
        tww = float(np.sum(rw_mat * rw_mat))
        gamma = float(np.clip(1.0 - factor * tww / max(ww, 1e-12), 0.0, 1.0)) if ww > 1e-16 else 0.0
        if gamma == 0.0 and ww > 1e-16:
            gamma = ww / max(ww + factor * tww, 1e-12)
        w_vec = gamma * w_vec

    return mu_c + w_vec


def stratum_ak_loco_eb(
    u_hard: np.ndarray,
    u_aux_list: Sequence[np.ndarray],
    u_hard_jack: np.ndarray,
    u_aux_jack_list: Sequence[np.ndarray],
    prior: float,
) -> np.ndarray:
    """Per-stratum LOCO alignment + exact A_k = Pi_perp W_{:, idx_k} Shapley-subspace SURE/EB."""
    u_pos = u_hard.copy()
    u_kubo = u_hard.copy()
    any_nz = False
    df = M_SELLERS - 1
    factor = max(df - 2, 1) / float(df)

    for k in range(1, M_SELLERS):
        idx = COALITION_SIZES == k
        n_k = int(idx.sum())
        if n_k <= 2:
            continue
        A_k = PW_NONEMPTY[:, idx]  # (8, n_k)
        mu_k = float(u_hard[idx].mean())
        yh = u_hard[idx] - mu_k
        ry = jack_residuals(u_hard_jack[:, idx] - u_hard_jack[:, idx].mean(axis=1, keepdims=True))
        yh_w = A_k @ yh
        ry_w = ry @ A_k.T

        z_hats_u, z_hats_w, rz_hats_w = [], [], []
        for ua, uaj in zip(u_aux_list, u_aux_jack_list):
            zk = ua[idx] - ua[idx].mean()
            rzk = jack_residuals(uaj[:, idx] - uaj[:, idx].mean(axis=1, keepdims=True))
            zz = float(np.sum(zk * zk))
            if zz <= 1e-16:
                continue
            ridge = 0.05 * zz + 1e-12
            denom = zz + ridge
            beta_f = float(np.sum(zk * yh)) / denom
            h_lev = (zk * zk) / denom
            resid = yh - zk * beta_f
            b_loco = np.maximum(beta_f - (zk / denom) * (resid / np.maximum(1.0 - h_lev, 1e-8)), 0.0)
            zh_u = zk * b_loco
            zh_u -= zh_u.mean()
            rzh_u = rzk * b_loco[None, :]
            rzh_u -= rzh_u.mean(axis=1, keepdims=True)
            zh_w = A_k @ zh_u
            rzh_w = rzh_u @ A_k.T
            if float(np.sum(zh_w * yh_w) - np.sum(rzh_w * ry_w)) > 0.0 and float(np.sum(zh_w * zh_w)) > 1e-20:
                z_hats_u.append(zh_u)
                z_hats_w.append(zh_w)
                rz_hats_w.append(rzh_w)

        w_vec, rw_w = yh, ry_w
        if len(z_hats_w) == 1:
            diff_r = ry_w - rz_hats_w[0]
            cov_yd = float(np.sum(ry_w * diff_r))
            d2 = float(np.sum((yh_w - z_hats_w[0]) ** 2))
            td = float(np.sum(diff_r * diff_r))
            lam = float(np.clip(max(0.0, cov_yd) / max(d2, td, 1e-16), 0.0, 1.0))
            w_vec = (1.0 - lam) * yh + lam * z_hats_u[0]
            rw_w = (1.0 - lam) * ry_w + lam * rz_hats_w[0]
        elif len(z_hats_w) >= 2:
            p_cnt = len(z_hats_w)
            deltas_w = np.column_stack([yh_w - zw for zw in z_hats_w])
            r_deltas_w = [ry_w - rzw for rzw in rz_hats_w]
            c_vec = np.array([max(0.0, float(np.sum(ry_w * rd))) for rd in r_deltas_w], dtype=float)
            q_emp = deltas_w.T @ deltas_w
            q_jk = np.array(
                [[float(np.sum(r_deltas_w[i] * r_deltas_w[j])) for j in range(p_cnt)] for i in range(p_cnt)],
                dtype=float,
            )
            q_mat = 0.5 * (q_emp + q_jk)
            for i in range(p_cnt):
                q_mat[i, i] = max(float(q_emp[i, i]), float(q_jk[i, i]), 1e-16)
            theta = np.maximum(np.linalg.solve(q_mat + 1e-12 * np.eye(p_cnt), c_vec), 0.0)
            if float(theta.sum()) > 1.0:
                theta /= float(theta.sum())
            w_vec = (1.0 - float(theta.sum())) * yh + sum(theta[i] * z_hats_u[i] for i in range(p_cnt))
            rw_w = (1.0 - float(theta.sum())) * ry_w + sum(theta[i] * rz_hats_w[i] for i in range(p_cnt))

        w_proj = A_k @ w_vec
        ww = float(np.sum(w_proj * w_proj))
        tww = float(np.sum(rw_w * rw_w))
        g_pos = float(np.clip(1.0 - factor * tww / max(ww, 1e-16), 0.0, 1.0)) if ww > 1e-20 else 0.0
        g_kub = ww / max(ww + factor * tww, 1e-16) if ww > 1e-20 else 0.0
        if g_pos > 0.0:
            any_nz = True
        u_pos[idx] = mu_k + g_pos * w_vec
        u_kubo[idx] = mu_k + g_kub * w_vec

    return W8 @ utility_table(u_pos if any_nz else u_kubo, prior)


def marginal_w_loco_eb(
    u_hard: np.ndarray,
    u_aux_list: Sequence[np.ndarray],
    u_hard_jack: np.ndarray,
    u_aux_jack_list: Sequence[np.ndarray],
    prior: float,
) -> np.ndarray:
    """Strict Leave-One-Seller-Out Stratum-Marginal Increment EB across all cardinalities k = 0..M-1.

    Operates directly on paired marginal increments `Delta_m(S) = u(S U {m}) - u(S)` (already differencing
    out common-mode validation sample noise between `S` and `S U {m}` across all `M * C(M-1, k)` increments
    per stratum, including singleton k=0 and leave-one-out k=M-1), fitting `beta_+^{(-m)}` strictly on the
    increments of the OTHER `M - 1` sellers `j != m`. Preserves exact grand-coalition efficiency!
    """
    uh_tab = np.r_[prior, u_hard]
    uhj_tab = np.column_stack([np.full(len(u_hard_jack), prior), u_hard_jack])
    ua_tabs = [np.r_[prior, ua] for ua in u_aux_list]
    uaj_tabs = [np.column_stack([np.full(len(uaj), prior), uaj]) for uaj in u_aux_jack_list]

    phi_pos = np.zeros(M_SELLERS, dtype=float)
    phi_kub = np.zeros(M_SELLERS, dtype=float)
    any_nz = False

    for _k, s_ids, w_in, w_out, w_sh in MARGINAL_STRATA:
        dh = uh_tab[w_in] - uh_tab[w_out]
        dh_j = uhj_tab[:, w_in] - uhj_tab[:, w_out]
        n_k = len(dh)
        mu_k = float(dh.mean())
        yh = dh - mu_k
        ry = jack_residuals(dh_j - dh_j.mean(axis=1, keepdims=True))
        df = n_k - 1
        factor = max(df - 2, 1) / float(df)

        z_cols, rz_cols = [], []
        for ua_t, uaj_t in zip(ua_tabs, uaj_tabs):
            da = ua_t[w_in] - ua_t[w_out]
            daj = uaj_t[:, w_in] - uaj_t[:, w_out]
            zk = da - da.mean()
            rzk = jack_residuals(daj - daj.mean(axis=1, keepdims=True))
            if float(np.sum(zk * zk)) > 1e-16:
                z_cols.append(zk)
                rz_cols.append(rzk)

        w_vec, rw_mat = yh, ry
        if z_cols:
            z_mat = np.column_stack(z_cols)  # (N_k, P)
            p_dim = z_mat.shape[1]
            ztz_all = z_mat.T @ z_mat
            zty_all = z_mat.T @ yh
            ridge = 0.05 * float(np.trace(ztz_all)) / p_dim + 1e-12
            rz_stack = np.stack(rz_cols, axis=0)  # (P, F, N_k)

            # Strict Leave-One-Seller-Out (`s_ids != m`) non-negative ridge projection!
            zh_raw = np.empty(n_k, dtype=float)
            rzh_raw = np.empty_like(ry)
            for m_id in range(M_SELLERS):
                is_m = s_ids == m_id
                zm = z_mat[is_m]
                ym = yh[is_m]
                ztz_other = ztz_all - (zm.T @ zm) + ridge * np.eye(p_dim)
                zty_other = zty_all - (zm.T @ ym)
                beta_m_pos = np.maximum(np.linalg.solve(ztz_other, zty_other), 0.0)
                zh_raw[is_m] = zm @ beta_m_pos
                rzh_raw[:, is_m] = np.tensordot(beta_m_pos, rz_stack[:, :, is_m], axes=(0, 0))

            z_hat = zh_raw - zh_raw.mean()
            rz_hat = rzh_raw - rzh_raw.mean(axis=1, keepdims=True)
            if float(np.sum(z_hat * yh) - np.sum(rz_hat * ry)) > 0.0 and float(np.sum(z_hat * z_hat)) > 1e-16:
                diff_r = ry - rz_hat
                cov_yd = float(np.sum(ry * diff_r))
                d2 = float(np.sum((yh - z_hat) ** 2))
                td = float(np.sum(diff_r * diff_r))
                lam = float(np.clip(max(0.0, cov_yd) / max(d2, td, 1e-12), 0.0, 1.0))
                w_vec = (1.0 - lam) * yh + lam * z_hat
                rw_mat = (1.0 - lam) * ry + lam * rz_hat

        ww = float(np.sum(w_vec * w_vec))
        tww = float(np.sum(rw_mat * rw_mat))
        gp = float(np.clip(1.0 - factor * tww / max(ww, 1e-12), 0.0, 1.0)) if ww > 1e-16 else 0.0
        gk = ww / max(ww + factor * tww, 1e-12) if ww > 1e-16 else 0.0
        if gp > 0.0:
            any_nz = True
        np.add.at(phi_pos, s_ids, w_sh * (mu_k + gp * w_vec))
        np.add.at(phi_kub, s_ids, w_sh * (mu_k + gk * w_vec))

    return phi_pos if any_nz else phi_kub


# ---------------------------------------------------------------------------
# Module 1C: Mechanism Isolation — Confusion-Cell Regularization vs. Probing
# ---------------------------------------------------------------------------


def _shrink_confusion_channel_loco(
    ch_hard: np.ndarray,
    ch_aux_list: Sequence[np.ndarray],
    folds: np.ndarray,
    uniq_folds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply LOCO-Stratum-EB linearly to a single [0,1] confusion-rate channel `(255, n)` across coalitions,
    returning `(u_shrunk_full, u_shrunk_jack_approximated_from_means)`.
    """
    u_h = ch_hard.mean(axis=1)
    tot_h = ch_hard.sum(axis=1)
    uh_j = np.stack(
        [(tot_h - ch_hard[:, folds == f].sum(axis=1)) / float(np.sum(folds != f)) for f in uniq_folds]
    )
    ua_list, uaj_list = [], []
    for ca in ch_aux_list:
        ua_list.append(ca.mean(axis=1))
        tot_a = ca.sum(axis=1)
        uaj_list.append(
            np.stack([(tot_a - ca[:, folds == f].sum(axis=1)) / float(np.sum(folds != f)) for f in uniq_folds])
        )

    u_pos = u_h.copy()
    u_kub = u_h.copy()
    uj_pos = uh_j.copy()
    uj_kub = uh_j.copy()
    any_nz = False

    for k in range(1, M_SELLERS):
        idx = COALITION_SIZES == k
        n_k = int(idx.sum())
        if n_k <= 2:
            continue
        mu_k = float(u_h[idx].mean())
        muj_k = uh_j[:, idx].mean(axis=1, keepdims=True)
        yh = u_h[idx] - mu_k
        yhj = uh_j[:, idx] - muj_k
        ry = jack_residuals(yhj)
        df = n_k - 1
        factor = max(df - 2, 1) / float(df)

        z_cols, zj_cols, rz_cols = [], [], []
        for ua, uaj in zip(ua_list, uaj_list):
            zk = ua[idx] - ua[idx].mean()
            zjk = uaj[:, idx] - uaj[:, idx].mean(axis=1, keepdims=True)
            rzk = jack_residuals(zjk)
            if float(np.sum(zk * zk)) > 1e-16:
                z_cols.append(zk)
                zj_cols.append(zjk)
                rz_cols.append(rzk)

        w_vec, wj_mat, rw_mat = yh, yhj, ry
        if z_cols:
            z_mat = np.column_stack(z_cols)
            p_dim = z_mat.shape[1]
            ztz = z_mat.T @ z_mat
            ridge = 0.05 * float(np.trace(ztz)) / p_dim + 1e-12
            a_inv = np.linalg.inv(ztz + ridge * np.eye(p_dim))
            beta_full = a_inv @ (z_mat.T @ yh)
            a_inv_zt = a_inv @ z_mat.T
            h_lev = np.sum(z_mat.T * a_inv_zt, axis=0)
            resid_full = yh - (z_mat @ beta_full)
            b_loco_pos = np.maximum(
                beta_full[:, None] - a_inv_zt * (resid_full / np.maximum(1.0 - h_lev, 1e-8))[None, :],
                0.0,
            )
            zh_raw = np.sum(z_mat * b_loco_pos.T, axis=1)
            z_hat = zh_raw - zh_raw.mean()
            zj_stack = np.stack(zj_cols, axis=0)  # (P, F, n_k)
            zjh_raw = np.sum(zj_stack * b_loco_pos[:, None, :], axis=0)
            zj_hat = zjh_raw - zjh_raw.mean(axis=1, keepdims=True)
            rz_stack = np.stack(rz_cols, axis=0)
            rzh_raw = np.sum(rz_stack * b_loco_pos[:, None, :], axis=0)
            rz_hat = rzh_raw - rzh_raw.mean(axis=1, keepdims=True)

            if float(np.sum(z_hat * yh) - np.sum(rz_hat * ry)) > 0.0 and float(np.sum(z_hat * z_hat)) > 1e-16:
                diff_r = ry - rz_hat
                cov_yd = float(np.sum(ry * diff_r))
                d2 = float(np.sum((yh - z_hat) ** 2))
                td = float(np.sum(diff_r * diff_r))
                lam = float(np.clip(max(0.0, cov_yd) / max(d2, td, 1e-12), 0.0, 1.0))
                w_vec = (1.0 - lam) * yh + lam * z_hat
                wj_mat = (1.0 - lam) * yhj + lam * zj_hat
                rw_mat = (1.0 - lam) * ry + lam * rz_hat

        ww = float(np.sum(w_vec * w_vec))
        tww = float(np.sum(rw_mat * rw_mat))
        gp = float(np.clip(1.0 - factor * tww / max(ww, 1e-12), 0.0, 1.0)) if ww > 1e-16 else 0.0
        gk = ww / max(ww + factor * tww, 1e-12) if ww > 1e-16 else 0.0
        if gp > 0.0:
            any_nz = True
        u_pos[idx] = np.maximum(mu_k + gp * w_vec, 0.0)
        u_kub[idx] = np.maximum(mu_k + gk * w_vec, 0.0)
        uj_pos[:, idx] = np.maximum(muj_k + gp * wj_mat, 0.0)
        uj_kub[:, idx] = np.maximum(muj_k + gk * wj_mat, 0.0)

    if any_nz:
        return u_pos, uj_pos
    return u_kub, uj_kub


def compute_confusion_eb_utilities(
    pts_clean: np.ndarray,
    pts_aux_list: Sequence[np.ndarray],
    yi: np.ndarray,
    folds: np.ndarray,
    contract: str,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Regularize per-class `(TP_c, FP_c, FN_c)` rates linearly via LOCO-Stratum-EB BEFORE forming nonlinear F1.

    Exploits exact conservation `TP_c(S) + FN_c(S) == P_c` (class prevalence constant across all coalitions `S`),
    shrinking `TP_c` and `FP_c` and setting `FN_c = max(P_c - TP_c, 0)` so class marginals remain coherent.
    On `accuracy`, `pts_clean` is `(255, n)` 0/1 correctness, directly returning shrunk accuracy.
    """
    uniq_f = np.unique(folds)
    if contract == "accuracy":
        return _shrink_confusion_channel_loco(pts_clean, pts_aux_list, folds, uniq_f)

    c_eff = pts_clean.shape[2]
    rates_full = np.empty((255, c_eff, 3), dtype=float)
    rates_jack = np.empty((len(uniq_f), 255, c_eff, 3), dtype=float)

    classes = (1,) if contract == "binary_f1" else tuple(range(n_classes))
    for ci, cls_id in enumerate(classes):
        p_cls_full = float(np.mean(yi == cls_id))
        p_cls_jack = np.array([float(np.mean(yi[folds != f] == cls_id)) for f in uniq_f], dtype=float)[:, None]

        tp_f, tp_j = _shrink_confusion_channel_loco(
            pts_clean[:, :, ci, 0], [a[:, :, ci, 0] for a in pts_aux_list], folds, uniq_f
        )
        fp_f, fp_j = _shrink_confusion_channel_loco(
            pts_clean[:, :, ci, 1], [a[:, :, ci, 1] for a in pts_aux_list], folds, uniq_f
        )
        tp_f = np.minimum(tp_f, p_cls_full)
        tp_j = np.minimum(tp_j, p_cls_jack)
        fn_f = np.maximum(p_cls_full - tp_f, 0.0)
        fn_j = np.maximum(p_cls_jack - tp_j, 0.0)

        rates_full[:, ci, 0] = tp_f
        rates_full[:, ci, 1] = fp_f
        rates_full[:, ci, 2] = fn_f
        rates_jack[:, :, ci, 0] = tp_j
        rates_jack[:, :, ci, 1] = fp_j
        rates_jack[:, :, ci, 2] = fn_j

    u_cf = reduce_scores(rates_full, contract)
    uj_cf = np.stack([reduce_scores(rates_jack[fi], contract) for fi in range(len(uniq_f))])
    return u_cf, uj_cf


# ---------------------------------------------------------------------------
# Strictly Isolated Single-Draw Deployable Evaluator (ZERO D_ref arguments!)
# ---------------------------------------------------------------------------


def _score_deployable_draw(
    hi: np.ndarray,
    pi: np.ndarray,
    yi: np.ndarray,
    mp_sem: np.ndarray,
    mp_g: np.ndarray,
    mp_int: np.ndarray,
    contract: str,
    n_classes: int,
    prior: float,
    primary_probe_key: str,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Score ALL deployable estimators (`Baselines`, `Module 1B`, `Module 1C`) on a single validation draw `D_val`.

    ARCHITECTURAL ISOLATION GUARANTEE: This function accepts ZERO `D_ref` / `phi_ref` / cross-draw inputs.
    Returns `(phis_deployable_dict, raw_5_utilities_dict_for_posthoc_oracle_audit)`.
    """
    folds = unstratified_jackknife_folds(len(yi))
    n_f = len(np.unique(folds))

    u_clean = np.asarray(pv3.eval_hard_utility_v3(hi, yi, contract, n_classes=n_classes), dtype=float)
    u_clean_j = roe_jackknife_utilities(hi[:, None, :], yi, folds, contract, n_classes)

    u_soft = np.asarray(soft_f1_utility(pi, yi, contract, n_classes), dtype=float)
    u_soft_j = jackknife_soft_f1(pi, yi, folds, contract, n_classes)

    u_sem = np.asarray(pv3.eval_masked_roe_utility_v3(mp_sem, yi, contract, n_classes=n_classes), dtype=float)
    u_sem_j = roe_jackknife_utilities(mp_sem, yi, folds, contract, n_classes)

    u_g = np.asarray(pv3.eval_masked_roe_utility_v3(mp_g, yi, contract, n_classes=n_classes), dtype=float)
    u_g_j = roe_jackknife_utilities(mp_g, yi, folds, contract, n_classes)

    u_int = np.asarray(pv3.eval_masked_roe_utility_v3(mp_int, yi, contract, n_classes=n_classes), dtype=float)
    u_int_j = roe_jackknife_utilities(mp_int, yi, folds, contract, n_classes)

    probe_map = {
        "sem": (u_sem, u_sem_j, mp_sem),
        "g": (u_g, u_g_j, mp_g),
        "int": (u_int, u_int_j, mp_int),
    }
    u_pr, u_pr_j, mp_pr = probe_map[primary_probe_key]

    phis: dict[str, np.ndarray] = {
        # Baselines
        "Clean_Hard": W8 @ utility_table(u_clean, prior),
        "Soft_Metric": W8 @ utility_table(u_soft, prior),
        "Col_Only_LOCO_EB": loco_stratum_eb(u_clean, [], u_clean_j, [], prior, m_sellers=M_SELLERS),
        "Soft_LOCO_EB": loco_stratum_eb(u_clean, [u_soft], u_clean_j, [u_soft_j], prior, m_sellers=M_SELLERS),
        "MaskVal_Sem_Row": W8 @ utility_table(u_sem, prior),
        "MaskVal_G_Row": W8 @ utility_table(u_g, prior),
        "MaskVal_Int_Row": W8 @ utility_table(u_int, prior),
        "MaskVal_Sem_Dual": loco_stratum_eb(u_clean, [u_sem], u_clean_j, [u_sem_j], prior, m_sellers=M_SELLERS),
        "MaskVal_G_Dual": loco_stratum_eb(u_clean, [u_g], u_clean_j, [u_g_j], prior, m_sellers=M_SELLERS),
        "MaskVal_Int_Dual": loco_stratum_eb(u_clean, [u_int], u_clean_j, [u_int_j], prior, m_sellers=M_SELLERS),
        "MaskVal_Joint_Soft": loco_stratum_eb(
            u_clean, [u_soft, u_pr], u_clean_j, [u_soft_j, u_pr_j], prior, m_sellers=M_SELLERS
        ),
        "MaskVal_Joint_Soft_G": loco_stratum_eb(
            u_clean, [u_soft, u_g], u_clean_j, [u_soft_j, u_g_j], prior, m_sellers=M_SELLERS
        ),
        "MaskVal_Joint_Soft_AllProbes": loco_stratum_eb(
            u_clean,
            [u_soft, u_sem, u_g, u_int],
            u_clean_j,
            [u_soft_j, u_sem_j, u_g_j, u_int_j],
            prior,
            m_sellers=M_SELLERS,
        ),
        # Module 1B: W*Sigma*W^T Shapley-Targeted Estimators
        "Direct_Phi_EB": direct_phi_eb(u_clean, u_clean_j, prior),
        "W_Space_CV_Soft": w_space_control_variate(u_clean, [u_soft], u_clean_j, [u_soft_j], prior, apply_eb_shrinkage=False),
        "W_Space_CV_Probe": w_space_control_variate(u_clean, [u_pr], u_clean_j, [u_pr_j], prior, apply_eb_shrinkage=False),
        "W_Space_CV_G": w_space_control_variate(u_clean, [u_g], u_clean_j, [u_g_j], prior, apply_eb_shrinkage=False),
        "W_Space_CV_Joint": w_space_control_variate(
            u_clean, [u_soft, u_pr], u_clean_j, [u_soft_j, u_pr_j], prior, apply_eb_shrinkage=False
        ),
        "W_Space_EB_Joint": w_space_control_variate(
            u_clean, [u_soft, u_pr], u_clean_j, [u_soft_j, u_pr_j], prior, apply_eb_shrinkage=True
        ),
        "Stratum_Ak_LOCO_EB_Joint": stratum_ak_loco_eb(
            u_clean, [u_soft, u_pr], u_clean_j, [u_soft_j, u_pr_j], prior
        ),
        "Marginal_W_LOCO_EB_Clean": marginal_w_loco_eb(u_clean, [], u_clean_j, [], prior),
        "Marginal_W_LOCO_EB_Soft": marginal_w_loco_eb(u_clean, [u_soft], u_clean_j, [u_soft_j], prior),
        "Marginal_W_LOCO_EB_Probe": marginal_w_loco_eb(u_clean, [u_pr], u_clean_j, [u_pr_j], prior),
        "Marginal_W_LOCO_EB_G": marginal_w_loco_eb(u_clean, [u_g], u_clean_j, [u_g_j], prior),
        "Marginal_W_LOCO_EB_Joint": marginal_w_loco_eb(
            u_clean, [u_soft, u_pr], u_clean_j, [u_soft_j, u_pr_j], prior
        ),
    }

    # Module 1C: Mechanism Isolation (Jackknife Bias Correction + Confusion-Cell EB before F1 ratio)
    u_jack_bc = np.clip(float(n_f) * u_clean - float(n_f - 1) * u_clean_j.mean(axis=0), 0.0, 1.0)
    phis["Clean_F1_JackBC"] = W8 @ utility_table(u_jack_bc, prior)

    pts_clean = point_scores(hi, yi, contract, n_classes).astype(float)
    eye_c = np.eye(n_classes)
    pts_soft = soft_point_statistics(pi, eye_c[yi], contract, n_classes)
    pts_pr = np.mean(
        [point_scores(mp_pr[:, kv, :], yi, contract, n_classes).astype(float) for kv in range(mp_pr.shape[1])],
        axis=0,
    )
    pts_g = np.mean(
        [point_scores(mp_g[:, kv, :], yi, contract, n_classes).astype(float) for kv in range(mp_g.shape[1])],
        axis=0,
    )

    ucf_clean, _ = compute_confusion_eb_utilities(pts_clean, [], yi, folds, contract, n_classes)
    ucf_soft, _ = compute_confusion_eb_utilities(pts_clean, [pts_soft], yi, folds, contract, n_classes)
    ucf_probe, _ = compute_confusion_eb_utilities(pts_clean, [pts_pr], yi, folds, contract, n_classes)
    ucf_g, _ = compute_confusion_eb_utilities(pts_clean, [pts_g], yi, folds, contract, n_classes)
    ucf_joint, ujcf_joint = compute_confusion_eb_utilities(
        pts_clean, [pts_soft, pts_pr], yi, folds, contract, n_classes
    )

    phis["Confusion_EB_Clean"] = W8 @ utility_table(ucf_clean, prior)
    phis["Confusion_EB_Soft"] = W8 @ utility_table(ucf_soft, prior)
    phis["Confusion_EB_Probe"] = W8 @ utility_table(ucf_probe, prior)
    phis["Confusion_EB_G"] = W8 @ utility_table(ucf_g, prior)
    phis["Confusion_EB_Joint"] = W8 @ utility_table(ucf_joint, prior)
    phis["Confusion_Marginal_W_Joint"] = marginal_w_loco_eb(
        u_clean, [u_soft, u_pr, ucf_joint], u_clean_j, [u_soft_j, u_pr_j, ujcf_joint], prior
    )

    raw_signals = {
        "clean": u_clean,
        "soft": u_soft,
        "sem": u_sem,
        "g": u_g,
        "int": u_int,
        "probe": u_pr,
    }
    return phis, raw_signals


def _draw_worker(task: tuple[str, int, int]) -> tuple[str, int, int, dict[str, np.ndarray], dict[str, np.ndarray]]:
    infra.configure_single_thread_blas()
    contract, bud, r_id = task
    ctx = _WORK["bank_ctx"]
    ids = ctx["draws_map"][bud][r_id]
    phis, raw_sigs = _score_deployable_draw(
        ctx["h_val"][:, ids],
        ctx["p_val"][:, ids, :],
        ctx["y_val"][ids],
        ctx["mp_sem"][:, :, ids],
        ctx["mp_g"][:, :, ids],
        ctx["mp_int"][:, :, ids],
        contract,
        int(ctx["n_classes"]),
        float(ctx["priors"][contract]),
        str(ctx["primary_probe_key"]),
    )
    return contract, bud, r_id, phis, raw_sigs


# ---------------------------------------------------------------------------
# Module 1A: Post-Hoc Research Oracle Upper Bounds (`Oracle_*`, D_ref used ONLY here)
# ---------------------------------------------------------------------------


def _solve_nonneg_ridge(X: np.ndarray, y: np.ndarray, ridge_scale: float = 1e-8) -> np.ndarray:
    """Solve `min_{w >= 0} ||X w - y||_2^2 + reg ||w||_2^2` for small `p <= 5` via exact active-set enumeration."""
    p = X.shape[1]
    if p == 0 or float(np.sum(X * X)) <= 1e-20:
        return np.zeros(p, dtype=float)
    xtx = X.T @ X
    reg = ridge_scale * float(np.trace(xtx)) / float(p) + 1e-14
    best_w = np.zeros(p, dtype=float)
    best_loss = float(np.sum(y * y))
    for mask in range(1, 1 << p):
        sub = [j for j in range(p) if (mask >> j) & 1]
        xs = X[:, sub]
        w_sub = np.linalg.solve(xs.T @ xs + reg * np.eye(len(sub)), xs.T @ y)
        if np.all(w_sub >= -1e-12):
            w_sub = np.maximum(w_sub, 0.0)
            resid = y - xs @ w_sub
            loss = float(np.sum(resid * resid))
            if loss < best_loss:
                best_loss = loss
                best_w = np.zeros(p, dtype=float)
                best_w[sub] = w_sub
    return best_w


def compute_oracle_bounds_for_bank(
    raw_sigs_draws: list[dict[str, np.ndarray]],
    u_ref_full: np.ndarray,
    phi_ref: np.ndarray,
    prior: float,
) -> dict[str, np.ndarray]:
    """Compute research-only `Oracle_*` upper bounds across the `R` draws of one `(market, arch)` bank.

    Includes BOTH `BankFixed` Oracles (one weight vector per bank minimizing expected MSE across all `R` draws,
    preventing per-draw overfitting on M=8) AND `PerDraw` Oracles (instance-wise projection ceiling).
    """
    r_cnt = len(raw_sigs_draws)
    u_ref_ne = u_ref_full[1:]  # (255,)
    phi_ref_perp = P_PERP @ phi_ref

    subsets: list[tuple[str, tuple[str, ...]]] = [
        ("CleanOnly", ("clean",)),
        ("CleanSoft", ("clean", "soft")),
        ("CleanProbe", ("clean", "probe")),
        ("All5", ("clean", "soft", "sem", "g", "int")),
    ]

    out: dict[str, list[np.ndarray]] = defaultdict(list)

    # 1. Oracle_Stratum_* (matching Layer-L2 hypothesis class per interior stratum k=1..7)
    for tag, keys in subsets:
        # BankFixed weights w_k in R^|keys|>=0 per stratum k across all R draws
        w_by_k: dict[int, np.ndarray] = {}
        for k in range(1, M_SELLERS):
            idx = COALITION_SIZES == k
            y_stack = []
            x_stack = []
            y_ref_k = u_ref_ne[idx] - u_ref_ne[idx].mean()
            for r in range(r_cnt):
                cols = [raw_sigs_draws[r][ck][idx] - raw_sigs_draws[r][ck][idx].mean() for ck in keys]
                x_stack.append(np.column_stack(cols))
                y_stack.append(y_ref_k)
            w_by_k[k] = _solve_nonneg_ridge(np.vstack(x_stack), np.concatenate(y_stack))

        for r in range(r_cnt):
            u_bf = raw_sigs_draws[r]["clean"].copy()
            for k in range(1, M_SELLERS):
                idx = COALITION_SIZES == k
                mu_k = float(raw_sigs_draws[r]["clean"][idx].mean())
                cols = np.column_stack([raw_sigs_draws[r][ck][idx] - raw_sigs_draws[r][ck][idx].mean() for ck in keys])
                u_bf[idx] = mu_k + cols @ w_by_k[k]
            out[f"Oracle_Stratum_BankFixed_{tag}"].append(W8 @ utility_table(u_bf, prior))

            if tag == "All5":
                u_pd = raw_sigs_draws[r]["clean"].copy()
                for k in range(1, M_SELLERS):
                    idx = COALITION_SIZES == k
                    mu_k = float(raw_sigs_draws[r]["clean"][idx].mean())
                    cols = np.column_stack(
                        [raw_sigs_draws[r][ck][idx] - raw_sigs_draws[r][ck][idx].mean() for ck in keys]
                    )
                    y_ref_k = u_ref_ne[idx] - u_ref_ne[idx].mean()
                    wk_r = _solve_nonneg_ridge(cols, y_ref_k)
                    u_pd[idx] = mu_k + cols @ wk_r
                out["Oracle_Stratum_PerDraw_All5"].append(W8 @ utility_table(u_pd, prior))

    # 2. Oracle_Shapley_* (direct combination in centered M-dim Shapley space)
    for tag, keys in subsets:
        x_sh_all = []
        y_sh_all = []
        per_r_mats = []
        for r in range(r_cnt):
            mat_r = np.column_stack([PW_NONEMPTY @ raw_sigs_draws[r][ck] for ck in keys])  # (8, P)
            per_r_mats.append(mat_r)
            x_sh_all.append(mat_r)
            y_sh_all.append(phi_ref_perp)
        w_sh_bf = _solve_nonneg_ridge(np.vstack(x_sh_all), np.concatenate(y_sh_all))
        for r in range(r_cnt):
            mu_c = float((W8 @ utility_table(raw_sigs_draws[r]["clean"], prior)).mean())
            out[f"Oracle_Shapley_BankFixed_{tag}"].append(mu_c + per_r_mats[r] @ w_sh_bf)
            if tag == "All5":
                w_sh_pd = _solve_nonneg_ridge(per_r_mats[r], phi_ref_perp)
                out["Oracle_Shapley_PerDraw_All5"].append(mu_c + per_r_mats[r] @ w_sh_pd)

    # 3. Oracle_Marginal_* (combining centered marginal increments Delta_m(S) per cardinality k=0..7)
    for tag, keys in [("CleanSoft", ("clean", "soft")), ("CleanProbe", ("clean", "probe")), ("All5", ("clean", "soft", "sem", "g", "int"))]:
        # Precompute centered seller-stratum marginal vectors phi_[k]^(r, c) in R^8 where sum_k phi_[k] == phi_perp!
        # Wait: even richer, optimize weights w_k >= 0 directly against true ref marginal increments in stratum k!
        w_mk_bf: dict[int, np.ndarray] = {}
        for k_id, _s_ids, w_in, w_out, _w_sh in MARGINAL_STRATA:
            d_ref = u_ref_full[w_in] - u_ref_full[w_out]
            y_ref_d = d_ref - d_ref.mean()
            x_d_stack, y_d_stack = [], []
            for r in range(r_cnt):
                cols_d = []
                for ck in keys:
                    ut = utility_table(raw_sigs_draws[r][ck], prior)
                    dc = ut[w_in] - ut[w_out]
                    cols_d.append(dc - dc.mean())
                x_d_stack.append(np.column_stack(cols_d))
                y_d_stack.append(y_ref_d)
            w_mk_bf[k_id] = _solve_nonneg_ridge(np.vstack(x_d_stack), np.concatenate(y_d_stack))

        for r in range(r_cnt):
            phi_m_bf = np.zeros(M_SELLERS, dtype=float)
            phi_m_pd = np.zeros(M_SELLERS, dtype=float)
            ut_clean = utility_table(raw_sigs_draws[r]["clean"], prior)
            for k_id, s_ids, w_in, w_out, w_sh in MARGINAL_STRATA:
                dh = ut_clean[w_in] - ut_clean[w_out]
                mu_d = float(dh.mean())
                cols_d = []
                for ck in keys:
                    ut = utility_table(raw_sigs_draws[r][ck], prior)
                    dc = ut[w_in] - ut[w_out]
                    cols_d.append(dc - dc.mean())
                mat_d = np.column_stack(cols_d)
                np.add.at(phi_m_bf, s_ids, w_sh * (mu_d + mat_d @ w_mk_bf[k_id]))
                if tag == "All5":
                    d_ref = u_ref_full[w_in] - u_ref_full[w_out]
                    wk_pd = _solve_nonneg_ridge(mat_d, d_ref - d_ref.mean())
                    np.add.at(phi_m_pd, s_ids, w_sh * (mu_d + mat_d @ wk_pd))
            out[f"Oracle_Marginal_BankFixed_{tag}"].append(phi_m_bf)
            if tag == "All5":
                out["Oracle_Marginal_PerDraw_All5"].append(phi_m_pd)

    return {k: np.stack(v) for k, v in out.items()}


# ---------------------------------------------------------------------------
# Exact Bias^2 + Variance = MSE Decomposition & Unified Evaluation Matrix
# ---------------------------------------------------------------------------


def _decompose_bias_variance_bank(arr_draws: np.ndarray, phi_ref: np.ndarray) -> dict[str, float]:
    """Exact Bias^2 + Variance = MSE decomposition in BOTH centered Shapley space and uncentered payout space."""
    # Centered space: Pi_perp(phi_hat^(r) - phi_ref)
    est_c = arr_draws - arr_draws.mean(axis=-1, keepdims=True)  # (R, M)
    ref_c = phi_ref - phi_ref.mean()  # (M,)
    mean_est_c = est_c.mean(axis=0)  # (M,)

    c_mse = float(np.mean((est_c - ref_c[None, :]) ** 2))
    c_bias_sq = float(np.mean((mean_est_c - ref_c) ** 2))
    c_var = float(np.mean((est_c - mean_est_c[None, :]) ** 2))
    assert abs(c_mse - (c_bias_sq + c_var)) < 1e-14, f"Centered Bias-Var identity failed: {c_mse} vs {c_bias_sq + c_var}"

    # Uncentered payout space: phi_hat^(r) - phi_ref (includes grand-coalition surplus 1/M * (u_hat(M) - u_ref(M)))
    mean_est_u = arr_draws.mean(axis=0)
    u_mse = float(np.mean((arr_draws - phi_ref[None, :]) ** 2))
    u_bias_sq = float(np.mean((mean_est_u - phi_ref) ** 2))
    u_var = float(np.mean((arr_draws - mean_est_u[None, :]) ** 2))
    assert abs(u_mse - (u_bias_sq + u_var)) < 1e-14, f"Payout Bias-Var identity failed: {u_mse} vs {u_bias_sq + u_var}"

    return {
        "centered_mse": c_mse,
        "centered_bias_sq": c_bias_sq,
        "centered_var": c_var,
        "centered_draw_rmse": float(math.sqrt(c_mse)),
        "centered_bias_share": float(c_bias_sq / max(c_mse, 1e-18)),
        "payout_mse": u_mse,
        "payout_bias_sq": u_bias_sq,
        "payout_var": u_var,
        "payout_rmse": float(math.sqrt(u_mse)),
        "grand_surplus_mse": float(max(0.0, u_mse - c_mse)),
    }


def _evaluate_dataset_matrix(
    dataset: str,
    raw_draws: dict[tuple[str, int, str], dict[tuple[str, int, str], np.ndarray]],
    refs_store: dict[str, dict[tuple[str, int, str], dict[str, Any]]],
    sorted_markets: list[tuple[str, int]],
    primary_dual_name: str,
) -> list[dict[str, Any]]:
    """Aggregate all methods (Deployable + Oracle) with 95% market Bootstrap CIs, win-counts, & Bias^2+Var."""
    mkt_cache: dict[tuple[str, int, str], dict[str, Any]] = {}
    archs_all = ("LR", "MLP", "GBDT", "SVM")

    for (contract, bud, method), mkt_dict in sorted(raw_draws.items()):
        by_mkt: dict[tuple[str, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        by_arch: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

        for (kind, seed, arch), arr in mkt_dict.items():
            ri = refs_store[contract][(kind, seed, arch)]
            fid = pv3.reference_fidelity_v3(arr, ri["phi_ref"], same_estimand=True)
            stab = pv3.draw_stability_v3(arr)
            bv = _decompose_bias_variance_bank(arr, ri["phi_ref"])
            regs, dus, ovs, wmds = [], [], [], []
            for r_i in range(arr.shape[0]):
                du = pv3.downstream_utility_v3(arr[r_i], ri["phi_ref_a"], ri["u_ref_a"], ri["u_test_b"], k=4)
                regs.append(du["regret_at_k"])
                dus.append(du["delta_u_vs_ref_sv"])
                ovs.append(du["overlap_at_k"])
                wmds.append(du["wmd_half"])

            vals = {
                "spearman": float(fid["spearman"]),
                "pcc": float(fid["pcc"]),
                "wmd_half": float(np.mean(wmds)),
                "overlap_at_4": float(np.mean(ovs)),
                "regret_at_4": float(np.mean(regs)),
                "delta_u_vs_ref_sv_at_4": float(np.mean(dus)),
                "draw_rho": float(stab["pairwise_rank_rho"]),
                "crmse": float(fid["centered_expected_rmse"]),
                **bv,
            }
            for k_m, v_m in vals.items():
                by_mkt[(kind, seed)][k_m].append(v_m)
                by_arch[arch][k_m].append(v_m)

        cad_pcc_mkt = np.empty(len(sorted_markets), dtype=float)
        cad_rho_mkt = np.empty(len(sorted_markets), dtype=float)
        for m_i, (kind, seed) in enumerate(sorted_markets):
            plist, rlist = [], []
            for a1, a2 in combinations(archs_all, 2):
                e1 = mkt_dict[(kind, seed, a1)]
                e2 = mkt_dict[(kind, seed, a2)]
                r1 = refs_store[contract][(kind, seed, a1)]["phi_ref"]
                r2 = refs_store[contract][(kind, seed, a2)]["phi_ref"]
                de = (e1 - e1.mean(axis=-1, keepdims=True)) - (e2 - e2.mean(axis=-1, keepdims=True))
                dr = (r1 - r1.mean()) - (r2 - r2.mean())
                fd = pv3.reference_fidelity_v3(de, dr, same_estimand=True)
                plist.append(float(fd["pcc"]))
                rlist.append(float(fd["spearman"]))
            cad_pcc_mkt[m_i] = float(np.mean(plist))
            cad_rho_mkt[m_i] = float(np.mean(rlist))

        series_keys = list(by_mkt[sorted_markets[0]].keys())
        ms = {k_m: np.array([float(np.mean(by_mkt[mk][k_m])) for mk in sorted_markets]) for k_m in series_keys}
        ms["cross_arch_diff_pcc"] = cad_pcc_mkt
        ms["cross_arch_diff_spearman"] = cad_rho_mkt

        mkt_cache[(contract, bud, method)] = {
            "ms": ms,
            "by_arch": {a: {k_m: float(np.mean(by_arch[a][k_m])) for k_m in series_keys} for a in archs_all},
        }

    rows_out: list[dict[str, Any]] = []
    for (contract, bud, method), info in sorted(mkt_cache.items()):
        family, is_oracle = METHOD_REGISTRY[method]
        ms = info["ms"]
        cl_ms = mkt_cache[(contract, bud, "Clean_Hard")]["ms"]
        col_ms = mkt_cache[(contract, bud, "Col_Only_LOCO_EB")]["ms"]
        sf_ms = mkt_cache[(contract, bud, "Soft_LOCO_EB")]["ms"]
        mv_ms = mkt_cache[(contract, bud, primary_dual_name)]["ms"]

        row = {
            "dataset": dataset,
            "contract": contract,
            "budget": int(bud),
            "method": method,
            "family": family,
            "is_oracle": bool(is_oracle),
            "spearman": float(np.mean(ms["spearman"])),
            "spearman_ci95": _bootstrap_ci95(ms["spearman"], seed=20261202),
            "pcc": float(np.mean(ms["pcc"])),
            "pcc_ci95": _bootstrap_ci95(ms["pcc"], seed=20261202),
            "cross_arch_diff_pcc": float(np.mean(ms["cross_arch_diff_pcc"])),
            "cross_arch_diff_pcc_ci95": _bootstrap_ci95(ms["cross_arch_diff_pcc"], seed=20261202),
            "cross_arch_diff_spearman": float(np.mean(ms["cross_arch_diff_spearman"])),
            "wmd_half": float(np.mean(ms["wmd_half"])),
            "overlap_at_4": float(np.mean(ms["overlap_at_4"])),
            "regret_at_4": float(np.mean(ms["regret_at_4"])),
            "delta_u_vs_ref_sv_at_4": float(np.mean(ms["delta_u_vs_ref_sv_at_4"])),
            "draw_rho": float(np.mean(ms["draw_rho"])),
            "crmse": float(np.mean(ms["crmse"])),
            "bias_variance_decomposition": {
                "centered_mse": float(np.mean(ms["centered_mse"])),
                "centered_bias_sq": float(np.mean(ms["centered_bias_sq"])),
                "centered_var": float(np.mean(ms["centered_var"])),
                "centered_draw_rmse": float(np.mean(ms["centered_draw_rmse"])),
                "centered_bias_share": float(np.mean(ms["centered_bias_share"])),
                "payout_mse": float(np.mean(ms["payout_mse"])),
                "payout_bias_sq": float(np.mean(ms["payout_bias_sq"])),
                "payout_var": float(np.mean(ms["payout_var"])),
                "payout_rmse": float(np.mean(ms["payout_rmse"])),
                "grand_surplus_mse": float(np.mean(ms["grand_surplus_mse"])),
            },
            "paired_wins": {
                "vs_clean_hard": {
                    "spearman": _paired_win_count(ms["spearman"], cl_ms["spearman"]),
                    "cross_arch_diff_pcc": _paired_win_count(ms["cross_arch_diff_pcc"], cl_ms["cross_arch_diff_pcc"]),
                },
                "vs_col_loco_eb": {
                    "spearman": _paired_win_count(ms["spearman"], col_ms["spearman"]),
                    "cross_arch_diff_pcc": _paired_win_count(ms["cross_arch_diff_pcc"], col_ms["cross_arch_diff_pcc"]),
                },
                "vs_soft_loco_eb": {
                    "spearman": _paired_win_count(ms["spearman"], sf_ms["spearman"]),
                    "cross_arch_diff_pcc": _paired_win_count(ms["cross_arch_diff_pcc"], sf_ms["cross_arch_diff_pcc"]),
                },
                "vs_primary_maskval_dual": {
                    "primary_method": primary_dual_name,
                    "spearman": _paired_win_count(ms["spearman"], mv_ms["spearman"]),
                    "cross_arch_diff_pcc": _paired_win_count(ms["cross_arch_diff_pcc"], mv_ms["cross_arch_diff_pcc"]),
                },
            },
            "by_arch": info["by_arch"],
        }
        pv3.assert_no_retired_metrics(row)
        rows_out.append(row)
    return rows_out


# ---------------------------------------------------------------------------
# Dataset Runners (`Adult`, `CIFAR-10`, `20-Newsgroups` in `mode="dev"` ONLY)
# ---------------------------------------------------------------------------


def run_tabular_or_vision_dev_benchmark(
    dataset: str,
    *,
    is_cpu_only: bool,
    workers: int = 24,
    ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    assert dataset in ("adult", "cifar10")
    if ckpt_dir is not None:
        cf = ckpt_dir / f"diag1_{dataset}.json"
        if cf.exists():
            print(f"[Diag-1] Loaded scratch checkpoint for {dataset}", flush=True)
            return json.loads(cf.read_text())

    t0 = perf_counter()
    ds = pv3.guarded_dev_dataset(dataset)
    X_tr, y_tr = ds.pool("dev_train_idx")
    X_val, y_val = ds.pool("dev_val_idx")
    X_ref, y_ref = ds.pool("dev_ref_idx")
    spec = pv3.get_v3_spec(dataset)
    cont = ds.schema["continuous_indices"]
    n_classes = spec.n_classes
    contracts = ("binary_f1", "accuracy") if dataset == "adult" else ("macro_f1", "accuracy")
    halves = split_dev_ref(y_ref)
    draws_map = {b: pv3.natural_disjoint_val_draws(len(X_val), b, max_draws=8, seed=20261202) for b in (50, 100, 200)}
    sorted_markets = sorted(product(("quantity", "label"), (202601, 202602, 202603)))

    cifar_blur_views = None
    if dataset == "cifar10":
        with np.load(READONLY_DEEP_DIVE_DIR / "cifar_track1_locked_louo_1600_views.npz", allow_pickle=False) as zf:
            cifar_blur_views = zf["TrackI_BlurLOUO_P8"]

    raw_draws: dict[tuple[str, int, str], dict[tuple[str, int, str], np.ndarray]] = defaultdict(dict)
    refs_store: dict[str, dict[tuple[str, int, str], dict[str, Any]]] = defaultdict(dict)

    for kind, seed in sorted_markets:
        sellers, _ = infra.guarded_market(y_tr, seed, kind, mode="dev", dataset=dataset)
        X_mkt = X_tr[np.concatenate(sellers)]
        q_gauss = make_market_gaussian_bolstering_masker(
            X_mkt, n_views=16, sigma=1.0 / math.sqrt(15.0), seed=20261202
        )(X_val).reshape(-1, spec.dim)

        if dataset == "adult":
            anc_med = pv3.FixedPoolAnchorStats.from_seller_pool(X_mkt, spec)
            q_t1 = pv3.SemanticUnitMasker(spec, anc_med, mode="louo")(X_val).reshape(-1, spec.dim)
            q_tag = f"v3_deep_adult_{kind}_{seed}_louo_f8_v2"
            k_t1 = 12
        else:
            assert cifar_blur_views is not None
            q_t1 = cifar_blur_views.reshape(-1, 512)
            q_tag = "v3_deep_cifar_blur16_pool16_neg8"
            k_t1 = 16

        for arch in ("LR", "MLP", "GBDT", "SVM"):
            bank = infra.materialize_coalition_bank(X_tr, y_tr, sellers, arch, continuous_indices=cont, seed=seed)
            assert bank.cache_hit, f"Expected cached bank for {dataset} {kind} {seed} {arch}"
            eng = infra.CompiledCoalitionBank(bank, device="auto", workers=workers)
            p_val, h_val = unmasked(eng, X_val, "dev_val")
            _, h_ref = unmasked(eng, X_ref, "dev_ref")

            # Load cached Track I & Track II + evaluate Gaussian Bolstering
            t1_key = digest(bank.signature, q_tag)
            t1_path = READONLY_MASKED_CACHE_DIR / f"{t1_key}.npz"
            if t1_path.exists():
                with np.load(t1_path, allow_pickle=False) as z1:
                    mp_sem = z1["hard"][:, : k_t1 * len(X_val)].reshape(255, k_t1, len(X_val))
            else:
                mp_sem = _fast_hard_predict(bank, eng, q_t1, is_cpu_only=is_cpu_only, workers=workers)[
                    :, : k_t1 * len(X_val)
                ].reshape(255, k_t1, len(X_val))

            t2_path = READONLY_MASKED_CACHE_DIR / f"v3_t2_k16_{dataset}_{kind}_{seed}_{arch}.npz"
            if t2_path.exists():
                with np.load(t2_path, allow_pickle=False) as z2:
                    mp_int = z2["mp_t2"]
            else:
                mp_int = _parallel_internal_kfold_hard(
                    bank, X_val, (spec if dataset == "cifar10" else None), n_folds=16, seed=20261202, workers=workers
                )

            mp_g = _fast_hard_predict(bank, eng, q_gauss, is_cpu_only=is_cpu_only, workers=workers).reshape(
                255, 16, len(X_val)
            )

            priors_c = {}
            u_ref_full_by_c = {}
            for contract in contracts:
                ri = compute_ref_oracle_and_test(h_ref, y_ref, halves, contract, n_classes)
                refs_store[contract][(kind, seed, arch)] = ri
                priors_c[contract] = float(ri["prior"])
                u_ref_full_by_c[contract] = utility_table(
                    pv3.eval_hard_utility_v3(h_ref, y_ref, contract, n_classes=n_classes), float(ri["prior"])
                )

            # 1. Parallel evaluation of ALL deployable estimators (zero D_ref passed to workers!)
            _WORK["bank_ctx"] = {
                "draws_map": draws_map,
                "h_val": h_val,
                "p_val": p_val,
                "y_val": y_val,
                "mp_sem": mp_sem,
                "mp_g": mp_g,
                "mp_int": mp_int,
                "n_classes": n_classes,
                "priors": priors_c,
                "primary_probe_key": "sem",
            }
            d_tasks = [(c_n, b_n, r_id) for c_n in contracts for b_n in (50, 100, 200) for r_id in range(8)]
            collected: dict[tuple[str, int], list[tuple[int, dict[str, np.ndarray], dict[str, np.ndarray]]]] = defaultdict(list)
            try:
                with ProcessPoolExecutor(min(workers, 24), mp_context=get_context("fork")) as pool:
                    for c_n, b_n, r_id, phis_r, sigs_r in pool.map(_draw_worker, d_tasks, chunksize=2):
                        collected[(c_n, b_n)].append((r_id, phis_r, sigs_r))
            finally:
                _WORK.clear()

            # 2. Assemble deployable draws + compute post-hoc Oracle bounds strictly outside deployable path
            for (c_n, b_n), items in collected.items():
                items.sort(key=lambda t: t[0])
                for m_k in items[0][1]:
                    raw_draws[(c_n, b_n, m_k)][(kind, seed, arch)] = np.stack([it[1][m_k] for it in items])

                sigs_list = [it[2] for it in items]
                ora_dict = compute_oracle_bounds_for_bank(
                    sigs_list,
                    u_ref_full_by_c[c_n],
                    refs_store[c_n][(kind, seed, arch)]["phi_ref"],
                    priors_c[c_n],
                )
                for ora_k, ora_arr in ora_dict.items():
                    raw_draws[(c_n, b_n, ora_k)][(kind, seed, arch)] = ora_arr

        print(f"  [Diag-1] {dataset} market ({kind}, {seed}) finished ({perf_counter() - t0:.1f}s)", flush=True)

    matrix = _evaluate_dataset_matrix(dataset, raw_draws, refs_store, sorted_markets, primary_dual_name="MaskVal_Sem_Dual")
    out = {"elapsed_sec": float(perf_counter() - t0), "primary_locked_dual": "MaskVal_Sem_Dual", "matrix": matrix}
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / f"diag1_{dataset}.json").write_text(json.dumps(out))
    return out


def run_text_dev_benchmark(
    *,
    is_cpu_only: bool,
    workers: int = 24,
    ckpt_dir: Path | None = None,
) -> dict[str, Any]:
    dataset = "newsgroups4_minilm_dev"
    if ckpt_dir is not None:
        cf = ckpt_dir / f"diag1_{dataset}.json"
        if cf.exists():
            print(f"[Diag-1] Loaded scratch checkpoint for {dataset}", flush=True)
            return json.loads(cf.read_text())

    t0 = perf_counter()
    _, all_y, _ = _load_nonblind_20newsgroups_4topic()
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
    y_train, y_val, y_ref = all_y[tr_idx], all_y[val_idx], all_y[ref_idx]

    if not READONLY_TEXT_ENC_NPZ.exists():
        raise FileNotFoundError(f"Missing cached MiniLM embeddings: {READONLY_TEXT_ENC_NPZ}")
    with np.load(READONLY_TEXT_ENC_NPZ, allow_pickle=False) as zf:
        X_train = zf["X_train"]
        X_val = zf["X_val"]
        X_ref = zf["X_ref"]
        views_text_2000 = zf["views_text_2000"]

    spec_text = pv3.DatasetSpecV3(
        name=dataset,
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
    q_t1 = views_text_2000.reshape(-1, 384)
    halves = split_dev_ref(y_ref)
    draws_map = {
        b: pv3.natural_disjoint_val_draws(len(X_val), b, max_draws=10, base_bucket_size=200, seed=20261202)
        for b in (50, 100, 200)
    }
    contracts = ("macro_f1", "accuracy")
    sorted_markets = sorted(product(("quantity", "label"), (202601, 202602, 202603)))

    raw_draws: dict[tuple[str, int, str], dict[tuple[str, int, str], np.ndarray]] = defaultdict(dict)
    refs_store: dict[str, dict[tuple[str, int, str], dict[str, Any]]] = defaultdict(dict)

    for kind, seed in sorted_markets:
        sellers, _ = infra.guarded_market(
            y_train, seed, kind, mode="dev", dataset="synthetic", m=8, per_seller=200, minimum=20
        )
        X_mkt = X_train[np.concatenate(sellers)]
        q_gauss = make_market_gaussian_bolstering_masker(
            X_mkt, n_views=16, sigma=1.0 / math.sqrt(15.0), seed=20261202
        )(X_val).reshape(-1, 384)
        q_both = np.concatenate([q_t1, q_gauss], axis=0)
        b_sp = len(q_t1)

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
            p_val, h_val = _fast_evaluate(bank, eng, X_val, is_cpu_only=is_cpu_only, workers=workers)
            h_ref = _fast_hard_predict(bank, eng, X_ref, is_cpu_only=is_cpu_only, workers=workers)
            h_both = _fast_hard_predict(bank, eng, q_both, is_cpu_only=is_cpu_only, workers=workers)
            mp_sem = h_both[:, :b_sp].reshape(255, 8, len(X_val))
            mp_g = h_both[:, b_sp:].reshape(255, 16, len(X_val))
            mp_int = _parallel_internal_kfold_hard(bank, X_val, spec_text, n_folds=16, seed=20261202, workers=workers)

            priors_c = {}
            u_ref_full_by_c = {}
            for contract in contracts:
                ri = compute_ref_oracle_and_test(h_ref, y_ref, halves, contract, 4)
                refs_store[contract][(kind, seed, arch)] = ri
                priors_c[contract] = float(ri["prior"])
                u_ref_full_by_c[contract] = utility_table(
                    pv3.eval_hard_utility_v3(h_ref, y_ref, contract, n_classes=4), float(ri["prior"])
                )

            # Note: on Text, locked primary operator is Track II (`MaskVal-Int`, `primary_probe_key="int"`)!
            _WORK["bank_ctx"] = {
                "draws_map": draws_map,
                "h_val": h_val,
                "p_val": p_val,
                "y_val": y_val,
                "mp_sem": mp_sem,
                "mp_g": mp_g,
                "mp_int": mp_int,
                "n_classes": 4,
                "priors": priors_c,
                "primary_probe_key": "int",
            }
            d_tasks = [(c_n, b_n, r_id) for c_n in contracts for b_n in (50, 100, 200) for r_id in range(10)]
            collected: dict[tuple[str, int], list[tuple[int, dict[str, np.ndarray], dict[str, np.ndarray]]]] = defaultdict(list)
            try:
                with ProcessPoolExecutor(min(workers, 24), mp_context=get_context("fork")) as pool:
                    for c_n, b_n, r_id, phis_r, sigs_r in pool.map(_draw_worker, d_tasks, chunksize=2):
                        collected[(c_n, b_n)].append((r_id, phis_r, sigs_r))
            finally:
                _WORK.clear()

            for (c_n, b_n), items in collected.items():
                items.sort(key=lambda t: t[0])
                for m_k in items[0][1]:
                    raw_draws[(c_n, b_n, m_k)][(kind, seed, arch)] = np.stack([it[1][m_k] for it in items])

                sigs_list = [it[2] for it in items]
                ora_dict = compute_oracle_bounds_for_bank(
                    sigs_list,
                    u_ref_full_by_c[c_n],
                    refs_store[c_n][(kind, seed, arch)]["phi_ref"],
                    priors_c[c_n],
                )
                for ora_k, ora_arr in ora_dict.items():
                    raw_draws[(c_n, b_n, ora_k)][(kind, seed, arch)] = ora_arr

        print(f"  [Diag-1] {dataset} market ({kind}, {seed}) finished ({perf_counter() - t0:.1f}s)", flush=True)

    matrix = _evaluate_dataset_matrix(dataset, raw_draws, refs_store, sorted_markets, primary_dual_name="MaskVal_Int_Dual")
    out = {"elapsed_sec": float(perf_counter() - t0), "primary_locked_dual": "MaskVal_Int_Dual", "matrix": matrix}
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / f"diag1_{dataset}.json").write_text(json.dumps(out))
    return out


def verify_parity_against_locked_v2_jsons(results_by_ds: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Verify `< 1e-9` parity on all overlapping baselines against `m8_supplements.json` and `r2b_shift_and_bolstering.json`."""
    name_map_m8 = {
        "Clean_Hard": "Clean_Hard",
        "Soft_Metric": "Soft_Metric",
        "Col_Only_LOCO_EB": "Col_Only_LOCO_EB",
        "Soft_LOCO_EB": "Soft_LOCO_EB",
        "MaskVal_Sem_Row": "Row_Only_Mask_Pure",
        "MaskVal_G_Row": "Gaussian_Bolstering_Row",
        "MaskVal_Int_Row": "TrackII_Row_Pure_K16",
        "MaskVal_Sem_Dual": "MaskVal_Dual_Axis",
        "MaskVal_G_Dual": "Gaussian_Bolstering_Dual",
        "MaskVal_Int_Dual": "TrackII_Dual_Internal_K16",
        "MaskVal_Joint_Soft": "MaskVal_Joint_Soft",
    }
    m8_data = json.loads((READONLY_V2_RESULTS_DIR / "m8_supplements.json").read_text())
    r2b_data = json.loads((READONLY_V2_RESULTS_DIR / "r2b_shift_and_bolstering.json").read_text())

    max_diffs = {"adult": 0.0, "cifar10": 0.0, "newsgroups4_minilm_dev": 0.0}
    for ds_k in ("adult", "cifar10"):
        ref_lk = {
            (r["contract"], int(r["budget"]), r["method"]): r
            for r in m8_data[ds_k]["unified_matrix"]
        }
        for row in results_by_ds[ds_k]["matrix"]:
            m_src = name_map_m8.get(row["method"])
            if m_src is None:
                continue
            key = (row["contract"], int(row["budget"]), m_src)
            if key in ref_lk:
                for col in ("spearman", "pcc", "cross_arch_diff_pcc"):
                    d = abs(float(row[col]) - float(ref_lk[key][col]))
                    assert d < 1e-9, f"Parity mismatch on {ds_k} {key} {col}: {d}"
                    max_diffs[ds_k] = max(max_diffs[ds_k], d)

    txt_name_map = {
        "Clean_Hard": "Clean_Hard",
        "Col_Only_LOCO_EB": "Col_Only_LOCO_EB",
        "Soft_LOCO_EB": "Soft_LOCO_EB",
        "MaskVal_Sem_Row": "Row_Only_TrackI",
        "MaskVal_G_Row": "Gaussian_Bolstering_Row",
        "MaskVal_Sem_Dual": "MaskVal_Dual_Axis",
        "MaskVal_G_Dual": "Gaussian_Bolstering_Dual",
        "MaskVal_Int_Dual": "TrackII_Dual_Internal_K16",
    }
    txt_lk = {
        (r["contract"], int(r["budget"]), r["method"]): r
        for r in r2b_data["text_dev_bolstering"]
    }
    for row in results_by_ds["newsgroups4_minilm_dev"]["matrix"]:
        m_src = txt_name_map.get(row["method"])
        if m_src is None:
            continue
        key = (row["contract"], int(row["budget"]), m_src)
        if key in txt_lk:
            for col in ("spearman", "pcc", "cross_arch_diff_pcc"):
                d = abs(float(row[col]) - float(txt_lk[key][col]))
                assert d < 1e-9, f"Text parity mismatch on {key} {col}: {d}"
                max_diffs["newsgroups4_minilm_dev"] = max(max_diffs["newsgroups4_minilm_dev"], d)

    return max_diffs


def main() -> None:
    _verify_zero_blind_audit_logs("before_diag1")
    infra.configure_single_thread_blas()
    hw = infra.probe_hardware(force_refresh=True)
    plan = infra.resolve_execution_plan("auto")
    is_cpu_only = not hw.gpu_available
    workers = min(hw.physical_cores, 24)

    t_start = perf_counter()
    print(
        f"[Diag-1] Starting Oracle Headroom, W*Sigma*W^T Estimation & Mechanism Isolation "
        f"(gpu_available={hw.gpu_available}, devices={plan.devices}, cpu_workers={workers}, gpu_error={hw.gpu_error!r})",
        flush=True,
    )

    results_by_ds = {
        "adult": run_tabular_or_vision_dev_benchmark("adult", is_cpu_only=is_cpu_only, workers=workers, ckpt_dir=SCRATCH_CKPT_DIR),
        "cifar10": run_tabular_or_vision_dev_benchmark("cifar10", is_cpu_only=is_cpu_only, workers=workers, ckpt_dir=SCRATCH_CKPT_DIR),
        "newsgroups4_minilm_dev": run_text_dev_benchmark(is_cpu_only=is_cpu_only, workers=workers, ckpt_dir=SCRATCH_CKPT_DIR),
    }

    parity_diffs = verify_parity_against_locked_v2_jsons(results_by_ds)
    _verify_zero_blind_audit_logs("after_diag1")

    raw_payload = {
        "protocol": {
            "experiment": "diag1_oracle_and_wspace",
            "access_mode": "dev",
            "blind_datasets_touched": 0,
            "blind_audit_logs_verified_absent": True,
            "deployable_oracle_architectural_isolation": True,
            "hardware": {
                "gpu_available": bool(hw.gpu_available),
                "gpu_devices": list(hw.gpu_devices),
                "gpu_details": list(hw.gpu_details),
                "gpu_probe_status_or_error": str(hw.gpu_error) if hw.gpu_error else "ok",
                "execution_plan_devices": list(plan.devices),
                "physical_cores": int(hw.physical_cores),
                "logical_cores": int(hw.logical_cores),
                "cpu_workers_capped": int(workers),
            },
            "parity_max_abs_diff_vs_locked_v2": parity_diffs,
            "method_registry": {
                k: {"family": fam, "is_oracle": bool(is_ora)}
                for k, (fam, is_ora) in METHOD_REGISTRY.items()
            },
            "total_elapsed_sec": float(perf_counter() - t_start),
        },
        "benchmarks": results_by_ds,
    }

    clean_payload = _sanitize_nonfinite_to_none(raw_payload)
    _assert_clean_keys_recursive(clean_payload)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "diag1_oracle_and_wspace.json"
    serialized = json.dumps(clean_payload, indent=2, allow_nan=False) + "\n"
    out_json.write_text(serialized, encoding="utf-8")

    print(
        f"[Diag-1] COMPLETED & AUDITED in {clean_payload['protocol']['total_elapsed_sec']:.2f}s "
        f"-> {out_json} ({len(serialized) / (1024 * 1024):.2f} MB), parity={parity_diffs}",
        flush=True,
    )


if __name__ == "__main__":
    main()
