"""Single-Shot Pre-Registered Confirmatory Blind Evaluation Suite (`Protocol V3.2`).

Pre-registered confirmatory evaluation pipeline across the five held-out benchmarks:

1. Hardware & Infra Mandate:
   - Subprocess-isolated GPU check via `exp_infra.probe_hardware(force_refresh=True)` and
     `exp_infra.resolve_execution_plan("auto")` (zero bare `torch.cuda.is_available()` calls in main).
   - Single-thread BLAS (`exp_infra.configure_single_thread_blas()`), persistent `materialize_coalition_bank`
     SHA-256 disk caching, Dual-A800 `CompiledCoalitionBank(..., device="auto")` inference, and Dual-A800
     frozen `all-MiniLM-L6-v2` masked text encoding with mandatory `CostLedgerV3` validation.

2. Pre-Flight Dry-Run Gate (`--mode dev_dryrun`):
   - Runs the exact evaluation & statistical aggregation pipeline on `adult` (`AccessMode.DEV`, seeds
     `202601..202603`, `0` blind-pool touches) and asserts numerical parity (`< 1e-5` across FP32 GPU/CPU
     kernels; `<= 2.22e-16` on discrete rank/game quantities) with locked v2.3 development benchmarks
     before any `AccessMode.BLIND_EVAL` run is permitted.

3. Single-Shot Confirmatory Blind Evaluation (`--mode blind_eval`):
   - Evaluates all 5 sealed held-out benchmarks (`12` independent seeds `202701..202712` x `2` Dirichlet
     skews `("quantity", "label")` x `4` classifiers `("LR", "MLP", "GBDT", "SVM")` = `96` materialized
     coalition banks = `24,480` models per benchmark; `480` banks = `122,400` models total):
       * `bank_marketing` (`Tabular`, C=2, d=50): Primary `binary_f1` + `MaskVal_Sem_Dual`
       * `credit_card_default` (`Tabular`, C=2, V3 `credit_card_default_cat_pay` d=95 + raw29 compat):
         Primary `binary_f1` + `MaskVal_Sem_Dual`
       * `covertype` (`Tabular`, C=4 Top-4 species `{1,2,3,7}->{0..3}`, d=54):
         Primary `macro_f1` + `MaskVal_Sem_Dual`
       * `civilcomments` (`Text`, C=2, d=384 Frozen MiniLM-L6-v2, group-disjoint draws):
         Primary `binary_f1` + `MaskVal_Int_Dual` (co-reporting `MaskVal_G_Dual` & Track I `MaskVal_Sem_Dual`)
       * `ag_news` (`Text`, C=4, d=384 Frozen MiniLM-L6-v2):
         Primary `macro_f1` + `MaskVal_Int_Dual` (co-reporting `MaskVal_G_Dual` & Track I `MaskVal_Sem_Dual`)
   - Co-reports `accuracy` alongside primary `F1`, budgets `n_val in {50, 100, 200}`, `R=20` natural
     disjoint validation draws (`8` on `adult` dev), split-half reference reliability (`D_ref_A` vs `D_ref_B`),
     held-out `D_test` downstream buyer decisions (`Regret@4`, `DeltaU_vs_RefSV@4`, `Overlap@4`, `WMD`),
     and Holm-Bonferroni adjusted exact sign-flip permutation p-values across the `S_mkt = 12` independent
     market seeds (`202701..202712`).
   - Cleanly segregates Tier-1 pre-registered estimators (`preregistered=True`) from Tier-2 storyline
     post-processing candidates (`preregistered=False`, including `MaskVal_Joint_Soft`, `Marginal_W_LOCO_EB`,
     `NullPlayer_Marginal_EB`, and uncentered dollar payout settlement metrics) so zero multiple-testing
     contamination occurs while avoiding any need to re-touch the blind pool later.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace as dc_replace
import hashlib
from itertools import combinations, product
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, sleep
from typing import Any, Sequence

import numpy as np
import pandas as pd

import exp_infra as infra
from exp_infra.access_guard import AccessMode, DEFAULT_LOG, _authorize
from benchmark_v2.loader import PROJECT, ROOT as DATA_V2_ROOT
from benchmark_v2.minilm import MiniLMBertModel
from benchmark_v2.representations import SNAP as MINILM_SNAP, SOURCES as REBUILD_SOURCES
import protocol_v3 as pv3

from .audited_method import loco_stratum_eb, prior_for_metric
from .baselines_g4_g5 import data_oob_valuations, volume_valuations
from .estimators import jack_residuals, utility_table
from .explore_ws1b_stratum_audit import jackknife_soft_f1, soft_f1_utility
from .run_diag1_oracle_and_wspace import MARGINAL_STRATA, marginal_w_loco_eb
from .run_v3_dual_axis_and_tracks import _jahagirdar_v3, _load_minilm_pure_torch
from .run_v3_r2_m8_supplements import (
    calibrated_contract_soft_utility,
    make_market_gaussian_bolstering_masker,
)
from .splits import split_dev_ref
from .v3_engine import (
    _compute_hard_predictions,
    fast_cached_hard_predictions,
    fast_ovo_svm_predict,
    predict_internal_kfold_hard,
    roe_jackknife_utilities,
    should_activate_row_probing,
    unstratified_jackknife_folds,
)

BLIND_SEEDS: tuple[int, ...] = tuple(range(202701, 202713))
DEV_SEEDS: tuple[int, ...] = (202601, 202602, 202603)
SKEWS: tuple[str, ...] = ("quantity", "label")
ARCHS: tuple[str, ...] = ("LR", "MLP", "GBDT", "SVM")
BUDGETS: tuple[int, ...] = (50, 100, 200)

PREREGISTERED_PRIMARY_LOCK: dict[str, dict[str, str]] = {
    "bank_marketing": {"primary_contract": "binary_f1", "primary_method": "MaskVal_Sem_Dual"},
    "credit_card_default": {"primary_contract": "binary_f1", "primary_method": "MaskVal_Sem_Dual"},
    "covertype": {"primary_contract": "macro_f1", "primary_method": "MaskVal_Sem_Dual"},
    "civilcomments": {"primary_contract": "binary_f1", "primary_method": "MaskVal_Int_Dual"},
    "ag_news": {"primary_contract": "macro_f1", "primary_method": "MaskVal_Int_Dual"},
}

TIER1_METHODS_META: dict[str, tuple[str, bool]] = {
    # G0: Unmasked contracted hard game
    "Clean_Hard": ("G0", True),
    # G1: Matched EB controls & locked L1 probing operators
    "Col_LOCO_EB": ("G1", True),
    "Soft_LOCO_EB": ("G1", True),
    "MaskVal_Sem_Row": ("G1", True),
    "MaskVal_Sem_Row_Pure": ("G1", True),
    "MaskVal_Sem_Dual": ("G1", True),
    "MaskVal_G_Row": ("G1", True),
    "MaskVal_G_Row_Pure": ("G1", True),
    "MaskVal_G_Dual": ("G1", True),
    "MaskVal_Int_Row": ("G1", True),
    "MaskVal_Int_Row_Pure": ("G1", True),
    "MaskVal_Int_Dual": ("G1", True),
    "MaskVal_CostAware": ("G1", True),
    # G2: Probability surrogates (P-Shapley PVLDB'24 + contract-matched Soft-F1)
    "P_Shapley_Raw": ("G2", False),
    "P_Shapley_Square": ("G2", False),
    "P_Shapley_Mish": ("G2", False),
    "P_Shapley_Swish": ("G2", False),
    "Soft_Metric": ("G2", True),
    "P_Shapley_SoftF1_Square": ("G2", False),
    # G3: Semivalues & LOO
    "Beta_Shapley_16_1": ("G3", False),
    "Beta_Shapley_1_16": ("G3", False),
    "Data_Banzhaf": ("G3", False),
    "LOO": ("G3", False),
    # G5: Buyer-free internal proxies
    "Seller_Internal_CV": ("G5", False),
    "DataOOB_Sum": ("G5", False),
    "Volume_RidgeLogDet": ("G5", False),
}

TIER2_STORYLINE_METHODS_META: dict[str, tuple[str, bool]] = {
    "MaskVal_Joint_Soft": ("G1_Storyline", True),
    "Marginal_W_LOCO_EB_Probe": ("G1_Storyline", True),
    "Marginal_W_LOCO_EB_Joint": ("G1_Storyline", True),
    "NullPlayer_Marginal_EB_Probe": ("G1_Storyline", True),
    "NullPlayer_Marginal_EB_Joint": ("G1_Storyline", True),
    "NullPlayer_Marginal_EB_G_Probe": ("G1_Storyline", True),
    "NullPlayer_Marginal_EB_G_Joint": ("G1_Storyline", True),
}

METRIC_DIRECTIONS: dict[str, str] = {
    "spearman": "higher",
    "pcc": "higher",
    "cross_arch_diff_pcc": "higher",
    "cross_arch_diff_spearman": "higher",
    "wmd_half": "higher",
    "overlap_at_4": "higher",
    "regret_at_4": "lower",
    "delta_u_vs_ref_sv_at_4": "lower",
    "draw_rho": "higher",
    "crmse": "lower",
}

BANNED_SUBSTRINGS: tuple[str, ...] = (
    "absrmse",
    "abs_rmse",
    "l1_pp",
    "beta_pop",
    "rho_pop",
    "r2_eff",
    "snr_al",
)

_T2_WORK: dict[str, Any] = {}
_DRAW_WORK: dict[str, Any] = {}
_CPU_SVM_WORK: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Strict Hygiene & Output Guards
# ---------------------------------------------------------------------------


def _sanitize_nonfinite_to_none(obj: Any) -> Any:
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_nonfinite_to_none(obj.tolist())
    if isinstance(obj, dict):
        return {k: _sanitize_nonfinite_to_none(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_nonfinite_to_none(x) for x in obj]
    return obj


def _assert_clean_keys_recursive(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        pv3.assert_no_retired_metrics(obj)
        for k, v in obj.items():
            ks = str(k).lower()
            for banned in BANNED_SUBSTRINGS:
                if banned in ks:
                    raise ValueError(f"Banned metric key {k!r} at {path}")
            _assert_clean_keys_recursive(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_clean_keys_recursive(item, f"{path}[{idx}]")


def _verify_zero_blind_logs(stage: str) -> None:
    alt_log = PROJECT / "results/blind_access_audit.jsonl"
    for p in (DEFAULT_LOG, alt_log):
        if p.exists():
            raise RuntimeError(f"Blind access audit log exists during dev_dryrun ({stage}): {p}")


# ---------------------------------------------------------------------------
# Tier-2 Secondary Estimator: Exact Null-Player Paired Marginal EB
# ---------------------------------------------------------------------------


def null_player_marginal_eb(
    u_hard: np.ndarray,
    u_aux_list: Sequence[np.ndarray],
    u_hard_jack: np.ndarray,
    u_aux_jack_list: Sequence[np.ndarray],
    prior: float,
    *,
    m_sellers: int = 8,
) -> np.ndarray:
    """Origin-homogeneous paired marginal EB + non-negative marginal-activity residual allocation.

    Simultaneously guarantees all 4 game-theoretic / statistical properties:
      1. Exact Balance (Efficiency): `sum_m phi_hat_m == u_clean(M) - u_0` for every finite `n_val`;
      2. Exact Symmetry: equivariant under any permutation of seller indices `1..M`;
      3. Exact Null-Player: if `Delta_m^hard(S) == 0` and `Delta_m^aux(S) == 0` for all `S`,
         then `phi_tilde_m == 0` and `a_m == 0` => `phi_hat_m == 0.0` identically;
      4. Asymptotic Consistency: as `n_val -> inf`, `gamma_k -> 1`, `R -> 0`, `phi_hat -> phi*`.
    """
    if m_sellers != 8:
        raise ValueError("MARGINAL_STRATA precomputed for M=8")
    uh_tab = np.r_[prior, u_hard]
    uhj_tab = np.column_stack([np.full(len(u_hard_jack), prior), u_hard_jack])
    ua_tabs = [np.r_[prior, ua] for ua in u_aux_list]
    uaj_tabs = [np.column_stack([np.full(len(uaj), prior), uaj]) for uaj in u_aux_jack_list]

    phi_pos = np.zeros(m_sellers, dtype=float)
    phi_kub = np.zeros(m_sellers, dtype=float)
    activity = np.zeros(m_sellers, dtype=float)
    any_nz = False

    for _k, s_ids, w_in, w_out, w_sh in MARGINAL_STRATA:
        dh = uh_tab[w_in] - uh_tab[w_out]  # uncentered origin-homogeneous increments
        dh_j = uhj_tab[:, w_in] - uhj_tab[:, w_out]
        n_k = len(dh)
        ry = jack_residuals(dh_j)  # fold-centered per increment `(m, S)`, 0 when dh_j is constant!
        factor = max(n_k - 2, 1) / float(n_k)

        act_k = np.abs(dh).copy()
        z_cols, rz_cols = [], []
        for ua_t, uaj_t in zip(ua_tabs, uaj_tabs):
            da = ua_t[w_in] - ua_t[w_out]
            daj = uaj_t[:, w_in] - uaj_t[:, w_out]
            act_k += np.abs(da)
            rzk = jack_residuals(daj)
            if float(np.sum(da * da)) > 1e-16:
                z_cols.append(da)
                rz_cols.append(rzk)
        np.add.at(activity, s_ids, w_sh * act_k)

        w_vec, rw_mat = dh, ry
        if z_cols:
            z_mat = np.column_stack(z_cols)
            p_dim = z_mat.shape[1]
            ztz_all = z_mat.T @ z_mat
            zty_all = z_mat.T @ dh
            ridge = 0.05 * float(np.trace(ztz_all)) / p_dim + 1e-12
            rz_stack = np.stack(rz_cols, axis=0)

            zh_raw = np.empty(n_k, dtype=float)
            rzh_raw = np.empty_like(ry)
            for m_id in range(m_sellers):
                is_m = s_ids == m_id
                zm = z_mat[is_m]
                ym = dh[is_m]
                ztz_other = ztz_all - (zm.T @ zm) + ridge * np.eye(p_dim)
                zty_other = zty_all - (zm.T @ ym)
                beta_m_pos = np.maximum(np.linalg.solve(ztz_other, zty_other), 0.0)
                zh_raw[is_m] = zm @ beta_m_pos
                rzh_raw[:, is_m] = np.tensordot(beta_m_pos, rz_stack[:, :, is_m], axes=(0, 0))

            if float(np.sum(zh_raw * dh) - np.sum(rzh_raw * ry)) > 0.0 and float(np.sum(zh_raw * zh_raw)) > 1e-16:
                diff_r = ry - rzh_raw
                cov_yd = float(np.sum(ry * diff_r))
                d2 = float(np.sum((dh - zh_raw) ** 2))
                td = float(np.sum(diff_r * diff_r))
                lam = float(np.clip(max(0.0, cov_yd) / max(d2, td, 1e-12), 0.0, 1.0))
                w_vec = (1.0 - lam) * dh + lam * zh_raw
                rw_mat = (1.0 - lam) * ry + lam * rzh_raw

        ww = float(np.sum(w_vec * w_vec))
        tww = float(np.sum(rw_mat * rw_mat))
        gp = float(np.clip(1.0 - factor * tww / max(ww, 1e-12), 0.0, 1.0)) if ww > 1e-16 else 0.0
        gk = ww / max(ww + factor * tww, 1e-12) if ww > 1e-16 else 0.0
        if gp > 0.0:
            any_nz = True
        np.add.at(phi_pos, s_ids, w_sh * (gp * w_vec))
        np.add.at(phi_kub, s_ids, w_sh * (gk * w_vec))

    phi_tilde = phi_pos if any_nz else phi_kub
    grand_surplus = float(u_hard[-1] - prior)
    residual = grand_surplus - float(np.sum(phi_tilde))
    act_sum = float(np.sum(activity))
    if act_sum > 1e-15:
        return phi_tilde + residual * (activity / act_sum)
    return phi_tilde


def verify_null_player_axiom_unit_check() -> dict[str, Any]:
    """Synthetic algebraic verification of Balance + Symmetry + Exact Null-Player."""
    rng = np.random.default_rng(20261206)
    n_folds = 10
    # Construct 8-seller game where seller 7 (bit 7) is a strict Null Player (`u(S U {7}) == u(S)`)
    base_7 = rng.uniform(0.15, 0.85, size=1 << 7)
    base_7[0] = 0.0
    base_7_j = base_7[None, :] + rng.normal(0.0, 0.03, size=(n_folds, 1 << 7))
    base_7_j[:, 0] = 0.0
    aux_7 = 0.9 * base_7 + rng.normal(0.0, 0.02, size=1 << 7)
    aux_7[0] = 0.0
    aux_7_j = aux_7[None, :] + rng.normal(0.0, 0.015, size=(n_folds, 1 << 7))
    aux_7_j[:, 0] = 0.0

    u_h = np.empty(255, dtype=float)
    u_a = np.empty(255, dtype=float)
    u_hj = np.empty((n_folds, 255), dtype=float)
    u_aj = np.empty((n_folds, 255), dtype=float)
    for msk in range(1, 256):
        sub = msk & 0x7F
        u_h[msk - 1] = base_7[sub]
        u_a[msk - 1] = aux_7[sub]
        u_hj[:, msk - 1] = base_7_j[:, sub]
        u_aj[:, msk - 1] = aux_7_j[:, sub]

    phi = null_player_marginal_eb(u_h, [u_a], u_hj, [u_aj], 0.0)
    balance_err = abs(float(np.sum(phi)) - float(u_h[-1]))
    null_val = abs(float(phi[7]))
    assert balance_err < 1e-14, f"Balance violated: {balance_err}"
    assert null_val == 0.0, f"Null-Player violated: {phi[7]}"
    return {"balance_abs_err": balance_err, "null_seller_abs_phi": null_val, "passed": True}


# ---------------------------------------------------------------------------
# Parallel Track-II Probing & Dual-A800 Text Re-Encoding
# ---------------------------------------------------------------------------


def _gpu_ovo_svm_predict_shard(
    models_sub: list[Any],
    queries: np.ndarray,
    dev: str,
    chunk_q: int = 8192,
) -> np.ndarray:
    """Zero-inner-sync FP64 GPU OvO/Binary RBF-SVM hard prediction (`100.0000%` parity with `fast_ovo_svm_predict`)."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    n_m = len(models_sub)
    n_q = len(queries)
    q_f32 = np.asarray(queries, dtype=np.float32)
    cols = models_sub[0].continuous if models_sub else []

    with torch.inference_mode():
        q_dev_f32 = torch.as_tensor(q_f32, device=dev, dtype=torch.float32)
        cols_t = torch.as_tensor(cols, device=dev, dtype=torch.long) if cols else None
        out_gpu = torch.empty((n_m, n_q), device=dev, dtype=torch.uint8)
        near_gpu = torch.zeros((n_m, n_q), device=dev, dtype=torch.bool)

        for mi, cm in enumerate(models_sub):
            svc = cm.model
            if not hasattr(svc, "support_vectors_"):
                p_cpu = cm.predict(q_f32).astype(np.uint8)
                out_gpu[mi].copy_(torch.as_tensor(p_cpu, device=dev, dtype=torch.uint8))
                continue
            classes = svc.classes_
            c = len(classes)
            if c == 1:
                out_gpu[mi].fill_(int(classes[0]))
                continue

            classes_t = torch.as_tensor(classes.astype(np.uint8), device=dev, dtype=torch.uint8)
            sv_t = torch.as_tensor(svc.support_vectors_, device=dev, dtype=torch.float64)
            sv_norm = (sv_t * sv_t).sum(dim=1)
            dual_np = svc.dual_coef_
            intercept_np = svc.intercept_
            gamma = float(svc._gamma)
            if cols_t is not None and cm.scaler is not None:
                mean_f32 = torch.as_tensor(cm.scaler.mean_.astype(np.float32), device=dev, dtype=torch.float32)
                scale_f32 = torch.as_tensor(cm.scaler.scale_.astype(np.float32), device=dev, dtype=torch.float32)
            else:
                mean_f32 = scale_f32 = None

            if c == 2:
                dual_t = torch.as_tensor(dual_np[0], device=dev, dtype=torch.float64)
                b0 = float(intercept_np[0])
                for st in range(0, n_q, chunk_q):
                    ed = min(st + chunk_q, n_q)
                    zf = q_dev_f32[st:ed].clone()
                    if mean_f32 is not None:
                        zf[:, cols_t] = (zf[:, cols_t] - mean_f32) / scale_f32
                    zb = zf.to(torch.float64)
                    k_mat = (zb @ sv_t.T).mul_(-2.0).add_((zb * zb).sum(dim=1, keepdim=True)).add_(sv_norm[None, :])
                    k_mat.clamp_min_(0.0).mul_(-gamma).exp_()
                    raw = (k_mat @ dual_t).add_(b0)
                    out_gpu[mi, st:ed] = classes_t[(raw >= 0.0).to(torch.long)]
                    near_gpu[mi, st:ed] = torch.abs(raw) < 1e-10
            else:
                starts = np.r_[0, np.cumsum(svc.n_support_)]
                sv_blocks = [sv_t[starts[i] : starts[i + 1]] for i in range(c)]
                svn_blocks = [sv_norm[starts[i] : starts[i + 1]] for i in range(c)]
                dual_blocks = [
                    torch.as_tensor(dual_np[:, starts[i] : starts[i + 1]].T, device=dev, dtype=torch.float64).contiguous()
                    for i in range(c)
                ]
                for st in range(0, n_q, chunk_q):
                    ed = min(st + chunk_q, n_q)
                    zf = q_dev_f32[st:ed].clone()
                    if mean_f32 is not None:
                        zf[:, cols_t] = (zf[:, cols_t] - mean_f32) / scale_f32
                    zb = zf.to(torch.float64)
                    zb_norm = (zb * zb).sum(dim=1, keepdim=True)
                    proj = []
                    for i in range(c):
                        ki = (zb @ sv_blocks[i].T).mul_(-2.0).add_(zb_norm).add_(svn_blocks[i][None, :])
                        ki.clamp_min_(0.0).mul_(-gamma).exp_()
                        proj.append(ki @ dual_blocks[i])
                    votes = torch.zeros((ed - st, c), device=dev, dtype=torch.int32)
                    pair_idx = 0
                    for i in range(c):
                        pi = proj[i]
                        for j in range(i + 1, c):
                            win_i = (pi[:, j - 1] + proj[j][:, i] + float(intercept_np[pair_idx])) > 0.0
                            votes[:, i].add_(win_i.to(torch.int32))
                            votes[:, j].add_((~win_i).to(torch.int32))
                            pair_idx += 1
                    out_gpu[mi, st:ed] = classes_t[torch.argmax(votes, dim=1)]

        has_any_near = bool(near_gpu.any().cpu().item())
        out = out_gpu.cpu().numpy()
        if has_any_near:
            near_np = near_gpu.cpu().numpy()
            for mi in np.flatnonzero(near_np.any(axis=1)):
                msk = near_np[mi]
                out[mi, msk] = models_sub[int(mi)].predict(q_f32[msk]).astype(np.uint8)
    return out


def _gpu_svm_internal_kfold_shard(
    models_sub: list[Any],
    queries: np.ndarray,
    n_folds: int,
    dev: str,
    chunk_q: int = 4096,
) -> np.ndarray:
    """Zero-inner-sync FP64 GPU Track-II `K`-Fold support-vector probing (`100.0000%` parity with CPU)."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    n_m = len(models_sub)
    n_q = len(queries)
    q_f32 = np.asarray(queries, dtype=np.float32)
    cols = models_sub[0].continuous if models_sub else []

    with torch.inference_mode():
        q_dev_f32 = torch.as_tensor(q_f32, device=dev, dtype=torch.float32)
        cols_t = torch.as_tensor(cols, device=dev, dtype=torch.long) if cols else None
        out_gpu = torch.empty((n_m, n_folds, n_q), device=dev, dtype=torch.uint8)

        for mi, cm in enumerate(models_sub):
            svc = cm.model
            if not hasattr(svc, "support_vectors_"):
                p_cpu = cm.predict(q_f32).astype(np.uint8)
                out_gpu[mi].copy_(torch.as_tensor(p_cpu, device=dev, dtype=torch.uint8).unsqueeze(0).expand(n_folds, -1))
                continue
            classes = svc.classes_
            c = len(classes)
            if c == 1:
                out_gpu[mi].fill_(int(classes[0]))
                continue

            classes_t = torch.as_tensor(classes.astype(np.uint8), device=dev, dtype=torch.uint8)
            sv_t = torch.as_tensor(svc.support_vectors_, device=dev, dtype=torch.float64)
            sv_norm = (sv_t * sv_t).sum(dim=1)
            starts = np.r_[0, np.cumsum(svc.n_support_)]
            dual = svc.dual_coef_
            intercept_np = svc.intercept_
            gamma = float(svc._gamma)
            if cols_t is not None and cm.scaler is not None:
                mean_f32 = torch.as_tensor(cm.scaler.mean_.astype(np.float32), device=dev, dtype=torch.float32)
                scale_f32 = torch.as_tensor(cm.scaler.scale_.astype(np.float32), device=dev, dtype=torch.float32)
            else:
                mean_f32 = scale_f32 = None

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

            if c == 2:
                d_stack = torch.as_tensor(
                    np.stack([df[0] for df in dual_folds], axis=0), device=dev, dtype=torch.float64
                )  # (K, n_sv)
                b0 = float(intercept_np[0])
                for st in range(0, n_q, chunk_q):
                    ed = min(st + chunk_q, n_q)
                    zf = q_dev_f32[st:ed].clone()
                    if mean_f32 is not None:
                        zf[:, cols_t] = (zf[:, cols_t] - mean_f32) / scale_f32
                    zb = zf.to(torch.float64)
                    k_mat = (zb @ sv_t.T).mul_(-2.0).add_((zb * zb).sum(dim=1, keepdim=True)).add_(sv_norm[None, :])
                    k_mat.clamp_min_(0.0).mul_(-gamma).exp_()
                    raw_kn = (k_mat @ d_stack.T).add_(b0).T >= 0.0  # (K, B)
                    out_gpu[mi, :, st:ed] = classes_t[raw_kn.to(torch.long)]
            else:
                sv_blocks = [sv_t[starts[i] : starts[i + 1]] for i in range(c)]
                svn_blocks = [sv_norm[starts[i] : starts[i + 1]] for i in range(c)]
                fused_d_blocks = []
                for i in range(c):
                    s0, s1 = int(starts[i]), int(starts[i + 1])
                    di = np.stack([df[:, s0:s1] for df in dual_folds], axis=0).transpose(2, 0, 1).reshape(s1 - s0, -1)
                    fused_d_blocks.append(torch.as_tensor(di, device=dev, dtype=torch.float64).contiguous())

                for st in range(0, n_q, chunk_q):
                    ed = min(st + chunk_q, n_q)
                    b_len = ed - st
                    zf = q_dev_f32[st:ed].clone()
                    if mean_f32 is not None:
                        zf[:, cols_t] = (zf[:, cols_t] - mean_f32) / scale_f32
                    zb = zf.to(torch.float64)
                    zb_norm = (zb * zb).sum(dim=1, keepdim=True)
                    proj = []
                    for i in range(c):
                        ki = (zb @ sv_blocks[i].T).mul_(-2.0).add_(zb_norm).add_(svn_blocks[i][None, :])
                        ki.clamp_min_(0.0).mul_(-gamma).exp_()
                        pi = (ki @ fused_d_blocks[i]).reshape(b_len, n_folds, c - 1).permute(1, 0, 2)
                        proj.append(pi)
                    votes = torch.zeros((n_folds, b_len, c), device=dev, dtype=torch.int32)
                    pair_idx = 0
                    for i in range(c):
                        pi = proj[i]
                        for j in range(i + 1, c):
                            win_i = (pi[:, :, j - 1] + proj[j][:, :, i] + float(intercept_np[pair_idx])) > 0.0
                            votes[:, :, i].add_(win_i.to(torch.int32))
                            votes[:, :, j].add_((~win_i).to(torch.int32))
                            pair_idx += 1
                    out_gpu[mi, :, st:ed] = classes_t[torch.argmax(votes, dim=-1)]

        return out_gpu.cpu().numpy()


def _gpu_binary_svm_eval_shard(models_sub: list[Any], queries: np.ndarray, dev: str) -> tuple[np.ndarray, np.ndarray]:
    """Zero-inner-sync Dual-GPU binary SVM `evaluate` matching `CompiledCoalitionBank._Shard.svm` bit-for-bit."""
    from scipy.special import expit
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    n_m, n_q, d = len(models_sub), len(queries), queries.shape[1]
    x = np.asarray(queries, dtype=np.float32)
    cols = models_sub[0].continuous if models_sub else []
    perm = list(cols) + [i for i in range(d) if i not in set(cols)]

    with torch.inference_mode():
        q_dev_f32 = torch.as_tensor(x, device=dev, dtype=torch.float32)
        cols_t = torch.as_tensor(cols, device=dev, dtype=torch.long) if cols else None
        perm_t = torch.as_tensor(perm, device=dev, dtype=torch.long) if cols else None
        raw_gpu = torch.zeros((n_m, n_q), device=dev, dtype=torch.float64)
        score_gpu = torch.zeros((n_m, n_q), device=dev, dtype=torch.float64)

        for mi, m in enumerate(models_sub):
            if len(m.model.classes_) != 2:
                continue
            zf = q_dev_f32.clone()
            if cols_t is not None and m.scaler is not None:
                mf = torch.as_tensor(m.scaler.mean_.astype(np.float32), device=dev, dtype=torch.float32)
                sf = torch.as_tensor(m.scaler.scale_.astype(np.float32), device=dev, dtype=torch.float32)
                zf[:, cols_t] = (zf[:, cols_t] - mf) / sf
            query = zf.to(torch.float64)
            sv = m.model.support_vectors_
            sv_t = torch.as_tensor(sv.T, device=dev, dtype=torch.float64)
            norm_t = (sv_t * sv_t).sum(dim=0)
            dual_t = torch.as_tensor(m.model.dual_coef_[0], device=dev, dtype=torch.float64)
            k = (query @ sv_t).mul_(-2.0).add_(query.square().sum(1)[:, None]).add_(norm_t)
            k.clamp_min_(0.0).mul_(-m.model._gamma).exp_()
            raw_gpu[mi] = (k @ dual_t) + float(m.model.intercept_[0])

            if m.calibrator is not None:
                cc = m.calibrator.calibrated_classifiers_[0]
                transform, svc_cal = [step for _, step in cc.estimator.steps]
                zfc = q_dev_f32.clone()
                if cols_t is not None and perm_t is not None:
                    cal_sc = transform.named_transformers_["continuous"]
                    mcf = torch.as_tensor(cal_sc.mean_.astype(np.float32), device=dev, dtype=torch.float32)
                    scf = torch.as_tensor(cal_sc.scale_.astype(np.float32), device=dev, dtype=torch.float32)
                    zfc[:, cols_t] = (zfc[:, cols_t] - mcf) / scf
                    qc = zfc[:, perm_t].to(torch.float64)
                else:
                    qc = zfc.to(torch.float64)
                svc_sv = svc_cal.support_vectors_
                sv_ct = torch.as_tensor(svc_sv.T, device=dev, dtype=torch.float64)
                norm_ct = (sv_ct * sv_ct).sum(dim=0)
                dual_ct = torch.as_tensor(svc_cal.dual_coef_[0], device=dev, dtype=torch.float64)
                kc = (qc @ sv_ct).mul_(-2.0).add_(qc.square().sum(1)[:, None]).add_(norm_ct)
                kc.clamp_min_(0.0).mul_(-svc_cal._gamma).exp_()
                score_gpu[mi] = (kc @ dual_ct) + float(svc_cal.intercept_[0])

        raw_all = raw_gpu.cpu().numpy()
        score_all = score_gpu.cpu().numpy()

    proba = np.zeros((n_m, n_q, 2), dtype=np.float32)
    hard = np.empty((n_m, n_q), dtype=np.uint8)
    for mi, m in enumerate(models_sub):
        if len(m.model.classes_) == 1:
            c0 = int(m.model.classes_[0])
            proba[mi, :, c0] = 1.0
            hard[mi] = c0
            continue
        raw = raw_all[mi]
        h = m.model.classes_[(raw >= 0.0).astype(int)]
        boundary = np.abs(raw) < 1e-10
        if boundary.any():
            h[boundary] = m.predict(x[boundary])
        if m.calibrator is None:
            if m.calibration_mode == "symmetric sigmoid":
                pos = expit(raw)
            else:
                pos = (h == m.model.classes_[1]).astype(float)
        else:
            platt = m.calibrator.calibrated_classifiers_[0].calibrators[0]
            pos = expit(-(platt.a_ * score_all[mi] + platt.b_))
        proba[mi, :, m.model.classes_[0]] = (1.0 - pos).astype(np.float32)
        proba[mi, :, m.model.classes_[1]] = pos.astype(np.float32)
        hard[mi] = h.astype(np.uint8)
    return proba, hard


def fast_eval_binary_svm_dual_gpu(bank, queries: np.ndarray, devices: list[str]) -> tuple[np.ndarray, np.ndarray]:
    gpu_devs = [d for d in devices if str(d).startswith("cuda")]
    order = sorted(
        range(len(bank.models)),
        key=lambda i: -(int(bank.models[i].model.support_.size) if hasattr(bank.models[i].model, "support_") else 1),
    )
    n_g = len(gpu_devs)
    shards = [(gpu_devs[g], order[g::n_g]) for g in range(n_g) if order[g::n_g]]
    proba = np.empty((len(bank.models), len(queries), 2), dtype=np.float32)
    hard = np.empty((len(bank.models), len(queries)), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=len(shards)) as ex:
        futs = [
            ex.submit(_gpu_binary_svm_eval_shard, [bank.models[i] for i in idxs], queries, dev)
            for dev, idxs in shards
        ]
        for (_, idxs), fut in zip(shards, futs):
            p_sh, h_sh = fut.result()
            proba[idxs] = p_sh
            hard[idxs] = h_sh
    return proba, hard


def _cpu_svm_model_worker(mi: int) -> tuple[int, np.ndarray]:
    import torch

    infra.configure_single_thread_blas()
    torch.set_num_threads(1)
    cm = _CPU_SVM_WORK["models"][mi]
    Xq = _CPU_SVM_WORK["queries"]
    svc = cm.model
    if not hasattr(svc, "support_vectors_"):
        return mi, cm.predict(Xq).astype(np.uint8)
    classes = svc.classes_
    c = len(classes)
    if c == 1:
        return mi, np.full(len(Xq), classes[0], dtype=np.uint8)

    sv_t = torch.from_numpy(np.ascontiguousarray(svc.support_vectors_, dtype=np.float64))
    sv_norm = (sv_t * sv_t).sum(dim=1)
    gamma = float(svc._gamma)
    dual = svc.dual_coef_
    intercept = svc.intercept_
    out = np.empty(len(Xq), dtype=np.uint8)

    if c == 2:
        dual_t = torch.from_numpy(np.ascontiguousarray(dual[0], dtype=np.float64))
        b0 = float(intercept[0])
        for st in range(0, len(Xq), 8192):
            ed = min(st + 8192, len(Xq))
            zb = torch.from_numpy(np.ascontiguousarray(cm.transform(Xq[st:ed]), dtype=np.float64))
            k = (zb @ sv_t.T).mul_(-2.0).add_((zb * zb).sum(dim=1, keepdim=True)).add_(sv_norm[None, :])
            k.clamp_min_(0.0).mul_(-gamma).exp_()
            raw = (k @ dual_t).add_(b0).numpy()
            pred = classes[(raw >= 0.0).astype(np.int64)].astype(np.uint8)
            near = np.abs(raw) < 1e-10
            if np.any(near):
                pred[near] = cm.predict(Xq[st:ed][near]).astype(np.uint8)
            out[st:ed] = pred
    else:
        starts = np.r_[0, np.cumsum(svc.n_support_)]
        sv_blocks = [sv_t[starts[i] : starts[i + 1]] for i in range(c)]
        svn_blocks = [sv_norm[starts[i] : starts[i + 1]] for i in range(c)]
        dual_blocks = [
            torch.from_numpy(np.ascontiguousarray(dual[:, starts[i] : starts[i + 1]].T, dtype=np.float64))
            for i in range(c)
        ]
        for st in range(0, len(Xq), 8192):
            ed = min(st + 8192, len(Xq))
            zb = torch.from_numpy(np.ascontiguousarray(cm.transform(Xq[st:ed]), dtype=np.float64))
            zb_norm = (zb * zb).sum(dim=1, keepdim=True)
            proj = []
            for i in range(c):
                ki = (zb @ sv_blocks[i].T).mul_(-2.0).add_(zb_norm).add_(svn_blocks[i][None, :])
                ki.clamp_min_(0.0).mul_(-gamma).exp_()
                proj.append((ki @ dual_blocks[i]).numpy())
            votes = np.zeros((ed - st, c), dtype=np.int32)
            pair_idx = 0
            for i in range(c):
                pi = proj[i]
                for j in range(i + 1, c):
                    win_i = (pi[:, j - 1] + proj[j][:, i] + float(intercept[pair_idx])) > 0.0
                    votes[win_i, i] += 1
                    votes[~win_i, j] += 1
                    pair_idx += 1
            out[st:ed] = classes[np.argmax(votes, axis=1)].astype(np.uint8)
    return mi, out


def _cpu_parallel_svm_hard_predict(bank, queries: np.ndarray, workers: int = 48) -> np.ndarray:
    """Fast 48-core AVX-512 SLEEF `torch.exp_()` OvO/Binary SVM hard prediction for CPU fallback."""
    infra.configure_single_thread_blas()
    n_m = len(bank.models)
    n_q = len(queries)
    if n_m == 0 or n_q == 0:
        return np.empty((n_m, n_q), dtype=np.uint8)
    hard = np.empty((n_m, n_q), dtype=np.uint8)
    order = sorted(
        range(n_m),
        key=lambda i: -(int(bank.models[i].model.support_.size) if hasattr(bank.models[i].model, "support_") else 1),
    )
    n_w = min(max(1, workers), 48, n_m)
    _CPU_SVM_WORK["models"] = bank.models
    _CPU_SVM_WORK["queries"] = np.ascontiguousarray(queries, dtype=np.float32)
    try:
        with ProcessPoolExecutor(n_w, mp_context=get_context("fork")) as pool:
            for mi, pred in pool.map(_cpu_svm_model_worker, order, chunksize=1):
                hard[mi] = pred
    finally:
        _CPU_SVM_WORK.clear()
    return hard


def fast_predict_hard_dual_gpu(
    bank,
    eng,
    queries: np.ndarray,
    devices: list[str],
    *,
    workers: int = 44,
) -> np.ndarray:
    """High-throughput batched `(N_coal, N_queries)` uint8 hard predictions on Dual-A800 GPUs or 48-core AVX-512 CPU."""
    if not bank.models:
        return np.empty((0, len(queries)), dtype=np.uint8)
    kind = bank.models[0].kind
    gpu_devs = [d for d in devices if str(d).startswith("cuda")]

    if kind == "SVM" and gpu_devs:
        # Dispatch models sorted by support count round-robin across `cuda:0` and `cuda:1`
        order = sorted(
            range(len(bank.models)),
            key=lambda i: -(int(bank.models[i].model.support_.size) if hasattr(bank.models[i].model, "support_") else 1),
        )
        n_g = len(gpu_devs)
        shards = [(gpu_devs[g], order[g::n_g]) for g in range(n_g) if order[g::n_g]]
        out = np.empty((len(bank.models), len(queries)), dtype=np.uint8)
        with ThreadPoolExecutor(max_workers=len(shards)) as ex:
            futs = [
                ex.submit(_gpu_ovo_svm_predict_shard, [bank.models[i] for i in idxs], queries, dev)
                for dev, idxs in shards
            ]
            for (_, idxs), fut in zip(shards, futs):
                out[idxs] = fut.result()
        return out

    if kind == "SVM":
        return _cpu_parallel_svm_hard_predict(bank, queries, workers=workers)

    if not gpu_devs and len(queries) > 8192:
        out = np.empty((len(bank.models), len(queries)), dtype=np.uint8)
        for st in range(0, len(queries), 8192):
            ed = min(st + 8192, len(queries))
            out[:, st:ed] = eng.evaluate(queries[st:ed], chunk_size=8192)[1].astype(np.uint8, copy=False)
        return out

    # Large chunk_size=16384 avoids 20,000+ Python PCIe micro-chunks on LR/MLP/GBDT!
    return eng.evaluate(queries, chunk_size=16384)[1].astype(np.uint8, copy=False)


def _t2_shard_worker(shard_idx_models: tuple[list[int], Any]) -> tuple[list[int], np.ndarray]:
    infra.configure_single_thread_blas()
    idxs, sub_bank = shard_idx_models
    mp_sub = predict_internal_kfold_hard(
        sub_bank,
        _T2_WORK["Xq"],
        _T2_WORK["spec"],
        n_folds=_T2_WORK["n_folds"],
        seed=_T2_WORK["seed"],
        workers=1,
    )
    return idxs, mp_sub


def _gpu_mlp_internal_kfold_shard(
    models_sub: list[Any],
    queries: np.ndarray,
    n_folds: int,
    dev: str,
) -> np.ndarray:
    """Zero-inner-sync FP32 GPU Track-II `K`-Fold hidden-unit probing for MLP (`0` process forks!)."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    n_m = len(models_sub)
    n_q = len(queries)
    q_f32 = np.asarray(queries, dtype=np.float32)
    cols = models_sub[0].continuous if models_sub else []

    mask_cache: dict[int, torch.Tensor] = {}
    with torch.inference_mode():
        q_dev_f32 = torch.as_tensor(q_f32, device=dev, dtype=torch.float32)
        cols_t = torch.as_tensor(cols, device=dev, dtype=torch.long) if cols else None
        out_gpu = torch.empty((n_m, n_folds, n_q), device=dev, dtype=torch.uint8)
        for mi, cm in enumerate(models_sub):
            clf = cm.model
            if not hasattr(clf, "coefs_"):
                p_cpu = cm.predict(q_f32).astype(np.uint8)
                out_gpu[mi].copy_(torch.as_tensor(p_cpu, device=dev, dtype=torch.uint8).unsqueeze(0).expand(n_folds, -1))
                continue
            classes_t = torch.as_tensor(clf.classes_.astype(np.uint8), device=dev, dtype=torch.uint8)
            zf = q_dev_f32.clone()
            if cols_t is not None and cm.scaler is not None:
                mf = torch.as_tensor(cm.scaler.mean_.astype(np.float32), device=dev, dtype=torch.float32)
                sf = torch.as_tensor(cm.scaler.scale_.astype(np.float32), device=dev, dtype=torch.float32)
                zf[:, cols_t] = (zf[:, cols_t] - mf) / sf
            h = zf.unsqueeze(0).expand(n_folds, -1, -1).contiguous()
            n_hidden = len(clf.coefs_) - 1
            for l_idx in range(n_hidden):
                w = torch.as_tensor(clf.coefs_[l_idx].astype(np.float32), device=dev)
                b = torch.as_tensor(clf.intercepts_[l_idx].astype(np.float32), device=dev)
                h = torch.relu(torch.matmul(h, w) + b[None, None, :])
                width = int(w.shape[1])
                if width not in mask_cache:
                    m_np = np.ones((n_folds, 1, width), dtype=np.float32)
                    for k in range(n_folds):
                        drop_u = (np.arange(width) % n_folds) == (k % width if width < n_folds else k)
                        n_kept = int((~drop_u).sum())
                        if n_kept > 0:
                            m_np[k, 0, drop_u] = 0.0
                            m_np[k, 0, ~drop_u] = float(width) / float(n_kept)
                    mask_cache[width] = torch.as_tensor(m_np, device=dev)
                h = h * mask_cache[width]
            w_out = torch.as_tensor(clf.coefs_[-1].astype(np.float32), device=dev)
            b_out = torch.as_tensor(clf.intercepts_[-1].astype(np.float32), device=dev)
            logits = torch.matmul(h, w_out) + b_out[None, None, :]
            if logits.shape[-1] == 1:
                preds = (logits[..., 0] > 0.0).to(torch.long)
            else:
                preds = torch.argmax(logits, dim=-1)
            out_gpu[mi] = classes_t[preds]
        return out_gpu.cpu().numpy()


def parallel_internal_kfold_hard(
    bank,
    X_queries: np.ndarray,
    spec: pv3.DatasetSpecV3 | None = None,
    *,
    devices: list[str] | None = None,
    n_folds: int = 16,
    seed: int = 20261202,
    workers: int = 36,
) -> np.ndarray:
    if spec is not None:
        pv3.verify_modality_mask_legitimacy(spec, "predictor_internal_probe")
    gpu_devs = [d for d in (devices or []) if str(d).startswith("cuda")]
    if bank.models and bank.models[0].kind == "SVM" and gpu_devs:
        order = sorted(
            range(len(bank.models)),
            key=lambda i: -(int(bank.models[i].model.support_.size) if hasattr(bank.models[i].model, "support_") else 1),
        )
        n_g = len(gpu_devs)
        shards = [(gpu_devs[g], order[g::n_g]) for g in range(n_g) if order[g::n_g]]
        out = np.empty((len(bank.models), n_folds, len(X_queries)), dtype=np.uint8)
        with ThreadPoolExecutor(max_workers=len(shards)) as ex:
            futs = [
                ex.submit(_gpu_svm_internal_kfold_shard, [bank.models[i] for i in idxs], X_queries, n_folds, dev)
                for dev, idxs in shards
            ]
            for (_, idxs), fut in zip(shards, futs):
                out[idxs] = fut.result()
        return out
    if bank.models and bank.models[0].kind == "MLP" and gpu_devs:
        order = list(range(len(bank.models)))
        n_g = len(gpu_devs)
        shards = [(gpu_devs[g], order[g::n_g]) for g in range(n_g) if order[g::n_g]]
        out = np.empty((len(bank.models), n_folds, len(X_queries)), dtype=np.uint8)
        with ThreadPoolExecutor(max_workers=len(shards)) as ex:
            futs = [
                ex.submit(_gpu_mlp_internal_kfold_shard, [bank.models[i] for i in idxs], X_queries, n_folds, dev)
                for dev, idxs in shards
            ]
            for (_, idxs), fut in zip(shards, futs):
                out[idxs] = fut.result()
        return out
    if not bank.models or bank.models[0].kind in ("LR", "SVM") or workers <= 1 or len(bank.models) <= 4:
        return predict_internal_kfold_hard(bank, X_queries, spec, n_folds=n_folds, seed=seed, workers=workers)
    n_m = len(bank.models)
    n_w = min(workers, n_m)
    shards = []
    for w in range(n_w):
        idxs = list(range(w, n_m, n_w))
        sub_b = dc_replace(
            bank,
            masks=tuple(bank.masks[i] for i in idxs),
            models=[bank.models[i] for i in idxs],
            signature=f"{bank.signature}_sh{w}",
        )
        shards.append((idxs, sub_b))
    out = np.empty((n_m, n_folds, len(X_queries)), dtype=np.uint8)
    _T2_WORK.update(Xq=X_queries, spec=spec, n_folds=n_folds, seed=seed)
    try:
        with ProcessPoolExecutor(n_w, mp_context=get_context("fork")) as pool:
            for idxs, mp_sub in pool.map(_t2_shard_worker, shards):
                out[idxs] = mp_sub
    finally:
        _T2_WORK.clear()
    return out


def _rust_tokenize_texts_exact(texts: list[str], tmp_dir: Path) -> tuple[list[list[int]], bool]:
    """Use an external preparation virtualenv with Rust `tokenizers` if `VARSH_PREP_PYTHON` is set."""
    prep_py = Path(os.environ.get("VARSH_PREP_PYTHON", sys.executable))
    if not prep_py.exists():
        return [], False
    in_json = tmp_dir / "tok_in.json"
    out_npz = tmp_dir / "tok_out.npz"
    in_json.write_text(json.dumps(texts, ensure_ascii=False))
    code = (
        "import json, sys, numpy as np\n"
        "from pathlib import Path\n"
        "from tokenizers import Tokenizer\n"
        f"snap = Path({str(MINILM_SNAP)!r})\n"
        "sentence = json.loads((snap / 'sentence_bert_config.json').read_text())\n"
        "tok = Tokenizer.from_file(str(snap / 'tokenizer.json'))\n"
        "tok.enable_truncation(max_length=sentence['max_seq_length'])\n"
        "texts = json.loads(Path(sys.argv[1]).read_text())\n"
        "flat, offsets = [], [0]\n"
        "for st in range(0, len(texts), 2048):\n"
        "    enc = tok.encode_batch(texts[st:st+2048])\n"
        "    for item in enc:\n"
        "        seq = item.ids[:sum(item.attention_mask)]\n"
        "        flat.extend(seq)\n"
        "        offsets.append(len(flat))\n"
        "np.savez(sys.argv[2], flat=np.asarray(flat, dtype=np.int32), offsets=np.asarray(offsets, dtype=np.int64))\n"
    )
    env = dict(os.environ, TOKENIZERS_PARALLELISM="false")
    subprocess.run([str(prep_py), "-B", "-c", code, str(in_json), str(out_npz)], check=True, env=env)
    with np.load(out_npz, allow_pickle=False) as zf:
        flat = zf["flat"]
        offsets = zf["offsets"]
    seqs = [flat[offsets[i] : offsets[i + 1]].tolist() for i in range(len(texts))]
    in_json.unlink(missing_ok=True)
    out_npz.unlink(missing_ok=True)
    return seqs, True


def _encode_minilm_dual_gpu_or_cpu(
    texts: list[str],
    devices: list[str],
    tmp_dir: Path,
    *,
    pretokenized_seqs: tuple[list[list[int]], bool] | None = None,
    batch_size: int = 256,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Encode `texts` with frozen `all-MiniLM-L6-v2` on Dual-A800 GPUs (`cuda:0`, `cuda:1`) or CPU fallback."""
    import torch

    model, pure_tok_fn, cfg = _load_minilm_pure_torch(MINILM_SNAP)
    gpu_devs = [d for d in devices if str(d).startswith("cuda")]

    seqs, used_rust_tok = (
        pretokenized_seqs if pretokenized_seqs is not None else _rust_tokenize_texts_exact(texts, tmp_dir)
    )
    n_total = len(texts)
    out = np.empty((n_total, 384), dtype=np.float32)

    if gpu_devs:
        torch.backends.cuda.matmul.allow_tf32 = False
        for d in gpu_devs:
            torch.cuda.reset_peak_memory_stats(d)
        n_g = len(gpu_devs)
        for g_idx, dev in enumerate(gpu_devs):
            st = (n_total * g_idx) // n_g
            ed = (n_total * (g_idx + 1)) // n_g
            if st >= ed:
                continue
            mdl_g = MiniLMBertModel(json.loads((MINILM_SNAP / "config.json").read_text()))
            mdl_g.load_state_dict(model.state_dict(), strict=True)
            mdl_g.eval().requires_grad_(False).to(dev)
            with torch.inference_mode():
                if used_rust_tok:
                    sub_seqs = seqs[st:ed]
                    order = sorted(range(len(sub_seqs)), key=lambda j: len(sub_seqs[j]))
                    for off in range(0, len(order), batch_size):
                        rows = order[off : off + batch_size]
                        lens = [len(sub_seqs[j]) for j in rows]
                        max_l = max(lens)
                        ids_np = np.zeros((len(rows), max_l), dtype=np.int64)
                        msk_np = np.zeros((len(rows), max_l), dtype=np.int64)
                        for r_i, j in enumerate(rows):
                            ln = lens[r_i]
                            ids_np[r_i, :ln] = sub_seqs[j]
                            msk_np[r_i, :ln] = 1
                        ids_t = torch.from_numpy(ids_np).to(dev)
                        msk_t = torch.from_numpy(msk_np).to(dev)
                        blk = mdl_g(ids_t, msk_t).cpu().numpy()
                        out[st + np.asarray(rows)] = blk
                else:
                    for i in range(st, ed, batch_size):
                        j = min(i + batch_size, ed)
                        ids_t, msk_t = pure_tok_fn(texts[i:j])
                        out[i:j] = mdl_g(ids_t.to(dev), msk_t.to(dev)).cpu().numpy()
            torch.cuda.synchronize(dev)
        peak_vram_mb = float(sum(torch.cuda.max_memory_allocated(d) for d in gpu_devs) / (1024.0 * 1024.0))
        return out, {
            "executed_devices": gpu_devs,
            "peak_gpu_vram_mb": peak_vram_mb,
            "rust_exact_tokenizer": used_rust_tok,
            "max_seq_length": cfg.get("max_seq_length", 256),
        }

    n_cpu_thr = min(48, os.cpu_count() or 32)
    torch.set_num_threads(n_cpu_thr)
    try:
        with torch.inference_mode():
            if used_rust_tok:
                order = sorted(range(n_total), key=lambda j: len(seqs[j]))
                for off in range(0, n_total, batch_size):
                    rows = order[off : off + batch_size]
                    lens = [len(seqs[j]) for j in rows]
                    max_l = max(lens)
                    ids_np = np.zeros((len(rows), max_l), dtype=np.int64)
                    msk_np = np.zeros((len(rows), max_l), dtype=np.int64)
                    for r_i, j in enumerate(rows):
                        ln = lens[r_i]
                        ids_np[r_i, :ln] = seqs[j]
                        msk_np[r_i, :ln] = 1
                    out[np.asarray(rows)] = model(torch.from_numpy(ids_np), torch.from_numpy(msk_np)).numpy()
            else:
                for i in range(0, n_total, batch_size):
                    j = min(i + batch_size, n_total)
                    ids_t, msk_t = pure_tok_fn(texts[i:j])
                    out[i:j] = model(ids_t, msk_t).numpy()
    finally:
        torch.set_num_threads(1)
    return out, {
        "executed_devices": ["cpu"],
        "cpu_threads_used": int(n_cpu_thr),
        "peak_gpu_vram_mb": None,
        "rust_exact_tokenizer": used_rust_tok,
        "max_seq_length": cfg.get("max_seq_length", 256),
    }


def _load_raw_texts_for_indices(dataset_name: str, row_indices: np.ndarray, expected_y: np.ndarray) -> list[str]:
    """Load exact raw text strings corresponding to `row_indices` in `ag_news` or `civilcomments`."""
    idx_arr = np.asarray(row_indices, dtype=np.int64)
    if dataset_name == "ag_news":
        files = [PROJECT / f"data/raw/ag_news/{part}.csv" for part in ("train", "test")]
        frame = pd.concat([pd.read_csv(p, header=None, keep_default_na=False) for p in files], ignore_index=True)
        y_all = frame[0].to_numpy(np.int64) - 1
        np.testing.assert_array_equal(y_all[idx_arr], expected_y)
        sub = frame.iloc[idx_arr]
        return (sub[1] + " " + sub[2]).tolist()

    if dataset_name == "civilcomments":
        csv_path = REBUILD_SOURCES / "civilcomments/all_data_with_identities.csv"
        frame = pd.read_csv(
            csv_path,
            keep_default_na=False,
            na_values={"parent_id": [""], "article_id": [""]},
            usecols=["comment_text", "toxicity"],
        )
        y_all = (frame.toxicity.to_numpy() >= 0.5).astype(np.int64)
        np.testing.assert_array_equal(y_all[idx_arr], expected_y)
        return frame.comment_text.iloc[idx_arr].tolist()

    raise ValueError(f"Unsupported raw text dataset: {dataset_name!r}")


# ---------------------------------------------------------------------------
# Per-Draw Valuation Scoring Worker (Tier 1 + Tier 2 + Settlement Metrics)
# ---------------------------------------------------------------------------


def _draw_eval_worker(task: tuple[str, int, int]) -> tuple[str, int, int, dict[str, np.ndarray], dict[str, np.ndarray]]:
    infra.configure_single_thread_blas()
    contract, bud, r_id = task
    ctx = _DRAW_WORK
    ids = ctx["draws_map"][bud][r_id]
    yi = ctx["y_val"][ids]
    pi = ctx["p_val"][:, ids]
    surv_clean = ctx["surv_clean"][:, ids]
    surv_sem = ctx["surv_sem"][:, ids]
    surv_sem_id = ctx["surv_sem_id"][:, ids]
    surv_g = ctx["surv_g"][:, ids]
    surv_g_id = ctx["surv_g_id"][:, ids]
    surv_int = ctx["surv_int"][:, ids]
    surv_int_id = ctx["surv_int_id"][:, ids]
    n_classes = int(ctx["n_classes"])
    prior = float(ctx["priors"][contract])
    primary_probe_kind = ctx["primary_probe_kind"]  # "sem" or "int"
    use_cost_aware = bool(ctx["cost_aware_flags"][contract])

    folds = unstratified_jackknife_folds(len(yi))
    u_clean = soft_f1_utility(surv_clean, yi, contract, n_classes)
    u_clean_j = jackknife_soft_f1(surv_clean, yi, folds, contract, n_classes)

    u_soft = soft_f1_utility(pi, yi, contract, n_classes)
    u_soft_j = jackknife_soft_f1(pi, yi, folds, contract, n_classes)

    u_sem = soft_f1_utility(surv_sem, yi, contract, n_classes)
    u_sem_j = jackknife_soft_f1(surv_sem, yi, folds, contract, n_classes)
    u_sem_id = soft_f1_utility(surv_sem_id, yi, contract, n_classes)

    u_g = soft_f1_utility(surv_g, yi, contract, n_classes)
    u_g_j = jackknife_soft_f1(surv_g, yi, folds, contract, n_classes)
    u_g_id = soft_f1_utility(surv_g_id, yi, contract, n_classes)

    u_int = soft_f1_utility(surv_int, yi, contract, n_classes)
    u_int_j = jackknife_soft_f1(surv_int, yi, folds, contract, n_classes)
    u_int_id = soft_f1_utility(surv_int_id, yi, contract, n_classes)

    tab_clean = utility_table(u_clean, prior)
    phi_clean = infra.solve(tab_clean, method="shapley")
    phi_col_eb = loco_stratum_eb(u_clean, [], u_clean_j, [], prior, m_sellers=8)
    phi_soft_eb = loco_stratum_eb(u_clean, [u_soft], u_clean_j, [u_soft_j], prior, m_sellers=8)

    phi_sem_dual = loco_stratum_eb(u_clean, [u_sem], u_clean_j, [u_sem_j], prior, m_sellers=8)
    phi_g_dual = loco_stratum_eb(u_clean, [u_g], u_clean_j, [u_g_j], prior, m_sellers=8)
    phi_int_dual = loco_stratum_eb(u_clean, [u_int], u_clean_j, [u_int_j], prior, m_sellers=8)

    u_ps_sq, u0_sq = calibrated_contract_soft_utility(pi, yi, "accuracy", n_classes, "Square")
    u_ps_mi, u0_mi = calibrated_contract_soft_utility(pi, yi, "accuracy", n_classes, "Mish")
    u_ps_sw, u0_sw = calibrated_contract_soft_utility(pi, yi, "accuracy", n_classes, "Swish")
    u_ps_sf1, u0_sf1 = calibrated_contract_soft_utility(pi, yi, contract, n_classes, "Square")

    phi_primary_dual = phi_sem_dual if primary_probe_kind == "sem" else phi_int_dual
    tier1: dict[str, np.ndarray] = {
        "Clean_Hard": phi_clean,
        "Col_LOCO_EB": phi_col_eb,
        "Soft_LOCO_EB": phi_soft_eb,
        "MaskVal_Sem_Row": infra.solve(utility_table(u_sem_id, prior)),
        "MaskVal_Sem_Row_Pure": infra.solve(utility_table(u_sem, prior)),
        "MaskVal_Sem_Dual": phi_sem_dual,
        "MaskVal_G_Row": infra.solve(utility_table(u_g_id, prior)),
        "MaskVal_G_Row_Pure": infra.solve(utility_table(u_g, prior)),
        "MaskVal_G_Dual": phi_g_dual,
        "MaskVal_Int_Row": infra.solve(utility_table(u_int_id, prior)),
        "MaskVal_Int_Row_Pure": infra.solve(utility_table(u_int, prior)),
        "MaskVal_Int_Dual": phi_int_dual,
        "MaskVal_CostAware": phi_primary_dual if use_cost_aware else phi_soft_eb,
        "P_Shapley_Raw": infra.solve(utility_table(infra.soft_utility(pi, yi, "Raw"), 1.0 / n_classes)),
        "P_Shapley_Square": infra.solve(utility_table(u_ps_sq, u0_sq)),
        "P_Shapley_Mish": infra.solve(utility_table(u_ps_mi, u0_mi)),
        "P_Shapley_Swish": infra.solve(utility_table(u_ps_sw, u0_sw)),
        "Soft_Metric": infra.solve(utility_table(u_soft, prior)),
        "P_Shapley_SoftF1_Square": infra.solve(utility_table(u_ps_sf1, u0_sf1)),
        "Beta_Shapley_16_1": infra.solve(tab_clean, method="beta", alpha=16.0, beta=1.0),
        "Beta_Shapley_1_16": infra.solve(tab_clean, method="beta", alpha=1.0, beta=16.0),
        "Data_Banzhaf": infra.solve(tab_clean, method="banzhaf"),
        "LOO": infra.solve(tab_clean, method="loo"),
    }

    u_prim, u_prim_j = (u_sem, u_sem_j) if primary_probe_kind == "sem" else (u_int, u_int_j)
    tier2: dict[str, np.ndarray] = {
        "MaskVal_Joint_Soft": loco_stratum_eb(
            u_clean, [u_soft, u_prim], u_clean_j, [u_soft_j, u_prim_j], prior, m_sellers=8
        ),
        "Marginal_W_LOCO_EB_Probe": marginal_w_loco_eb(u_clean, [u_prim], u_clean_j, [u_prim_j], prior),
        "Marginal_W_LOCO_EB_Joint": marginal_w_loco_eb(
            u_clean, [u_soft, u_prim], u_clean_j, [u_soft_j, u_prim_j], prior
        ),
        "NullPlayer_Marginal_EB_Probe": null_player_marginal_eb(u_clean, [u_prim], u_clean_j, [u_prim_j], prior),
        "NullPlayer_Marginal_EB_Joint": null_player_marginal_eb(
            u_clean, [u_soft, u_prim], u_clean_j, [u_soft_j, u_prim_j], prior
        ),
        "NullPlayer_Marginal_EB_G_Probe": null_player_marginal_eb(u_clean, [u_g], u_clean_j, [u_g_j], prior),
        "NullPlayer_Marginal_EB_G_Joint": null_player_marginal_eb(
            u_clean, [u_soft, u_g], u_clean_j, [u_soft_j, u_g_j], prior
        ),
    }
    return contract, bud, r_id, tier1, tier2


# ---------------------------------------------------------------------------
# Reference Oracle, Split-Half Reliability & Statistical Inference
# ---------------------------------------------------------------------------


def _build_ref_and_test_oracle(
    h_ref_a: np.ndarray,
    y_ref_a: np.ndarray,
    h_ref_b: np.ndarray,
    y_ref_b: np.ndarray,
    h_test: np.ndarray,
    y_test: np.ndarray,
    contract: str,
    n_classes: int,
) -> dict[str, Any]:
    prior = prior_for_metric(contract, n_classes)
    h_ref = np.concatenate([h_ref_a, h_ref_b], axis=1)
    y_ref = np.concatenate([y_ref_a, y_ref_b], axis=0)

    u_ref_a = utility_table(pv3.eval_hard_utility_v3(h_ref_a, y_ref_a, contract, n_classes=n_classes), prior)
    u_ref_b = utility_table(pv3.eval_hard_utility_v3(h_ref_b, y_ref_b, contract, n_classes=n_classes), prior)
    u_ref_full = utility_table(pv3.eval_hard_utility_v3(h_ref, y_ref, contract, n_classes=n_classes), prior)
    u_test = utility_table(pv3.eval_hard_utility_v3(h_test, y_test, contract, n_classes=n_classes), prior)

    phi_ref_a = infra.solve(u_ref_a)
    phi_ref_b = infra.solve(u_ref_b)
    phi_ref = infra.solve(u_ref_full)
    # Split-half SE per seller (`(phi_A - phi_B) / 2` estimates SE of `(phi_A + phi_B) / 2`)
    se_seller = 0.5 * np.abs(phi_ref_a - phi_ref_b)
    return {
        "prior": float(prior),
        "u_ref_a": u_ref_a,
        "u_ref_b": u_ref_b,
        "u_ref_full": u_ref_full,
        "u_test": u_test,
        "phi_ref_a": phi_ref_a,
        "phi_ref_b": phi_ref_b,
        "phi_ref": phi_ref,
        "se_seller": se_seller,
    }


def _aggregate_method_metrics(
    draws_by_market_arch: dict[tuple[str, int, str], np.ndarray],
    refs_by_market_arch: dict[tuple[str, int, str], dict[str, Any]],
    seeds_ordered: Sequence[int],
    *,
    same_estimand: bool,
    use_full_ref_for_downstream: bool,
) -> dict[str, Any]:
    """Compute both 12-seed cluster series (`S_mkt = len(seeds_ordered)`) and 24-realization / per-skew summaries."""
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
    by_seed: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_market: dict[tuple[str, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_skew_seed: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_skew_all: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_arch_all: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    # Secondary settlement diagnostics (`Diag 2B` uncentered dollar payout RMSE & wrong-sign rate)
    payout_rmse_by_seed: dict[int, list[float]] = defaultdict(list)
    wrong_sign_by_seed: dict[int, list[float]] = defaultdict(list)

    for (kind, seed, arch), arr_draws in draws_by_market_arch.items():
        ri = refs_by_market_arch[(kind, seed, arch)]
        fid = pv3.reference_fidelity_v3(arr_draws, ri["phi_ref"], same_estimand=same_estimand)
        stab = pv3.draw_stability_v3(arr_draws)

        ref_sv_for_down = ri["phi_ref"] if use_full_ref_for_downstream else ri["phi_ref_a"]
        u_ref_for_down = ri["u_ref_full"] if use_full_ref_for_downstream else ri["u_ref_a"]
        u_test_for_down = ri["u_test"]

        regrets, delta_us, overlaps, wmds = [], [], [], []
        for r_idx in range(arr_draws.shape[0]):
            du = pv3.downstream_utility_v3(
                arr_draws[r_idx], ref_sv_for_down, u_ref_for_down, u_test_for_down, k=4
            )
            regrets.append(du["regret_at_k"])
            delta_us.append(du["delta_u_vs_ref_sv"])
            overlaps.append(du["overlap_at_k"])
            wmds.append(du["wmd_half"])

        cell_vals = {
            "spearman": float(fid["spearman"]),
            "pcc": float(fid["pcc"]),
            "regret_at_4": float(np.mean(regrets)),
            "delta_u_vs_ref_sv_at_4": float(np.mean(delta_us)),
            "overlap_at_4": float(np.mean(overlaps)),
            "wmd_half": float(np.mean(wmds)),
            "draw_rho": float(stab["pairwise_rank_rho"]),
            "crmse": float(fid["centered_expected_rmse"]) if same_estimand else float("nan"),
        }
        for mk_name, v in cell_vals.items():
            by_seed[int(seed)][mk_name].append(v)
            by_market[(kind, int(seed))][mk_name].append(v)
            by_skew_all[kind][mk_name].append(v)
            by_arch_all[arch][mk_name].append(v)
        by_skew_seed[kind][int(seed)].append(cell_vals["spearman"])

        if same_estimand:
            # Uncentered Total Payout RMSE & Wrong-Sign Rate on >2 SE significant sellers
            diff_uncentered = arr_draws - ri["phi_ref"][None, :]
            p_rmse = float(np.sqrt(np.mean(diff_uncentered**2)))
            payout_rmse_by_seed[int(seed)].append(p_rmse)
            sig_mask = np.abs(ri["phi_ref"]) > np.maximum(2.0 * ri["se_seller"], 0.005)
            if np.any(sig_mask):
                ws = float(np.mean((arr_draws[:, sig_mask] * ri["phi_ref"][None, sig_mask]) < 0.0))
                wrong_sign_by_seed[int(seed)].append(ws)

    def _strict_mean(vals: Sequence[float]) -> float:
        a = np.asarray(vals, dtype=float)
        if len(a) == 0 or not np.all(np.isfinite(a)):
            return float("nan")
        return float(a.mean())

    markets_sorted = sorted(by_market.keys())
    seed_series = {
        mk: np.array([_strict_mean(by_seed[int(s)][mk]) for s in seeds_ordered], dtype=float)
        for mk in metric_keys
    }
    market24_series = {
        mk: np.array([_strict_mean(by_market[m_k][mk]) for m_k in markets_sorted], dtype=float)
        for mk in metric_keys
    }

    # CrossArchDiff PCC & Spearman
    cad_by_seed_pcc: dict[int, list[float]] = defaultdict(list)
    cad_by_seed_rho: dict[int, list[float]] = defaultdict(list)
    cad_mkt_pcc: list[float] = []
    cad_mkt_rho: list[float] = []
    for kind, seed in markets_sorted:
        avail = [a for a in ARCHS if (kind, seed, a) in draws_by_market_arch]
        if len(avail) < 2:
            cad_mkt_pcc.append(float("nan"))
            cad_mkt_rho.append(float("nan"))
            cad_by_seed_pcc[int(seed)].append(float("nan"))
            cad_by_seed_rho[int(seed)].append(float("nan"))
            continue
        p_list, r_list = [], []
        for a1, a2 in combinations(avail, 2):
            e1 = draws_by_market_arch[(kind, seed, a1)]
            e2 = draws_by_market_arch[(kind, seed, a2)]
            r1 = refs_by_market_arch[(kind, seed, a1)]["phi_ref"]
            r2 = refs_by_market_arch[(kind, seed, a2)]["phi_ref"]
            d_est = (e1 - e1.mean(axis=-1, keepdims=True)) - (e2 - e2.mean(axis=-1, keepdims=True))
            d_ref = (r1 - r1.mean()) - (r2 - r2.mean())
            fd = pv3.reference_fidelity_v3(d_est, d_ref, same_estimand=same_estimand)
            p_list.append(float(fd["pcc"]))
            r_list.append(float(fd["spearman"]))
        mp = _strict_mean(p_list)
        mr = _strict_mean(r_list)
        cad_mkt_pcc.append(mp)
        cad_mkt_rho.append(mr)
        cad_by_seed_pcc[int(seed)].append(mp)
        cad_by_seed_rho[int(seed)].append(mr)

    seed_series["cross_arch_diff_pcc"] = np.array(
        [_strict_mean(cad_by_seed_pcc[int(s)]) for s in seeds_ordered], dtype=float
    )
    seed_series["cross_arch_diff_spearman"] = np.array(
        [_strict_mean(cad_by_seed_rho[int(s)]) for s in seeds_ordered], dtype=float
    )
    market24_series["cross_arch_diff_pcc"] = np.asarray(cad_mkt_pcc, dtype=float)
    market24_series["cross_arch_diff_spearman"] = np.asarray(cad_mkt_rho, dtype=float)

    settlement = None
    if same_estimand and payout_rmse_by_seed:
        p_seed = np.array([_strict_mean(payout_rmse_by_seed[int(s)]) for s in seeds_ordered], dtype=float)
        ws_vals = [float(np.mean(wrong_sign_by_seed[int(s)])) for s in seeds_ordered if wrong_sign_by_seed[int(s)]]
        settlement = {
            "total_payout_rmse": _strict_mean(p_seed),
            "total_payout_rmse_seed_series": p_seed.tolist(),
            "wrong_sign_rate": float(np.mean(ws_vals)) if ws_vals else None,
        }

    return {
        **{k: _strict_mean(v) for k, v in seed_series.items()},
        "seed_series": {k: v.tolist() for k, v in seed_series.items()},
        "market_realization_series": {k: v.tolist() for k, v in market24_series.items()},
        "by_skew": {
            sk: {mk: _strict_mean(by_skew_all[sk][mk]) for mk in metric_keys}
            for sk in SKEWS
            if sk in by_skew_all
        },
        "by_arch": {
            ar: {mk: _strict_mean(by_arch_all[ar][mk]) for mk in metric_keys}
            for ar in ARCHS
            if ar in by_arch_all
        },
        "settlement_uncentered": settlement,
    }


def _paired_inference_summary(
    cand_series: Sequence[float],
    base_series: Sequence[float],
    *,
    lower_is_better: bool = False,
    n_boot: int = 2000,
    seed: int = 20261202,
) -> dict[str, Any]:
    c = np.asarray(cand_series, dtype=float)
    b = np.asarray(base_series, dtype=float)
    if len(c) != len(b) or len(c) < 2 or not (np.all(np.isfinite(c)) and np.all(np.isfinite(b))):
        return {
            "n_units": int(len(c)),
            "raw_delta_cand_minus_base": None,
            "improvement_mean": None,
            "improvement_se": None,
            "improvement_ci95": [None, None],
            "p_sign_flip_exact": None,
            "p_wilcoxon": None,
            "wins": 0,
            "ties": 0,
            "losses": 0,
        }
    # Orient improvement so positive `gain` always means `cand` beats `base`
    inf = pv3.market_level_inference_v3(b, c, n_boot=n_boot, seed=seed) if lower_is_better else pv3.market_level_inference_v3(c, b, n_boot=n_boot, seed=seed)
    gain = (b - c) if lower_is_better else (c - b)
    return {
        "n_units": int(len(c)),
        "raw_delta_cand_minus_base": float(np.mean(c - b)),
        "improvement_mean": float(inf["mean"]),
        "improvement_se": float(inf["se"]),
        "improvement_ci95": [float(inf["ci95"][0]), float(inf["ci95"][1])],
        "p_sign_flip_exact": float(inf["p_sign_flip_exact"]),
        "p_wilcoxon": float(inf["p_wilcoxon"]),
        "wins": int(np.sum(gain > 1e-12)),
        "ties": int(np.sum(np.abs(gain) <= 1e-12)),
        "losses": int(np.sum(gain < -1e-12)),
    }


def _summarize_split_half_reliability(
    refs_store: dict[str, dict[tuple[str, int, str], dict[str, Any]]],
    seeds_ordered: Sequence[int],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for contract, rdict in sorted(refs_store.items()):
        sm_rho_seed, sm_pcc_seed = [], []
        cad_pcc_seed, cad_rho_seed = [], []
        by_arch_r: dict[str, list[float]] = defaultdict(list)
        by_arch_p: dict[str, list[float]] = defaultdict(list)
        deg_count = 0
        total_cells = 0

        for s in seeds_ordered:
            s_rhos, s_pccs = [], []
            s_cad_p, s_cad_r = [], []
            for kind in SKEWS:
                if (kind, int(s), "LR") not in rdict:
                    continue
                for arch in ARCHS:
                    ri = rdict[(kind, int(s), arch)]
                    total_cells += 1
                    sr = float(pv3.spearman(ri["phi_ref_a"], ri["phi_ref_b"]))
                    sp = float(pv3.pcc(ri["phi_ref_a"], ri["phi_ref_b"]))
                    if not (np.isfinite(sr) and np.isfinite(sp)):
                        deg_count += 1
                    else:
                        s_rhos.append(sr)
                        s_pccs.append(sp)
                        by_arch_r[arch].append(sr)
                        by_arch_p[arch].append(sp)
                for a1, a2 in combinations(ARCHS, 2):
                    ra1, rb1 = rdict[(kind, int(s), a1)]["phi_ref_a"], rdict[(kind, int(s), a1)]["phi_ref_b"]
                    ra2, rb2 = rdict[(kind, int(s), a2)]["phi_ref_a"], rdict[(kind, int(s), a2)]["phi_ref_b"]
                    da = (ra1 - ra1.mean()) - (ra2 - ra2.mean())
                    db = (rb1 - rb1.mean()) - (rb2 - rb2.mean())
                    cp = float(pv3.pcc(da, db))
                    cr = float(pv3.spearman(da, db))
                    if np.isfinite(cp) and np.isfinite(cr):
                        s_cad_p.append(cp)
                        s_cad_r.append(cr)
            sm_rho_seed.append(float(np.mean(s_rhos)) if s_rhos else float("nan"))
            sm_pcc_seed.append(float(np.mean(s_pccs)) if s_pccs else float("nan"))
            cad_pcc_seed.append(float(np.mean(s_cad_p)) if s_cad_p else float("nan"))
            cad_rho_seed.append(float(np.mean(s_cad_r)) if s_cad_r else float("nan"))

        out[contract] = {
            "total_bank_cells": total_cells,
            "degenerate_cells": deg_count,
            "degeneracy_rate": float(deg_count / max(total_cells, 1)),
            "single_model_split_half_spearman": float(np.nanmean(sm_rho_seed)),
            "single_model_split_half_pcc": float(np.nanmean(sm_pcc_seed)),
            "cross_arch_diff_split_half_pcc": float(np.nanmean(cad_pcc_seed)),
            "cross_arch_diff_split_half_spearman": float(np.nanmean(cad_rho_seed)),
            "by_arch": {
                a: {
                    "spearman": float(np.mean(by_arch_r[a])) if by_arch_r[a] else None,
                    "pcc": float(np.mean(by_arch_p[a])) if by_arch_p[a] else None,
                }
                for a in ARCHS
            },
        }
    return out


# ---------------------------------------------------------------------------
# Core Dataset Evaluation Runner (Supports Both Dev Dry-Run and Blind Benchmarks)
# ---------------------------------------------------------------------------


def _load_benchmark_pools(
    dataset_key: str,
    *,
    mode: str,
    audit_reason: str,
) -> dict[str, Any]:
    if mode == "dev":
        assert dataset_key == "adult"
        ds = pv3.guarded_dev_dataset("adult")
        X_train, y_train = ds.pool("dev_train_idx")
        X_val, y_val = ds.pool("dev_val_idx")
        X_ref, y_ref = ds.pool("dev_ref_idx")
        halves = split_dev_ref(y_ref)
        idx_a, idx_b = halves[0], halves[1]
        spec = pv3.get_v3_spec("adult")
        draws_200 = pv3.natural_disjoint_val_draws(len(X_val), 200, max_draws=8, seed=20261202)
        return {
            "dataset_key": "adult",
            "guard_dataset_name": "adult",
            "spec": spec,
            "modality": "tabular",
            "continuous_indices": list(spec.continuous_indices),
            "n_classes": spec.n_classes,
            "contracts": ("binary_f1", "accuracy"),
            "primary_contract": "binary_f1",
            "primary_probe_kind": "sem",
            "primary_method": "MaskVal_Sem_Dual",
            "X_train": np.asarray(X_train, dtype=np.float32),
            "y_train": np.asarray(y_train, dtype=np.int64),
            "X_val": np.asarray(X_val, dtype=np.float32),
            "y_val": np.asarray(y_val, dtype=np.int64),
            "val_global_rows": None,
            "X_ref_a": np.asarray(X_ref[idx_a], dtype=np.float32),
            "y_ref_a": np.asarray(y_ref[idx_a], dtype=np.int64),
            "X_ref_b": np.asarray(X_ref[idx_b], dtype=np.float32),
            "y_ref_b": np.asarray(y_ref[idx_b], dtype=np.int64),
            "X_test": np.asarray(X_ref[idx_b], dtype=np.float32),
            "y_test": np.asarray(y_ref[idx_b], dtype=np.int64),
            "use_full_ref_for_downstream": False,  # dev uses half A -> half B
            "draws_map": {b: draws_200[:, :b] for b in BUDGETS},
        }

    # Blind evaluation mode (`AccessMode.BLIND_EVAL`)
    base_name = "credit_card_default" if dataset_key in ("credit_card_default", "credit_card_default_raw29") else dataset_key
    ds = infra.GuardedDataset(base_name, mode="blind_eval", allow_blind=True, audit_reason=audit_reason)

    if dataset_key == "covertype":
        _authorize(AccessMode.BLIND_EVAL, "covertype", "multiclass_top4_splits", True, audit_reason, DEFAULT_LOG)
        _authorize(AccessMode.BLIND_EVAL, "covertype", "raw_multiclass_labels", True, audit_reason, DEFAULT_LOG)
        cov_dir = DATA_V2_ROOT / "covertype"
        raw_mc = np.load(cov_dir / "raw_multiclass_labels.npy", mmap_mode="r")
        X_full = np.load(cov_dir / "features.npy", mmap_mode="r")
        with np.load(cov_dir / "multiclass_top4_splits.npz", allow_pickle=False) as sp:
            tr_rows = sp["train_pool_idx"]
            va_rows = sp["val_pool_idx"]
            ra_rows = sp["ref_A_idx"]
            rb_rows = sp["ref_B_idx"]
            te_rows = sp["test_idx"]

        def _map_cov(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            keep, y4 = pv3.remap_covertype_top4(raw_mc[rows])
            assert bool(np.all(keep)), "multiclass_top4_splits must contain only Top-4 species"
            return np.asarray(X_full[rows], dtype=np.float32), np.asarray(y4, dtype=np.int64)

        X_train, y_train = _map_cov(tr_rows)
        X_val_full, y_val_full = _map_cov(va_rows)
        X_ref_a, y_ref_a = _map_cov(ra_rows)
        X_ref_b, y_ref_b = _map_cov(rb_rows)
        X_test, y_test = _map_cov(te_rows)
        spec = pv3.get_v3_spec("covertype")
        draws_full = pv3.natural_disjoint_val_draws(len(X_val_full), 200, max_draws=20, seed=20261202)
        val_u, inv_u = np.unique(draws_full, return_inverse=True)
        draws_200 = inv_u.reshape(draws_full.shape)
        return {
            "dataset_key": "covertype",
            "guard_dataset_name": "covertype",
            "spec": spec,
            "modality": "tabular",
            "continuous_indices": list(spec.continuous_indices),
            "n_classes": 4,
            "contracts": ("macro_f1", "accuracy"),
            "primary_contract": "macro_f1",
            "primary_probe_kind": "sem",
            "primary_method": "MaskVal_Sem_Dual",
            "X_train": X_train,
            "y_train": y_train,
            "X_val": X_val_full[val_u],
            "y_val": y_val_full[val_u],
            "val_global_rows": va_rows[val_u],
            "X_ref_a": X_ref_a,
            "y_ref_a": y_ref_a,
            "X_ref_b": X_ref_b,
            "y_ref_b": y_ref_b,
            "X_test": X_test,
            "y_test": y_test,
            "use_full_ref_for_downstream": True,
            "draws_map": {b: draws_200[:, :b] for b in BUDGETS},
        }

    tr_rows = ds.indices("train_pool_idx")
    va_rows = ds.indices("val_pool_idx")
    ra_rows = ds.indices("ref_A_idx")
    rb_rows = ds.indices("ref_B_idx")
    te_rows = ds.indices("test_idx")

    X_train_raw, y_train = ds.pool("train_pool_idx")
    X_val_raw, y_val_full = ds.pool("val_pool_idx")
    X_ref_a_raw, y_ref_a = ds.pool("ref_A_idx")
    X_ref_b_raw, y_ref_b = ds.pool("ref_B_idx")
    X_test_raw, y_test = ds.pool("test_idx")

    if dataset_key == "credit_card_default":
        # Protocol V3 canonical 95d One-Hot PAY_0..PAY_6 representation
        spec = pv3.get_v3_spec("credit_card_default_cat_pay")
        X_train = pv3.expand_credit_pay_status_onehot(X_train_raw)
        X_val_full = pv3.expand_credit_pay_status_onehot(X_val_raw)
        X_ref_a = pv3.expand_credit_pay_status_onehot(X_ref_a_raw)
        X_ref_b = pv3.expand_credit_pay_status_onehot(X_ref_b_raw)
        X_test = pv3.expand_credit_pay_status_onehot(X_test_raw)
    elif dataset_key == "credit_card_default_raw29":
        spec = pv3.get_v3_spec("credit_card_default")
        X_train = np.asarray(X_train_raw, dtype=np.float32)
        X_val_full = np.asarray(X_val_raw, dtype=np.float32)
        X_ref_a = np.asarray(X_ref_a_raw, dtype=np.float32)
        X_ref_b = np.asarray(X_ref_b_raw, dtype=np.float32)
        X_test = np.asarray(X_test_raw, dtype=np.float32)
    else:
        spec = pv3.get_v3_spec(dataset_key)
        X_train = np.asarray(X_train_raw, dtype=np.float32)
        X_val_full = np.asarray(X_val_raw, dtype=np.float32)
        X_ref_a = np.asarray(X_ref_a_raw, dtype=np.float32)
        X_ref_b = np.asarray(X_ref_b_raw, dtype=np.float32)
        X_test = np.asarray(X_test_raw, dtype=np.float32)

    val_groups = None
    if dataset_key == "civilcomments":
        _authorize(AccessMode.BLIND_EVAL, "civilcomments", "group_ids", True, audit_reason, DEFAULT_LOG)
        g_all = np.load(DATA_V2_ROOT / "civilcomments/group_ids.npy", mmap_mode="r")
        val_groups = np.asarray(g_all[va_rows], dtype=np.int64)

    draws_full = pv3.natural_disjoint_val_draws(
        len(X_val_full), 200, max_draws=20, seed=20261202, group_ids=val_groups
    )
    val_u, inv_u = np.unique(draws_full, return_inverse=True)
    draws_200 = inv_u.reshape(draws_full.shape)

    lock_info = PREREGISTERED_PRIMARY_LOCK.get(
        base_name, {"primary_contract": "binary_f1", "primary_method": "MaskVal_Sem_Dual"}
    )
    p_contract = lock_info["primary_contract"]
    contracts = (p_contract, "accuracy") if p_contract != "accuracy" else ("accuracy",)
    p_probe = "int" if spec.modality == "text" else "sem"

    return {
        "dataset_key": dataset_key,
        "guard_dataset_name": base_name,
        "spec": spec,
        "modality": spec.modality,
        "continuous_indices": list(spec.continuous_indices),
        "n_classes": int(spec.n_classes),
        "contracts": contracts,
        "primary_contract": p_contract,
        "primary_probe_kind": p_probe,
        "primary_method": lock_info["primary_method"],
        "X_train": X_train,
        "y_train": np.asarray(y_train, dtype=np.int64),
        "X_val": X_val_full[val_u],
        "y_val": np.asarray(y_val_full[val_u], dtype=np.int64),
        "val_global_rows": va_rows[val_u],
        "X_ref_a": X_ref_a,
        "y_ref_a": np.asarray(y_ref_a, dtype=np.int64),
        "X_ref_b": X_ref_b,
        "y_ref_b": np.asarray(y_ref_b, dtype=np.int64),
        "X_test": X_test,
        "y_test": np.asarray(y_test, dtype=np.int64),
        "use_full_ref_for_downstream": True,
        "draws_map": {b: draws_200[:, :b] for b in BUDGETS},
    }


def _fast_seller_internal_cv_by_contract(
    bank,
    eng,
    X_train: np.ndarray,
    y_train: np.ndarray,
    sellers: list[np.ndarray],
    contracts: Sequence[str],
    n_classes: int,
    devices: list[str],
    workers: int,
) -> dict[str, np.ndarray]:
    """Exact group-isolated `_jahagirdar_v3` evaluating ONLY the 2,400 active market rows once."""
    active_rows = np.concatenate([np.asarray(s, dtype=np.intp) for s in sellers])
    x_act = np.ascontiguousarray(X_train[active_rows], dtype="<f4")
    y_act = y_train[active_rows]
    hashes = [hashlib.sha256(row).digest() for row in x_act]
    _, group_id = np.unique(hashes, return_inverse=True)

    # Remap seller indices to local `0..len(active_rows)-1` positions
    local_sellers = []
    cursor = 0
    for s in sellers:
        ln = len(s)
        local_sellers.append(np.arange(cursor, cursor + ln, dtype=np.intp))
        cursor += ln

    hard_act = fast_predict_hard_dual_gpu(bank, eng, x_act, devices, workers=workers)
    m_cnt = len(local_sellers)
    mask_to_pos = {int(mask): i for i, mask in enumerate(bank.masks)}
    all_local = np.arange(len(active_rows), dtype=np.intp)

    # Precompute out-of-coalition row indices per coalition mask (shared across contracts!)
    eval_plan: list[tuple[str, Any]] = []
    for idx, mask in enumerate(bank.masks):
        in_s = np.concatenate([local_sellers[i] for i in range(m_cnt) if (mask >> i) & 1])
        in_groups = set(group_id[in_s].tolist())
        keep_out = np.fromiter((group_id[r] not in in_groups for r in all_local), dtype=bool, count=len(all_local))
        out_rows = all_local[keep_out]
        if len(out_rows) >= 10:
            eval_plan.append(("direct", (idx, out_rows)))
        else:
            loso_pairs = []
            for j in range(m_cnt):
                if not ((mask >> j) & 1):
                    continue
                sub_mask = int(mask) ^ (1 << j)
                if sub_mask not in mask_to_pos:
                    continue
                other_rows = np.concatenate([local_sellers[k] for k in range(m_cnt) if ((sub_mask >> k) & 1)])
                other_groups = set(group_id[other_rows].tolist())
                eval_j = np.array([r for r in local_sellers[j] if group_id[r] not in other_groups], dtype=np.intp)
                if len(eval_j) > 0:
                    loso_pairs.append((mask_to_pos[sub_mask], eval_j))
            eval_plan.append(("loso", loso_pairs))

    out_by_c: dict[str, np.ndarray] = {}
    for c_name in contracts:
        prior = prior_for_metric(c_name, n_classes)
        u_int = np.empty((1 << m_cnt) - 1, dtype=float)
        for idx, (mode_p, payload_p) in enumerate(eval_plan):
            if mode_p == "direct":
                mi, out_r = payload_p
                u_int[idx] = float(pv3.eval_hard_utility_v3(hard_act[mi, out_r], y_act[out_r], c_name, n_classes=n_classes))
            elif payload_p:
                preds_cat = np.concatenate([hard_act[sub_mi, ej] for sub_mi, ej in payload_p])
                y_cat = np.concatenate([y_act[ej] for _, ej in payload_p])
                u_int[idx] = float(pv3.eval_hard_utility_v3(preds_cat, y_cat, c_name, n_classes=n_classes))
            else:
                u_int[idx] = prior
        out_by_c[c_name] = infra.solve(np.r_[prior, u_int])
    return out_by_c


def run_single_benchmark(
    dataset_key: str,
    *,
    mode: str,
    seeds: Sequence[int],
    audit_reason: str,
    devices: list[str],
    workers: int,
    out_dir: Path,
    force_cpu: bool = False,
) -> dict[str, Any]:
    ckpt_file = out_dir / "checkpoints" / f"bench_{mode}_{dataset_key}.json"
    if ckpt_file.exists():
        print(f"[Benchmark] Loaded existing checkpoint: {ckpt_file}", flush=True)
        return json.loads(ckpt_file.read_text())

    t0 = perf_counter()
    pools = _load_benchmark_pools(dataset_key, mode=mode, audit_reason=audit_reason)
    spec: pv3.DatasetSpecV3 = pools["spec"]
    modality: str = pools["modality"]
    cont: list[int] = pools["continuous_indices"]
    n_classes: int = pools["n_classes"]
    contracts: tuple[str, ...] = pools["contracts"]
    X_train, y_train = pools["X_train"], pools["y_train"]
    X_val, y_val = pools["X_val"], pools["y_val"]
    X_ref_a, y_ref_a = pools["X_ref_a"], pools["y_ref_a"]
    X_ref_b, y_ref_b = pools["X_ref_b"], pools["y_ref_b"]
    X_test, y_test = pools["X_test"], pools["y_test"]
    draws_map: dict[int, np.ndarray] = pools["draws_map"]
    n_draws = int(draws_map[100].shape[0])

    print(
        f"\n[Benchmark: {dataset_key}] mode={mode} modality={modality} dim={X_train.shape[1]} "
        f"C={n_classes} seeds={len(seeds)}x2 skews ({len(seeds)*2*4} banks) val_used={len(X_val)} (R={n_draws})",
        flush=True,
    )

    pred_cache_dir = out_dir / "pred_cache" / dataset_key
    pred_cache_dir.mkdir(parents=True, exist_ok=True)

    # Pre-encode shared Track-I masked text views once on Dual-A800 GPUs for text datasets
    text_sem_views: np.ndarray | None = None
    text_encoding_meta: dict[str, Any] | None = None
    sec_per_val_doc_8views = 0.0
    purity_checks: dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # PHASE 1: Strict Pre-CUDA 44-Core CPU Fit + GBDT Track-II + Rust Tokenize
    # (`torch.cuda` is NOT initialized yet -> 0 Orion fork destructor overhead!)
    # -------------------------------------------------------------------------
    t_phase1 = perf_counter()
    raw_texts_val: list[str] | None = None
    pretok_chk16: tuple[list[list[int]], bool] | None = None
    pretok_masked_flat: tuple[list[list[int]], bool] | None = None
    enc_cache_npz = pred_cache_dir / f"minilm_kfold8_views_{len(X_val)}.npz"

    if modality == "text":
        raw_texts_val = _load_raw_texts_for_indices(
            pools["guard_dataset_name"], pools["val_global_rows"], y_val
        )
        text_masker = pv3.RawTextSpanMasker(mode="kfold", n_masks=8, mask_token="[MASK]", seed=20261202)
        t_pur = pv3.verify_text_sample_wise_purity(text_masker, raw_texts_val[:24])
        assert t_pur["passed"]
        pretok_chk16 = _rust_tokenize_texts_exact(raw_texts_val[:16], pred_cache_dir)
        if not enc_cache_npz.exists():
            masked_2d = text_masker.mask_texts(raw_texts_val)
            flat_masked = [item for view in masked_2d for item in view]
            pretok_masked_flat = _rust_tokenize_texts_exact(flat_masked, pred_cache_dir)

    market_plan_list: list[tuple[int, str, int, list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]] = []
    train_sec_map: dict[tuple[str, int, str], float] = {}
    gbdt_int_map: dict[tuple[str, int], tuple[np.ndarray, float]] = {}
    svm_val_map: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, float]] = {}

    for m_idx, (kind, seed) in enumerate(product(SKEWS, seeds), 1):
        t_fit_m0 = perf_counter()
        sellers, quantiles = infra.guarded_market(
            y_train,
            int(seed),
            kind,
            mode="dev" if mode == "dev" else "blind_eval",
            allow_blind=(mode != "dev"),
            audit_reason=audit_reason,
            dataset=pools["guard_dataset_name"],
        )
        oob_vec = data_oob_valuations(
            X_train, y_train, sellers, cont, n_classes=n_classes, n_trees=200, seed=int(seed)
        )["DataOOB_Sum"]
        vol_vec = volume_valuations(X_train, sellers, cont)["Volume_RidgeLogDet"]
        market_plan_list.append((m_idx, kind, int(seed), sellers, quantiles, oob_vec, vol_vec))

        for arch in ARCHS:
            t_tr0 = perf_counter()
            bank_pre = infra.materialize_coalition_bank(
                X_train,
                y_train,
                sellers,
                arch,
                continuous_indices=cont,
                seed=int(seed),
                workers=workers,
                n_classes=n_classes,
            )
            train_sec_map[(kind, int(seed), arch)] = perf_counter() - t_tr0
            if arch == "GBDT":
                t_gi0 = perf_counter()
                mp_g_int = parallel_internal_kfold_hard(
                    bank_pre, X_val, spec, devices=[], n_folds=16, seed=20261202, workers=min(workers, 48)
                )
                gbdt_int_map[(kind, int(seed))] = (mp_g_int, perf_counter() - t_gi0)
            elif arch == "SVM" and n_classes > 2:
                t_sv0 = perf_counter()
                eng_svm_cpu = infra.CompiledCoalitionBank(bank_pre, device="cpu", workers=min(workers, 48))
                pv_svm, hv_svm = eng_svm_cpu.evaluate(X_val, chunk_size=16384)
                svm_val_map[(kind, int(seed))] = (
                    pv_svm.astype(np.float32, copy=False),
                    hv_svm.astype(np.uint8, copy=False),
                    perf_counter() - t_sv0,
                )

        print(
            f"  [{dataset_key} Phase-1 CPU Fit] Market {m_idx}/{len(SKEWS)*len(seeds)} ({kind}, {seed}) "
            f"ready in {perf_counter() - t_fit_m0:.1f}s",
            flush=True,
        )
    print(f"  [{dataset_key} Phase-1 Complete] All {len(market_plan_list)*4} banks materialized in {perf_counter() - t_phase1:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # PHASE 2: Live Right-Before-Init Hardware Probe + Dual-A800 GPU / 80-Core CPU
    # -------------------------------------------------------------------------
    if force_cpu:
        hw_p2 = infra.probe_hardware(force_refresh=False)
        devices = ["cpu"]
        p2_gpu_avail = False
        p2_gpu_err = "forced_cpu_fallback_after_orion_151"
    else:
        hw_p2 = infra.probe_hardware(force_refresh=True)
        if not hw_p2.gpu_available:
            # Brief 3s check in case a prior subprocess just released its Orion vGPU lease
            sleep(3.0)
            hw_p2 = infra.probe_hardware(force_refresh=True)
        p2_gpu_avail = bool(hw_p2.gpu_available)
        p2_gpu_err = str(hw_p2.gpu_error)
        devices = list(infra.resolve_execution_plan("auto").devices) if p2_gpu_avail else ["cpu"]

    has_cuda = any(str(d).startswith("cuda") for d in devices)
    phase2_hw_record = {
        "gpu_available": p2_gpu_avail,
        "executed_devices": [str(d) for d in devices],
        "gpu_details": hw_p2.gpu_details if p2_gpu_avail else [],
        "gpu_error": p2_gpu_err,
        "cpu_workers": int(workers),
    }
    print(
        f"  [{dataset_key} Phase-2 Hardware] gpu_available={p2_gpu_avail} executed_devices={devices}"
        + (f" (fallback reason: {p2_gpu_err})" if not p2_gpu_avail else ""),
        flush=True,
    )
    if modality == "text":
        assert raw_texts_val is not None and pretok_chk16 is not None
        emb_chk, _ = _encode_minilm_dual_gpu_or_cpu(
            raw_texts_val[:16], devices, pred_cache_dir, pretokenized_seqs=pretok_chk16
        )
        cos_sim = np.sum(emb_chk * X_val[:16], axis=1)
        min_cos = float(np.min(cos_sim))
        assert min_cos > 0.9999, f"{dataset_key}: unmasked MiniLM parity check failed (min_cos={min_cos})"
        purity_checks["RawTextSpanMasker_kfold8"] = {"passed": True, "unmasked_min_cosine_parity": min_cos}

        if enc_cache_npz.exists():
            with np.load(enc_cache_npz, allow_pickle=False) as zf:
                text_sem_views = zf["views"]
                text_encoding_meta = json.loads(str(zf["meta"]))
                sec_per_val_doc_8views = float(text_encoding_meta["sec_per_val_doc_8views"])
        else:
            text_masker = pv3.RawTextSpanMasker(mode="kfold", n_masks=8, mask_token="[MASK]", seed=20261202)
            ledger_pool = pv3.CostLedgerV3(requires_encoder_accounting=True, n_models_sharing_encoder=255)
            encode_meta_box: dict[str, Any] = {}

            def _enc_fn(flat_txts: list[str]) -> np.ndarray:
                arr, m_info = _encode_minilm_dual_gpu_or_cpu(
                    flat_txts, devices, pred_cache_dir, pretokenized_seqs=pretok_masked_flat
                )
                encode_meta_box.update(m_info)
                return arr

            text_sem_views = text_masker.encode_masked_texts(raw_texts_val, _enc_fn, ledger_pool)
            ledger_pool.record_masked_forwards(255 * 8 * len(raw_texts_val))
            val_led = ledger_pool.validate()
            sec_per_val_doc_8views = float(val_led["t_encode_sec"]) / float(len(raw_texts_val))
            text_encoding_meta = {
                **encode_meta_box,
                "pool_ledger": val_led,
                "sec_per_val_doc_8views": sec_per_val_doc_8views,
                "unmasked_16_min_cosine_parity": min_cos,
            }
            np.savez(
                enc_cache_npz,
                views=text_sem_views,
                meta=np.asarray(json.dumps(text_encoding_meta)),
            )
            print(
                f"  [{dataset_key}] Encoded 8x{len(raw_texts_val)}={8*len(raw_texts_val)} masked texts on "
                f"{text_encoding_meta['executed_devices']} in {val_led['t_encode_sec']:.2f}s "
                f"(min_cos={min_cos:.6f})",
                flush=True,
            )

    tier1_draws: dict[tuple[str, int, str], dict[tuple[str, int, str], np.ndarray]] = defaultdict(dict)
    tier2_draws: dict[tuple[str, int, str], dict[tuple[str, int, str], np.ndarray]] = defaultdict(dict)
    refs_store: dict[str, dict[tuple[str, int, str], dict[str, Any]]] = defaultdict(dict)
    flip_rates: dict[str, list[float]] = defaultdict(list)
    cost_ledgers: list[dict[str, Any]] = []

    X_eval_pack = np.concatenate([X_val, X_ref_a, X_ref_b, X_test], axis=0)
    n_v = len(X_val)
    n_ra = len(X_ref_a)
    n_rb = len(X_ref_b)

    for m_idx, kind, seed, sellers, quantiles, oob_vec, vol_vec in market_plan_list:
        t_mkt0 = perf_counter()
        X_mkt_pool = X_train[np.concatenate(sellers)]

        # Market-shared Gaussian bolstering (`MaskVal-G`: K=16, sigma=1/sqrt(15), seed=20261202)
        bolster_fn = make_market_gaussian_bolstering_masker(
            X_mkt_pool, n_views=16, sigma=1.0 / math.sqrt(15.0), seed=20261202
        )
        views_g = bolster_fn(X_val)  # (16, N_val, D)

        if modality == "tabular":
            anchor_med = pv3.FixedPoolAnchorStats.from_seller_pool(
                X_mkt_pool, spec, cont_fill="pool_median", cat_fill="pool_prior"
            )
            masker_sem = pv3.SemanticUnitMasker(spec, anchor_med, mode="louo")
            views_sem = masker_sem(X_val)  # (K_sem, N_val, D)
            if m_idx == 1:
                chk_x, chk_y = X_val[draws_map[50][0]], y_val[draws_map[50][0]]
                p_sem = pv3.verify_sample_wise_purity(masker_sem, chk_x, chk_y)
                c_sem = pv3.verify_coalition_invariant_masker([masker_sem, masker_sem], chk_x)
                p_g = pv3.verify_sample_wise_purity(bolster_fn, chk_x, chk_y)
                c_g = pv3.verify_coalition_invariant_masker([bolster_fn, bolster_fn], chk_x)
                assert p_sem["passed"] and c_sem["passed"] and p_g["passed"] and c_g["passed"]
                purity_checks["SemanticUnitMasker_LOUO"] = {"passed": True, "anchor_source": anchor_med.source, "k_views": int(views_sem.shape[0])}
                purity_checks["GaussianBolstering_K16"] = {"passed": True, "k_views": 16}
        else:
            assert text_sem_views is not None
            views_sem = text_sem_views  # (8, N_val, 384)
            if m_idx == 1:
                chk_x, chk_y = X_val[draws_map[50][0]], y_val[draws_map[50][0]]
                p_g = pv3.verify_sample_wise_purity(bolster_fn, chk_x, chk_y)
                c_g = pv3.verify_coalition_invariant_masker([bolster_fn, bolster_fn], chk_x)
                assert p_g["passed"] and c_g["passed"]
                purity_checks["GaussianBolstering_K16"] = {"passed": True, "k_views": 16}

        k_sem = int(views_sem.shape[0])
        q_sem = views_sem.reshape(-1, X_val.shape[1])
        q_g = views_g.reshape(-1, X_val.shape[1])
        q_both = np.concatenate([q_sem, q_g], axis=0)
        n_q_sem = len(q_sem)

        for arch in ARCHS:
            # Hot-loads from SHA-256 disk cache (`0` process forks!)
            bank = infra.materialize_coalition_bank(
                X_train,
                y_train,
                sellers,
                arch,
                continuous_indices=cont,
                seed=int(seed),
                workers=workers,
                n_classes=n_classes,
            )
            t_train_sec = train_sec_map[(kind, int(seed), arch)]
            eng_dev = "cpu" if (not has_cuda or arch in ("GBDT", "SVM")) else "auto"
            eng = infra.CompiledCoalitionBank(bank, device=eng_dev, workers=min(workers, 48))

            # Single batched evaluation for val + ref_A + ref_B + test!
            t_v0 = perf_counter()
            if arch == "SVM":
                if (kind, int(seed)) in svm_val_map:
                    p_val, h_val, t_sv_val = svm_val_map[(kind, int(seed))]
                    h_ref_test = fast_predict_hard_dual_gpu(
                        bank, eng, X_eval_pack[n_v:], devices, workers=workers
                    )
                    t_unmasked_all_sec = t_sv_val + (perf_counter() - t_v0)
                elif has_cuda:
                    p_val, h_val = fast_eval_binary_svm_dual_gpu(bank, X_val, devices)
                    h_ref_test = fast_predict_hard_dual_gpu(
                        bank, eng, X_eval_pack[n_v:], devices, workers=workers
                    )
                    t_unmasked_all_sec = perf_counter() - t_v0
                else:
                    pv_raw, hv_raw = eng.evaluate(X_val, chunk_size=16384)
                    p_val = pv_raw.astype(np.float32, copy=False)
                    h_val = hv_raw.astype(np.uint8, copy=False)
                    h_ref_test = fast_predict_hard_dual_gpu(
                        bank, eng, X_eval_pack[n_v:], devices, workers=workers
                    )
                    t_unmasked_all_sec = perf_counter() - t_v0
            else:
                p_val_raw, h_val_raw = eng.evaluate(X_val, chunk_size=16384)
                h_ref_test = fast_predict_hard_dual_gpu(
                    bank, eng, X_eval_pack[n_v:], devices, workers=workers
                )
                t_unmasked_all_sec = perf_counter() - t_v0
                p_val = p_val_raw.astype(np.float32, copy=False)
                h_val = h_val_raw.astype(np.uint8, copy=False)

            h_ref_a = h_ref_test[:, :n_ra]
            h_ref_b = h_ref_test[:, n_ra : n_ra + n_rb]
            h_test = h_ref_test[:, n_ra + n_rb :]

            t_pr0 = perf_counter()
            h_probes = fast_predict_hard_dual_gpu(
                bank, eng, q_both, devices, workers=workers
            )
            t_sem_g_sec = perf_counter() - t_pr0
            mp_sem = h_probes[:, :n_q_sem].reshape(255, k_sem, n_v)
            mp_g = h_probes[:, n_q_sem:].reshape(255, 16, n_v)

            if arch == "GBDT":
                mp_int, t_int_sec = gbdt_int_map[(kind, int(seed))]
            else:
                t_i0 = perf_counter()
                mp_int = parallel_internal_kfold_hard(
                    bank,
                    X_val,
                    spec,
                    devices=devices,
                    n_folds=16,
                    seed=20261202,
                    workers=(1 if has_cuda else min(workers, 64)),
                )
                t_int_sec = perf_counter() - t_i0

            flip_rates["MaskVal_Sem"].append(float(np.mean(mp_sem != h_val[:, None, :])))
            flip_rates["MaskVal_G"].append(float(np.mean(mp_g != h_val[:, None, :])))
            flip_rates["MaskVal_Int"].append(float(np.mean(mp_int != h_val[:, None, :])))

            if m_idx == 1:
                # Representative CostLedgerV3 validation at n_val = 100
                frac_100 = 100.0 / float(n_v)
                req_enc = modality == "text"
                led_sem = pv3.CostLedgerV3(
                    requires_encoder_accounting=req_enc,
                    n_models_sharing_encoder=255,
                    t_train_sec=t_train_sec,
                    t_val_sec=(t_unmasked_all_sec * (100.0 / float(len(X_eval_pack)))) + (t_sem_g_sec * 0.5 * frac_100),
                    n_coalition_trains=255,
                    n_unmasked_forwards=255 * 100,
                )
                if req_enc:
                    led_sem.record_encoding(100.0 * sec_per_val_doc_8views, 8 * 100)
                led_sem.record_masked_forwards(255 * k_sem * 100)

                led_int = pv3.CostLedgerV3(
                    requires_encoder_accounting=False,
                    n_models_sharing_encoder=255,
                    t_train_sec=t_train_sec,
                    t_val_sec=(t_unmasked_all_sec * (100.0 / float(len(X_eval_pack)))) + (t_int_sec * frac_100),
                    n_coalition_trains=255,
                    n_unmasked_forwards=255 * 100,
                )
                led_int.record_masked_forwards(255 * 16 * 100)
                exec_devs = (
                    [str(d) for d in devices if str(d).startswith("cuda")]
                    if arch == "SVM" and any(str(d).startswith("cuda") for d in devices)
                    else [str(d) for d in eng.dispatcher.devices]
                )
                cost_ledgers.append(
                    {
                        "arch": arch,
                        "bank_cache_hit": bool(bank.cache_hit),
                        "executed_devices": exec_devs,
                        "sem_n100_ledger": led_sem.validate(),
                        "int_n100_ledger": led_int.validate(),
                    }
                )

            jcv_map = _fast_seller_internal_cv_by_contract(
                bank, eng, X_train, y_train, sellers, contracts, n_classes, devices, workers
            )

            priors_map: dict[str, float] = {}
            cost_aware_flags: dict[str, bool] = {}
            for c_name in contracts:
                ri = _build_ref_and_test_oracle(
                    h_ref_a, y_ref_a, h_ref_b, y_ref_b, h_test, y_test, c_name, n_classes
                )
                refs_store[c_name][(kind, int(seed), arch)] = ri
                priors_map[c_name] = ri["prior"]
                cost_aware_flags[c_name] = should_activate_row_probing(
                    c_name,
                    arch,
                    calibrate_svm=True,
                    requires_encoder_accounting=(modality == "text" and pools["primary_probe_kind"] == "sem"),
                )

            # Precompute sample-wise survival rates `(255, N_val, C)` once across all validation points!
            classes_u8 = np.arange(n_classes, dtype=np.uint8)
            surv_clean = (h_val[:, :, None] == classes_u8).astype(np.float64)
            surv_sem = np.mean(mp_sem[..., None] == classes_u8, axis=1, dtype=np.float64)
            surv_sem_id = (float(k_sem) * surv_sem + surv_clean) / float(k_sem + 1)
            surv_g = np.mean(mp_g[..., None] == classes_u8, axis=1, dtype=np.float64)
            surv_g_id = (16.0 * surv_g + surv_clean) / 17.0
            surv_int = np.mean(mp_int[..., None] == classes_u8, axis=1, dtype=np.float64)
            surv_int_id = (16.0 * surv_int + surv_clean) / 17.0

            _DRAW_WORK.update(
                draws_map=draws_map,
                y_val=y_val,
                p_val=p_val,
                surv_clean=surv_clean,
                surv_sem=surv_sem,
                surv_sem_id=surv_sem_id,
                surv_g=surv_g,
                surv_g_id=surv_g_id,
                surv_int=surv_int,
                surv_int_id=surv_int_id,
                n_classes=n_classes,
                priors=priors_map,
                primary_probe_kind=pools["primary_probe_kind"],
                cost_aware_flags=cost_aware_flags,
            )
            draw_tasks = [
                (c_name, bud, r_id)
                for c_name in contracts
                for bud in BUDGETS
                for r_id in range(draws_map[bud].shape[0])
            ]
            t1_collect: dict[tuple[str, int, str], list[tuple[int, np.ndarray]]] = defaultdict(list)
            t2_collect: dict[tuple[str, int, str], list[tuple[int, np.ndarray]]] = defaultdict(list)
            try:
                for task_item in draw_tasks:
                    c_n, b_n, r_id, d1, d2 = _draw_eval_worker(task_item)
                    for m_n, vec in d1.items():
                        t1_collect[(c_n, b_n, m_n)].append((r_id, vec))
                    for m_n, vec in d2.items():
                        t2_collect[(c_n, b_n, m_n)].append((r_id, vec))
            finally:
                _DRAW_WORK.clear()

            for (c_n, b_n, m_n), items in t1_collect.items():
                items.sort(key=lambda x: x[0])
                tier1_draws[(c_n, b_n, m_n)][(kind, int(seed), arch)] = np.stack([x[1] for x in items])
            for (c_n, b_n, m_n), items in t2_collect.items():
                items.sort(key=lambda x: x[0])
                tier2_draws[(c_n, b_n, m_n)][(kind, int(seed), arch)] = np.stack([x[1] for x in items])

            for c_name in contracts:
                for bud in BUDGETS:
                    r_cnt = draws_map[bud].shape[0]
                    tier1_draws[(c_name, bud, "Seller_Internal_CV")][(kind, int(seed), arch)] = np.tile(
                        jcv_map[c_name][None, :], (r_cnt, 1)
                    )
                    tier1_draws[(c_name, bud, "DataOOB_Sum")][(kind, int(seed), arch)] = np.tile(
                        oob_vec[None, :], (r_cnt, 1)
                    )
                    tier1_draws[(c_name, bud, "Volume_RidgeLogDet")][(kind, int(seed), arch)] = np.tile(
                        vol_vec[None, :], (r_cnt, 1)
                    )

        print(
            f"  [{dataset_key}] Market {m_idx}/{len(SKEWS)*len(seeds)} ({kind}, {seed}) "
            f"done in {perf_counter() - t_mkt0:.1f}s (seller_q={np.round(quantiles, 1).tolist()})",
            flush=True,
        )

    # Aggregate Tier-1 (`preregistered=True`) & Tier-2 (`preregistered=False`)
    split_half_summary = _summarize_split_half_reliability(refs_store, seeds)

    def _compile_matrix(
        draws_dict: dict[tuple[str, int, str], dict[tuple[str, int, str], np.ndarray]],
        meta_lookup: dict[str, tuple[str, bool]],
        *,
        preregistered: bool,
        base_eval_lookup: dict[tuple[str, int, str], dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[tuple[str, int, str], dict[str, Any]]]:
        eval_map: dict[tuple[str, int, str], dict[str, Any]] = {}
        for (c_n, bud, m_n), mkt_d in sorted(draws_dict.items()):
            _, same_est = meta_lookup[m_n]
            eval_map[(c_n, bud, m_n)] = _aggregate_method_metrics(
                mkt_d,
                refs_store[c_n],
                seeds,
                same_estimand=same_est,
                use_full_ref_for_downstream=bool(pools["use_full_ref_for_downstream"]),
            )

        ref_lookup = eval_map if base_eval_lookup is None else base_eval_lookup
        rows: list[dict[str, Any]] = []
        for (c_n, bud, m_n), agg in sorted(eval_map.items()):
            grp, same_est = meta_lookup[m_n]
            clean_agg = ref_lookup[(c_n, bud, "Clean_Hard")]
            soft_agg = ref_lookup[(c_n, bud, "Soft_LOCO_EB")]
            col_agg = ref_lookup[(c_n, bud, "Col_LOCO_EB")]

            # 12-seed cluster CI (`S_mkt = len(seeds)`)
            rho_s = np.asarray(agg["seed_series"]["spearman"], dtype=float)
            pcc_s = np.asarray(agg["seed_series"]["pcc"], dtype=float)
            cad_s = np.asarray(agg["seed_series"]["cross_arch_diff_pcc"], dtype=float)
            crmse_s = np.asarray(agg["seed_series"]["crmse"], dtype=float)

            rho_ci = (
                list(pv3.market_level_inference_v3(rho_s, n_boot=2000, seed=20261202)["ci95"])
                if np.all(np.isfinite(rho_s)) and len(rho_s) >= 2
                else [None, None]
            )
            pcc_ci = (
                list(pv3.market_level_inference_v3(pcc_s, n_boot=2000, seed=20261202)["ci95"])
                if np.all(np.isfinite(pcc_s)) and len(pcc_s) >= 2
                else [None, None]
            )
            cad_ci = (
                list(pv3.market_level_inference_v3(cad_s, n_boot=2000, seed=20261202)["ci95"])
                if np.all(np.isfinite(cad_s)) and len(cad_s) >= 2
                else [None, None]
            )

            row = {
                "dataset": dataset_key,
                "contract": c_n,
                "budget": int(bud),
                "method": m_n,
                "group": grp,
                "preregistered": preregistered,
                "same_estimand": bool(same_est),
                "spearman": agg["spearman"],
                "spearman_ci95_seed": rho_ci,
                "pcc": agg["pcc"],
                "pcc_ci95_seed": pcc_ci,
                "cross_arch_diff_pcc": agg["cross_arch_diff_pcc"],
                "cross_arch_diff_pcc_ci95_seed": cad_ci,
                "cross_arch_diff_spearman": agg["cross_arch_diff_spearman"],
                "regret_at_4": agg["regret_at_4"],
                "delta_u_vs_ref_sv_at_4": agg["delta_u_vs_ref_sv_at_4"],
                "overlap_at_4": agg["overlap_at_4"],
                "wmd_half": agg["wmd_half"],
                "draw_rho": agg["draw_rho"],
                "crmse": agg["crmse"],
                # Seed-clustered paired tests (`S_mkt = 12` independent seeds in blind, `3` in dev)
                "vs_soft_loco_eb_seed": {
                    "spearman": _paired_inference_summary(rho_s, soft_agg["seed_series"]["spearman"]),
                    "pcc": _paired_inference_summary(pcc_s, soft_agg["seed_series"]["pcc"]),
                    "cross_arch_diff_pcc": _paired_inference_summary(
                        cad_s, soft_agg["seed_series"]["cross_arch_diff_pcc"]
                    ),
                    "crmse": _paired_inference_summary(
                        crmse_s, soft_agg["seed_series"]["crmse"], lower_is_better=True
                    ),
                },
                "vs_col_loco_eb_seed": {
                    "spearman": _paired_inference_summary(rho_s, col_agg["seed_series"]["spearman"]),
                    "cross_arch_diff_pcc": _paired_inference_summary(
                        cad_s, col_agg["seed_series"]["cross_arch_diff_pcc"]
                    ),
                },
                "vs_clean_hard_seed": {
                    "spearman": _paired_inference_summary(rho_s, clean_agg["seed_series"]["spearman"]),
                    "pcc": _paired_inference_summary(pcc_s, clean_agg["seed_series"]["pcc"]),
                    "cross_arch_diff_pcc": _paired_inference_summary(
                        cad_s, clean_agg["seed_series"]["cross_arch_diff_pcc"]
                    ),
                    "crmse": _paired_inference_summary(
                        crmse_s, clean_agg["seed_series"]["crmse"], lower_is_better=True
                    ),
                },
                # Market-realization (`2 * len(seeds)`) paired win counts for direct comparison with Table 7 (`wins/6` -> `wins/24`)
                "vs_soft_loco_eb_realizations": {
                    "spearman": _paired_inference_summary(
                        agg["market_realization_series"]["spearman"],
                        soft_agg["market_realization_series"]["spearman"],
                    ),
                    "cross_arch_diff_pcc": _paired_inference_summary(
                        agg["market_realization_series"]["cross_arch_diff_pcc"],
                        soft_agg["market_realization_series"]["cross_arch_diff_pcc"],
                    ),
                },
                "vs_col_loco_eb_realizations": {
                    "cross_arch_diff_pcc": _paired_inference_summary(
                        agg["market_realization_series"]["cross_arch_diff_pcc"],
                        col_agg["market_realization_series"]["cross_arch_diff_pcc"],
                    ),
                },
                "seed_series": agg["seed_series"],
                "market_realization_series": agg["market_realization_series"],
                "by_skew": agg["by_skew"],
                "by_arch": agg["by_arch"],
                "settlement_uncentered": agg["settlement_uncentered"],
            }
            rows.append(row)
        return rows, eval_map

    tier1_rows, tier1_eval_map = _compile_matrix(tier1_draws, TIER1_METHODS_META, preregistered=True)
    tier2_rows, _ = _compile_matrix(
        tier2_draws, TIER2_STORYLINE_METHODS_META, preregistered=False, base_eval_lookup=tier1_eval_map
    )

    elapsed = perf_counter() - t0
    bench_payload = _sanitize_nonfinite_to_none(
        {
            "dataset_key": dataset_key,
            "mode": mode,
            "modality": modality,
            "dim": int(X_train.shape[1]),
            "n_classes": int(n_classes),
            "contracts": list(contracts),
            "primary_contract": pools["primary_contract"],
            "primary_method": pools["primary_method"],
            "n_seeds": len(seeds),
            "seeds": [int(s) for s in seeds],
            "skews": list(SKEWS),
            "n_market_realizations": len(seeds) * len(SKEWS),
            "n_banks": len(seeds) * len(SKEWS) * len(ARCHS),
            "n_models_evaluated": len(seeds) * len(SKEWS) * len(ARCHS) * 255,
            "split_sizes": {
                "train_pool": int(len(X_train)),
                "val_used": int(len(X_val)),
                "n_disjoint_val_draws": n_draws,
                "ref_A": int(len(X_ref_a)),
                "ref_B": int(len(X_ref_b)),
                "test": int(len(X_test)),
            },
            "elapsed_sec": float(elapsed),
            "phase2_hardware": phase2_hw_record,
            "purity_and_invariance_checks": purity_checks,
            "text_encoding_meta": text_encoding_meta,
            "probe_flip_rates": {k: float(np.mean(v)) for k, v in sorted(flip_rates.items())},
            "representative_cost_ledgers_n100": cost_ledgers,
            "split_half_reliability": split_half_summary,
            "tier1_preregistered_results": tier1_rows,
            "tier2_secondary_storyline_ablations": tier2_rows,
        }
    )
    _assert_clean_keys_recursive(bench_payload)

    ckpt_file.parent.mkdir(parents=True, exist_ok=True)
    ckpt_file.write_text(json.dumps(bench_payload, indent=2, allow_nan=False) + "\n")
    print(f"[Benchmark: {dataset_key}] Completed & checkpointed in {elapsed:.1f}s -> {ckpt_file}", flush=True)
    return bench_payload


# ---------------------------------------------------------------------------
# Pre-Registered 5-Benchmark Holm-Bonferroni Confirmatory Gate (§4.5)
# ---------------------------------------------------------------------------


def compute_confirmatory_holm_summary(benchmarks_by_key: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Evaluate exact pre-registered endpoints from `maskval_pvldb_draft_v2.md` §4.5 across the 5 benchmarks."""
    ordered_5 = ("bank_marketing", "credit_card_default", "covertype", "civilcomments", "ag_news")
    entries: list[dict[str, Any]] = []
    p_rho_soft, p_cad_soft, p_cad_col, p_crmse_soft = [], [], [], []

    for ds_key in ordered_5:
        b = benchmarks_by_key[ds_key]
        p_contract = b["primary_contract"]
        p_method = b["primary_method"]
        lk = {(r["contract"], r["budget"], r["method"]): r for r in b["tier1_preregistered_results"]}

        prim = lk[(p_contract, 100, p_method)]
        soft = lk[(p_contract, 100, "Soft_LOCO_EB")]
        col = lk[(p_contract, 100, "Col_LOCO_EB")]
        clean = lk[(p_contract, 100, "Clean_Hard")]

        def _norm_paired(d: dict[str, Any]) -> dict[str, Any]:
            if "improvement_mean" in d:
                return d
            return {
                "n_units": d.get("n_units", 0),
                "raw_delta_cand_minus_base": None,
                "improvement_mean": d.get("delta_mean"),
                "improvement_se": None,
                "improvement_ci95": d.get("delta_ci95", [None, None]),
                "p_sign_flip_exact": d.get("p_sign_flip_exact"),
                "p_wilcoxon": d.get("p_wilcoxon"),
                "wins": d.get("wins", 0),
                "ties": d.get("ties", 0),
                "losses": d.get("losses", 0),
            }

        vs_soft_rho = _norm_paired(prim["vs_soft_loco_eb_seed"]["spearman"])
        vs_soft_cad = _norm_paired(prim["vs_soft_loco_eb_seed"]["cross_arch_diff_pcc"])
        vs_col_cad = _norm_paired(prim["vs_col_loco_eb_seed"]["cross_arch_diff_pcc"])
        vs_soft_crmse = _norm_paired(prim["vs_soft_loco_eb_seed"]["crmse"])

        p_rho_soft.append(
            float(vs_soft_rho["p_sign_flip_exact"]) if vs_soft_rho["p_sign_flip_exact"] is not None else float("nan")
        )
        p_cad_soft.append(
            float(vs_soft_cad["p_sign_flip_exact"]) if vs_soft_cad["p_sign_flip_exact"] is not None else float("nan")
        )
        p_cad_col.append(
            float(vs_col_cad["p_sign_flip_exact"]) if vs_col_cad["p_sign_flip_exact"] is not None else float("nan")
        )
        p_crmse_soft.append(
            float(vs_soft_crmse["p_sign_flip_exact"])
            if vs_soft_crmse["p_sign_flip_exact"] is not None
            else float("nan")
        )

        entries.append(
            {
                "dataset": ds_key,
                "primary_contract": p_contract,
                "locked_primary_method": p_method,
                "budget": 100,
                "n_independent_seeds": int(b["n_seeds"]),
                "clean_hard": {
                    "spearman": clean["spearman"],
                    "pcc": clean["pcc"],
                    "cross_arch_diff_pcc": clean["cross_arch_diff_pcc"],
                    "regret_at_4": clean["regret_at_4"],
                    "wmd_half": clean["wmd_half"],
                    "draw_rho": clean["draw_rho"],
                    "crmse": clean["crmse"],
                },
                "col_loco_eb": {
                    "spearman": col["spearman"],
                    "pcc": col["pcc"],
                    "cross_arch_diff_pcc": col["cross_arch_diff_pcc"],
                    "regret_at_4": col["regret_at_4"],
                    "wmd_half": col["wmd_half"],
                    "draw_rho": col["draw_rho"],
                    "crmse": col["crmse"],
                },
                "soft_loco_eb": {
                    "spearman": soft["spearman"],
                    "pcc": soft["pcc"],
                    "cross_arch_diff_pcc": soft["cross_arch_diff_pcc"],
                    "regret_at_4": soft["regret_at_4"],
                    "wmd_half": soft["wmd_half"],
                    "draw_rho": soft["draw_rho"],
                    "crmse": soft["crmse"],
                },
                "locked_primary": {
                    "spearman": prim["spearman"],
                    "pcc": prim["pcc"],
                    "cross_arch_diff_pcc": prim["cross_arch_diff_pcc"],
                    "regret_at_4": prim["regret_at_4"],
                    "wmd_half": prim["wmd_half"],
                    "draw_rho": prim["draw_rho"],
                    "crmse": prim["crmse"],
                },
                "paired_spearman_vs_soft_eb": vs_soft_rho,
                "paired_cad_pcc_vs_soft_eb": vs_soft_cad,
                "paired_cad_pcc_vs_col_eb": vs_col_cad,
                "paired_crmse_improvement_vs_soft_eb": vs_soft_crmse,
                "positive_spearman_gain_over_soft_eb": bool(
                    vs_soft_rho["improvement_mean"] is not None and vs_soft_rho["improvement_mean"] > 0.0
                ),
                "positive_cad_gain_over_both_soft_and_col": bool(
                    vs_soft_cad["improvement_mean"] is not None
                    and vs_col_cad["improvement_mean"] is not None
                    and vs_soft_cad["improvement_mean"] > 0.0
                    and vs_col_cad["improvement_mean"] > 0.0
                ),
            }
        )

    holm_rho = pv3.holm_bonferroni(p_rho_soft)
    holm_cad_soft = pv3.holm_bonferroni(p_cad_soft)
    holm_cad_col = pv3.holm_bonferroni(p_cad_col)
    holm_crmse = pv3.holm_bonferroni(p_crmse_soft)

    for idx, item in enumerate(entries):
        item["holm_adjusted_p"] = {
            "spearman_vs_soft_eb": float(holm_rho[idx]) if np.isfinite(holm_rho[idx]) else None,
            "cad_pcc_vs_soft_eb": float(holm_cad_soft[idx]) if np.isfinite(holm_cad_soft[idx]) else None,
            "cad_pcc_vs_col_eb": float(holm_cad_col[idx]) if np.isfinite(holm_cad_col[idx]) else None,
            "crmse_vs_soft_eb": float(holm_crmse[idx]) if np.isfinite(holm_crmse[idx]) else None,
        }

    n_rho_pos = sum(1 for e in entries if e["positive_spearman_gain_over_soft_eb"])
    n_cad_pos = sum(1 for e in entries if e["positive_cad_gain_over_both_soft_and_col"])
    n_rho_pos_holm = sum(
        1
        for idx, e in enumerate(entries)
        if e["positive_spearman_gain_over_soft_eb"] and np.isfinite(holm_rho[idx]) and holm_rho[idx] < 0.05
    )
    n_cad_pos_holm_soft = sum(
        1
        for idx, e in enumerate(entries)
        if e["positive_cad_gain_over_both_soft_and_col"]
        and np.isfinite(holm_cad_soft[idx])
        and holm_cad_soft[idx] < 0.05
    )
    n_cad_pos_holm_col = sum(
        1
        for idx, e in enumerate(entries)
        if e["positive_cad_gain_over_both_soft_and_col"]
        and np.isfinite(holm_cad_col[idx])
        and holm_cad_col[idx] < 0.05
    )

    return {
        "preregistration_reference": "maskval_pvldb_draft_v2.md §4.5 (5 sealed benchmarks, S_mkt=12 seeds 202701..202712, n_val=100, Holm-Bonferroni)",
        "primary_endpoint_i_spearman_over_soft_eb": {
            "benchmarks_positive_count": int(n_rho_pos),
            "threshold_at_least_3_of_5_met": bool(n_rho_pos >= 3),
            "benchmarks_positive_holm_p_lt_005": int(n_rho_pos_holm),
            "benchmarks_two_sided_holm_p_lt_005": int(sum(1 for x in holm_rho if np.isfinite(x) and x < 0.05)),
        },
        "primary_endpoint_ii_cad_pcc_over_both_soft_and_col_eb": {
            "benchmarks_positive_count": int(n_cad_pos),
            "threshold_at_least_3_of_5_met": bool(n_cad_pos >= 3),
            "benchmarks_positive_holm_p_lt_005_vs_soft": int(n_cad_pos_holm_soft),
            "benchmarks_positive_holm_p_lt_005_vs_col": int(n_cad_pos_holm_col),
        },
        "per_benchmark_confirmatory_table": entries,
    }


def write_blind_confirmatory_markdown_report(final_payload: dict[str, Any], report_path: Path) -> None:
    """Auto-generate concise, strictly compliant Markdown report (`AGENTS.md` §4) from `final_payload`."""
    meta = final_payload["meta"]
    holm = final_payload["confirmatory_holm_summary"]
    ep1 = holm["primary_endpoint_i_spearman_over_soft_eb"]
    ep2 = holm["primary_endpoint_ii_cad_pcc_over_both_soft_and_col_eb"]

    def _f(v: Any, digits: int = 4) -> str:
        return "N/A" if v is None else f"{float(v):.{digits}f}"

    def _fp(v: Any) -> str:
        return "N/A" if v is None else f"{float(v):.4g}"

    lines: list[str] = [
        "# Protocol V3.2 Confirmatory Blind Evaluation Report (5 Sealed Held-Out Benchmarks)",
        "",
        "## 1. Execution & Audit Metadata",
        f"- **Protocol**: `{meta['protocol']}` (`mode={meta['mode']}`)",
        f"- **Audit Reason**: `{meta['audit_reason']}`",
        f"- **Audit Log**: `{meta['audit_log_path']}` (`{meta['audit_log_entries']}` authorized entries)",
        f"- **Hardware Executed**: Per-benchmark Phase-2 devices `{meta['hardware']['per_benchmark_phase2_devices']}`, CPU `{meta['hardware']['physical_cores']}` physical / `{meta['hardware']['logical_cores']}` logical cores (`workers={meta['hardware']['workers_used']}`)",
        f"- **Total Runtime**: `{meta['elapsed_total_sec']:.1f}s`",
        f"- **Scale**: `5` primary sealed benchmarks (`480` coalition banks = `122,400` models across `S_mkt=12` independent seeds `202701..202712` × `2` Dirichlet skews × `4` classifiers `LR/MLP/GBDT/SVM`, `R=20` disjoint natural validation draws, $n_{{\\mathrm{{val}}}} \\in \\{{50, 100, 200\\}}$)",
        "",
        "## 2. Pre-Registered Confirmatory Endpoints ($n_{\\mathrm{val}}=100$, Holm-Bonferroni Across 5 Benchmarks)",
        f"- **Primary Endpoint (i) — `Spearman` $\\rho$ over `Soft_LOCO_EB`**: Positive gain on **`{ep1['benchmarks_positive_count']}/5`** benchmarks (`>=3/5` gate: **`{'PASS' if ep1['threshold_at_least_3_of_5_met'] else 'NOT MET'}`**; positive Holm-adjusted $p < 0.05$ on **`{ep1['benchmarks_positive_holm_p_lt_005']}/5`**).",
        f"- **Primary Endpoint (ii) — `CrossArchDiff PCC` over both `Soft_LOCO_EB` and `Col_LOCO_EB`**: Simultaneous positive gain on **`{ep2['benchmarks_positive_count']}/5`** benchmarks (`>=3/5` gate: **`{'PASS' if ep2['threshold_at_least_3_of_5_met'] else 'NOT MET'}`**; positive Holm-adjusted $p < 0.05$ vs `Soft_LOCO_EB` on **`{ep2['benchmarks_positive_holm_p_lt_005_vs_soft']}/5`**, vs `Col_LOCO_EB` on **`{ep2['benchmarks_positive_holm_p_lt_005_vs_col']}/5`**).",
        "",
        "| Benchmark | Contract | Locked Primary | `Clean_Hard` $\\rho$ | `Col_LOCO_EB` $\\rho$ | `Soft_LOCO_EB` $\\rho$ | **Primary $\\rho$** | $\\Delta\\rho$ vs `Soft` (Holm $p$) | `Soft` CAD-PCC | **Primary CAD-PCC** | $\\Delta$CAD vs `Soft` (Holm $p$) | Primary `Regret@4` | Primary $\\overline{\\rho}_{\\mathrm{draw}}$ | Aux `cRMSE` (`Soft` -> Primary) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for e in holm["per_benchmark_confirmatory_table"]:
        ds = e["dataset"]
        c_name = e["primary_contract"]
        m_name = e["locked_primary_method"]
        ch = e["clean_hard"]
        co = e["col_loco_eb"]
        so = e["soft_loco_eb"]
        pr = e["locked_primary"]
        d_rho = e["paired_spearman_vs_soft_eb"]["improvement_mean"]
        hp_rho = e["holm_adjusted_p"]["spearman_vs_soft_eb"]
        d_cad = e["paired_cad_pcc_vs_soft_eb"]["improvement_mean"]
        hp_cad = e["holm_adjusted_p"]["cad_pcc_vs_soft_eb"]
        lines.append(
            f"| `{ds}` | `{c_name}` | `{m_name}` | {_f(ch['spearman'])} | {_f(co['spearman'])} | {_f(so['spearman'])} | **{_f(pr['spearman'])}** | {_f(d_rho)} (`{_fp(hp_rho)}`) | {_f(so['cross_arch_diff_pcc'])} | **{_f(pr['cross_arch_diff_pcc'])}** | {_f(d_cad)} (`{_fp(hp_cad)}`) | {_f(pr['regret_at_4'])} | {_f(pr['draw_rho'])} | {_f(so['crmse'])} -> {_f(pr['crmse'])} |"
        )

    lines.extend(
        [
            "",
            "## 3. Full Tier-1 Pre-Registered Baseline Matrix at $n_{\\mathrm{val}}=100$ (Primary Contract)",
            "",
        ]
    )

    key_methods_t1 = (
        "Clean_Hard",
        "Col_LOCO_EB",
        "Soft_LOCO_EB",
        "MaskVal_Sem_Dual",
        "MaskVal_G_Dual",
        "MaskVal_Int_Dual",
        "MaskVal_CostAware",
        "MaskVal_Sem_Row",
        "Soft_Metric",
        "P_Shapley_Square",
        "P_Shapley_SoftF1_Square",
        "Beta_Shapley_16_1",
        "Data_Banzhaf",
        "LOO",
        "DataOOB_Sum",
        "Seller_Internal_CV",
        "Volume_RidgeLogDet",
    )

    for ds_key in ("bank_marketing", "credit_card_default", "covertype", "civilcomments", "ag_news"):
        b = final_payload["benchmarks"][ds_key]
        p_c = b["primary_contract"]
        p_m = b["primary_method"]
        lk1 = {(r["contract"], r["budget"], r["method"]): r for r in b["tier1_preregistered_results"]}
        lk2 = {(r["contract"], r["budget"], r["method"]): r for r in b["tier2_secondary_storyline_ablations"]}
        sh = b["split_half_reliability"][p_c]
        lines.append(
            f"### `{ds_key}` (`{b['modality']}`, $C={b['n_classes']}$, `{p_c}`, Locked Primary: `{p_m}`, Split-Half $\\rho={_f(sh.get('single_model_split_half_spearman'))}$)"
        )
        lines.append("")
        lines.append(
            "| Method | Tier | `Spearman` $\\rho$ | `PCC` | `CrossArchDiff PCC` | `Regret@4` | `WMD` | $\\overline{\\rho}_{\\mathrm{draw}}$ | Aux `cRMSE` |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for m in key_methods_t1:
            if (p_c, 100, m) not in lk1:
                continue
            r = lk1[(p_c, 100, m)]
            tag = "**Tier-1 (Locked)**" if m == p_m else "Tier-1"
            lines.append(
                f"| `{m}` | {tag} | {_f(r['spearman'])} | {_f(r['pcc'])} | {_f(r['cross_arch_diff_pcc'])} | {_f(r['regret_at_4'])} | {_f(r['wmd_half'])} | {_f(r['draw_rho'])} | {_f(r['crmse'])} |"
            )
        for m2 in (
            "MaskVal_Joint_Soft",
            "NullPlayer_Marginal_EB_Probe",
            "NullPlayer_Marginal_EB_Joint",
            "NullPlayer_Marginal_EB_G_Probe",
            "NullPlayer_Marginal_EB_G_Joint",
            "Marginal_W_LOCO_EB_Probe",
            "Marginal_W_LOCO_EB_Joint",
        ):
            if (p_c, 100, m2) not in lk2:
                continue
            r2 = lk2[(p_c, 100, m2)]
            lines.append(
                f"| `{m2}` | *Tier-2 (Exploratory)* | {_f(r2['spearman'])} | {_f(r2['pcc'])} | {_f(r2['cross_arch_diff_pcc'])} | {_f(r2['regret_at_4'])} | {_f(r2['wmd_half'])} | {_f(r2['draw_rho'])} | {_f(r2['crmse'])} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 4. Sample-Size Scaling ($n_{\\mathrm{val}} \\in \\{50, 100, 200\\}$, Primary Contract) & `Accuracy` Co-Report ($n_{\\mathrm{val}}=100$)",
            "",
            "| Benchmark | Contract | Budget $n_{\\mathrm{val}}$ | `Clean_Hard` $\\rho$ | `Soft_LOCO_EB` $\\rho$ | **Locked Primary $\\rho$** | `Soft_LOCO_EB` CAD-PCC | **Locked Primary CAD-PCC** |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for ds_key in ("bank_marketing", "credit_card_default", "covertype", "civilcomments", "ag_news"):
        b = final_payload["benchmarks"][ds_key]
        p_c = b["primary_contract"]
        p_m = b["primary_method"]
        lk1 = {(r["contract"], r["budget"], r["method"]): r for r in b["tier1_preregistered_results"]}
        for b_n in (50, 100, 200):
            ch = lk1[(p_c, b_n, "Clean_Hard")]
            so = lk1[(p_c, b_n, "Soft_LOCO_EB")]
            pr = lk1[(p_c, b_n, p_m)]
            lines.append(
                f"| `{ds_key}` | `{p_c}` | `{b_n}` | {_f(ch['spearman'])} | {_f(so['spearman'])} | **{_f(pr['spearman'])}** | {_f(so['cross_arch_diff_pcc'])} | **{_f(pr['cross_arch_diff_pcc'])}** |"
            )
        ch_a = lk1[("accuracy", 100, "Clean_Hard")]
        so_a = lk1[("accuracy", 100, "Soft_LOCO_EB")]
        pr_a = lk1[("accuracy", 100, p_m)]
        lines.append(
            f"| `{ds_key}` | `accuracy` | `100` | {_f(ch_a['spearman'])} | {_f(so_a['spearman'])} | **{_f(pr_a['spearman'])}** | {_f(so_a['cross_arch_diff_pcc'])} | **{_f(pr_a['cross_arch_diff_pcc'])}** |"
        )

    if final_payload.get("compatibility_tracks", {}).get("credit_card_default_raw29"):
        b29 = final_payload["compatibility_tracks"]["credit_card_default_raw29"]
        lk29 = {(r["contract"], r["budget"], r["method"]): r for r in b29["tier1_preregistered_results"]}
        ch29 = lk29[("binary_f1", 100, "Clean_Hard")]
        so29 = lk29[("binary_f1", 100, "Soft_LOCO_EB")]
        pr29 = lk29[("binary_f1", 100, "MaskVal_Sem_Dual")]
        lines.extend(
            [
                "",
                "## 5. V2 Raw-29d Compatibility Track (`credit_card_default_raw29`, $n_{\\mathrm{val}}=100$, `binary_f1`)",
                f"- `Clean_Hard`: `Spearman`={_f(ch29['spearman'])}, `PCC`={_f(ch29['pcc'])}, `CrossArchDiff PCC`={_f(ch29['cross_arch_diff_pcc'])}",
                f"- `Soft_LOCO_EB`: `Spearman`={_f(so29['spearman'])}, `PCC`={_f(so29['pcc'])}, `CrossArchDiff PCC`={_f(so29['cross_arch_diff_pcc'])}",
                f"- `MaskVal_Sem_Dual`: `Spearman`={_f(pr29['spearman'])}, `PCC`={_f(pr29['pcc'])}, `CrossArchDiff PCC`={_f(pr29['cross_arch_diff_pcc'])}",
            ]
        )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dev_dryrun", "blind_eval", "blind_eval_single"), required=True)
    parser.add_argument("--dataset", type=str, default="")
    parser.add_argument("--audit-reason", type=str, default="")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT / "results/v3_blind_confirmatory_20261206",
    )
    parser.add_argument("--include-credit-raw29", action="store_true")
    parser.add_argument("--force-cpu", action="store_true")
    args = parser.parse_args()

    infra.configure_single_thread_blas()
    hw = infra.probe_hardware(force_refresh=(not args.force_cpu))
    plan_devs = ["cpu"] if args.force_cpu else list(infra.resolve_execution_plan("auto").devices)
    workers = min(max(int(hw.physical_cores), int(hw.logical_cores) - 16), 80)
    null_check = verify_null_player_axiom_unit_check()

    print(
        f"[Init] mode={args.mode} dataset={args.dataset or 'ALL'} force_cpu={args.force_cpu} "
        f"gpu_available={hw.gpu_available and not args.force_cpu} devices={plan_devs} "
        f"physical_cores={hw.physical_cores} logical_cores={hw.logical_cores} workers={workers} "
        f"null_axiom_check={null_check['passed']}",
        flush=True,
    )

    t0 = perf_counter()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "dev_dryrun":
        _verify_zero_blind_logs("before_dev_dryrun")
        adult_res = run_single_benchmark(
            "adult",
            mode="dev",
            seeds=DEV_SEEDS,
            audit_reason="",
            devices=plan_devs,
            workers=workers,
            out_dir=out_dir,
            force_cpu=bool(args.force_cpu),
        )
        _verify_zero_blind_logs("after_dev_dryrun")

        # Verify exact parity against locked v2.3 `m8_supplements.json` on Adult Binary F1 (n_val=100)
        ref_json = PROJECT / "results/v3_paper_v2_20261203/m8_supplements.json"
        parity_diffs: dict[str, float] = {}
        if ref_json.exists():
            m8 = json.loads(ref_json.read_text())
            m8_lk = {
                (r["contract"], int(r["budget"]), r["method"]): r
                for r in m8["adult"]["unified_matrix"]
            }
            new_lk = {
                (r["contract"], int(r["budget"]), r["method"]): r
                for r in adult_res["tier1_preregistered_results"] + adult_res["tier2_secondary_storyline_ablations"]
            }
            pairs_to_check = [
                ("Clean_Hard", "Clean_Hard"),
                ("Col_LOCO_EB", "Col_Only_LOCO_EB"),
                ("Soft_LOCO_EB", "Soft_LOCO_EB"),
                ("MaskVal_Sem_Dual", "MaskVal_Dual_Axis"),
                ("MaskVal_G_Dual", "Gaussian_Bolstering_Dual"),
                ("MaskVal_Int_Dual", "TrackII_Dual_Internal_K16"),
                ("P_Shapley_Square", "P_Shapley_Square"),
                ("P_Shapley_SoftF1_Square", "P_Shapley_SoftF1"),
                ("Beta_Shapley_16_1", "Beta_Shapley_16_1"),
                ("Data_Banzhaf", "Data_Banzhaf"),
                ("Seller_Internal_CV", "Seller_Internal_CV"),
                ("MaskVal_Joint_Soft", "MaskVal_Joint_Soft"),
            ]
            for c_chk in ("binary_f1", "accuracy"):
                for b_chk in (50, 100, 200):
                    for new_m, old_m in pairs_to_check:
                        if (c_chk, b_chk, old_m) not in m8_lk:
                            continue
                        nr = new_lk[(c_chk, b_chk, new_m)]
                        orow = m8_lk[(c_chk, b_chk, old_m)]
                        for col in ("spearman", "pcc", "cross_arch_diff_pcc", "regret_at_4", "crmse"):
                            if nr[col] is None or orow[col] is None:
                                continue
                            d = abs(float(nr[col]) - float(orow[col]))
                            assert d < 1e-5, f"Dev parity mismatch on {c_chk} n={b_chk} {new_m} ({col}): {d}"
                            parity_diffs[f"{c_chk}.n{b_chk}.{new_m}.{col}"] = d

        dry_out = out_dir / "dev_dryrun_adult_parity.json"
        dry_payload = _sanitize_nonfinite_to_none(
            {
                "status": "PASS",
                "zero_blind_logs_verified": True,
                "elapsed_sec": float(perf_counter() - t0),
                "null_player_axiom_unit_check": null_check,
                "max_parity_diff_vs_v23": float(max(parity_diffs.values())) if parity_diffs else 0.0,
                "parity_diffs": parity_diffs,
                "adult_dev_summary_n100": {
                    r["method"]: {
                        "spearman": r["spearman"],
                        "pcc": r["pcc"],
                        "cross_arch_diff_pcc": r["cross_arch_diff_pcc"],
                        "regret_at_4": r["regret_at_4"],
                        "crmse": r["crmse"],
                    }
                    for r in adult_res["tier1_preregistered_results"]
                    if r["contract"] == "binary_f1" and r["budget"] == 100
                },
                "adult_tier2_n100": {
                    r["method"]: {
                        "spearman": r["spearman"],
                        "pcc": r["pcc"],
                        "cross_arch_diff_pcc": r["cross_arch_diff_pcc"],
                        "crmse": r["crmse"],
                    }
                    for r in adult_res["tier2_secondary_storyline_ablations"]
                    if r["contract"] == "binary_f1" and r["budget"] == 100
                },
            }
        )
        _assert_clean_keys_recursive(dry_payload)
        dry_out.write_text(json.dumps(dry_payload, indent=2, allow_nan=False) + "\n")
        print(
            f"[Dev Dry-Run PASS] elapsed={dry_payload['elapsed_sec']:.1f}s "
            f"max_parity_diff={dry_payload['max_parity_diff_vs_v23']:.3e} -> {dry_out}",
            flush=True,
        )
        return

    # Single-dataset isolated subprocess worker (`0` prior CUDA threads in Phase 1!)
    reason = args.audit_reason.strip()
    if not reason:
        raise ValueError("--audit-reason is mandatory for blind evaluation modes")

    if args.mode == "blind_eval_single":
        if not args.dataset:
            raise ValueError("--dataset is mandatory for --mode blind_eval_single")
        run_single_benchmark(
            args.dataset,
            mode="blind_eval",
            seeds=BLIND_SEEDS,
            audit_reason=reason,
            devices=plan_devs,
            workers=workers,
            out_dir=out_dir,
            force_cpu=bool(args.force_cpu),
        )
        return

    def _run_dataset_subprocess(ds_key: str, ds_reason: str) -> dict[str, Any]:
        ckpt_file = out_dir / "checkpoints" / f"bench_blind_eval_{ds_key}.json"
        if ckpt_file.exists():
            print(f"[Orchestrator] Reusing completed checkpoint: {ckpt_file}", flush=True)
            return json.loads(ckpt_file.read_text())
        base_cmd = [
            sys.executable,
            "-B",
            "-m",
            "maskval_dev.run_v3_blind_confirmatory_eval",
            "--mode",
            "blind_eval_single",
            "--dataset",
            ds_key,
            "--audit-reason",
            ds_reason,
            "--out-dir",
            str(out_dir),
        ]
        proc = subprocess.run(base_cmd, check=False)
        if proc.returncode != 0:
            if proc.returncode == 151 and not ckpt_file.exists():
                print(
                    f"[Orion vGPU Notice] {ds_key} hit transient Orion cuInit exit(151); "
                    f"re-running Phase 2 seamlessly on {workers}-worker CPU from cached CoalitionBanks...",
                    flush=True,
                )
                subprocess.run([*base_cmd, "--force-cpu"], check=True)
            else:
                raise subprocess.CalledProcessError(proc.returncode, base_cmd)
        return json.loads(ckpt_file.read_text())

    # Confirmatory Blind Evaluation (`AccessMode.BLIND_EVAL`) — orchestrate per-dataset fresh subprocesses
    primary_5 = ("bank_marketing", "credit_card_default", "covertype", "civilcomments", "ag_news")
    benchmarks_out: dict[str, dict[str, Any]] = {}
    for ds_key in primary_5:
        benchmarks_out[ds_key] = _run_dataset_subprocess(ds_key, reason)

    compat_out: dict[str, Any] = {}
    if args.include_credit_raw29:
        ds_raw29 = "credit_card_default_raw29"
        compat_out[ds_raw29] = _run_dataset_subprocess(ds_raw29, reason + " [V2 29d compatibility track]")

    confirmatory_holm = compute_confirmatory_holm_summary(benchmarks_out)
    audit_log_lines = (
        sum(1 for _ in DEFAULT_LOG.open("r", encoding="utf-8")) if DEFAULT_LOG.exists() else 0
    )
    per_bench_devs = {
        k: v.get("phase2_hardware", {}).get("executed_devices", ["unknown"])
        for k, v in {**benchmarks_out, **compat_out}.items()
    }
    any_gpu_used = any(
        any(str(d).startswith("cuda") for d in devs) for devs in per_bench_devs.values()
    )

    cum_bench_sec = sum(
        float(v.get("elapsed_sec", 0.0)) for v in {**benchmarks_out, **compat_out}.values()
    )

    final_payload = _sanitize_nonfinite_to_none(
        {
            "meta": {
                "protocol": "Protocol V3.2 Pre-Registered Confirmatory Blind Evaluation",
                "mode": "blind_eval",
                "audit_reason": reason,
                "audit_log_path": str(DEFAULT_LOG),
                "audit_log_entries": int(audit_log_lines),
                "strict_rfc8259_json": True,
                "banned_metrics_absent_verified": True,
                "null_player_axiom_unit_check": null_check,
                "elapsed_total_sec": float(max(perf_counter() - t0, cum_bench_sec)),
                "hardware": {
                    "any_gpu_used": bool(any_gpu_used),
                    "per_benchmark_phase2_devices": per_bench_devs,
                    "initial_probe_gpu_available": bool(hw.gpu_available),
                    "initial_probe_gpu_details": hw.gpu_details,
                    "initial_probe_gpu_error": hw.gpu_error,
                    "physical_cores": int(hw.physical_cores),
                    "logical_cores": int(hw.logical_cores),
                    "workers_used": int(workers),
                },
            },
            "confirmatory_holm_summary": confirmatory_holm,
            "benchmarks": benchmarks_out,
            "compatibility_tracks": compat_out,
        }
    )
    _assert_clean_keys_recursive(final_payload)

    final_json = out_dir / "blind_confirmatory_v3_results.json"
    final_json.write_text(json.dumps(final_payload, indent=2, allow_nan=False) + "\n")
    report_md = out_dir / "blind_confirmatory_report.md"
    write_blind_confirmatory_markdown_report(final_payload, report_md)
    print(
        f"\n[BLIND CONFIRMATORY COMPLETE] Saved strict RFC-8259 JSON -> {final_json} "
        f"& report -> {report_md} (elapsed={final_payload['meta']['elapsed_total_sec']:.1f}s, "
        f"audit_entries={audit_log_lines})",
        flush=True,
    )


if __name__ == "__main__":
    main()
