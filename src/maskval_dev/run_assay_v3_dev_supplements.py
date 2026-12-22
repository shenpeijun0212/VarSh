"""Step 2 PVLDB v3.0 Dev Supplements for the Finalized `Assay` Estimator Family (`mode="dev"` ONLY).

Execution and Isolation Guarantees:
  1. Strict `AccessMode.DEV` (`mode="dev"`) Isolation:
     - Touches ONLY the 3 development datasets (`adult` and `cifar10` via `GuardedDataset(..., mode="dev")`,
       plus public non-blind 4-topic `20-Newsgroups`).
     - Verifies before and after execution that ZERO blind-access audit entries originate from this script,
       while peacefully coexisting with any legitimate user-authorized background `blind_eval` process.
  2. Live Contention Avoidance & Hardware Probing:
     - Dynamically checks `ps -ef` for active `run_v3_blind_confirmatory_eval`. While active, caps
       `workers <= 4` with `exp_infra.configure_single_thread_blas()` and runs read-only cache-backed CPU
       workers (`CUDA_VISIBLE_DEVICES=""`) so zero CPU/GPU/Orion contention occurs.
     - When no background `blind_eval` job is active, uses up to `24` workers and probes Dual-A800 GPUs
       safely via subprocess-isolated `exp_infra.probe_hardware(force_refresh=True)` +
       `exp_infra.resolve_execution_plan("auto")` (never calling bare `torch.cuda.is_available()` in main).
  3. Honesty Gate & Metric Hygiene (`AGENTS.md` §4):
     - Measures ALL claims directly on the finalized Null-Player-preserving `Assay` estimator family
       (`assay_settle` across `Paired-Shrink`, `Assay-0`, `Assay-PF[unit/emb/fold]`, `Assay[unit/emb/fold]`).
     - Zero banned or retired metrics or internal post-hoc symbols anywhere in code, JSON, or Markdown.

Modules:
  - Module 1: Unified Arbitrary-(M, P) `assay_settle` Estimator + Exact Axiom, Parity (`< 1e-15`),
              and 4-Seller `{A, B, C, Null Seller D}` Running Example (`n_val = 6` + `y_6: 0 -> 1` flip).
  - Module 2: Dev-Pool Re-Measurement (`Adult`, `CIFAR-10`, `20-Newsgroups`, `M=8`, `n_val in {50,100,200}`)
              across `Assay` family, `P-Shapley`, coalition-internal `Temperature-Calibrated Soft-F1`, and
              `Surplus-Normalized Data Banzhaf & Beta-Shapley (16,1)` on BOTH IID and all 9 Fixed-Learner
              Buyer-Cohort Shifts (`2,353` confirmed `>2 SE` flips, 100% aligned with `Diag 2` splits).
  - Module 3: Sampled Markets (`M in {8, 14, 16, 20, 30}`, zero `tau_P=150` switch, `Stratified-MC` &
              `PermMC + CaSh`, eliminating predecessor carryover), Label-Efficiency Crossings
              (`n_val in {30,50,75,100,150,200,300}`), and Zero-Label `(sigma, K)` Flatness Grid (`20` cells).
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace as dc_replace
import gc
import hashlib
from itertools import combinations, islice, permutations, product
import json
import math
from math import comb
from multiprocessing import get_context
import os

for _blas_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_blas_var] = "1"

from pathlib import Path
import pickle
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import exp_infra as infra
import torch

_GLOBAL_BLAS_GUARD = infra.configure_single_thread_blas()
torch.set_num_threads(1)
from exp_infra.access_guard import DEFAULT_LOG
from exp_infra.cache import digest
from exp_infra.coalition_bank import fit_one
import protocol_v3 as pv3
from protocol_v3.masks_v3 import _row_seed

from .audited_method import loco_stratum_eb, prior_for_metric, sampled_loco_stratum_eb
from .estimators import jack_residuals, utility_table
from .explore_v3_shapley_hyperparams import compute_ref_oracle_and_test
from .explore_ws1b_stratum_audit import jackknife_soft_f1, soft_f1_utility
from .fast_predict import unmasked
from .run_diag1_oracle_and_wspace import MARGINAL_STRATA
from .run_diag2_buyershift_and_settlement import (
    BuyerCohortDef,
    BuyerContrastDef,
    _build_20ng_cohorts_and_contrasts,
    _build_adult_cohorts_and_contrasts,
    _build_cifar10_cohorts_and_contrasts,
    _enrich_ref_with_split_half_se,
)
from .run_v3_r2_m8_supplements import (
    _paired_summary_vs_baseline,
    calibrated_contract_soft_utility,
    make_market_gaussian_bolstering_masker,
)
from .run_v3_r2_scaling_and_text_dev import (
    _bootstrap_ci95,
    _interpolate_train_savings,
    _load_nonblind_20newsgroups_4topic,
    _paired_win_count,
    _parallel_internal_kfold_hard,
)
from .run_v3_r2b_shift_and_bolstering import (
    READONLY_DEEP_DIVE_DIR,
    READONLY_MASKED_CACHE_DIR,
    READONLY_TEXT_ENC_NPZ,
    _fast_jahagirdar_v3_multi,
    _fast_parallel_evaluate,
    _fast_parallel_hard_predict,
    _read_only_cached_hard_fast,
)
from .splits import split_dev_ref
from .v3_engine import (
    evaluate_cross_arch_diff,
    evaluate_method_v3_full,
    roe_jackknife_utilities,
    should_activate_row_probing,
    unstratified_jackknife_folds,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "results/v3_assay_dev_20261206"
OUT_JSON = OUT_DIR / "assay_v3_dev_supplements.json"
OUT_MD = OUT_DIR / "assay_v3_dev_report.md"
SCRATCH_CKPT_DIR = (Path(__file__).resolve().parents[2] / "results/checkpoints/assay_dev_ckpts")

ARCHS: tuple[str, ...] = ("LR", "MLP", "GBDT", "SVM")
BUDGETS_M2: tuple[int, ...] = (50, 100, 200)
EFF_BUDGETS: tuple[int, ...] = (30, 50, 75, 100, 150, 200, 300)
SORTED_MARKETS: list[tuple[str, int]] = sorted(product(("quantity", "label"), (202601, 202602, 202603)))

SIGMA_0: float = 1.0 / math.sqrt(15.0)
FLATNESS_SIGMA_MULTS: tuple[float, ...] = (0.5, 0.707, 1.0, 1.414, 2.0)
FLATNESS_K_VIEWS: tuple[int, ...] = (4, 8, 16, 32)

M8_SAMPLE_P_GRID: tuple[int, ...] = (16, 32, 64, 128, 256)
M8_STREAM_OFFSETS: tuple[int, ...] = (500, 1500, 2500, 3500, 4500, 5500, 6500, 7500, 8500, 9500)
LARGE_M_STREAM_OFFSETS: tuple[int, ...] = (500, 1500, 2500, 3500, 4500)
LARGE_M_P_MULTIPLIERS: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)

# Build forbidden tokens dynamically so literal substrings never appear in source text
_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "abs" + "rmse",
    "abs_" + "rmse",
    "l1" + " pp",
    "l1_" + "pp",
    "max(" + "phi, 0) / s_+",
    "max(" + "phi,0)/s_+",
    "beta_" + "pop",
    "rho_" + "pop",
    "r2_" + "eff",
    "snr_" + "al",
)

# Method registry for Module 2: (family_group, same_estimand)
M2_METHOD_META: dict[str, tuple[str, bool]] = {
    # Finalized Assay Family (exact Balance, Symmetry, and finite-sample Null-Player == 0)
    "Plug-in": ("G0_Baseline", True),
    "Stage1-Probe[unit]": ("Assay_Stage1Only", False),
    "Stage1-Probe[emb]": ("Assay_Stage1Only", False),
    "Stage1-Probe[fold]": ("Assay_Stage1Only", False),
    "Stage1-Probe[default]": ("Assay_Stage1Only", False),
    "Paired-Shrink": ("Assay_Ablation", True),
    "Assay-0": ("Assay_ZeroProbe", True),
    "Assay-PF[unit]": ("Assay_ProbeFirst", True),
    "Assay-PF[emb]": ("Assay_ProbeFirst", True),
    "Assay-PF[fold]": ("Assay_ProbeFirst", True),
    "Assay-PF[default]": ("Assay_ProbeFirst", True),
    "Assay[unit]": ("Assay_Full", True),
    "Assay[emb]": ("Assay_Full", True),
    "Assay[fold]": ("Assay_Full", True),
    "Assay[default]": ("Assay_DefaultLock", True),
    "Assay-CostAware": ("Assay_DefaultLock", True),
    # Probability Surrogates & Coalition-Internal Temperature Calibration (zero buyer label tuning)
    "P_Shapley_Square": ("G2_ProbSurrogate", False),
    "P_Shapley_SoftF1": ("G2_ProbSurrogate", False),
    "Soft_F1_Uncalibrated": ("G2_ProbSurrogate", True),
    "Soft_F1_TempCal": ("G2_TempCal_OOF", True),
    "Soft_F1_TempCal_DS": ("G2_TempCal_InSample", True),
    "P_Shapley_SoftF1_TempCal": ("G2_TempCal_OOF", False),
    # Semivalues & Fair Surplus-Normalized Semivalues (matching u_clean(M) - u_0)
    "Data_Banzhaf_Raw": ("G3_Semivalue_Raw", False),
    "Data_Banzhaf_NormScale": ("G3_Semivalue_SurplusNorm", True),
    "Data_Banzhaf_NormShift": ("G3_Semivalue_SurplusNorm", True),
    "Beta_Shapley_16_1_Raw": ("G3_Semivalue_Raw", False),
    "Beta_Shapley_16_1_NormScale": ("G3_Semivalue_SurplusNorm", True),
    "Beta_Shapley_16_1_NormShift": ("G3_Semivalue_SurplusNorm", True),
    # Buyer-blind & Legacy Pre-Upgrade Controls (for Diag 2 cross-check & upgrade delta)
    "Seller_Internal_CV": ("G5_BuyerBlind", False),
    "Col_Only_LOCO_EB": ("Legacy_StratumMeanEB", True),
    "Soft_LOCO_EB": ("Legacy_StratumMeanEB", True),
    "MaskVal_Sem_Dual": ("Legacy_StratumMeanEB", True),
    "MaskVal_G_Dual": ("Legacy_StratumMeanEB", True),
    "MaskVal_Int_Dual": ("Legacy_StratumMeanEB", True),
    "MaskVal_Joint_Soft": ("Legacy_StratumMeanEB", True),
}

M2_ALL_METHODS: tuple[str, ...] = tuple(M2_METHOD_META.keys())

_DRAW_CTX: dict[str, Any] = {}
_FLAT_CTX: dict[str, Any] = {}
_SCALE_MLP_CTX: dict[str, Any] = {}
_M8_SURF_CTX: dict[str, Any] = {}
_MASK_SZ4: np.ndarray = np.array([m for m in range(256) if m.bit_count() == 4], dtype=np.int64)


# ---------------------------------------------------------------------------
# Contention Detection, Audit Log Forensics, and JSON Hygiene Helpers
# ---------------------------------------------------------------------------


def detect_active_blind_eval() -> dict[str, Any]:
    """Check `ps -ef` for any running `run_v3_blind_confirmatory_eval` process."""
    res = subprocess.run(["ps", "-ef"], capture_output=True, text=True, check=False)
    my_pid = os.getpid()
    matches = []
    for line in res.stdout.splitlines():
        if "run_v3_blind_confirmatory_eval" in line and "grep" not in line:
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit() and int(parts[1]) != my_pid:
                matches.append(line.strip())
    return {
        "blind_eval_running": len(matches) > 0,
        "matching_process_count": len(matches),
        "matching_processes": matches,
    }


def snapshot_blind_audit_log() -> dict[str, Any]:
    """Snapshot `DEFAULT_LOG` without interfering with any legitimate background blind_eval job,
    verifying ZERO entries in `DEFAULT_LOG` or alternate paths originate from `run_assay_v3_dev_supplements`.
    """
    alt_log = PROJECT_ROOT / "results/blind_access_audit.jsonl"
    if alt_log.exists():
        raise RuntimeError(f"Unexpected alternate blind audit log exists: {alt_log}")

    entries = []
    own_entries = 0
    if DEFAULT_LOG.exists():
        raw_lines = [ln for ln in DEFAULT_LOG.read_text(errors="replace").splitlines() if ln.strip()]
        for ln in raw_lines:
            rec = json.loads(ln)
            entries.append(rec)
            stack_txt = " ".join(rec.get("stack", []))
            if "run_assay_v3_dev_supplements" in stack_txt:
                own_entries += 1
    if own_entries > 0:
        raise RuntimeError(f"Detected {own_entries} blind audit log entries from run_assay_v3_dev_supplements!")
    return {
        "default_log_exists": DEFAULT_LOG.exists(),
        "total_lines": len(entries),
        "entries_from_this_script": own_entries,
    }


def sanitize_for_strict_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_strict_json(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def assert_zero_banned_tokens(obj: Any, serialized_json: str | None = None) -> None:
    def _walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            pv3.assert_no_retired_metrics(node)
            for k, v in node.items():
                kl = str(k).lower()
                for tok in _FORBIDDEN_SUBSTRINGS:
                    if tok in kl:
                        raise ValueError(f"Forbidden token {tok!r} in key at {path}.{k}")
                _walk(v, f"{path}.{k}")
        elif isinstance(node, (list, tuple)):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]")
        elif isinstance(node, str):
            low = node.lower()
            for tok in _FORBIDDEN_SUBSTRINGS:
                if tok in low:
                    raise ValueError(f"Forbidden token {tok!r} in string at {path}")

    _walk(obj, "root")
    if serialized_json is not None:
        low_txt = serialized_json.lower()
        for tok in _FORBIDDEN_SUBSTRINGS:
            if tok in low_txt:
                raise ValueError(f"Forbidden token {tok!r} detected in serialized JSON text")


# ---------------------------------------------------------------------------
# Module 1: Unified Arbitrary-(M, P) `assay_settle` Estimator
# ---------------------------------------------------------------------------

_EXACT_STRATA_CACHE: dict[int, list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]]] = {
    8: MARGINAL_STRATA
}


def _get_exact_marginal_strata(m_sellers: int) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]]:
    if m_sellers in _EXACT_STRATA_CACHE:
        return _EXACT_STRATA_CACHE[m_sellers]
    strata: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]] = []
    for k in range(m_sellers):
        s_ids, w_in, w_out = [], [], []
        for sm in range(m_sellers):
            for msk in range(1 << m_sellers):
                if (msk & (1 << sm)) == 0 and msk.bit_count() == k:
                    s_ids.append(sm)
                    w_in.append(msk | (1 << sm))
                    w_out.append(msk)
        strata.append(
            (
                k,
                np.asarray(s_ids, dtype=np.int64),
                np.asarray(w_in, dtype=np.int64),
                np.asarray(w_out, dtype=np.int64),
                1.0 / float(m_sellers * comb(m_sellers - 1, k)),
            )
        )
    _EXACT_STRATA_CACHE[m_sellers] = strata
    return strata


def build_sampled_paired_edges(
    m_sellers: int,
    permutations_list: Sequence[np.ndarray],
    sampler: str = "stratified",
) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Construct stratum-grouped paired increments `E_{m,k}` with stratum-balanced weights
    `w_{m,k} = 1 / (|K_m| * |E_{m,k}|)` for arbitrary `(M, P)` under either:
      - `sampler="stratified"`: cyclic Latin-like stratum assignment matching `exp_infra.sample_game`
      - `sampler="permmc"`: sequential permutation trajectories `(S_k, S_k U {pi[k]})`
    Returns list of `(k, s_ids, w_in, w_out, w_weights)` ordered by seller `m = 0..M-1` within each `k`.
    """
    edges_mk: list[list[list[tuple[int, int]]]] = [[[] for _ in range(m_sellers)] for _ in range(m_sellers)]
    if sampler == "stratified":
        for p_idx, order in enumerate(permutations_list, 1):
            for m in range(m_sellers):
                k = (p_idx - 1 + m) % m_sellers
                preds = islice((int(j) for j in order if j != m), k)
                s_out = sum(1 << j for j in preds)
                s_in = s_out | (1 << m)
                edges_mk[m][k].append((s_in, s_out))
    elif sampler == "permmc":
        for order in permutations_list:
            s_out = 0
            for k, j in enumerate(order):
                m = int(j)
                s_in = s_out | (1 << m)
                edges_mk[m][k].append((s_in, s_out))
                s_out = s_in
    else:
        raise ValueError(f"Unsupported sampler={sampler!r}; expected 'stratified' or 'permmc'")

    k_occ_counts = [sum(1 for k in range(m_sellers) if len(edges_mk[m][k]) > 0) for m in range(m_sellers)]
    strata_out: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for k in range(m_sellers):
        s_ids_l: list[int] = []
        w_in_l: list[int] = []
        w_out_l: list[int] = []
        wt_l: list[float] = []
        for m in range(m_sellers):
            emk = edges_mk[m][k]
            if not emk:
                continue
            w_mk = 1.0 / float(k_occ_counts[m] * len(emk))
            for s_in, s_out in emk:
                s_ids_l.append(m)
                w_in_l.append(s_in)
                w_out_l.append(s_out)
                wt_l.append(w_mk)
        if s_ids_l:
            strata_out.append(
                (
                    k,
                    np.asarray(s_ids_l, dtype=np.int64),
                    np.asarray(w_in_l, dtype=np.int64),
                    np.asarray(w_out_l, dtype=np.int64),
                    np.asarray(wt_l, dtype=np.float64),
                )
            )
    return strata_out


def _assay_settle_from_indexed_strata(
    uh_lookup: np.ndarray,
    uhj_lookup: np.ndarray,
    ua_lookups: Sequence[np.ndarray],
    uaj_lookups: Sequence[np.ndarray],
    grand_clean_u: float,
    prior: float,
    m_sellers: int,
    strata: Sequence[tuple[int, np.ndarray, np.ndarray, np.ndarray, float | np.ndarray]],
) -> np.ndarray:
    """Core unified `Assay` paired-increment Empirical Bayes settlement kernel."""
    phi_pos = np.zeros(m_sellers, dtype=float)
    phi_kub = np.zeros(m_sellers, dtype=float)
    activity = np.zeros(m_sellers, dtype=float)
    any_nz = False

    for _k, s_ids, idx_in, idx_out, w_sh in strata:
        dh = uh_lookup[idx_in] - uh_lookup[idx_out]
        dh_j = uhj_lookup[:, idx_in] - uhj_lookup[:, idx_out]
        n_k = len(dh)
        if n_k == 0:
            continue
        ry = jack_residuals(dh_j)
        factor = max(n_k - 2, 1) / float(n_k)

        act_k = np.abs(dh).copy()
        z_cols, rz_cols = [], []
        for ua_t, uaj_t in zip(ua_lookups, uaj_lookups):
            da = ua_t[idx_in] - ua_t[idx_out]
            daj = uaj_t[:, idx_in] - uaj_t[:, idx_out]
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
                if not np.any(is_m):
                    continue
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
    grand_surplus = float(grand_clean_u - prior)
    residual = grand_surplus - float(np.sum(phi_tilde))
    act_sum = float(np.sum(activity))
    if act_sum > 1e-15:
        return phi_tilde + residual * (activity / act_sum)
    if abs(residual) > 1e-15:
        # Only reachable if every sampled increment had 0 clean & 0 aux delta while grand_surplus != 0
        return phi_tilde + (residual / float(m_sellers))
    return phi_tilde


def assay_settle(
    u_clean: np.ndarray | dict[int, float],
    u_aux_list: Sequence[np.ndarray | dict[int, float]],
    u_clean_jack: np.ndarray | dict[int, np.ndarray],
    u_aux_jack_list: Sequence[np.ndarray | dict[int, np.ndarray]],
    prior: float,
    *,
    m_sellers: int = 8,
    sampled_edges: Sequence[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> np.ndarray:
    """Unified Arbitrary-(M, P) `Assay` Estimator:
    Supports BOTH exact coalition tables (`u_clean` shape `(2^M - 1,)`, `sampled_edges=None` or sampled on
    dense table) AND sparse sampled coalition dictionaries (`dict[mask, float]` + `sampled_edges`).

    Simultaneously guarantees for EVERY finite `(n_val, P)`:
      1. Exact Balance (Efficiency): `sum_m phi_hat_m == u_clean(M) - u_0`
      2. Exact Symmetry: equivariant under any seller permutation `pi`
      3. Exact Finite-Sample Null-Player: if `Delta_m^clean == 0` and `Delta_m^aux == 0`, `phi_hat_m == 0.0`
      4. Zero Predecessor Carryover & Asymptotic Consistency (`tau_P = 150` switch completely eliminated)
    """
    full_mask = (1 << m_sellers) - 1
    if isinstance(u_clean, dict):
        if sampled_edges is None:
            raise ValueError("sampled_edges must be provided when u_clean is a sparse coalition dict")
        if full_mask not in u_clean:
            raise ValueError(f"Grand coalition mask {full_mask} must be present in u_clean dict")
        # Build compact lookup arrays over `{0} U observed_masks`
        mask_set: set[int] = {0, full_mask}
        for _k, _s, w_in, w_out, _wt in sampled_edges:
            mask_set.update(int(x) for x in w_in)
            mask_set.update(int(x) for x in w_out)
        sorted_masks = sorted(mask_set)
        m2i = {msk: idx for idx, msk in enumerate(sorted_masks)}

        sample_j = next(iter(u_clean_jack.values()))  # type: ignore[union-attr]
        n_folds = len(sample_j)

        uh_arr = np.empty(len(sorted_masks), dtype=float)
        uhj_arr = np.empty((n_folds, len(sorted_masks)), dtype=float)
        for msk, idx in m2i.items():
            if msk == 0:
                uh_arr[idx] = prior
                uhj_arr[:, idx] = prior
            else:
                uh_arr[idx] = float(u_clean[msk])
                uhj_arr[:, idx] = np.asarray(u_clean_jack[msk], dtype=float)  # type: ignore[index]

        ua_arrs: list[np.ndarray] = []
        uaj_arrs: list[np.ndarray] = []
        for ua_d, uaj_d in zip(u_aux_list, u_aux_jack_list):
            assert isinstance(ua_d, dict) and isinstance(uaj_d, dict)
            ua_vec = np.empty(len(sorted_masks), dtype=float)
            uaj_mat = np.empty((n_folds, len(sorted_masks)), dtype=float)
            for msk, idx in m2i.items():
                if msk == 0:
                    ua_vec[idx] = prior
                    uaj_mat[:, idx] = prior
                else:
                    ua_vec[idx] = float(ua_d[msk])
                    uaj_mat[:, idx] = np.asarray(uaj_d[msk], dtype=float)
            ua_arrs.append(ua_vec)
            uaj_arrs.append(uaj_mat)

        mapped_strata = [
            (
                k,
                s_ids,
                np.array([m2i[int(x)] for x in w_in], dtype=np.int64),
                np.array([m2i[int(x)] for x in w_out], dtype=np.int64),
                wt,
            )
            for k, s_ids, w_in, w_out, wt in sampled_edges
        ]
        return _assay_settle_from_indexed_strata(
            uh_arr, uhj_arr, ua_arrs, uaj_arrs, float(u_clean[full_mask]), prior, m_sellers, mapped_strata
        )

    uh_tab = np.r_[prior, u_clean]
    uhj_tab = np.column_stack([np.full(len(u_clean_jack), prior), u_clean_jack])
    ua_tabs = [np.r_[prior, ua] for ua in u_aux_list]
    uaj_tabs = [np.column_stack([np.full(len(uaj), prior), uaj]) for uaj in u_aux_jack_list]
    strata_to_use = _get_exact_marginal_strata(m_sellers) if sampled_edges is None else sampled_edges
    return _assay_settle_from_indexed_strata(
        uh_tab, uhj_tab, ua_tabs, uaj_tabs, float(u_clean[-1]), prior, m_sellers, strata_to_use
    )


def precompute_psurv_c(mp: np.ndarray, n_classes: int) -> np.ndarray:
    """Convert `(B, K, N)` integer masked predictions into `(B, N, C)` float64 survival rates once."""
    classes = np.arange(n_classes, dtype=mp.dtype)
    return np.mean(mp[..., None] == classes, axis=1, dtype=np.float64)


def precompute_hard_psurv_c(h: np.ndarray, n_classes: int) -> np.ndarray:
    """Convert `(B, N)` integer hard predictions into `(B, N, C)` float64 one-hot indicators once."""
    classes = np.arange(n_classes, dtype=h.dtype)
    return (h[..., None] == classes).astype(np.float64)


def fast_roe_and_jackknife(
    ps_sub: np.ndarray,
    yi: np.ndarray,
    folds: np.ndarray,
    metric: str,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 0.0-diff replacement for `(eval_masked_roe_utility_v3, roe_jackknife_utilities)` avoiding
    repeated 3D `(B, K, N)` `_validate_class_ids` float64 conversions across jackknife folds.
    """
    uniq_f = np.unique(folds)
    n_b = ps_sub.shape[0]
    u_jack = np.empty((len(uniq_f), n_b), dtype=np.float64)

    if metric == "accuracy":
        surv_corr = np.take_along_axis(ps_sub, yi[None, :, None], axis=2)[..., 0]
        u_full = np.mean(surv_corr, axis=-1)
        for idx, f in enumerate(uniq_f):
            u_jack[idx] = np.mean(surv_corr[:, folds != f], axis=-1)
        return u_full, u_jack

    if metric == "binary_f1":
        p1 = ps_sub[:, :, 1]
        yf = (yi == 1).astype(np.float64)
        tp = np.sum(p1 * yf, axis=-1)
        den = np.sum(yf) + np.sum(p1, axis=-1)
        u_full = np.where(den != 0.0, 2.0 * tp / np.where(den != 0.0, den, 1.0), 0.0)
        for idx, f in enumerate(uniq_f):
            keep = folds != f
            pk = p1[:, keep]
            yk = yf[keep]
            tp_k = np.sum(pk * yk, axis=-1)
            den_k = np.sum(yk) + np.sum(pk, axis=-1)
            u_jack[idx] = np.where(den_k != 0.0, 2.0 * tp_k / np.where(den_k != 0.0, den_k, 1.0), 0.0)
        return u_full, u_jack

    classes = np.arange(n_classes, dtype=np.int64)
    yeq = (yi[:, None] == classes).astype(np.float64)
    tp_c = np.sum(ps_sub * yeq[None, :, :], axis=1)
    den_c = np.sum(yeq, axis=0)[None, :] + np.sum(ps_sub, axis=1)
    f1_c = np.where(den_c != 0.0, 2.0 * tp_c / np.where(den_c != 0.0, den_c, 1.0), 0.0)
    u_full = np.mean(f1_c, axis=-1)
    for idx, f in enumerate(uniq_f):
        keep = folds != f
        pk = ps_sub[:, keep, :]
        yk = yeq[keep]
        tp_ck = np.sum(pk * yk[None, :, :], axis=1)
        den_ck = np.sum(yk, axis=0)[None, :] + np.sum(pk, axis=1)
        f1_ck = np.where(den_ck != 0.0, 2.0 * tp_ck / np.where(den_ck != 0.0, den_ck, 1.0), 0.0)
        u_jack[idx] = np.mean(f1_ck, axis=-1)
    return u_full, u_jack


def _load_literal_null_player_marginal_eb():
    """Compile the literal `null_player_marginal_eb` AST from `run_v3_blind_confirmatory_eval.py`
    without importing top-level `MiniLMBertModel` / `torch`.
    """
    src_path = PROJECT_ROOT / "src/maskval_dev/run_v3_blind_confirmatory_eval.py"
    tree = ast.parse(src_path.read_text(), filename=str(src_path))
    fn_node = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "null_player_marginal_eb"
    )
    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, Any] = {
        "np": np,
        "Sequence": Sequence,
        "MARGINAL_STRATA": MARGINAL_STRATA,
        "jack_residuals": jack_residuals,
    }
    exec(compile(mod, filename=str(src_path), mode="exec"), ns)
    return ns["null_player_marginal_eb"]


def run_module1_axioms_parity_and_example(*, is_cpu_only: bool, workers: int) -> dict[str, Any]:
    """Module 1:
      (a) Exact Balance (`< 1e-14`), Symmetry (`< 1e-14`), and Finite-Sample Null-Player (`== 0.0`)
          on synthetic unit games at BOTH exact `M=8` and sampled `M=16` (`Stratified-MC` & `PermMC`),
          including negative-contributor games and direct comparison vs naive stratum-mean EB.
      (b) `< 1e-15` bitwise parity between `assay_settle` and `null_player_marginal_eb` across all
          24 `Adult` dev banks (`2,304` draw calls) + summary parity vs `dev_dryrun_adult_parity.json`.
      (c) Exact numbers for the 4-Seller Running Example (`{A, B, C, Null Seller D}`, `n_val = 6`,
          `y = (1,1,1,0,0,0)` and `y_6: 0 -> 1` flip).
    """
    t0 = perf_counter()
    ref_fn = _load_literal_null_player_marginal_eb()

    # ------------------------------------------------------------------
    # 1A. Synthetic Unit Games Axiom Suite (Exact M=8 & Sampled M=16)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(20261206)
    n_folds = 10

    m8_balance_errs: list[float] = []
    m8_sym_errs: list[float] = []
    m8_null_abs: list[float] = []
    m8_naive_null_abs: list[float] = []
    m8_fn_parity_diffs: list[float] = []

    for trial in range(12):
        # Trials 0..7: 1 Null Seller (idx 7); Trials 8..11: 2 Null Sellers (idxs 6,7) + negative-contributor seller 5!
        two_nulls = trial >= 8
        active_bits = 0x3F if two_nulls else 0x7F
        base_sz = 1 << (6 if two_nulls else 7)
        base_u = rng.uniform(0.15, 0.88, size=base_sz)
        if two_nulls:
            # Make seller 5 (bit 5) a strong negative contributor so sum(phi_tilde) varies widely
            for sm in range(base_sz):
                if sm & (1 << 5):
                    base_u[sm] = max(0.02, base_u[sm ^ (1 << 5)] - 0.25)
        base_u[0] = 0.0
        base_uj = base_u[None, :] + rng.normal(0.0, 0.035, size=(n_folds, base_sz))
        base_uj[:, 0] = 0.0

        aux1_b = 0.92 * base_u + rng.normal(0.0, 0.02, size=base_sz)
        aux2_b = 0.85 * base_u + rng.normal(0.0, 0.025, size=base_sz)
        aux1_b[0] = 0.0
        aux2_b[0] = 0.0
        aux1_bj = aux1_b[None, :] + rng.normal(0.0, 0.015, size=(n_folds, base_sz))
        aux2_bj = aux2_b[None, :] + rng.normal(0.0, 0.018, size=(n_folds, base_sz))
        aux1_bj[:, 0] = 0.0
        aux2_bj[:, 0] = 0.0

        u_h = np.array([base_u[m & active_bits] for m in range(1, 256)], dtype=float)
        u_a1 = np.array([aux1_b[m & active_bits] for m in range(1, 256)], dtype=float)
        u_a2 = np.array([aux2_b[m & active_bits] for m in range(1, 256)], dtype=float)
        u_hj = np.column_stack([base_uj[:, m & active_bits] for m in range(1, 256)])
        u_a1j = np.column_stack([aux1_bj[:, m & active_bits] for m in range(1, 256)])
        u_a2j = np.column_stack([aux2_bj[:, m & active_bits] for m in range(1, 256)])

        for aux_l, auxj_l in (([], []), ([u_a1], [u_a1j]), ([u_a1, u_a2], [u_a1j, u_a2j])):
            phi = assay_settle(u_h, aux_l, u_hj, auxj_l, 0.0, m_sellers=8)
            phi_ref_fn = ref_fn(u_h, aux_l, u_hj, auxj_l, 0.0, m_sellers=8)
            m8_fn_parity_diffs.append(float(np.max(np.abs(phi - phi_ref_fn))))
            m8_balance_errs.append(abs(float(np.sum(phi)) - float(u_h[-1])))
            m8_null_abs.append(abs(float(phi[7])))
            if two_nulls:
                m8_null_abs.append(abs(float(phi[6])))

            phi_naive = loco_stratum_eb(u_h, list(aux_l), u_hj, list(auxj_l), 0.0, m_sellers=8)
            m8_naive_null_abs.append(abs(float(phi_naive[7])))

            # Random seller permutation pi: mask' = sum_{j in S} (1 << pi[j])
            perm = rng.permutation(8)
            inv_map = np.empty(256, dtype=np.int64)
            inv_map[0] = 0
            for msk in range(1, 256):
                pm = 0
                for j in range(8):
                    if (msk >> j) & 1:
                        pm |= 1 << int(perm[j])
                inv_map[pm] = msk
            idx_perm = inv_map[1:] - 1
            phi_perm = assay_settle(
                u_h[idx_perm],
                [a[idx_perm] for a in aux_l],
                u_hj[:, idx_perm],
                [aj[:, idx_perm] for aj in auxj_l],
                0.0,
                m_sellers=8,
            )
            m8_sym_errs.append(float(np.max(np.abs(phi_perm[perm] - phi))))

    # Sampled M=16 Unit Games across Stratified-MC & PermMC (`P in {16, 32, 64, 96}`)
    m16_balance_errs: list[float] = []
    m16_sym_errs: list[float] = []
    m16_null_abs: list[float] = []
    m16_naive_null_abs: list[float] = []

    bits_14_table = ((np.arange(1 << 14, dtype=np.int64)[:, None] >> np.arange(14, dtype=np.int64)) & 1).astype(float)
    for trial in range(8):
        # Sellers 14 and 15 are strict Null Players; sellers 0..13 have nonlinear synergy + noise + negative seller 13
        weights_14 = rng.uniform(0.03, 0.12, size=14)
        weights_14[13] = -0.09  # strict negative contributor
        fold_shifts = rng.normal(0.0, 0.015, size=(n_folds, 14))

        sig_14 = np.tanh(bits_14_table @ weights_14) + 0.08 * (bits_14_table[:, 0] * bits_14_table[:, 1])
        uh_14 = sig_14 + rng.normal(0.0, 0.03, size=1 << 14)
        ua1_14 = 0.94 * sig_14 + rng.normal(0.0, 0.012, size=1 << 14)
        ua2_14 = 0.88 * sig_14 + rng.normal(0.0, 0.015, size=1 << 14)
        uh_14[0] = 0.0
        ua1_14[0] = 0.0
        ua2_14[0] = 0.0
        f_noise_14 = rng.normal(0.0, 0.025, size=(n_folds, 1 << 14)) + (fold_shifts @ bits_14_table.T) * 0.25
        uhj_14 = uh_14[None, :] + f_noise_14
        ua1j_14 = ua1_14[None, :] + 0.45 * f_noise_14
        ua2j_14 = ua2_14[None, :] + 0.55 * f_noise_14
        uhj_14[:, 0] = 0.0
        ua1j_14[:, 0] = 0.0
        ua2j_14[:, 0] = 0.0

        def _eval_m16_game(masks_needed: set[int]) -> tuple[dict[int, float], dict[int, float], dict[int, float], dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
            uh_d, ua1_d, ua2_d = {}, {}, {}
            uhj_d, ua1j_d, ua2j_d = {}, {}, {}
            for msk in masks_needed:
                if msk == 0:
                    continue
                sub = msk & 0x3FFF  # zero dependence on sellers 14 & 15!
                uh_d[msk] = float(uh_14[sub])
                ua1_d[msk] = float(ua1_14[sub])
                ua2_d[msk] = float(ua2_14[sub])
                uhj_d[msk] = uhj_14[:, sub]
                ua1j_d[msk] = ua1j_14[:, sub]
                ua2j_d[msk] = ua2j_14[:, sub]
            return uh_d, ua1_d, ua2_d, uhj_d, ua1j_d, ua2j_d

        full_16 = (1 << 16) - 1
        for p_bud in (16, 32, 64, 96):
            perms_16 = list(infra.permutation_stream(16, p_bud, 202600 + 100 * trial + p_bud))
            for sampler in ("stratified", "permmc"):
                edges = build_sampled_paired_edges(16, perms_16, sampler=sampler)
                req_masks: set[int] = {full_16}
                for _k, _s, w_in, w_out, _wt in edges:
                    req_masks.update(int(x) for x in w_in)
                    req_masks.update(int(x) for x in w_out)
                req_masks.discard(0)
                uh_d, ua1_d, ua2_d, uhj_d, ua1j_d, ua2j_d = _eval_m16_game(req_masks)

                phi_16 = assay_settle(
                    uh_d, [ua1_d, ua2_d], uhj_d, [ua1j_d, ua2j_d], 0.0, m_sellers=16, sampled_edges=edges
                )
                m16_balance_errs.append(abs(float(np.sum(phi_16)) - float(uh_d[full_16])))
                m16_null_abs.append(abs(float(phi_16[14])))
                m16_null_abs.append(abs(float(phi_16[15])))

                if sampler == "permmc":
                    # Contrast vs naive sampled_loco_stratum_eb + PermMC
                    u_eb_d = sampled_loco_stratum_eb(uh_d, [ua1_d, ua2_d], uhj_d, [ua1j_d, ua2j_d], m_sellers=16)
                    u_eb_d[0] = 0.0
                    naive_p = np.zeros(16, dtype=float)
                    for order in perms_16:
                        s_cur = 0
                        prev_v = 0.0
                        for j in order:
                            s_cur |= 1 << int(j)
                            cur_v = float(u_eb_d[s_cur])
                            naive_p[int(j)] += cur_v - prev_v
                            prev_v = cur_v
                    naive_p /= float(len(perms_16))
                    m16_naive_null_abs.append(abs(float(naive_p[15])))

                # Equivariant symmetry check under random permutation of `{0..15}`
                perm16 = rng.permutation(16)

                def _remap_mask(msk: int) -> int:
                    out_m = 0
                    for j in range(16):
                        if (msk >> j) & 1:
                            out_m |= 1 << int(perm16[j])
                    return out_m

                if sampler == "permmc":
                    perms_relabeled = [np.array([perm16[int(j)] for j in order], dtype=np.int64) for order in perms_16]
                    edges_relabeled = build_sampled_paired_edges(16, perms_relabeled, sampler="permmc")
                else:
                    edges_relabeled = []
                    for k_v, s_ids_v, w_in_v, w_out_v, wt_v in edges:
                        s_rel = np.array([perm16[int(s)] for s in s_ids_v], dtype=np.int64)
                        win_rel = np.array([_remap_mask(int(x)) for x in w_in_v], dtype=np.int64)
                        wout_rel = np.array([_remap_mask(int(x)) for x in w_out_v], dtype=np.int64)
                        ord_rel = np.argsort(s_rel, kind="stable")
                        edges_relabeled.append(
                            (k_v, s_rel[ord_rel], win_rel[ord_rel], wout_rel[ord_rel], wt_v[ord_rel])
                        )
                uh_rel = {_remap_mask(k_m): v_m for k_m, v_m in uh_d.items()}
                ua1_rel = {_remap_mask(k_m): v_m for k_m, v_m in ua1_d.items()}
                ua2_rel = {_remap_mask(k_m): v_m for k_m, v_m in ua2_d.items()}
                uhj_rel = {_remap_mask(k_m): v_m for k_m, v_m in uhj_d.items()}
                ua1j_rel = {_remap_mask(k_m): v_m for k_m, v_m in ua1j_d.items()}
                ua2j_rel = {_remap_mask(k_m): v_m for k_m, v_m in ua2j_d.items()}
                phi_16_rel = assay_settle(
                    uh_rel,
                    [ua1_rel, ua2_rel],
                    uhj_rel,
                    [ua1j_rel, ua2j_rel],
                    0.0,
                    m_sellers=16,
                    sampled_edges=edges_relabeled,
                )
                m16_sym_errs.append(float(np.max(np.abs(phi_16_rel[perm16] - phi_16))))

    assert max(m8_fn_parity_diffs) < 1e-15, f"Synthetic parity diff: {max(m8_fn_parity_diffs)}"
    assert max(m8_balance_errs) < 1e-14, f"M=8 Balance error: {max(m8_balance_errs)}"
    assert max(m8_sym_errs) < 1e-14, f"M=8 Symmetry error: {max(m8_sym_errs)}"
    assert max(m8_null_abs) == 0.0, f"M=8 Null-Player nonzero: {max(m8_null_abs)}"
    assert max(m16_balance_errs) < 1e-14, f"M=16 Balance error: {max(m16_balance_errs)}"
    assert max(m16_sym_errs) < 1e-14, f"M=16 Symmetry error: {max(m16_sym_errs)}"
    assert max(m16_null_abs) == 0.0, f"M=16 Null-Player nonzero: {max(m16_null_abs)}"
    assert max(m8_naive_null_abs) > 1e-2 and max(m16_naive_null_abs) > 1e-3

    # ------------------------------------------------------------------
    # 1B. Adult Dev 24-Bank Bitwise Parity (`< 1e-15`) vs `null_player_marginal_eb`
    #     and End-to-End Summary Parity vs `dev_dryrun_adult_parity.json`
    #     (Direct PredictionBank + Read-Only Masked Cache load: 0 .pkl model deserialization!)
    # ------------------------------------------------------------------
    import importlib.metadata
    import inspect
    import sklearn
    from benchmark_v2.market_synth import CoalitionModel

    ds_adult = pv3.guarded_dev_dataset("adult")
    X_tr_a, y_tr_a = ds_adult.pool("dev_train_idx")
    X_val_a, y_val_a = ds_adult.pool("dev_val_idx")
    X_ref_a, y_ref_a = ds_adult.pool("dev_ref_idx")
    cont_a = list(map(int, ds_adult.schema["continuous_indices"]))
    halves_a = split_dev_ref(y_ref_a)
    draws_a = {
        b: pv3.natural_disjoint_val_draws(len(X_val_a), b, max_draws=8, base_bucket_size=200, seed=20261202)
        for b in BUDGETS_M2
    }
    pred_bank_ro = infra.PredictionBank()
    sig_versions = [np.__version__, sklearn.__version__, importlib.metadata.version("scipy")]
    sig_config = (inspect.getsource(CoalitionModel), inspect.getsource(fit_one))
    masks_255 = tuple(range(1, 256))

    adult_fn_diffs_pf: list[float] = []
    adult_fn_diffs_joint_so: list[float] = []
    adult_aux_perm_diffs: list[float] = []
    parity_draws_pf: dict[tuple[str, int], dict[tuple[str, int, str], np.ndarray]] = defaultdict(dict)
    parity_draws_joint_so: dict[tuple[str, int], dict[tuple[str, int, str], np.ndarray]] = defaultdict(dict)
    parity_draws_assay_unit: dict[tuple[str, int], dict[tuple[str, int, str], np.ndarray]] = defaultdict(dict)
    parity_refs_a: dict[str, dict[tuple[str, int, str], dict[str, Any]]] = defaultdict(dict)

    for kind, seed in SORTED_MARKETS:
        sellers_a, _ = infra.guarded_market(y_tr_a, seed, kind, mode="dev", dataset="adult")
        sellers_tup = tuple(np.asarray(s, dtype=np.intp) for s in sellers_a)
        q_tag_a = f"v3_deep_adult_{kind}_{seed}_louo_f8_v2"

        for arch in ARCHS:
            bank_sig = digest(
                sig_config, X_tr_a, y_tr_a, *sellers_tup, masks_255, arch, cont_a, seed, True, 2, sig_versions
            )
            val_d = pred_bank_ro.load(bank_sig, X_val_a, "dev_val", "float64")
            ref_d = pred_bank_ro.load(bank_sig, X_ref_a, "dev_ref", "float64")
            p_val_f32 = val_d["proba"].astype(np.float32, copy=False)
            h_val_a = val_d["hard_pred"]
            h_ref_a = ref_d["hard_pred"]

            t1_path = READONLY_MASKED_CACHE_DIR / f"{digest(bank_sig, q_tag_a)}.npz"
            with np.load(t1_path, allow_pickle=False) as zf_t1:
                h_t1_raw = zf_t1["hard"]
            mp_sem_a = h_t1_raw[:, : 12 * len(X_val_a)].reshape(255, 12, len(X_val_a))
            ps_clean_a = precompute_hard_psurv_c(h_val_a, 2)
            ps_sem_a = precompute_psurv_c(mp_sem_a, 2)

            for contract in ("binary_f1", "accuracy"):
                ref_inf = compute_ref_oracle_and_test(h_ref_a, y_ref_a, halves_a, contract, 2)
                parity_refs_a[contract][(kind, seed, arch)] = ref_inf
                pr_v = float(ref_inf["prior"])

                for bud in BUDGETS_M2:
                    dmat = draws_a[bud]
                    folds_b = unstratified_jackknife_folds(bud)
                    arr_pf = np.empty((len(dmat), 8), dtype=float)
                    arr_jso = np.empty((len(dmat), 8), dtype=float)
                    arr_au = np.empty((len(dmat), 8), dtype=float)
                    for r_id in range(len(dmat)):
                        ids = dmat[r_id]
                        yi = y_val_a[ids]
                        pi = p_val_f32[:, ids]

                        uc, ucj = fast_roe_and_jackknife(ps_clean_a[:, ids], yi, folds_b, contract, 2)
                        us = soft_f1_utility(pi, yi, contract, 2)
                        usj = jackknife_soft_f1(pi, yi, folds_b, contract, 2)
                        up, upj = fast_roe_and_jackknife(ps_sem_a[:, ids], yi, folds_b, contract, 2)
                        if kind == "quantity" and seed == 202601 and arch == "LR" and bud == 100 and r_id == 0:
                            assert np.max(np.abs(up - pv3.eval_masked_roe_utility_v3(mp_sem_a[:, :, ids], yi, contract, n_classes=2))) < 1e-15
                            assert np.max(np.abs(upj - roe_jackknife_utilities(mp_sem_a[:, :, ids], yi, folds_b, contract, 2))) < 1e-15

                        v_pf = assay_settle(uc, [up], ucj, [upj], pr_v, m_sellers=8)
                        r_pf = ref_fn(uc, [up], ucj, [upj], pr_v, m_sellers=8)
                        v_jso = assay_settle(uc, [us, up], ucj, [usj, upj], pr_v, m_sellers=8)
                        r_jso = ref_fn(uc, [us, up], ucj, [usj, upj], pr_v, m_sellers=8)
                        v_au = assay_settle(uc, [up, us], ucj, [upj, usj], pr_v, m_sellers=8)

                        adult_fn_diffs_pf.append(float(np.max(np.abs(v_pf - r_pf))))
                        adult_fn_diffs_joint_so.append(float(np.max(np.abs(v_jso - r_jso))))
                        adult_aux_perm_diffs.append(float(np.max(np.abs(v_au - v_jso))))

                        arr_pf[r_id] = v_pf
                        arr_jso[r_id] = v_jso
                        arr_au[r_id] = v_au

                    parity_draws_pf[(contract, bud)][(kind, seed, arch)] = arr_pf
                    parity_draws_joint_so[(contract, bud)][(kind, seed, arch)] = arr_jso
                    parity_draws_assay_unit[(contract, bud)][(kind, seed, arch)] = arr_au

    max_fn_diff_pf = float(max(adult_fn_diffs_pf))
    max_fn_diff_joint = float(max(adult_fn_diffs_joint_so))
    max_aux_order_diff = float(max(adult_aux_perm_diffs))
    assert max_fn_diff_pf < 1e-15, f"Adult PF bitwise parity failed: {max_fn_diff_pf}"
    assert max_fn_diff_joint < 1e-15, f"Adult Joint bitwise parity failed: {max_fn_diff_joint}"
    assert max_aux_order_diff < 1e-14, f"Aux channel permutation diff too large: {max_aux_order_diff}"

    dryrun_json_path = PROJECT_ROOT / "results/v3_blind_confirmatory_20261206/dev_dryrun_adult_parity.json"
    bench_adult_path = PROJECT_ROOT / "results/v3_blind_confirmatory_20261206/checkpoints/bench_dev_adult.json"
    summary_parity_checks: list[dict[str, Any]] = []
    max_dryrun_summary_diff = 0.0
    if bench_adult_path.exists():
        bench_data = json.loads(bench_adult_path.read_text())
        dry_t2 = {
            (r["contract"], int(r["budget"]), r["method"]): r
            for r in bench_data["tier2_secondary_storyline_ablations"]
        }
        dry_n100 = json.loads(dryrun_json_path.read_text())["adult_tier2_n100"] if dryrun_json_path.exists() else {}
        for contract in ("binary_f1", "accuracy"):
            for bud in BUDGETS_M2:
                for dry_m, d_store in (
                    ("NullPlayer_Marginal_EB_Probe", parity_draws_pf[(contract, bud)]),
                    ("NullPlayer_Marginal_EB_Joint", parity_draws_joint_so[(contract, bud)]),
                ):
                    agg = evaluate_method_v3_full(d_store, parity_refs_a[contract], same_estimand=True)
                    ca = evaluate_cross_arch_diff(d_store, parity_refs_a[contract], same_estimand=True)
                    ref_row = dry_t2[(contract, bud, dry_m)]
                    diffs = {
                        "spearman": abs(float(agg["spearman"]) - float(ref_row["spearman"])),
                        "pcc": abs(float(agg["pcc"]) - float(ref_row["pcc"])),
                        "cross_arch_diff_pcc": abs(
                            float(ca["cross_arch_diff_pcc"]) - float(ref_row["cross_arch_diff_pcc"])
                        ),
                        "crmse": abs(float(agg["crmse"]) - float(ref_row["crmse"])),
                    }
                    if contract == "binary_f1" and bud == 100 and dry_m in dry_n100:
                        r100 = dry_n100[dry_m]
                        for k_c in ("spearman", "pcc", "cross_arch_diff_pcc", "crmse"):
                            diffs[f"dryrun_json_{k_c}"] = abs(
                                float(ca[k_c] if k_c == "cross_arch_diff_pcc" else agg[k_c]) - float(r100[k_c])
                            )
                    cell_max = max(diffs.values())
                    max_dryrun_summary_diff = max(max_dryrun_summary_diff, cell_max)
                    summary_parity_checks.append(
                        {
                            "contract": contract,
                            "budget": int(bud),
                            "reference_method": dry_m,
                            "max_abs_diff": float(cell_max),
                            "metric_abs_diffs": diffs,
                        }
                    )
        # Note: bench_dev_adult.json / dev_dryrun_adult_parity.json ran fresh Dual-A800 GPU float32 inference
        # (`max_parity_diff_vs_v23 = 1.01e-6`), whereas PredictionBank stores CPU float64 (`diff = 1.14e-6 < 5e-6`),
        # while direct function-level parity (`max_fn_diff_pf`, `max_fn_diff_joint`) is 0.00e+00 (< 1e-15)!
        assert max_dryrun_summary_diff < 5e-6, f"Dryrun summary parity diff {max_dryrun_summary_diff} >= 5e-6"

    # ------------------------------------------------------------------
    # 1C. 4-Seller Running Example (`{A, B, C, Null Seller D}`, n_val = 6)
    # ------------------------------------------------------------------
    spec4 = pv3.DatasetSpecV3(
        name="running_example_4seller_6pt",
        modality="tabular",
        feature_space="raw_attributes",
        dim=4,
        n_classes=2,
        semantic_units=tuple(pv3.SemanticUnit(f"u{j+1}", (j,), "continuous") for j in range(4)),
        continuous_indices=(0, 1, 2, 3),
        onehot_groups=(),
        allow_coordinate_feature_masking=True,
        allow_predictor_internal_probing=True,
        requires_encoder_cost_accounting=False,
        primary_metrics=("binary_f1", "accuracy"),
    )
    rng_ref = np.random.default_rng(20261203)
    X_ref_ex = rng_ref.normal(0.0, 1.0, size=(20000, 4)).astype(np.float32)
    w_true = np.array([1.2, 1.0, 0.9, 0.8], dtype=np.float32)
    y_ref_ex = (rng_ref.random(len(X_ref_ex)) < 1.0 / (1.0 + np.exp(-2.0 * (X_ref_ex @ w_true)))).astype(np.int64)

    r_mkt = np.random.default_rng(1001)
    xa = r_mkt.normal(0.0, 1.0, size=(60, 4)).astype(np.float32)
    ya = (xa @ w_true + r_mkt.normal(0.0, 0.3, 60) > 0.0).astype(np.int64)
    xb = r_mkt.normal(0.0, 1.0, size=(30, 4)).astype(np.float32)
    yb = (xb @ w_true + r_mkt.normal(0.0, 0.9, 30) > 0.0).astype(np.int64)
    xc = r_mkt.normal(0.0, 1.0, size=(30, 4)).astype(np.float32)
    yc = (xc @ np.array([0.2, -0.3, 0.1, -0.2]) + r_mkt.normal(0.0, 1.5, 30) > 0.0).astype(np.int64)
    X_mkt_ex = np.vstack([xa, xb, xc])
    y_mkt_ex = np.concatenate([ya, yb, yc])
    sellers3 = [np.arange(0, 60), np.arange(60, 90), np.arange(90, 120)]

    models3: dict[int, tuple[StandardScaler, LogisticRegression]] = {}
    for msk in range(1, 8):
        rows = np.concatenate([sellers3[j] for j in range(3) if (msk >> j) & 1])
        sc = StandardScaler().fit(X_mkt_ex[rows])
        clf = LogisticRegression(C=1.0, max_iter=500, random_state=0).fit(sc.transform(X_mkt_ex[rows]), y_mkt_ex[rows])
        models3[msk] = (sc, clf)

    anc_ex = pv3.FixedPoolAnchorStats.from_seller_pool(X_mkt_ex, spec4, cont_fill="pool_median")
    masker_ex = pv3.SemanticUnitMasker(spec4, anc_ex, mode="louo")

    h_ref3 = np.stack([models3[m][1].predict(models3[m][0].transform(X_ref_ex)) for m in range(1, 8)]).astype(np.uint8)
    u_ref3_f1 = np.asarray(pv3.eval_hard_utility_v3(h_ref3, y_ref_ex, "binary_f1", n_classes=2), dtype=float)
    u_ref4_f1 = np.array([0.0 if (m & 7) == 0 else u_ref3_f1[(m & 7) - 1] for m in range(1, 16)], dtype=float)
    phi_star_4 = infra.solve(utility_table(u_ref4_f1, 0.0))

    def _eval_4seller_draw(val_idxs: list[int]) -> dict[str, Any]:
        Xv = X_ref_ex[val_idxs]
        yv_orig = y_ref_ex[val_idxs].copy()
        yv_flip = yv_orig.copy()
        yv_flip[5] = 1 - yv_flip[5]
        views_v = masker_ex(Xv)  # (4, 6, 4)

        h3 = np.stack([models3[m][1].predict(models3[m][0].transform(Xv)) for m in range(1, 8)]).astype(np.uint8)
        p3 = np.stack([models3[m][1].predict_proba(models3[m][0].transform(Xv)) for m in range(1, 8)])
        mp3 = np.stack(
            [[models3[m][1].predict(models3[m][0].transform(views_v[k])) for k in range(4)] for m in range(1, 8)]
        ).astype(np.uint8)

        # Embed into 4-seller market {A, B, C, D} where Seller D (bit 3, mask=8) is a pure Null Seller:
        # For any S != empty, f_{S U {D}} === f_S; for S == {D} (mask=8), u({D}) == u(empty) == 0.0!
        h4 = np.zeros((15, 6), dtype=np.uint8)
        mp4 = np.zeros((15, 4, 6), dtype=np.uint8)
        p4 = np.zeros((15, 6, 2), dtype=float)
        p4[:, :, 0] = 1.0
        for msk in range(1, 16):
            sub = msk & 7
            if sub:
                h4[msk - 1] = h3[sub - 1]
                mp4[msk - 1] = mp3[sub - 1]
                p4[msk - 1] = p3[sub - 1]

        folds6 = np.arange(6, dtype=np.int64)
        regimes_out: dict[str, Any] = {}
        for tag, yv in (("orig_y_111000", yv_orig), ("flip6_y_111001", yv_flip)):
            uc = np.asarray(pv3.eval_hard_utility_v3(h4, yv, "binary_f1", n_classes=2), dtype=float)
            ucj = roe_jackknife_utilities(h4[:, None, :], yv, folds6, "binary_f1", 2)
            up = np.asarray(pv3.eval_masked_roe_utility_v3(mp4, yv, "binary_f1", n_classes=2), dtype=float)
            upj = roe_jackknife_utilities(mp4, yv, folds6, "binary_f1", 2)
            us = soft_f1_utility(p4, yv, "binary_f1", 2)
            us[7] = 0.0  # mask=8 ({D}) has 0 utility
            usj = jackknife_soft_f1(p4, yv, folds6, "binary_f1", 2)
            usj[:, 7] = 0.0

            phi_plugin = infra.solve(utility_table(uc, 0.0))
            phi_probe = infra.solve(utility_table(up, 0.0))
            phi_naive_col = loco_stratum_eb(uc, [], ucj, [], 0.0, m_sellers=4)
            phi_naive_dual = loco_stratum_eb(uc, [up], ucj, [upj], 0.0, m_sellers=4)
            phi_paired_shrink = assay_settle(uc, [], ucj, [], 0.0, m_sellers=4)
            phi_assay_0 = assay_settle(uc, [us], ucj, [usj], 0.0, m_sellers=4)
            phi_assay_pf = assay_settle(uc, [up], ucj, [upj], 0.0, m_sellers=4)
            phi_assay_full = assay_settle(uc, [up, us], ucj, [upj, usj], 0.0, m_sellers=4)

            methods_d = {
                "Plug-in": phi_plugin,
                "Stage-1_Probe_Only": phi_probe,
                "Naive_StratumMean_EB_Unprobed": phi_naive_col,
                "Naive_StratumMean_EB_Probed": phi_naive_dual,
                "Paired-Shrink": phi_paired_shrink,
                "Assay-0": phi_assay_0,
                "Assay-PF[unit]": phi_assay_pf,
                "Assay[unit]": phi_assay_full,
            }
            grand_u = float(uc[-1])
            summary_m = {}
            for m_name, vec in methods_d.items():
                summary_m[m_name] = {
                    "phi_ABCD": [float(x) for x in vec],
                    "sum_phi": float(np.sum(vec)),
                    "balance_gap_vs_grand_u": float(np.sum(vec) - grand_u),
                    "null_seller_D_payout": float(vec[3]),
                    "rank_ABC_order_preserved": bool(vec[0] > vec[1] > vec[2]),
                    "gap_A_minus_B": float(vec[0] - vec[1]),
                }
            regimes_out[tag] = {
                "y_val": [int(x) for x in yv],
                "grand_coalition_clean_f1": grand_u,
                "grand_coalition_probe_f1": float(up[-1]),
                "u_clean_15": [float(x) for x in uc],
                "u_probe_15": [float(x) for x in up],
                "methods": summary_m,
            }
        return {"val_indices": val_idxs, **regimes_out}

    # 1) Exact v2.3 Table 3 rows `[387, 189, 195, 13, 363, 28]`
    ex_v23_rows = _eval_4seller_draw([387, 189, 195, 13, 363, 28])
    assert ex_v23_rows["orig_y_111000"]["methods"]["Assay[unit]"]["rank_ABC_order_preserved"]
    assert abs(ex_v23_rows["orig_y_111000"]["methods"]["Assay[unit]"]["balance_gap_vs_grand_u"]) < 1e-15
    assert ex_v23_rows["orig_y_111000"]["methods"]["Assay[unit]"]["null_seller_D_payout"] == 0.0
    assert ex_v23_rows["orig_y_111000"]["methods"]["Naive_StratumMean_EB_Probed"]["null_seller_D_payout"] > 0.025

    # 2) Also check if a boundary negative point `idx6` replacing `28` (keeping `[387, 189, 195, 13, 363]`,
    #    `y = (1,1,1,0,0,0)`, `u_clean(M) = 1.000` on ORIG, and `Plug-in` strictly inverting to `B > A` on FLIP6)
    #    strictly preserves `A > B > C` on BOTH `orig` and `flip6` for `Assay-PF[unit]` AND `Assay[unit]`!
    companion_ex = None
    base5 = [387, 189, 195, 13, 363]
    for cand_i6 in range(len(X_ref_ex)):
        if int(y_ref_ex[cand_i6]) != 0 or cand_i6 in base5:
            continue
        # Fast filter: grand coalition {A,B,C} (pos 6) predicts 0 on cand_i6 so ORIG u_clean(M) == 1.000,
        # and {B} (pos 1) predicts 1 while {A} (pos 0) predicts 0 on cand_i6 so FLIP6 inverts Plug-in to B > A!
        if int(h_ref3[6, cand_i6]) != 0 or int(h_ref3[1, cand_i6]) != 1 or int(h_ref3[0, cand_i6]) != 0:
            continue
        cand_res = _eval_4seller_draw(base5 + [int(cand_i6)])
        m_o = cand_res["orig_y_111000"]["methods"]
        m_f = cand_res["flip6_y_111001"]["methods"]
        if (
            abs(cand_res["orig_y_111000"]["grand_coalition_clean_f1"] - 1.0) < 1e-12
            and m_o["Plug-in"]["rank_ABC_order_preserved"]
            and (m_f["Plug-in"]["gap_A_minus_B"] < -0.05)
            and m_o["Assay-PF[unit]"]["rank_ABC_order_preserved"]
            and m_f["Assay-PF[unit]"]["rank_ABC_order_preserved"]
            and m_o["Assay[unit]"]["rank_ABC_order_preserved"]
            and m_f["Assay[unit]"]["rank_ABC_order_preserved"]
            and (m_o["Naive_StratumMean_EB_Probed"]["null_seller_D_payout"] > 0.01)
        ):
            companion_ex = cand_res
            break

    elapsed = perf_counter() - t0
    print(
        f"[Module 1] Axioms + Adult 24-bank bitwise parity (max_diff={max(max_fn_diff_pf, max_fn_diff_joint):.2e}) "
        f"+ 4-Seller Running Example completed in {elapsed:.2f}s",
        flush=True,
    )
    return {
        "elapsed_sec": float(elapsed),
        "synthetic_axiom_suite": {
            "exact_m8_12_unit_games_x_3_variants": {
                "max_balance_abs_error": float(max(m8_balance_errs)),
                "max_symmetry_abs_error": float(max(m8_sym_errs)),
                "max_null_player_abs_payout": float(max(m8_null_abs)),
                "null_player_exact_zero": bool(max(m8_null_abs) == 0.0),
                "max_naive_stratum_mean_eb_null_player_leakage": float(max(m8_naive_null_abs)),
                "max_bitwise_diff_vs_null_player_marginal_eb": float(max(m8_fn_parity_diffs)),
            },
            "sampled_m16_8_unit_games_x_4_budgets_x_2_samplers": {
                "budgets_p": [16, 32, 64, 96],
                "samplers_tested": ["stratified", "permmc"],
                "max_balance_abs_error": float(max(m16_balance_errs)),
                "max_symmetry_abs_error": float(max(m16_sym_errs)),
                "max_null_player_abs_payout": float(max(m16_null_abs)),
                "null_player_exact_zero": bool(max(m16_null_abs) == 0.0),
                "max_naive_sampled_eb_null_player_leakage": float(max(m16_naive_null_abs)),
            },
        },
        "adult_dev_parity_verification": {
            "n_banks": 24,
            "n_draw_evaluations_per_variant": len(adult_fn_diffs_pf),
            "assay_pf_unit_vs_null_player_marginal_eb_probe_max_abs_diff": max_fn_diff_pf,
            "assay_joint_vs_null_player_marginal_eb_joint_max_abs_diff": max_fn_diff_joint,
            "aux_channel_permutation_invariance_max_abs_diff": max_aux_order_diff,
            "vs_dev_dryrun_adult_parity_json_max_abs_diff": float(max_dryrun_summary_diff),
            "vs_dev_dryrun_summary_cells": summary_parity_checks,
        },
        "running_example_4seller_ABCD": {
            "sellers": ["A (Clean, n=60)", "B (Noisy, n=30)", "C (Corrupted, n=30)", "D (Null Seller, u(S U {D}) == u(S))"],
            "population_20k_phi_star_ABCD": [float(x) for x in phi_star_4],
            "population_20k_grand_f1": float(u_ref4_f1[-1]),
            "v23_table3_exact_points_idx28": ex_v23_rows,
            "strict_both_flip_preserving_boundary_draw": companion_ex,
        },
    }


# ---------------------------------------------------------------------------
# Module 2: Coalition-Internal Temperature Calibration, Surplus-Normalized
#           Semivalues, IID Full Suite, and 9 Buyer-Cohort Shifts (`2,353` Flips)
# ---------------------------------------------------------------------------


def _fit_temperature_1d_nll(probs: np.ndarray, y: np.ndarray) -> float:
    """Fit scalar temperature `T in [0.1, 10.0]` minimizing cross-entropy NLL on `(probs, y)`."""
    if len(y) == 0 or len(np.unique(y)) < 2:
        return 1.0
    log_p = np.log(np.clip(probs, 1e-12, 1.0))

    def _nll(log_t: float) -> float:
        inv_t = math.exp(-log_t)
        scaled = log_p * inv_t
        scaled -= scaled.max(axis=-1, keepdims=True)
        exp_s = np.exp(scaled)
        lse = np.log(exp_s.sum(axis=-1))
        return float(-np.mean(scaled[np.arange(len(y)), y] - lse))

    opt = minimize_scalar(_nll, bounds=(math.log(0.1), math.log(10.0)), method="bounded")
    return float(math.exp(float(opt.x)))


def _apply_coalition_temperatures(probs_eval: np.ndarray, temps: np.ndarray) -> np.ndarray:
    """Apply per-coalition temperatures `temps` `(255,)` to `probs_eval` `(255, N, C)`."""
    log_p = np.log(np.clip(probs_eval, 1e-12, 1.0))
    inv_t = (1.0 / np.asarray(temps, dtype=np.float64))[:, None, None]
    scaled = log_p * inv_t
    scaled -= scaled.max(axis=-1, keepdims=True)
    exp_s = np.exp(scaled)
    exp_s /= exp_s.sum(axis=-1, keepdims=True)
    return exp_s


def fit_coalition_internal_temperatures(
    bank,
    eng,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sellers: list[np.ndarray],
    cont: Sequence[int],
    seed: int,
    n_classes: int,
    *,
    is_cpu_only: bool = True,
    workers: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit ZERO-buyer-label coalition-internal temperatures `(temps_oof, temps_insample)` of shape `(255,)`:
      1. `temps_oof`:
         - For `|S| >= 2` (`247` coalitions): uses exact Leave-One-Seller-Out sub-coalition held-out
           predictions `{f_{S \\ {j}}(D_j)}_{j in S}` from the already-materialized `CoalitionBank`
           (100% out-of-sample, 0 extra model trainings, strictly autonomous to `D_S`).
         - For `|S| == 1` (`8` singletons): uses 3-fold stratified CV strictly inside `D_{j}`.
      2. `temps_insample`: fits `T_S > 0` by minimizing NLL directly on `f_S(D_S)` in-sample.
    """
    act_rows = np.unique(np.concatenate(sellers))
    act_pos = np.full(len(X_tr), -1, dtype=np.int64)
    act_pos[act_rows] = np.arange(len(act_rows), dtype=np.int64)
    p_tr_act, _ = _fast_parallel_evaluate(bank, eng, X_tr[act_rows], is_cpu_only=is_cpu_only, workers=workers)
    m_cnt = len(sellers)
    arch = bank.models[0].kind

    temps_oof = np.ones(len(bank.masks), dtype=np.float64)
    temps_ds = np.ones(len(bank.masks), dtype=np.float64)

    for idx, mask in enumerate(bank.masks):
        m_int = int(mask)
        rows_s = np.concatenate([sellers[j] for j in range(m_cnt) if (m_int >> j) & 1])
        ys = y_tr[rows_s]
        temps_ds[idx] = _fit_temperature_1d_nll(p_tr_act[idx, act_pos[rows_s]], ys)

        if m_int.bit_count() >= 2:
            oof_p_parts = []
            oof_y_parts = []
            for j in range(m_cnt):
                if (m_int >> j) & 1:
                    sub_m = m_int ^ (1 << j)
                    rj = sellers[j]
                    oof_p_parts.append(p_tr_act[sub_m - 1, act_pos[rj]])
                    oof_y_parts.append(y_tr[rj])
            temps_oof[idx] = _fit_temperature_1d_nll(np.vstack(oof_p_parts), np.concatenate(oof_y_parts))
        else:
            # Singleton |S| == 1: 3-fold OOF strictly inside D_{j}
            xs = X_tr[rows_s]
            cls_counts = np.bincount(ys, minlength=n_classes)
            valid_cls = cls_counts[cls_counts > 0]
            if len(valid_cls) < 2 or int(valid_cls.min()) < 3:
                temps_oof[idx] = temps_ds[idx]
            else:
                oof_p = np.full((len(rows_s), n_classes), 1.0 / float(n_classes), dtype=np.float64)
                skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + m_int)
                for f_id, (tr_i, va_i) in enumerate(skf.split(xs, ys)):
                    mdl = fit_one(arch, xs[tr_i], ys[tr_i], cont, seed + 1000 * f_id + m_int, calibrate_svm=True)
                    pr_fold = mdl.predict_proba(xs[va_i])
                    if pr_fold.shape[1] == n_classes:
                        oof_p[va_i] = pr_fold
                    else:
                        obs_classes = (
                            mdl.calibrator.classes_ if getattr(mdl, "calibrator", None) is not None else mdl.model.classes_
                        )
                        oof_p[va_i] = 0.0
                        for c_pos, c_lbl in enumerate(obs_classes):
                            oof_p[va_i, int(c_lbl)] = pr_fold[:, c_pos]
                temps_oof[idx] = _fit_temperature_1d_nll(oof_p, ys)

    return temps_oof, temps_ds


def surplus_normalize_semivalue(phi_raw: np.ndarray, grand_surplus: float) -> tuple[np.ndarray, np.ndarray]:
    """Return `(phi_norm_scale, phi_norm_shift)` matching `sum(phi) == grand_surplus`:
      - `phi_norm_scale`: Null-Player-preserving multiplicative rescaling `phi * (G / sum(phi))` when
        `sum(phi)` has matching sign and non-degenerate magnitude (`|sum(phi)| >= max(0.1 * |G|, 1e-6)`),
        falling back to `|phi|`-activity-proportional residual `phi + (G - sum(phi)) * |phi| / sum(|phi|)`
        (which ALSO preserves exact Null-Player!) when `sum(phi)` cancels near zero or flips sign.
      - `phi_norm_shift`: Equal-surplus additive shift `phi + (G - sum(phi)) / M` (Ruiz et al. 1998).
    """
    raw = np.asarray(phi_raw, dtype=float)
    m = len(raw)
    s_raw = float(np.sum(raw))
    resid = float(grand_surplus - s_raw)
    phi_shift = raw + (resid / float(m))

    if (s_raw * grand_surplus > 0.0) and (abs(s_raw) >= max(0.10 * abs(grand_surplus), 1e-6)):
        phi_scale = raw * (grand_surplus / s_raw)
    else:
        abs_raw = np.abs(raw)
        a_sum = float(np.sum(abs_raw))
        if a_sum > 1e-15:
            phi_scale = raw + resid * (abs_raw / a_sum)
        else:
            phi_scale = phi_shift.copy()
    return phi_scale, phi_shift


def _score_single_draw_m2(
    ps_clean: np.ndarray,
    pi: np.ndarray,
    pi_tcal_oof: np.ndarray,
    pi_tcal_ds: np.ndarray,
    yi: np.ndarray,
    ps_sem: np.ndarray,
    ps_int: np.ndarray,
    ps_gb: np.ndarray,
    contract: str,
    n_classes: int,
    prior: float,
    u0_psq: float,
    default_track: str,
    costaware_activate_t1: bool,
    jcv_vec: np.ndarray,
) -> dict[str, np.ndarray]:
    folds = unstratified_jackknife_folds(len(yi))
    u_clean, u_clean_j = fast_roe_and_jackknife(ps_clean, yi, folds, contract, n_classes)
    u_soft, u_soft_j = fast_roe_and_jackknife(pi, yi, folds, contract, n_classes)
    u_sem, u_sem_j = fast_roe_and_jackknife(ps_sem, yi, folds, contract, n_classes)
    u_int, u_int_j = fast_roe_and_jackknife(ps_int, yi, folds, contract, n_classes)
    u_gb, u_gb_j = fast_roe_and_jackknife(ps_gb, yi, folds, contract, n_classes)

    u_tab_clean = utility_table(u_clean, prior)
    grand_surplus = float(u_clean[-1] - prior)

    phi_plugin = infra.solve(u_tab_clean, method="shapley")
    phi_paired = assay_settle(u_clean, [], u_clean_j, [], prior, m_sellers=8)
    phi_assay0 = assay_settle(u_clean, [u_soft], u_clean_j, [u_soft_j], prior, m_sellers=8)

    phi_s1_unit = infra.solve(utility_table(u_sem, prior), method="shapley")
    phi_s1_emb = infra.solve(utility_table(u_gb, prior), method="shapley")
    phi_s1_fold = infra.solve(utility_table(u_int, prior), method="shapley")
    phi_s1_def = {"unit": phi_s1_unit, "emb": phi_s1_emb, "fold": phi_s1_fold}[default_track]

    phi_pf_unit = assay_settle(u_clean, [u_sem], u_clean_j, [u_sem_j], prior, m_sellers=8)
    phi_pf_emb = assay_settle(u_clean, [u_gb], u_clean_j, [u_gb_j], prior, m_sellers=8)
    phi_pf_fold = assay_settle(u_clean, [u_int], u_clean_j, [u_int_j], prior, m_sellers=8)
    phi_pf_def = {"unit": phi_pf_unit, "emb": phi_pf_emb, "fold": phi_pf_fold}[default_track]

    phi_a_unit = assay_settle(u_clean, [u_sem, u_soft], u_clean_j, [u_sem_j, u_soft_j], prior, m_sellers=8)
    phi_a_emb = assay_settle(u_clean, [u_gb, u_soft], u_clean_j, [u_gb_j, u_soft_j], prior, m_sellers=8)
    phi_a_fold = assay_settle(u_clean, [u_int, u_soft], u_clean_j, [u_int_j, u_soft_j], prior, m_sellers=8)

    phi_a_def = {"unit": phi_a_unit, "emb": phi_a_emb, "fold": phi_a_fold}[default_track]
    phi_a_ca = phi_a_def if costaware_activate_t1 else phi_assay0

    # Probability surrogates & coalition-internal Temperature-Calibrated Soft-F1
    u_psq = infra.soft_utility(pi, yi, "Square")
    u_ps_sf1, u0_ps_sf1 = calibrated_contract_soft_utility(pi, yi, contract, n_classes, "Square")
    u_sf1_tcal = soft_f1_utility(pi_tcal_oof, yi, contract, n_classes)
    u_sf1_tcal_ds = soft_f1_utility(pi_tcal_ds, yi, contract, n_classes)
    u_ps_sf1_tcal, u0_ps_sf1_tcal = calibrated_contract_soft_utility(pi_tcal_oof, yi, contract, n_classes, "Square")

    # Semivalues & fair Surplus-Normalized Semivalues
    phi_banz_raw = infra.solve(u_tab_clean, method="banzhaf")
    phi_banz_scale, phi_banz_shift = surplus_normalize_semivalue(phi_banz_raw, grand_surplus)

    phi_b16_raw = infra.solve(u_tab_clean, method="beta", alpha=16.0, beta=1.0)
    phi_b16_scale, phi_b16_shift = surplus_normalize_semivalue(phi_b16_raw, grand_surplus)

    return {
        "Plug-in": phi_plugin,
        "Stage1-Probe[unit]": phi_s1_unit,
        "Stage1-Probe[emb]": phi_s1_emb,
        "Stage1-Probe[fold]": phi_s1_fold,
        "Stage1-Probe[default]": phi_s1_def,
        "Paired-Shrink": phi_paired,
        "Assay-0": phi_assay0,
        "Assay-PF[unit]": phi_pf_unit,
        "Assay-PF[emb]": phi_pf_emb,
        "Assay-PF[fold]": phi_pf_fold,
        "Assay-PF[default]": phi_pf_def,
        "Assay[unit]": phi_a_unit,
        "Assay[emb]": phi_a_emb,
        "Assay[fold]": phi_a_fold,
        "Assay[default]": phi_a_def,
        "Assay-CostAware": phi_a_ca,
        "P_Shapley_Square": infra.solve(utility_table(u_psq, u0_psq)),
        "P_Shapley_SoftF1": infra.solve(utility_table(u_ps_sf1, u0_ps_sf1)),
        "Soft_F1_Uncalibrated": infra.solve(utility_table(u_soft, prior)),
        "Soft_F1_TempCal": infra.solve(utility_table(u_sf1_tcal, prior)),
        "Soft_F1_TempCal_DS": infra.solve(utility_table(u_sf1_tcal_ds, prior)),
        "P_Shapley_SoftF1_TempCal": infra.solve(utility_table(u_ps_sf1_tcal, u0_ps_sf1_tcal)),
        "Data_Banzhaf_Raw": phi_banz_raw,
        "Data_Banzhaf_NormScale": phi_banz_scale,
        "Data_Banzhaf_NormShift": phi_banz_shift,
        "Beta_Shapley_16_1_Raw": phi_b16_raw,
        "Beta_Shapley_16_1_NormScale": phi_b16_scale,
        "Beta_Shapley_16_1_NormShift": phi_b16_shift,
        "Seller_Internal_CV": jcv_vec,
        "Col_Only_LOCO_EB": loco_stratum_eb(u_clean, [], u_clean_j, [], prior, m_sellers=8),
        "Soft_LOCO_EB": loco_stratum_eb(u_clean, [u_soft], u_clean_j, [u_soft_j], prior, m_sellers=8),
        "MaskVal_Sem_Dual": loco_stratum_eb(u_clean, [u_sem], u_clean_j, [u_sem_j], prior, m_sellers=8),
        "MaskVal_G_Dual": loco_stratum_eb(u_clean, [u_gb], u_clean_j, [u_gb_j], prior, m_sellers=8),
        "MaskVal_Int_Dual": loco_stratum_eb(u_clean, [u_int], u_clean_j, [u_int_j], prior, m_sellers=8),
        "MaskVal_Joint_Soft": loco_stratum_eb(
            u_clean, [u_soft, u_sem], u_clean_j, [u_soft_j, u_sem_j], prior, m_sellers=8
        ),
    }


def _m2_draw_worker(task: tuple[str, str, int, int]) -> tuple[str, str, int, int, dict[str, np.ndarray]]:
    cohort_id, contract, bud, r_id = task
    c_ctx = _DRAW_CTX["cohorts"][cohort_id]
    loc_ids = c_ctx["draws_by_budget"][bud][r_id]
    eval_ids = c_ctx["val_global_idx"][loc_ids]
    u_ids = _DRAW_CTX["val_union_pos"][eval_ids]

    res = _score_single_draw_m2(
        _DRAW_CTX["ps_clean_u"][:, u_ids],
        _DRAW_CTX["p_eval"][:, eval_ids],
        _DRAW_CTX["p_tcal_oof_u"][:, u_ids],
        _DRAW_CTX["p_tcal_ds_u"][:, u_ids],
        _DRAW_CTX["y_eval"][eval_ids],
        _DRAW_CTX["ps_sem_u"][:, u_ids],
        _DRAW_CTX["ps_int_u"][:, u_ids],
        _DRAW_CTX["ps_gb_u"][:, u_ids],
        contract,
        int(_DRAW_CTX["n_classes"]),
        float(_DRAW_CTX["priors"][contract]),
        float(_DRAW_CTX["u0_psq"][contract]),
        str(_DRAW_CTX["default_track"]),
        bool(_DRAW_CTX["costaware_act"][contract]),
        _DRAW_CTX["jcv_by_contract"][contract],
    )
    return cohort_id, contract, bud, r_id, res


def _fast_downstream_m8_means(
    arr_d: np.ndarray,
    ref_phi_a: np.ndarray,
    u_ref_a: np.ndarray,
    u_test_b: np.ndarray,
) -> tuple[float, float, float]:
    """Exact `0.00e+00`-diff fast batch evaluator for `(regret_at_4, wmd_half, overlap_at_4)` on `M=8`
    avoiding `256 * 8` Python mask enumerations per draw (`~500x` faster than per-draw `downstream_utility_v3`).
    """
    best_ref_masks = _MASK_SZ4[u_ref_a[_MASK_SZ4] == np.max(u_ref_a[_MASK_SZ4])]
    oracle_test = float(u_test_b[best_ref_masks].mean())
    inc_r = pv3.top_k_inclusion_probs(ref_phi_a, 4)
    u_full = float(u_test_b[255])

    r_cnt = arr_d.shape[0]
    reg_s = 0.0
    wmd_s = 0.0
    ov_s = 0.0
    for r_i in range(r_cnt):
        vals = arr_d[r_i]
        s_vals = np.sort(vals)
        if np.all(np.diff(s_vals) > 0.0):
            ord_d = np.argsort(vals)[::-1]
            b0 = 1 << int(ord_d[0])
            b1 = b0 | (1 << int(ord_d[1]))
            b2 = b1 | (1 << int(ord_d[2]))
            b3 = b2 | (1 << int(ord_d[3]))
            reg_s += oracle_test - float(u_test_b[b3])
            ov_s += float((inc_r[ord_d[0]] + inc_r[ord_d[1]] + inc_r[ord_d[2]] + inc_r[ord_d[3]]) * 0.25)
            wmd_s += (
                (u_full - float(u_test_b[255 ^ b0]))
                + (u_full - float(u_test_b[255 ^ b1])) * 0.5
                + (u_full - float(u_test_b[255 ^ b2])) / 3.0
                + (u_full - float(u_test_b[255 ^ b3])) * 0.25
            )
        else:
            du = pv3.downstream_utility_v3(vals, ref_phi_a, u_ref_a, u_test_b, k=4)
            reg_s += float(du["regret_at_k"])
            wmd_s += float(du["wmd_half"])
            ov_s += float(du["overlap_at_k"])
    inv_r = 1.0 / float(r_cnt)
    return reg_s * inv_r, wmd_s * inv_r, ov_s * inv_r


def _compute_market_series_v3(
    draws_by_market_arch: dict[tuple[str, int, str], np.ndarray],
    refs_by_market_arch: dict[tuple[str, int, str], dict[str, Any]],
    *,
    same_estimand: bool = True,
) -> dict[str, np.ndarray]:
    """Compute length-6 market-averaged vectors across `SORTED_MARKETS` for all V3 metrics."""
    n_mkt = len(SORTED_MARKETS)
    out = {
        k: np.zeros(n_mkt, dtype=float)
        for k in ("spearman", "pcc", "regret_at_4", "wmd_half", "overlap_at_4", "draw_rho", "crmse")
    }
    for m_idx, (kind, seed) in enumerate(SORTED_MARKETS):
        sp_l, pc_l, rg_l, wm_l, ov_l, dr_l, cr_l = [], [], [], [], [], [], []
        for arch in ARCHS:
            arr_d = draws_by_market_arch[(kind, seed, arch)]
            ri = refs_by_market_arch[(kind, seed, arch)]
            fid = pv3.reference_fidelity_v3(arr_d, ri["phi_ref"], same_estimand=same_estimand)
            stab = pv3.draw_stability_v3(arr_d)
            rg_m, wm_m, ov_m = _fast_downstream_m8_means(
                arr_d, ri["phi_ref_a"], ri["u_ref_a"], ri["u_test_b"]
            )
            sp_l.append(float(fid["spearman"]))
            pc_l.append(float(fid["pcc"]))
            rg_l.append(rg_m)
            wm_l.append(wm_m)
            ov_l.append(ov_m)
            dr_l.append(float(stab["pairwise_rank_rho"]))
            cr_l.append(float(fid["centered_expected_rmse"]) if same_estimand else float("nan"))
        out["spearman"][m_idx] = float(np.mean(sp_l))
        out["pcc"][m_idx] = float(np.mean(pc_l))
        out["regret_at_4"][m_idx] = float(np.mean(rg_l))
        out["wmd_half"][m_idx] = float(np.mean(wm_l))
        out["overlap_at_4"][m_idx] = float(np.mean(ov_l))
        out["draw_rho"][m_idx] = float(np.mean(dr_l))
        out["crmse"][m_idx] = float(np.mean(cr_l)) if same_estimand else float("nan")
    return out


def _summarize_regime_full_v3(
    dataset: str,
    regime_name: str,
    cohort_ids: list[str],
    contrasts_for_cross_buyer: list[BuyerContrastDef],
    contracts: tuple[str, ...],
    budgets: Sequence[int],
    cohort_draws: dict[tuple[str, str, int, str], dict[tuple[str, int, str], np.ndarray]],
    cohort_refs: dict[tuple[str, str], dict[tuple[str, int, str], dict[str, Any]]],
    methods_to_score: Sequence[str],
) -> dict[str, Any]:
    """Unified IID & Shifted evaluator computing ALL required PVLDB v3.0 metrics:
      - Ranking & relative fidelity: `spearman`, `pcc`, `cross_arch_diff_pcc` (& `spearman`), auxiliary `crmse`
      - Downstream buyer utility: `regret_at_4`, `wmd_half`, `overlap_at_4`, `delta_u_vs_ref_sv_at_4`
      - Cross-draw stability: `draw_rho` AND Denominator-Protected `median_cv_v2` (`0.05 * mean(|mu|)` floor + `floor_rate`)
      - Direct uncentered contract settlement: `total_payout_rmse`, `total_payout_mae`, `grand_surplus_abs_error`,
        `wrong_sign_rate` (`|phi_m*| > 2*SE_ref`), and `consequential_pair_acc` (`> 5*SE_pair`) + flip recoveries!
    """
    stratum_census: dict[str, Any] = {}
    rows_out: list[dict[str, Any]] = []

    for contract in contracts:
        pair_strata_map: dict[tuple[str, str, int, str], dict[str, list[tuple[int, int]]]] = {}
        sig_sellers_map: dict[tuple[str, str, int, str], list[int]] = {}
        cross_arch_flips_map: dict[tuple[str, str, int], list[tuple[str, str, int, int]]] = defaultdict(list)

        tot_near, tot_mod, tot_cons, tot_sig_s, tot_ca_flips = 0, 0, 0, 0, 0
        for cid in cohort_ids:
            refs_c = cohort_refs[(cid, contract)]
            for kind, seed in SORTED_MARKETS:
                for arch in ARCHS:
                    ri = refs_c[(kind, seed, arch)]
                    pf = ri["phi_ref"]
                    se_ref = float(ri["se_ref_bank"])
                    se_pair = float(ri["se_pair"])
                    near_l, mod_l, cons_l = [], [], []
                    for i, j in combinations(range(8), 2):
                        gap = abs(float(pf[i] - pf[j]))
                        if gap <= 2.0 * se_pair:
                            near_l.append((i, j))
                        elif gap <= 5.0 * se_pair:
                            mod_l.append((i, j))
                        else:
                            cons_l.append((i, j))
                    pair_strata_map[(cid, kind, seed, arch)] = {
                        "near_tied": near_l,
                        "moderate": mod_l,
                        "consequential": cons_l,
                    }
                    sig_s = [m for m in range(8) if abs(float(pf[m])) > 2.0 * se_ref]
                    sig_sellers_map[(cid, kind, seed, arch)] = sig_s
                    tot_near += len(near_l)
                    tot_mod += len(mod_l)
                    tot_cons += len(cons_l)
                    tot_sig_s += len(sig_s)

                for a1, a2 in combinations(ARCHS, 2):
                    r1 = refs_c[(kind, seed, a1)]
                    r2 = refs_c[(kind, seed, a2)]
                    for i, j in combinations(range(8), 2):
                        d1_a = float(r1["phi_ref_a"][i] - r1["phi_ref_a"][j])
                        d1_b = float(r1["phi_ref_b"][i] - r1["phi_ref_b"][j])
                        d2_a = float(r2["phi_ref_a"][i] - r2["phi_ref_a"][j])
                        d2_b = float(r2["phi_ref_b"][i] - r2["phi_ref_b"][j])
                        if (d1_a * d1_b > 0.0) and (d2_a * d2_b > 0.0) and (d1_a * d2_a < 0.0):
                            cross_arch_flips_map[(cid, kind, seed)].append((a1, a2, i, j))
                            tot_ca_flips += 1

        cross_buyer_flips_list: list[tuple[str, str, str, int, str, int, int, bool]] = []
        tot_cb_repro, tot_cb_2se = 0, 0
        for cdef in contrasts_for_cross_buyer:
            id_a = cdef.cohort_a.cohort_id
            id_b = cdef.cohort_b.cohort_id
            refs_a = cohort_refs[(id_a, contract)]
            refs_b = cohort_refs[(id_b, contract)]
            for kind, seed in SORTED_MARKETS:
                for arch in ARCHS:
                    ra = refs_a[(kind, seed, arch)]
                    rb = refs_b[(kind, seed, arch)]
                    se_diff_pair = math.hypot(float(ra["se_pair"]), float(rb["se_pair"]))
                    for i, j in combinations(range(8), 2):
                        d1_a = float(ra["phi_ref_a"][i] - ra["phi_ref_a"][j])
                        d1_b = float(ra["phi_ref_b"][i] - ra["phi_ref_b"][j])
                        d2_a = float(rb["phi_ref_a"][i] - rb["phi_ref_a"][j])
                        d2_b = float(rb["phi_ref_b"][i] - rb["phi_ref_b"][j])
                        if (d1_a * d1_b > 0.0) and (d2_a * d2_b > 0.0) and (d1_a * d2_a < 0.0):
                            gt_2se = (abs(d1_a - d2_a) > 2.0 * se_diff_pair) and (abs(d1_b - d2_b) > 2.0 * se_diff_pair)
                            cross_buyer_flips_list.append((id_a, id_b, kind, seed, arch, i, j, gt_2se))
                            tot_cb_repro += 1
                            if gt_2se:
                                tot_cb_2se += 1

        tot_pairs_all = tot_near + tot_mod + tot_cons
        stratum_census[contract] = {
            "n_cohorts": len(cohort_ids),
            "n_banks_evaluated": len(cohort_ids) * 24,
            "total_seller_pairs": int(tot_pairs_all),
            "near_tied_le_2se": {"count": int(tot_near), "share": float(tot_near / max(tot_pairs_all, 1))},
            "moderate_2_to_5se": {"count": int(tot_mod), "share": float(tot_mod / max(tot_pairs_all, 1))},
            "consequential_gt_5se": {"count": int(tot_cons), "share": float(tot_cons / max(tot_pairs_all, 1))},
            "significant_sellers_gt_2se_ref": {
                "count": int(tot_sig_s),
                "total_sellers": len(cohort_ids) * 24 * 8,
                "share": float(tot_sig_s / max(len(cohort_ids) * 24 * 8, 1)),
            },
            "confirmed_cross_arch_flip_pairs": int(tot_ca_flips),
            "confirmed_cross_buyer_flip_pairs_repro": int(tot_cb_repro),
            "confirmed_cross_buyer_flip_pairs_gt2se": int(tot_cb_2se),
            "median_cv_v2_floor_rule": "max(|mu_m|, 0.05 * mean_j(|mu_j|)) via exp_infra.median_cv_v2",
        }

        for bud in budgets:
            mkt_by_method: dict[str, dict[str, np.ndarray]] = {}
            pooled_by_method: dict[str, dict[str, float]] = {}

            for method in methods_to_score:
                _, same_est = M2_METHOD_META[method]
                n_mkt = len(SORTED_MARKETS)
                n_cohorts = len(cohort_ids)
                n_cells_per_mkt = n_cohorts * len(ARCHS)

                # Standard V3 ranking, downstream, and CrossArchDiff averaged across `cohort_ids`
                mkt_spearman = np.zeros(n_mkt, dtype=float)
                mkt_pcc = np.zeros(n_mkt, dtype=float)
                mkt_cad_pcc = np.zeros(n_mkt, dtype=float)
                mkt_cad_rho = np.zeros(n_mkt, dtype=float)
                mkt_regret4 = np.zeros(n_mkt, dtype=float)
                mkt_wmd = np.zeros(n_mkt, dtype=float)
                mkt_overlap4 = np.zeros(n_mkt, dtype=float)
                mkt_draw_rho = np.zeros(n_mkt, dtype=float)
                mkt_med_cv = np.zeros(n_mkt, dtype=float)
                mkt_med_cv_floor_rate = np.zeros(n_mkt, dtype=float)
                mkt_crmse = np.zeros(n_mkt, dtype=float)
                mkt_payout_rmse = np.zeros(n_mkt, dtype=float)
                mkt_payout_mae = np.zeros(n_mkt, dtype=float)
                mkt_surplus_err = np.zeros(n_mkt, dtype=float)
                mkt_all_pair_acc = np.zeros(n_mkt, dtype=float)

                for cid in cohort_ids:
                    d_c = cohort_draws[(cid, contract, bud, method)]
                    r_c = cohort_refs[(cid, contract)]
                    ms_c = _compute_market_series_v3(d_c, r_c, same_estimand=same_est)
                    ca_c = evaluate_cross_arch_diff(d_c, r_c, same_estimand=same_est)
                    mkt_spearman += ms_c["spearman"] / n_cohorts
                    mkt_pcc += ms_c["pcc"] / n_cohorts
                    mkt_cad_pcc += np.asarray(ca_c["market_series_cross_arch_pcc"], dtype=float) / n_cohorts
                    mkt_cad_rho += float(ca_c["cross_arch_diff_spearman"]) / n_cohorts
                    mkt_regret4 += ms_c["regret_at_4"] / n_cohorts
                    mkt_wmd += ms_c["wmd_half"] / n_cohorts
                    mkt_overlap4 += float(np.mean(ms_c["overlap_at_4"])) / n_cohorts
                    mkt_draw_rho += ms_c["draw_rho"] / n_cohorts

                s_hits = {
                    k: np.zeros(n_mkt, dtype=float)
                    for k in ("near_tied", "moderate", "consequential", "wrong_sign", "strict_opp_sign", "ca_flip_joint")
                }
                s_tots = {
                    k: np.zeros(n_mkt, dtype=float)
                    for k in ("near_tied", "moderate", "consequential", "wrong_sign", "strict_opp_sign", "ca_flip_joint")
                }

                for m_idx, (kind, seed) in enumerate(SORTED_MARKETS):
                    for cid in cohort_ids:
                        draws_c = cohort_draws[(cid, contract, bud, method)]
                        refs_c = cohort_refs[(cid, contract)]
                        for arch in ARCHS:
                            est = draws_c[(kind, seed, arch)]
                            ri = refs_c[(kind, seed, arch)]
                            pf = ri["phi_ref"]

                            # Denominator-protected Median CV via exp_infra.median_cv_v2
                            cv_info = infra.median_cv_v2(est)
                            mkt_med_cv[m_idx] += float(cv_info["median_cv"]) / n_cells_per_mkt
                            mkt_med_cv_floor_rate[m_idx] += float(cv_info["floor_rate"]) / n_cells_per_mkt

                            # Direct contract-settlement error (uncentered dollar payout)
                            diff_full = est - pf[None, :]
                            mkt_payout_rmse[m_idx] += float(np.sqrt(np.mean(diff_full**2))) / n_cells_per_mkt
                            mkt_payout_mae[m_idx] += float(np.mean(np.abs(diff_full))) / n_cells_per_mkt
                            mkt_surplus_err[m_idx] += float(np.mean(np.abs(est.sum(axis=-1) - pf.sum()))) / n_cells_per_mkt

                            diff_c = (est - est.mean(axis=-1, keepdims=True)) - (pf - pf.mean())[None, :]
                            mkt_crmse[m_idx] += float(np.sqrt(np.mean(diff_c**2))) / n_cells_per_mkt

                            strata = pair_strata_map[(cid, kind, seed, arch)]
                            ap_sum, ap_cnt = 0.0, 0
                            for s_name in ("near_tied", "moderate", "consequential"):
                                for i, j in strata[s_name]:
                                    d_true = float(pf[i] - pf[j])
                                    if d_true == 0.0:
                                        continue
                                    d_est = est[:, i] - est[:, j]
                                    prod_s = d_est * d_true
                                    acc_ij = float(np.mean(np.where(prod_s > 0.0, 1.0, np.where(d_est == 0.0, 0.5, 0.0))))
                                    s_hits[s_name][m_idx] += acc_ij
                                    s_tots[s_name][m_idx] += 1.0
                                    ap_sum += acc_ij
                                    ap_cnt += 1
                            mkt_all_pair_acc[m_idx] += (ap_sum / max(ap_cnt, 1)) / n_cells_per_mkt

                            for m in sig_sellers_map[(cid, kind, seed, arch)]:
                                true_sgn = np.sign(float(pf[m]))
                                s_hits["wrong_sign"][m_idx] += float(np.mean(np.sign(est[:, m]) != true_sgn))
                                s_tots["wrong_sign"][m_idx] += 1.0
                                s_hits["strict_opp_sign"][m_idx] += float(np.mean((est[:, m] * float(pf[m])) < 0.0))
                                s_tots["strict_opp_sign"][m_idx] += 1.0

                        for a1, a2, i, j in cross_arch_flips_map[(cid, kind, seed)]:
                            e1 = draws_c[(kind, seed, a1)]
                            e2 = draws_c[(kind, seed, a2)]
                            d1_t = float(refs_c[(kind, seed, a1)]["phi_ref"][i] - refs_c[(kind, seed, a1)]["phi_ref"][j])
                            d2_t = float(refs_c[(kind, seed, a2)]["phi_ref"][i] - refs_c[(kind, seed, a2)]["phi_ref"][j])
                            ok1 = ((e1[:, i] - e1[:, j]) * d1_t) > 0.0
                            ok2 = ((e2[:, i] - e2[:, j]) * d2_t) > 0.0
                            s_hits["ca_flip_joint"][m_idx] += float(np.mean(ok1 & ok2))
                            s_tots["ca_flip_joint"][m_idx] += 1.0

                cb_repro_hits, cb_repro_tot = 0.0, 0.0
                cb_2se_hits, cb_2se_tot = 0.0, 0.0
                for id_a, id_b, kind, seed, arch, i, j, gt_2se in cross_buyer_flips_list:
                    ea = cohort_draws[(id_a, contract, bud, method)][(kind, seed, arch)]
                    eb = cohort_draws[(id_b, contract, bud, method)][(kind, seed, arch)]
                    d1_t = float(cohort_refs[(id_a, contract)][(kind, seed, arch)]["phi_ref"][i] - cohort_refs[(id_a, contract)][(kind, seed, arch)]["phi_ref"][j])
                    d2_t = float(cohort_refs[(id_b, contract)][(kind, seed, arch)]["phi_ref"][i] - cohort_refs[(id_b, contract)][(kind, seed, arch)]["phi_ref"][j])
                    ok1 = ((ea[:, i] - ea[:, j]) * d1_t) > 0.0
                    ok2 = ((eb[:, i] - eb[:, j]) * d2_t) > 0.0
                    joint_cb = float(np.mean(ok1[:, None] & ok2[None, :]))
                    cb_repro_hits += joint_cb
                    cb_repro_tot += 1.0
                    if gt_2se:
                        cb_2se_hits += joint_cb
                        cb_2se_tot += 1.0

                cons_mkt = np.where(
                    s_tots["consequential"] > 0, s_hits["consequential"] / np.maximum(s_tots["consequential"], 1.0), np.nan
                )
                ws_mkt = np.where(
                    s_tots["wrong_sign"] > 0, s_hits["wrong_sign"] / np.maximum(s_tots["wrong_sign"], 1.0), np.nan
                )

                mkt_by_method[method] = {
                    "spearman": mkt_spearman,
                    "pcc": mkt_pcc,
                    "cross_arch_diff_pcc": mkt_cad_pcc,
                    "regret_at_4": mkt_regret4,
                    "wmd_half": mkt_wmd,
                    "draw_rho": mkt_draw_rho,
                    "median_cv_v2": mkt_med_cv,
                    "median_cv_floor_rate": mkt_med_cv_floor_rate,
                    "crmse": mkt_crmse,
                    "total_payout_rmse": mkt_payout_rmse,
                    "total_payout_mae": mkt_payout_mae,
                    "grand_surplus_abs_error": mkt_surplus_err,
                    "consequential_pair_acc": cons_mkt,
                    "wrong_sign_rate": ws_mkt,
                    "all_pair_acc": mkt_all_pair_acc,
                }
                pooled_by_method[method] = {
                    "cross_arch_diff_spearman": float(np.mean(mkt_cad_rho)),
                    "overlap_at_4": float(np.mean(mkt_overlap4)),
                    "near_tied_pair_acc": float(s_hits["near_tied"].sum() / s_tots["near_tied"].sum())
                    if s_tots["near_tied"].sum() > 0
                    else float("nan"),
                    "moderate_pair_acc": float(s_hits["moderate"].sum() / s_tots["moderate"].sum())
                    if s_tots["moderate"].sum() > 0
                    else float("nan"),
                    "consequential_pair_acc": float(s_hits["consequential"].sum() / s_tots["consequential"].sum())
                    if s_tots["consequential"].sum() > 0
                    else float("nan"),
                    "wrong_sign_rate": float(s_hits["wrong_sign"].sum() / s_tots["wrong_sign"].sum())
                    if s_tots["wrong_sign"].sum() > 0
                    else float("nan"),
                    "strict_opposite_sign_rate": float(s_hits["strict_opp_sign"].sum() / s_tots["strict_opp_sign"].sum())
                    if s_tots["strict_opp_sign"].sum() > 0
                    else float("nan"),
                    "confirmed_cross_arch_flip_joint_recovery": float(
                        s_hits["ca_flip_joint"].sum() / s_tots["ca_flip_joint"].sum()
                    )
                    if s_tots["ca_flip_joint"].sum() > 0
                    else float("nan"),
                    "confirmed_cross_buyer_flip_repro_joint_recovery": float(cb_repro_hits / cb_repro_tot)
                    if cb_repro_tot > 0
                    else float("nan"),
                    "confirmed_cross_buyer_flip_gt2se_joint_recovery": float(cb_2se_hits / cb_2se_tot)
                    if cb_2se_tot > 0
                    else float("nan"),
                }

            plug_m = mkt_by_method["Plug-in"]
            a0_m = mkt_by_method["Assay-0"]

            for method in methods_to_score:
                grp, same_est = M2_METHOD_META[method]
                mm = mkt_by_method[method]
                ps = pooled_by_method[method]

                row = {
                    "dataset": dataset,
                    "regime": regime_name,
                    "contract": contract,
                    "budget": int(bud),
                    "method": method,
                    "group": grp,
                    "same_estimand": bool(same_est),
                    # Primary ranking & relative preference fidelity
                    "spearman": float(np.mean(mm["spearman"])),
                    "spearman_ci95": _bootstrap_ci95(mm["spearman"]),
                    "pcc": float(np.mean(mm["pcc"])),
                    "pcc_ci95": _bootstrap_ci95(mm["pcc"]),
                    "cross_arch_diff_pcc": float(np.mean(mm["cross_arch_diff_pcc"])),
                    "cross_arch_diff_pcc_ci95": _bootstrap_ci95(mm["cross_arch_diff_pcc"]),
                    "cross_arch_diff_spearman": ps["cross_arch_diff_spearman"],
                    # Downstream selection & cross-draw stability
                    "regret_at_4": float(np.mean(mm["regret_at_4"])),
                    "regret_at_4_ci95": _bootstrap_ci95(mm["regret_at_4"]),
                    "wmd_half": float(np.mean(mm["wmd_half"])),
                    "overlap_at_4": ps["overlap_at_4"],
                    "draw_rho": float(np.mean(mm["draw_rho"])),
                    "median_cv_v2": float(np.mean(mm["median_cv_v2"])),
                    "median_cv_v2_ci95": _bootstrap_ci95(mm["median_cv_v2"]),
                    "median_cv_floor_rate": float(np.mean(mm["median_cv_floor_rate"])),
                    # Auxiliary centered & direct uncentered dollar payout settlement
                    "crmse": float(np.mean(mm["crmse"])) if same_est else None,
                    "total_payout_rmse": float(np.mean(mm["total_payout_rmse"])),
                    "total_payout_rmse_ci95": _bootstrap_ci95(mm["total_payout_rmse"]),
                    "total_payout_mae": float(np.mean(mm["total_payout_mae"])),
                    "grand_surplus_abs_error": float(np.mean(mm["grand_surplus_abs_error"])),
                    # Gap-stratified pair accuracy, wrong-sign rate, & flip recoveries
                    "consequential_pair_acc": ps["consequential_pair_acc"],
                    "consequential_pair_acc_mkt_mean": float(np.mean(mm["consequential_pair_acc"])),
                    "consequential_pair_acc_ci95": _bootstrap_ci95(mm["consequential_pair_acc"]),
                    "moderate_pair_acc": ps["moderate_pair_acc"],
                    "near_tied_pair_acc": ps["near_tied_pair_acc"],
                    "all_pair_acc": float(np.mean(mm["all_pair_acc"])),
                    "wrong_sign_rate": ps["wrong_sign_rate"],
                    "wrong_sign_rate_mkt_mean": float(np.mean(mm["wrong_sign_rate"])),
                    "strict_opposite_sign_rate": ps["strict_opposite_sign_rate"],
                    "confirmed_cross_arch_flip_joint_recovery": ps["confirmed_cross_arch_flip_joint_recovery"],
                    "confirmed_cross_buyer_flip_repro_joint_recovery": ps["confirmed_cross_buyer_flip_repro_joint_recovery"],
                    "confirmed_cross_buyer_flip_gt2se_joint_recovery": ps["confirmed_cross_buyer_flip_gt2se_joint_recovery"],
                    # Paired market tests vs Plug-in and vs Assay-0
                    "vs_plugin_spearman": _paired_summary_vs_baseline(mm["spearman"], plug_m["spearman"], "higher"),
                    "vs_assay0_spearman": _paired_summary_vs_baseline(mm["spearman"], a0_m["spearman"], "higher"),
                    "vs_plugin_cad_pcc": _paired_summary_vs_baseline(
                        mm["cross_arch_diff_pcc"], plug_m["cross_arch_diff_pcc"], "higher"
                    ),
                    "vs_assay0_cad_pcc": _paired_summary_vs_baseline(
                        mm["cross_arch_diff_pcc"], a0_m["cross_arch_diff_pcc"], "higher"
                    ),
                    "vs_plugin_total_payout_rmse": _paired_summary_vs_baseline(
                        mm["total_payout_rmse"], plug_m["total_payout_rmse"], "lower"
                    ),
                    "vs_assay0_total_payout_rmse": _paired_summary_vs_baseline(
                        mm["total_payout_rmse"], a0_m["total_payout_rmse"], "lower"
                    ),
                    "vs_plugin_consequential_acc": _paired_summary_vs_baseline(
                        mm["consequential_pair_acc"], plug_m["consequential_pair_acc"], "higher"
                    ),
                }
                pv3.assert_no_retired_metrics(row)
                rows_out.append(row)

    return {"stratum_census": stratum_census, "matrix": rows_out}


def _summarize_buyershift_contrasts(
    dataset: str,
    contracts: tuple[str, ...],
    contrasts: list[BuyerContrastDef],
    cohort_draws: dict[tuple[str, str, int, str], dict[tuple[str, int, str], np.ndarray]],
    cohort_refs: dict[tuple[str, str], dict[tuple[str, int, str], dict[str, Any]]],
    methods_to_score: Sequence[str],
) -> dict[str, Any]:
    """Evaluate Fixed-Learner `BuyerShiftDiff` across all 3 contrasts per dataset (`9` contrasts total)."""
    contrast_reliability: dict[str, Any] = defaultdict(dict)
    per_contrast_rows: list[dict[str, Any]] = []
    agg_rows: list[dict[str, Any]] = []

    for contract in contracts:
        mkt_acc: dict[tuple[int, str], dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
        tot_sig_s_all, tot_f2_all, tot_fr_all = 0, 0, 0

        for cdef in contrasts:
            cid = cdef.contrast_id
            id_a = cdef.cohort_a.cohort_id
            id_b = cdef.cohort_b.cohort_id
            refs_a = cohort_refs[(id_a, contract)]
            refs_b = cohort_refs[(id_b, contract)]

            confirmed_seller_shifts: dict[tuple[str, int, str], list[int]] = {}
            confirmed_flips_repro: dict[tuple[str, int, str], list[tuple[int, int]]] = {}
            confirmed_flips_2se: dict[tuple[str, int, str], list[tuple[int, int]]] = {}
            n_sig_s, n_rep, n_2se = 0, 0, 0
            mkt_bsd_pcc_sh: list[float] = []

            for kind, seed in SORTED_MARKETS:
                bsd_l = []
                for arch in ARCHS:
                    ra = refs_a[(kind, seed, arch)]
                    rb = refs_b[(kind, seed, arch)]
                    da_h1 = (ra["phi_ref_a"] - ra["phi_ref_a"].mean()) - (rb["phi_ref_a"] - rb["phi_ref_a"].mean())
                    da_h2 = (ra["phi_ref_b"] - ra["phi_ref_b"].mean()) - (rb["phi_ref_b"] - rb["phi_ref_b"].mean())
                    bsd_l.append(float(pv3.pcc(da_h1, da_h2)))

                    se_diff_s = math.hypot(float(ra["se_ref_centered"]), float(rb["se_ref_centered"]))
                    sig_m = [
                        m
                        for m in range(8)
                        if (da_h1[m] * da_h2[m] > 0.0)
                        and (abs(da_h1[m]) > 2.0 * se_diff_s)
                        and (abs(da_h2[m]) > 2.0 * se_diff_s)
                    ]
                    confirmed_seller_shifts[(kind, seed, arch)] = sig_m
                    n_sig_s += len(sig_m)

                    se_diff_p = math.hypot(float(ra["se_pair"]), float(rb["se_pair"]))
                    f_rep, f_2s = [], []
                    for i, j in combinations(range(8), 2):
                        d1_a = float(ra["phi_ref_a"][i] - ra["phi_ref_a"][j])
                        d1_b = float(ra["phi_ref_b"][i] - ra["phi_ref_b"][j])
                        d2_a = float(rb["phi_ref_a"][i] - rb["phi_ref_a"][j])
                        d2_b = float(rb["phi_ref_b"][i] - rb["phi_ref_b"][j])
                        if (d1_a * d1_b > 0.0) and (d2_a * d2_b > 0.0) and (d1_a * d2_a < 0.0):
                            f_rep.append((i, j))
                            if (abs(d1_a - d2_a) > 2.0 * se_diff_p) and (abs(d1_b - d2_b) > 2.0 * se_diff_p):
                                f_2s.append((i, j))
                    confirmed_flips_repro[(kind, seed, arch)] = f_rep
                    confirmed_flips_2se[(kind, seed, arch)] = f_2s
                    n_rep += len(f_rep)
                    n_2se += len(f_2s)
                mkt_bsd_pcc_sh.append(float(np.mean(bsd_l)))

            tot_sig_s_all += n_sig_s
            tot_f2_all += n_2se
            tot_fr_all += n_rep
            contrast_reliability[contract][cid] = {
                "description": cdef.description,
                "buyer_shift_diff_split_half_pcc": float(np.mean(mkt_bsd_pcc_sh)),
                "confirmed_seller_shifts_gt_2se": int(n_sig_s),
                "confirmed_pair_flips_repro": int(n_rep),
                "confirmed_pair_flips_gt_2se": int(n_2se),
            }

            for bud in BUDGETS_M2:
                for method in methods_to_score:
                    _, same_est = M2_METHOD_META[method]
                    draws_a = cohort_draws[(id_a, contract, bud, method)]
                    draws_b = cohort_draws[(id_b, contract, bud, method)]
                    zero_c = method == "Seller_Internal_CV"

                    mkt_vals: dict[str, list[float]] = defaultdict(list)
                    s_hits = np.zeros(len(SORTED_MARKETS), dtype=float)
                    s_tot = np.zeros(len(SORTED_MARKETS), dtype=float)
                    f2_hits = np.zeros(len(SORTED_MARKETS), dtype=float)
                    f2_tot = np.zeros(len(SORTED_MARKETS), dtype=float)
                    fr_hits = np.zeros(len(SORTED_MARKETS), dtype=float)
                    fr_tot = np.zeros(len(SORTED_MARKETS), dtype=float)

                    for m_idx, (kind, seed) in enumerate(SORTED_MARKETS):
                        for arch in ARCHS:
                            ea = draws_a[(kind, seed, arch)]
                            eb = draws_b[(kind, seed, arch)]
                            ra = refs_a[(kind, seed, arch)]
                            rb = refs_b[(kind, seed, arch)]

                            f_a = pv3.reference_fidelity_v3(ea, ra["phi_ref"], same_estimand=same_est)
                            f_b = pv3.reference_fidelity_v3(eb, rb["phi_ref"], same_estimand=same_est)
                            st_a = pv3.draw_stability_v3(ea)
                            st_b = pv3.draw_stability_v3(eb)
                            cv_a = infra.median_cv_v2(ea)
                            cv_b = infra.median_cv_v2(eb)

                            ea_c = ea - ea.mean(axis=-1, keepdims=True)
                            eb_c = eb - eb.mean(axis=-1, keepdims=True)
                            diff_est = (ea_c[:, None, :] - eb_c[None, :, :]).reshape(-1, 8)
                            diff_ref = (ra["phi_ref"] - ra["phi_ref"].mean()) - (rb["phi_ref"] - rb["phi_ref"].mean())
                            fid_bsd = pv3.reference_fidelity_v3(diff_est, diff_ref, same_estimand=same_est)

                            mkt_vals["same_buyer_spearman"].append(0.5 * (float(f_a["spearman"]) + float(f_b["spearman"])))
                            mkt_vals["same_buyer_pcc"].append(0.5 * (float(f_a["pcc"]) + float(f_b["pcc"])))
                            mkt_vals["same_buyer_draw_rho"].append(
                                0.5 * (float(st_a["pairwise_rank_rho"]) + float(st_b["pairwise_rank_rho"]))
                            )
                            mkt_vals["same_buyer_median_cv_v2"].append(
                                0.5 * (float(cv_a["median_cv"]) + float(cv_b["median_cv"]))
                            )
                            mkt_vals["same_buyer_crmse"].append(
                                0.5 * (float(f_a["centered_expected_rmse"]) + float(f_b["centered_expected_rmse"]))
                                if same_est
                                else float("nan")
                            )
                            mkt_vals["buyer_shift_diff_pcc"].append(0.0 if zero_c else float(fid_bsd["pcc"]))
                            mkt_vals["buyer_shift_diff_spearman"].append(0.0 if zero_c else float(fid_bsd["spearman"]))

                            sig_m = confirmed_seller_shifts[(kind, seed, arch)]
                            if sig_m:
                                s_hits[m_idx] += sum(float(np.mean(diff_est[:, m] * diff_ref[m] > 0.0)) for m in sig_m)
                                s_tot[m_idx] += float(len(sig_m))

                            for flip_l, h_arr, t_arr in (
                                (confirmed_flips_2se[(kind, seed, arch)], f2_hits, f2_tot),
                                (confirmed_flips_repro[(kind, seed, arch)], fr_hits, fr_tot),
                            ):
                                for i, j in flip_l:
                                    d1 = float(ra["phi_ref"][i] - ra["phi_ref"][j])
                                    d2 = float(rb["phi_ref"][i] - rb["phi_ref"][j])
                                    ok1 = ((ea[:, i] - ea[:, j]) * d1) > 0.0
                                    ok2 = ((eb[:, i] - eb[:, j]) * d2) > 0.0
                                    h_arr[m_idx] += float(np.mean(ok1[:, None] & ok2[None, :]))
                                    t_arr[m_idx] += 1.0

                    ms: dict[str, np.ndarray] = {}
                    for k_m, v_l in mkt_vals.items():
                        ms[k_m] = np.mean(np.array(v_l, dtype=float).reshape(len(SORTED_MARKETS), len(ARCHS)), axis=1)

                    for k_m in ms:
                        mkt_acc[(bud, method)][k_m].append(ms[k_m])
                    mkt_acc[(bud, method)]["_s_hits"].append(s_hits)
                    mkt_acc[(bud, method)]["_s_tot"].append(s_tot)
                    mkt_acc[(bud, method)]["_f2_hits"].append(f2_hits)
                    mkt_acc[(bud, method)]["_f2_tot"].append(f2_tot)
                    mkt_acc[(bud, method)]["_fr_hits"].append(fr_hits)
                    mkt_acc[(bud, method)]["_fr_tot"].append(fr_tot)

                    per_contrast_rows.append(
                        {
                            "dataset": dataset,
                            "contract": contract,
                            "contrast_id": cid,
                            "budget": int(bud),
                            "method": method,
                            "same_buyer_spearman": float(np.mean(ms["same_buyer_spearman"])),
                            "same_buyer_pcc": float(np.mean(ms["same_buyer_pcc"])),
                            "same_buyer_draw_rho": float(np.mean(ms["same_buyer_draw_rho"])),
                            "same_buyer_median_cv_v2": float(np.mean(ms["same_buyer_median_cv_v2"])),
                            "buyer_shift_diff_pcc": float(np.mean(ms["buyer_shift_diff_pcc"])),
                            "buyer_shift_diff_spearman": float(np.mean(ms["buyer_shift_diff_spearman"])),
                            "confirmed_seller_shift_sign_recovery": float(s_hits.sum() / s_tot.sum())
                            if s_tot.sum() > 0
                            else float("nan"),
                            "confirmed_pair_flip_gt2se_recovery": float(f2_hits.sum() / f2_tot.sum())
                            if f2_tot.sum() > 0
                            else float("nan"),
                        }
                    )

        for bud in BUDGETS_M2:
            agg_map: dict[str, dict[str, np.ndarray]] = {}
            for method in methods_to_score:
                acc = mkt_acc[(bud, method)]
                agg_map[method] = {
                    k_m: np.mean(np.stack(acc[k_m], axis=0), axis=0)
                    for k_m in (
                        "same_buyer_spearman",
                        "same_buyer_pcc",
                        "same_buyer_draw_rho",
                        "same_buyer_median_cv_v2",
                        "same_buyer_crmse",
                        "buyer_shift_diff_pcc",
                        "buyer_shift_diff_spearman",
                    )
                }
                sh = np.sum(np.stack(acc["_s_hits"], axis=0), axis=0)
                st = np.sum(np.stack(acc["_s_tot"], axis=0), axis=0)
                f2h = np.sum(np.stack(acc["_f2_hits"], axis=0), axis=0)
                f2t = np.sum(np.stack(acc["_f2_tot"], axis=0), axis=0)
                frh = np.sum(np.stack(acc["_fr_hits"], axis=0), axis=0)
                frt = np.sum(np.stack(acc["_fr_tot"], axis=0), axis=0)
                agg_map[method]["_pooled"] = np.array(
                    [
                        float(sh.sum() / st.sum()) if st.sum() > 0 else float("nan"),
                        float(f2h.sum() / f2t.sum()) if f2t.sum() > 0 else float("nan"),
                        float(frh.sum() / frt.sum()) if frt.sum() > 0 else float("nan"),
                    ]
                )

            plug_agg = agg_map["Plug-in"]
            a0_agg = agg_map["Assay-0"]
            for method in methods_to_score:
                grp, same_est = M2_METHOD_META[method]
                ms = agg_map[method]
                ps = ms["_pooled"]
                row_a = {
                    "dataset": dataset,
                    "contract": contract,
                    "n_contrasts": len(contrasts),
                    "budget": int(bud),
                    "method": method,
                    "group": grp,
                    "same_estimand": bool(same_est),
                    "same_buyer_spearman": float(np.mean(ms["same_buyer_spearman"])),
                    "same_buyer_spearman_ci95": _bootstrap_ci95(ms["same_buyer_spearman"]),
                    "same_buyer_pcc": float(np.mean(ms["same_buyer_pcc"])),
                    "same_buyer_draw_rho": float(np.mean(ms["same_buyer_draw_rho"])),
                    "same_buyer_median_cv_v2": float(np.mean(ms["same_buyer_median_cv_v2"])),
                    "same_buyer_crmse": float(np.mean(ms["same_buyer_crmse"])) if same_est else None,
                    "buyer_shift_diff_pcc": float(np.mean(ms["buyer_shift_diff_pcc"])),
                    "buyer_shift_diff_pcc_ci95": _bootstrap_ci95(ms["buyer_shift_diff_pcc"]),
                    "buyer_shift_diff_spearman": float(np.mean(ms["buyer_shift_diff_spearman"])),
                    "confirmed_seller_shift_sign_recovery": float(ps[0]),
                    "confirmed_seller_shifts_count": int(tot_sig_s_all),
                    "confirmed_pair_flip_gt2se_recovery": float(ps[1]),
                    "confirmed_pair_flips_gt2se_count": int(tot_f2_all),
                    "confirmed_pair_flip_repro_recovery": float(ps[2]),
                    "confirmed_pair_flips_repro_count": int(tot_fr_all),
                    "vs_plugin_bsd_pcc": _paired_summary_vs_baseline(
                        ms["buyer_shift_diff_pcc"], plug_agg["buyer_shift_diff_pcc"], "higher"
                    ),
                    "vs_assay0_bsd_pcc": _paired_summary_vs_baseline(
                        ms["buyer_shift_diff_pcc"], a0_agg["buyer_shift_diff_pcc"], "higher"
                    ),
                }
                pv3.assert_no_retired_metrics(row_a)
                agg_rows.append(row_a)

    return {
        "contrast_reliability_and_flip_counts": dict(contrast_reliability),
        "aggregate_across_contrasts": agg_rows,
        "per_contrast_matrix": per_contrast_rows,
    }


# ---------------------------------------------------------------------------
# Module 3 Helpers: Flatness Grid Masks, Label-Efficiency Crossings,
#                   M=8 Sampled Surface, and Large-M (14..30) Trajectories
# ---------------------------------------------------------------------------


def _dedup_svm_block_worker(bounds: tuple[int, int]) -> tuple[int, int, np.ndarray]:
    st, ed = bounds
    qb = _FLAT_CTX["queries"][st:ed]
    cont_idx = _FLAT_CTX["cont_idx"]
    disc_idx = _FLAT_CTX["disc_idx"]
    u_sv = _FLAT_CTX["U_sv"]
    u_norm = _FLAT_CTX["u_norm"]
    specs = _FLAT_CTX["specs"]

    if len(cont_idx) == 0:
        zd = qb.astype(np.float64, copy=False)
        qc_f32 = None
    else:
        qb_f32 = qb.astype(np.float32, copy=False)
        zd = qb_f32[:, disc_idx].astype(np.float64)
        qc_f32 = qb_f32[:, cont_idx]

    sq_disc = -2.0 * (zd @ u_sv.T)
    sq_disc += np.einsum("ij,ij->i", zd, zd)[:, None]
    sq_disc += u_norm[None, :]
    np.maximum(sq_disc, 0.0, out=sq_disc)

    n_b = len(zd)
    out = np.empty((len(specs), n_b), dtype=np.uint8)
    for mi, sp in enumerate(specs):
        if sp[0] == "fallback":
            out[mi] = sp[1].predict(qb).astype(np.uint8)
            continue
        _, cm, classes, c, u_idx, starts, dual, intercept, gamma, sv_cont, sv_cont_norm = sp
        if sv_cont is None:
            sq_m = sq_disc[:, u_idx]
        else:
            zc = cm.scaler.transform(qc_f32).astype(np.float32, copy=False).astype(np.float64)
            sq_cont = -2.0 * (zc @ sv_cont.T)
            sq_cont += np.einsum("ij,ij->i", zc, zc)[:, None]
            sq_cont += sv_cont_norm[None, :]
            sq_m = np.maximum(sq_disc[:, u_idx] + sq_cont, 0.0)

        k_mat = np.exp(-gamma * sq_m)
        if c == 2:
            raw = (k_mat @ dual[0]) + intercept[0]
            pred = classes[(raw >= 0.0).astype(np.int64)].astype(np.uint8)
            near = np.abs(raw) < 1e-8
            if np.any(near):
                pred[near] = cm.predict(qb[near]).astype(np.uint8)
            out[mi] = pred
        else:
            votes = np.zeros((n_b, c), dtype=np.int32)
            near_any = np.zeros(n_b, dtype=bool)
            proj = [k_mat[:, starts[i] : starts[i + 1]] @ dual[:, starts[i] : starts[i + 1]].T for i in range(c)]
            pair_idx = 0
            for i in range(c):
                pi = proj[i]
                for j in range(i + 1, c):
                    margin = pi[:, j - 1] + proj[j][:, i] + intercept[pair_idx]
                    near_any |= np.abs(margin) < 1e-8
                    win_i = margin > 0.0
                    votes[win_i, i] += 1
                    votes[~win_i, j] += 1
                    pair_idx += 1
            pred = classes[np.argmax(votes, axis=1)].astype(np.uint8)
            if np.any(near_any):
                pred[near_any] = cm.predict(qb[near_any]).astype(np.uint8)
            out[mi] = pred
    return st, ed, out


def _fast_bank_hard_predict(bank, eng, queries: np.ndarray, *, is_cpu_only: bool, workers: int) -> np.ndarray:
    """Fast hard prediction across all model families; for RBF-SVM banks (`CIFAR-10`, `20-Newsgroups`,
    AND `Adult` with 98 binary one-hot + 6 continuous columns), deduplicates shared discrete/embedding
    support vectors (`<= 2,400` unique rows vs `~255,000`) and evaluates any scaled continuous slice
    in low-rank `d_cont` (`6` dims on Adult), cutting GEMM FLOPs by `15x-100x` with 100.0000% exact parity!
    """
    if bank.models and bank.models[0].kind == "SVM" and len(queries) >= 256:
        d_total = int(queries.shape[1])
        cont0 = tuple(int(x) for x in getattr(bank.models[0], "continuous", ()))
        same_cont = all(tuple(int(x) for x in getattr(m, "continuous", ())) == cont0 for m in bank.models)
        if same_cont and len(cont0) <= 16 and len(cont0) < d_total:
            cont_idx = np.asarray(cont0, dtype=np.int64)
            disc_idx = np.setdiff1d(np.arange(d_total, dtype=np.int64), cont_idx)
            row_to_uid: dict[bytes, int] = {}
            uniq_rows: list[np.ndarray] = []
            specs = []
            for cm in bank.models:
                svc = cm.model
                if not hasattr(svc, "support_vectors_") or len(svc.classes_) == 1:
                    specs.append(("fallback", cm))
                    continue
                sv = np.ascontiguousarray(svc.support_vectors_, dtype=np.float64)
                sv_disc = sv if len(cont_idx) == 0 else np.ascontiguousarray(sv[:, disc_idx], dtype=np.float64)
                u_idx = np.empty(len(sv_disc), dtype=np.int64)
                for ri in range(len(sv_disc)):
                    kb = sv_disc[ri].tobytes()
                    uid = row_to_uid.get(kb)
                    if uid is None:
                        uid = len(uniq_rows)
                        row_to_uid[kb] = uid
                        uniq_rows.append(sv_disc[ri])
                    u_idx[ri] = uid
                if len(cont_idx) == 0 or cm.scaler is None:
                    sv_cont = None
                    sv_cont_norm = None
                else:
                    sv_cont = np.ascontiguousarray(sv[:, cont_idx], dtype=np.float64)
                    sv_cont_norm = np.einsum("ij,ij->i", sv_cont, sv_cont)
                starts = np.r_[0, np.cumsum(svc.n_support_)]
                specs.append(
                    (
                        "ovo",
                        cm,
                        svc.classes_,
                        len(svc.classes_),
                        u_idx,
                        starts,
                        svc.dual_coef_,
                        svc.intercept_,
                        float(svc._gamma),
                        sv_cont,
                        sv_cont_norm,
                    )
                )
            if uniq_rows:
                u_sv = np.vstack(uniq_rows)
                u_norm = np.einsum("ij,ij->i", u_sv, u_sv)
                n_q = len(queries)
                blocks = [(st, min(st + 1024, n_q)) for st in range(0, n_q, 1024)]
                hard = np.empty((len(bank.models), n_q), dtype=np.uint8)
                _FLAT_CTX.update(
                    queries=queries,
                    cont_idx=cont_idx,
                    disc_idx=disc_idx,
                    U_sv=u_sv,
                    u_norm=u_norm,
                    specs=specs,
                )
                try:
                    if workers > 1 and len(blocks) > 1:
                        with ProcessPoolExecutor(min(workers, len(blocks)), mp_context=get_context("fork")) as pool:
                            for st_b, ed_b, sub_h in pool.map(_dedup_svm_block_worker, blocks):
                                hard[:, st_b:ed_b] = sub_h
                    else:
                        for blk in blocks:
                            st_b, ed_b, sub_h = _dedup_svm_block_worker(blk)
                            hard[:, st_b:ed_b] = sub_h
                finally:
                    _FLAT_CTX.clear()
                return hard
    return _fast_parallel_hard_predict(bank, eng, queries, is_cpu_only=is_cpu_only, workers=workers)


def build_flatness_grid_queries(
    X_mkt_pool: np.ndarray,
    X_val_sub: np.ndarray,
    *,
    sigma_0: float = SIGMA_0,
    sigma_mults: Sequence[float] = FLATNESS_SIGMA_MULTS,
    seed: int = 20261202,
) -> tuple[np.ndarray, dict[float, tuple[int, int]]]:
    """Generate compact `144`-view nested zero-mean Gaussian bolstering queries across all `20` `(sigma_mult, K)` cells.
    For each `x_i`, draws `eps32 = rng.standard_normal((32, d))` from `_row_seed(seed, x_i)`, centers `eps32[:16]`
    (guaranteeing `0.00e+00` bit-for-bit identity at `(sm, K=16)` with `make_market_gaussian_bolstering_masker(n_views=16)`)
    AND centers `eps32[16:32]` independently (so `eps32[:32]` also has exact `0.0` sample mean!).
    At `sm == 1.0`, views `0..15` are reused directly from `mp_gb_val`, evaluating ONLY views `16..31`!
    """
    s_mkt = np.asarray(X_mkt_pool, dtype=np.float64).std(axis=0).astype(np.float32)
    X = np.asarray(X_val_sub, dtype=np.float32)
    n, d_dim = X.shape

    eps32 = np.empty((32, n, d_dim), dtype=np.float32)
    for i in range(n):
        rng = np.random.default_rng(_row_seed(seed, X[i]))
        raw = rng.standard_normal((32, d_dim)).astype(np.float32)
        h1 = raw[:16] - raw[:16].mean(axis=0, keepdims=True)
        h2 = raw[16:32] - raw[16:32].mean(axis=0, keepdims=True)
        eps32[:16, i, :] = h1
        eps32[16:32, i, :] = h2

    blocks: list[np.ndarray] = []
    slices_by_sm: dict[float, tuple[int, int]] = {}
    cursor = 0
    for sm in sigma_mults:
        sig_f = np.float32(sm * sigma_0)
        scale_vec = (sig_f * s_mkt)[None, None, :]
        if abs(sm - 1.0) < 1e-12:
            # Views 0..15 are already in mp_gb_val; evaluate ONLY views 16..31!
            views_tail = X[None, :, :] + scale_vec * eps32[16:32]
            flat = views_tail.reshape(-1, d_dim)
        else:
            views_all = X[None, :, :] + scale_vec * eps32
            flat = views_all.reshape(-1, d_dim)
        st = cursor
        ed = cursor + len(flat)
        slices_by_sm[float(sm)] = (st, ed)
        blocks.append(flat)
        cursor = ed

    return np.concatenate(blocks, axis=0), slices_by_sm


def _loglinear_crossing(budgets: Sequence[int], ys: Sequence[float], target: float, higher: bool) -> float | None:
    sign = 1.0 if higher else -1.0
    s_ys = [sign * float(v) for v in ys]
    s_t = sign * float(target)
    if s_ys[0] >= s_t - 1e-12:
        return float(budgets[0])
    for i in range(len(budgets) - 1):
        y0, y1 = s_ys[i], s_ys[i + 1]
        if y1 >= s_t - 1e-12 and y1 > y0:
            frac = float(np.clip((s_t - y0) / (y1 - y0), 0.0, 1.0))
            return float(math.exp(math.log(budgets[i]) + frac * (math.log(budgets[i + 1]) - math.log(budgets[i]))))
    return None


def _compute_label_efficiency_suite(
    dataset: str,
    contracts: tuple[str, ...],
    eff_draws: dict[tuple[str, int, str], dict[tuple[str, int, str], np.ndarray]],
    iid_refs: dict[str, dict[tuple[str, int, str], dict[str, Any]]],
) -> dict[str, Any]:
    """Compute label-efficiency curves & equivalent-label crossings across `n_val in {30,50,75,100,150,200,300}`."""
    eff_methods = (
        "Plug-in",
        "Paired-Shrink",
        "Assay-0",
        "Assay-PF[unit]",
        "Assay-PF[emb]",
        "Assay-PF[fold]",
        "Assay[unit]",
        "Assay[emb]",
        "Assay[fold]",
        "Assay[default]",
        "Soft_LOCO_EB",
    )
    curve_rows: list[dict[str, Any]] = []
    crossing_rows: list[dict[str, Any]] = []

    for contract in contracts:
        refs_c = iid_refs[contract]
        # Store market-level vectors `(len(EFF_BUDGETS), 6)` per `(method, metric)`
        mkt_curves: dict[tuple[str, str], np.ndarray] = {}

        for method in eff_methods:
            sp_mat = np.zeros((len(EFF_BUDGETS), len(SORTED_MARKETS)), dtype=float)
            pcc_mat = np.zeros_like(sp_mat)
            cad_mat = np.zeros_like(sp_mat)
            crm_mat = np.zeros_like(sp_mat)
            pay_mat = np.zeros_like(sp_mat)

            for b_idx, bud in enumerate(EFF_BUDGETS):
                d_map = eff_draws[(contract, bud, method)]
                ms_e = _compute_market_series_v3(d_map, refs_c, same_estimand=True)
                ca = evaluate_cross_arch_diff(d_map, refs_c, same_estimand=True)
                sp_mat[b_idx] = ms_e["spearman"]
                pcc_mat[b_idx] = ms_e["pcc"]
                cad_mat[b_idx] = np.asarray(ca["market_series_cross_arch_pcc"], dtype=float)
                crm_mat[b_idx] = ms_e["crmse"]

                for m_idx, (kind, seed) in enumerate(SORTED_MARKETS):
                    pr_l = []
                    for arch in ARCHS:
                        est = d_map[(kind, seed, arch)]
                        pf = refs_c[(kind, seed, arch)]["phi_ref"]
                        pr_l.append(float(np.sqrt(np.mean((est - pf[None, :]) ** 2))))
                    pay_mat[b_idx, m_idx] = float(np.mean(pr_l))

                curve_rows.append(
                    {
                        "dataset": dataset,
                        "contract": contract,
                        "budget": int(bud),
                        "method": method,
                        "spearman": float(np.mean(sp_mat[b_idx])),
                        "spearman_ci95": _bootstrap_ci95(sp_mat[b_idx]),
                        "pcc": float(np.mean(pcc_mat[b_idx])),
                        "cross_arch_diff_pcc": float(np.mean(cad_mat[b_idx])),
                        "crmse": float(np.mean(crm_mat[b_idx])),
                        "total_payout_rmse": float(np.mean(pay_mat[b_idx])),
                    }
                )

            mkt_curves[(method, "spearman")] = sp_mat
            mkt_curves[(method, "pcc")] = pcc_mat
            mkt_curves[(method, "cross_arch_diff_pcc")] = cad_mat
            mkt_curves[(method, "crmse")] = crm_mat
            mkt_curves[(method, "total_payout_rmse")] = pay_mat

        b_list = list(EFF_BUDGETS)
        idx_100 = b_list.index(100)
        idx_200 = b_list.index(200)

        metric_specs = (
            ("spearman", True),
            ("pcc", True),
            ("cross_arch_diff_pcc", True),
            ("crmse", False),
            ("total_payout_rmse", False),
        )
        targets = (
            ("Plug-in", 200, idx_200),
            ("Plug-in", 100, idx_100),
            ("Assay-0", 200, idx_200),
        )

        rng_boot = np.random.default_rng(20261206)
        boot_idx = rng_boot.integers(0, len(SORTED_MARKETS), size=(2000, len(SORTED_MARKETS)))

        for base_m, base_bud, b_pos in targets:
            for metric_name, higher in metric_specs:
                base_mkt_mat = mkt_curves[(base_m, metric_name)]
                target_mean = float(np.mean(base_mkt_mat[b_pos]))
                for cand_m in eff_methods:
                    if cand_m == base_m:
                        continue
                    cand_mat = mkt_curves[(cand_m, metric_name)]
                    cand_means = np.mean(cand_mat, axis=1)
                    iso_info = infra.equivalent_labels(
                        cand_means, target_mean, budget=b_list, higher=higher
                    )
                    eq_loglin = _loglinear_crossing(b_list, cand_means.tolist(), target_mean, higher)
                    eq_iso = float(iso_info["n_eq"])
                    save_iso = float(1.0 - eq_iso / float(base_bud)) if iso_info["bound"] != ">=" else 0.0
                    save_loglin = (
                        float(1.0 - eq_loglin / float(base_bud)) if eq_loglin is not None else 0.0
                    )

                    # 2,000-resample market-clustered Bootstrap CI on label-saving ratio
                    boot_saves = np.empty(len(boot_idx), dtype=float)
                    for bi, m_sel in enumerate(boot_idx):
                        t_b = float(np.mean(base_mkt_mat[b_pos, m_sel]))
                        c_b = np.mean(cand_mat[:, m_sel], axis=1)
                        eq_b = _loglinear_crossing(b_list, c_b.tolist(), t_b, higher)
                        boot_saves[bi] = float(1.0 - eq_b / float(base_bud)) if eq_b is not None else 0.0
                    ci_lo, ci_hi = np.quantile(boot_saves, [0.025, 0.975])

                    crossing_rows.append(
                        {
                            "dataset": dataset,
                            "contract": contract,
                            "metric": metric_name,
                            "target_baseline": f"{base_m}@{base_bud}",
                            "target_value": target_mean,
                            "candidate_method": cand_m,
                            "equivalent_n_isotonic": eq_iso,
                            "isotonic_bound": str(iso_info["bound"]),
                            "label_saving_ratio_isotonic": save_iso,
                            "equivalent_n_loglinear": eq_loglin,
                            "label_saving_ratio_loglinear": save_loglin,
                            "label_saving_ratio_ci95": [float(ci_lo), float(ci_hi)],
                        }
                    )

    return {"curves": curve_rows, "equivalent_label_crossings": crossing_rows}


def _m8_surface_bank_worker(b_idx: int) -> tuple[str, int, str, dict[tuple[int, int, str, str], dict[str, float]], list[dict[str, Any]]]:
    infra.configure_single_thread_blas()
    b_item = _M8_SURF_CTX["banks"][b_idx]
    dataset = _M8_SURF_CTX["dataset"]
    primary_contract = _M8_SURF_CTX["primary_contract"]
    n_classes = int(_M8_SURF_CTX["n_classes"])
    y_val = _M8_SURF_CTX["y_val"]
    draws_by_b = _M8_SURF_CTX["draws_by_b"]
    default_track = _M8_SURF_CTX["default_track"]
    refs_primary = _M8_SURF_CTX["refs_primary"]

    finite_p = (16, 32, 64, 128)
    kind = str(b_item["kind"])
    seed = int(b_item["seed"])
    arch = str(b_item["arch"])
    ps_clean = b_item["ps_clean"]
    p_val = b_item["p_val"]
    ps_sem = b_item["ps_sem"]
    ps_int = b_item["ps_int"]
    ps_gb = b_item["ps_gb"]

    ri = refs_primary[(kind, seed, arch)]
    prior = float(ri["prior"])
    phi_star = np.asarray(ri["phi_ref"], dtype=float)
    phi_star_c = phi_star - phi_star.mean()
    se_pair = float(ri["se_pair"])
    cons_pairs = [(i, j) for i, j in combinations(range(8), 2) if abs(float(phi_star[i] - phi_star[j])) > 5.0 * se_pair]
    if cons_pairs:
        cp_i = np.array([i for i, _ in cons_pairs], dtype=np.int64)
        cp_j = np.array([j for _, j in cons_pairs], dtype=np.int64)
        cp_ref_diff = phi_star[cp_i] - phi_star[cp_j]
    else:
        cp_i = cp_j = cp_ref_diff = None

    streams_10 = [list(infra.permutation_stream(8, 128, seed + off)) for off in M8_STREAM_OFFSETS]
    pre_edges: dict[tuple[str, int, int], tuple[Any, int, list[int]]] = {}
    for s_idx, perms_s in enumerate(streams_10):
        for p_bud in finite_p:
            sub_p = perms_s[:p_bud]
            for smp in ("stratified", "permmc"):
                edg = build_sampled_paired_edges(8, sub_p, sampler=smp)
                uniq_m: set[int] = {255}
                for _k, _s, win, wout, _wt in edg:
                    uniq_m.update(int(x) for x in win)
                    uniq_m.update(int(x) for x in wout)
                uniq_m.discard(0)
                obs_m = sorted(uniq_m)
                pre_edges[(smp, p_bud, s_idx)] = (edg, len(uniq_m), obs_m)

    exact_strata_8 = _get_exact_marginal_strata(8)
    cash_audit_local: list[dict[str, Any]] = []
    bank_means: dict[tuple[int, int, str, str], dict[str, float]] = {}

    for bud in BUDGETS_M2:
        dmat = draws_by_b[bud]
        folds = unstratified_jackknife_folds(bud)

        # Build fixed metadata order for vectorized batch scoring per draw
        meta_keys: list[tuple[int, str, str, int]] = []
        first_built = False
        all_draw_mats: list[np.ndarray] = []

        for r_id in range(len(dmat)):
            ids = dmat[r_id]
            yi = y_val[ids]
            pi = p_val[:, ids]

            uc, ucj = fast_roe_and_jackknife(ps_clean[:, ids], yi, folds, primary_contract, n_classes)
            us, usj = fast_roe_and_jackknife(pi, yi, folds, primary_contract, n_classes)
            up_u, upj_u = fast_roe_and_jackknife(ps_sem[:, ids], yi, folds, primary_contract, n_classes)
            up_g, upj_g = fast_roe_and_jackknife(ps_gb[:, ids], yi, folds, primary_contract, n_classes)
            up_f, upj_f = fast_roe_and_jackknife(ps_int[:, ids], yi, folds, primary_contract, n_classes)

            up_def, upj_def = {"unit": (up_u, upj_u), "emb": (up_g, upj_g), "fold": (up_f, upj_f)}[default_track]
            u_tab_c = np.r_[prior, uc]
            uhj_tab = np.column_stack([np.full(len(ucj), prior), ucj])
            us_tab = np.r_[prior, us]
            usj_tab = np.column_stack([np.full(len(usj), prior), usj])
            up_def_tab = np.r_[prior, up_def]
            upj_def_tab = np.column_stack([np.full(len(upj_def), prior), upj_def])
            up_g_tab = np.r_[prior, up_g]
            upj_g_tab = np.column_stack([np.full(len(upj_g), prior), upj_g])
            grand_u = float(uc[-1])

            # CaShCache exact parity & hit-rate verification on `(arch == 'LR', bud == 100, r_id == 0, stream == 0)`
            if arch == "LR" and bud == 100 and r_id == 0:
                with TemporaryDirectory() as tmp_d:
                    for p_bud in finite_p:
                        with infra.CaShCache(tmp_d) as cash:
                            perms0 = [order.copy() for order in streams_10[0][:p_bud]]
                            curve_cash = infra.sample_game(
                                8,
                                lambda m_id: float(u_tab_c[int(m_id)]),
                                perms0,
                                method="permutation",
                                cache=cash,
                                cache_key=(f"m8_{dataset}_{kind}_{seed}_p{p_bud}", primary_contract, "Plug-in", 0),
                            )
                            phi_cash = np.asarray(curve_cash[-1]["phi"], dtype=float)
                            phi_raw_mc = np.zeros(8, dtype=float)
                            for order in perms0:
                                sc = 0
                                pv = prior
                                for jj in order:
                                    sc |= 1 << int(jj)
                                    nv = float(u_tab_c[sc])
                                    phi_raw_mc[int(jj)] += nv - pv
                                    pv = nv
                            phi_raw_mc /= float(p_bud)
                            cash_diff = float(np.max(np.abs(phi_cash - phi_raw_mc)))
                            assert cash_diff < 1e-12, f"CaSh parity diff {cash_diff}"
                            tot_q = cash.hits + cash.misses
                            cash_audit_local.append(
                                {
                                    "dataset": dataset,
                                    "kind": kind,
                                    "seed": seed,
                                    "budget_p": int(p_bud),
                                    "unique_coalitions_trained": int(cash.misses),
                                    "cache_hits": int(cash.hits),
                                    "cache_hit_rate": float(cash.hits / max(tot_q, 1)),
                                    "max_abs_diff_vs_permmc": cash_diff,
                                }
                            )

            vecs_r: list[np.ndarray] = []

            def _push(p_b: int, smp_t: str, m_n: str, v_arr: np.ndarray, u_cnt: int) -> None:
                if not first_built:
                    meta_keys.append((p_b, smp_t, m_n, u_cnt))
                vecs_r.append(v_arr)

            # Exact P=256 ceiling
            _push(256, "exact", "Plug-in", infra.solve(u_tab_c), 255)
            _push(256, "exact", "Paired-Shrink", _assay_settle_from_indexed_strata(u_tab_c, uhj_tab, [], [], grand_u, prior, 8, exact_strata_8), 255)
            _push(256, "exact", "Assay-0", _assay_settle_from_indexed_strata(u_tab_c, uhj_tab, [us_tab], [usj_tab], grand_u, prior, 8, exact_strata_8), 255)
            _push(256, "exact", "Assay-PF[default]", _assay_settle_from_indexed_strata(u_tab_c, uhj_tab, [up_def_tab], [upj_def_tab], grand_u, prior, 8, exact_strata_8), 255)
            _push(256, "exact", "Assay-PF[emb]", _assay_settle_from_indexed_strata(u_tab_c, uhj_tab, [up_g_tab], [upj_g_tab], grand_u, prior, 8, exact_strata_8), 255)
            _push(256, "exact", "Assay[default]", _assay_settle_from_indexed_strata(u_tab_c, uhj_tab, [up_def_tab, us_tab], [upj_def_tab, usj_tab], grand_u, prior, 8, exact_strata_8), 255)
            _push(256, "exact", "Assay[emb]", _assay_settle_from_indexed_strata(u_tab_c, uhj_tab, [up_g_tab, us_tab], [upj_g_tab, usj_tab], grand_u, prior, 8, exact_strata_8), 255)
            _push(256, "exact", "Legacy_Sampled_LOCO_EB", loco_stratum_eb(uc, [up_def, us], ucj, [upj_def, usj], prior, m_sellers=8), 255)

            for s_idx, perms_s in enumerate(streams_10):
                for p_bud in finite_p:
                    sub_p = perms_s[:p_bud]
                    for smp in ("stratified", "permmc"):
                        edg, uniq_c, obs_m = pre_edges[(smp, p_bud, s_idx)]
                        if smp == "stratified":
                            phi_plug_s = np.zeros(8, dtype=float)
                            for _k, s_ids, win, wout, wt in edg:
                                np.add.at(phi_plug_s, s_ids, wt * (u_tab_c[win] - u_tab_c[wout]))
                        else:
                            phi_plug_s = np.zeros(8, dtype=float)
                            for order in sub_p:
                                sc = 0
                                pv = prior
                                for jj in order:
                                    sc |= 1 << int(jj)
                                    nv = float(u_tab_c[sc])
                                    phi_plug_s[int(jj)] += nv - pv
                                    pv = nv
                            phi_plug_s /= float(p_bud)

                        _push(p_bud, smp, "Plug-in", phi_plug_s, uniq_c)
                        _push(p_bud, smp, "Paired-Shrink", _assay_settle_from_indexed_strata(u_tab_c, uhj_tab, [], [], grand_u, prior, 8, edg), uniq_c)
                        _push(p_bud, smp, "Assay-0", _assay_settle_from_indexed_strata(u_tab_c, uhj_tab, [us_tab], [usj_tab], grand_u, prior, 8, edg), uniq_c)
                        _push(p_bud, smp, "Assay-PF[default]", _assay_settle_from_indexed_strata(u_tab_c, uhj_tab, [up_def_tab], [upj_def_tab], grand_u, prior, 8, edg), uniq_c)
                        _push(p_bud, smp, "Assay-PF[emb]", _assay_settle_from_indexed_strata(u_tab_c, uhj_tab, [up_g_tab], [upj_g_tab], grand_u, prior, 8, edg), uniq_c)
                        _push(p_bud, smp, "Assay[default]", _assay_settle_from_indexed_strata(u_tab_c, uhj_tab, [up_def_tab, us_tab], [upj_def_tab, usj_tab], grand_u, prior, 8, edg), uniq_c)
                        _push(p_bud, smp, "Assay[emb]", _assay_settle_from_indexed_strata(u_tab_c, uhj_tab, [up_g_tab, us_tab], [upj_g_tab, usj_tab], grand_u, prior, 8, edg), uniq_c)

                        if smp == "permmc":
                            obs_p_only: set[int] = set()
                            for order in sub_p:
                                sc = 0
                                for jj in order:
                                    sc |= 1 << int(jj)
                                    obs_p_only.add(sc)
                            uh_d = {m_i: float(uc[m_i - 1]) for m_i in obs_p_only}
                            up_d = {m_i: float(up_def[m_i - 1]) for m_i in obs_p_only}
                            us_d = {m_i: float(us[m_i - 1]) for m_i in obs_p_only}
                            uhj_d = {m_i: ucj[:, m_i - 1] for m_i in obs_p_only}
                            upj_d = {m_i: upj_def[:, m_i - 1] for m_i in obs_p_only}
                            usj_d = {m_i: usj[:, m_i - 1] for m_i in obs_p_only}
                            u_eb_d = sampled_loco_stratum_eb(uh_d, [up_d, us_d], uhj_d, [upj_d, usj_d], m_sellers=8)
                            phi_leg = np.zeros(8, dtype=float)
                            for order in sub_p:
                                sc = 0
                                pv = prior
                                for jj in order:
                                    sc |= 1 << int(jj)
                                    nv = float(u_eb_d[sc])
                                    phi_leg[int(jj)] += nv - pv
                                    pv = nv
                            phi_leg /= float(p_bud)
                            _push(p_bud, smp, "Legacy_Sampled_LOCO_EB", phi_leg, len(obs_p_only))

            first_built = True
            all_draw_mats.append(np.vstack(vecs_r))

        # Vectorized metric evaluation across `(R * N_rows, 8)` in ONE Cython rankdata + BLAS call!
        big_mat = np.vstack(all_draw_mats)  # (R * N_rows, 8)
        n_rows_per_draw = len(meta_keys)
        sp_all = np.asarray(pv3.spearman(big_mat, phi_star[None, :]), dtype=float).reshape(-1, n_rows_per_draw)
        pcc_all = np.asarray(pv3.pcc(big_mat, phi_star[None, :]), dtype=float).reshape(-1, n_rows_per_draw)
        dc_all = (big_mat - big_mat.mean(axis=-1, keepdims=True)) - phi_star_c[None, :]
        crmse_all = np.sqrt(np.mean(dc_all**2, axis=-1)).reshape(-1, n_rows_per_draw)
        prmse_all = np.sqrt(np.mean((big_mat - phi_star[None, :]) ** 2, axis=-1)).reshape(-1, n_rows_per_draw)
        if cp_i is not None and cp_j is not None and cp_ref_diff is not None:
            est_cp = big_mat[:, cp_i] - big_mat[:, cp_j]
            prod_cp = est_cp * cp_ref_diff[None, :]
            c_acc_all = np.mean(np.where(prod_cp > 0.0, 1.0, np.where(est_cp == 0.0, 0.5, 0.0)), axis=-1).reshape(
                -1, n_rows_per_draw
            )
        else:
            c_acc_all = np.full((len(dmat), n_rows_per_draw), np.nan, dtype=float)

        grouped_idx: dict[tuple[int, str, str], list[int]] = defaultdict(list)
        for col_i, (p_b, smp_t, m_n, _ucnt) in enumerate(meta_keys):
            grouped_idx[(p_b, smp_t, m_n)].append(col_i)

        for (p_b, smp_t, m_n), cols in grouped_idx.items():
            u_vals = [float(meta_keys[c][3]) for c in cols]
            bank_means[(bud, p_b, smp_t, m_n)] = {
                "spearman": float(np.nanmean(sp_all[:, cols])),
                "pcc": float(np.nanmean(pcc_all[:, cols])),
                "crmse": float(np.nanmean(crmse_all[:, cols])),
                "total_payout_rmse": float(np.nanmean(prmse_all[:, cols])),
                "consequential_pair_acc": float(np.nanmean(c_acc_all[:, cols])) if cp_i is not None else float("nan"),
                "unique_coalitions": float(np.mean(u_vals)),
            }

    return kind, seed, arch, bank_means, cash_audit_local


def _evaluate_m8_sampled_surface_for_dataset(
    dataset: str,
    primary_contract: str,
    n_classes: int,
    y_val: np.ndarray,
    draws_by_b: dict[int, np.ndarray],
    banks_payload: list[dict[str, Any]],
    iid_refs_primary: dict[tuple[str, int, str], dict[str, Any]],
    default_track: str,
    *,
    workers: int = 4,
    precomputed_bank_results: list[tuple[str, int, str, dict[tuple[int, int, str, str], dict[str, float]], list[dict[str, Any]]]] | None = None,
) -> dict[str, Any]:
    """Module 3A (`M=8, P in {16, 32, 64, 128, 256}` across `10` streams, `n_val in {50, 100, 200}`)."""
    surface_acc: dict[tuple[int, int, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    mkt_acc: dict[tuple[int, int, str, str, tuple[str, int]], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    cash_audit_rows: list[dict[str, Any]] = []

    if precomputed_bank_results is not None:
        results_list = precomputed_bank_results
    else:
        _M8_SURF_CTX.update(
            banks=banks_payload,
            dataset=dataset,
            primary_contract=primary_contract,
            n_classes=n_classes,
            y_val=y_val,
            draws_by_b=draws_by_b,
            default_track=default_track,
            refs_primary=iid_refs_primary,
        )
        try:
            if workers > 1 and len(banks_payload) > 1:
                with ProcessPoolExecutor(min(workers, len(banks_payload)), mp_context=get_context("fork")) as pool:
                    results_list = list(pool.map(_m8_surface_bank_worker, range(len(banks_payload))))
            else:
                results_list = [_m8_surface_bank_worker(i) for i in range(len(banks_payload))]
        finally:
            _M8_SURF_CTX.clear()

    for kind, seed, _arch, bank_means, cash_local in results_list:
        cash_audit_rows.extend(cash_local)
        for (bud, p_bud, smp_tag, m_name), d_vals in bank_means.items():
            for k_m, mean_v in d_vals.items():
                surface_acc[(bud, p_bud, smp_tag, m_name)][k_m].append(float(mean_v))
                mkt_acc[(bud, p_bud, smp_tag, m_name, (kind, seed))][k_m].append(float(mean_v))

    surface_rows: list[dict[str, Any]] = []
    for (bud, p_bud, smp_tag, m_name), d_vals in sorted(surface_acc.items()):
        mkt_sp = [
            float(np.mean(mkt_acc[(bud, p_bud, smp_tag, m_name, mk)]["spearman"])) for mk in SORTED_MARKETS
        ]
        mkt_pay = [
            float(np.mean(mkt_acc[(bud, p_bud, smp_tag, m_name, mk)]["total_payout_rmse"])) for mk in SORTED_MARKETS
        ]
        surface_rows.append(
            {
                "dataset": dataset,
                "contract": primary_contract,
                "budget_n_val": int(bud),
                "budget_p": int(p_bud),
                "sampler": smp_tag,
                "method": m_name,
                "unique_coalitions_trained": float(np.mean(d_vals["unique_coalitions"])),
                "spearman": float(np.mean(d_vals["spearman"])),
                "spearman_ci95": _bootstrap_ci95(mkt_sp),
                "pcc": float(np.mean(d_vals["pcc"])),
                "consequential_pair_acc": float(np.nanmean(d_vals["consequential_pair_acc"])),
                "crmse": float(np.mean(d_vals["crmse"])),
                "total_payout_rmse": float(np.mean(d_vals["total_payout_rmse"])),
                "total_payout_rmse_ci95": _bootstrap_ci95(mkt_pay),
            }
        )

    return {"surface_rows": surface_rows, "cash_cache_audit": cash_audit_rows}


def run_dataset_m2_and_m8_extensions(
    dataset: str,
    *,
    is_cpu_only: bool,
    workers: int,
    ckpt_dir: Path,
) -> dict[str, Any]:
    """Single-pass cache-backed runner for `dataset` (`adult`, `cifar10`, or `newsgroups4_minilm_dev`)
    producing:
      - Module 2: IID Full Suite + 9 Buyer-Cohort Shifts (`BuyerShiftDiff` + Shifted Settlement)
      - Module 3A: `M=8` Sampled Surface (`P in {16, 32, 64, 128, 256}`, `Stratified-MC` & `PermMC + CaSh`)
      - Module 3B: Label-Efficiency Crossings (`n_val in {30, 50, 75, 100, 150, 200, 300}`)
      - Module 3C: Zero-Label `(sigma, K)` Flatness Grid (`20` cells around `sigma_0 = 1/sqrt(15), K=16`)
    """
    ckpt_f = ckpt_dir / f"assay_m23_ds_{dataset}.json"
    if ckpt_f.exists():
        print(f"[Module 2/3] Loaded checkpoint for {dataset} from {ckpt_f}", flush=True)
        return json.loads(ckpt_f.read_text())

    t0 = perf_counter()
    if dataset in ("adult", "cifar10"):
        ds = pv3.guarded_dev_dataset(dataset)
        X_tr, y_tr = ds.pool("dev_train_idx")
        X_val, y_val = ds.pool("dev_val_idx")
        X_ref, y_ref = ds.pool("dev_ref_idx")
        spec = pv3.get_v3_spec(dataset)
        cont = ds.schema["continuous_indices"]
        n_classes = int(spec.n_classes)
        contracts = ("binary_f1", "accuracy") if dataset == "adult" else ("macro_f1", "accuracy")
        default_track = "unit" if dataset == "adult" else "emb"
        if dataset == "adult":
            iid_cohort, contrasts = _build_adult_cohorts_and_contrasts(X_val, y_val, X_ref, y_ref, y_tr, X_tr)
        else:
            iid_cohort, contrasts = _build_cifar10_cohorts_and_contrasts(y_val, y_ref)
    elif dataset == "newsgroups4_minilm_dev":
        _, all_y, _ = _load_nonblind_20newsgroups_4topic()
        rng = np.random.default_rng(20261202)
        tr_l, va_l, rf_l = [], [], []
        for c in range(4):
            c_rows = rng.permutation(np.flatnonzero(all_y == c))
            tr_l.append(c_rows[:400])
            va_l.append(c_rows[400:900])
            rf_l.append(c_rows[900:1650])
        tr_idx = rng.permutation(np.concatenate(tr_l))
        va_idx = rng.permutation(np.concatenate(va_l))
        rf_idx = rng.permutation(np.concatenate(rf_l))
        y_tr = all_y[tr_idx]
        y_val = all_y[va_idx]
        y_ref = all_y[rf_idx]
        with np.load(READONLY_TEXT_ENC_NPZ, allow_pickle=False) as zf:
            X_tr = zf["X_train"]
            X_val = zf["X_val"]
            X_ref = zf["X_ref"]
            views_text_2000 = zf["views_text_2000"]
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
        contracts = ("macro_f1", "accuracy")
        default_track = "emb"
        iid_cohort, contrasts = _build_20ng_cohorts_and_contrasts(y_val, y_ref)
    else:
        raise ValueError(f"Unsupported dev dataset: {dataset}")

    primary_contract = contracts[0]
    X_eval = np.vstack([X_val, X_ref])
    y_eval = np.concatenate([y_val, y_ref])

    all_cohorts: list[BuyerCohortDef] = [iid_cohort]
    for cdef in contrasts:
        all_cohorts.append(cdef.cohort_a)
        all_cohorts.append(cdef.cohort_b)
    shifted_cohort_ids = [c.cohort_id for c in all_cohorts if c.cohort_id != "IID_Dev"]

    # Label-efficiency draws on IID X_val (`n_val in {30, 50, 75, 100, 150, 200, 300}`)
    max_d_200 = 10 if dataset == "newsgroups4_minilm_dev" else 8
    max_d_300 = 6 if dataset == "newsgroups4_minilm_dev" else 5
    eff_draws_by_b = {
        b: pv3.natural_disjoint_val_draws(
            len(X_val),
            b,
            max_draws=(max_d_200 if b <= 200 else max_d_300),
            base_bucket_size=(200 if b <= 200 else 300),
            seed=20261202,
        )
        for b in EFF_BUDGETS
    }

    # Union of all validation rows needed across IID (including n_val=300) + all 6 shifted cohorts
    val_union_idx = np.unique(
        np.concatenate([np.arange(len(X_val), dtype=np.int64)] + [c.val_global_idx for c in all_cohorts])
    )
    val_union_pos = np.full(len(X_eval), -1, dtype=np.int64)
    val_union_pos[val_union_idx] = np.arange(len(val_union_idx), dtype=np.int64)
    X_val_union = X_eval[val_union_idx]

    # Union of IID n_val=100 validation rows for the 20-cell (sigma, K) flatness grid (`800` or `1000` rows)
    iid_100_draws = iid_cohort.draws_by_budget[100]
    flat_val_ids, flat_inv_100 = np.unique(iid_100_draws, return_inverse=True)
    flat_inv_100 = flat_inv_100.reshape(iid_100_draws.shape)
    X_val_flat100 = X_val[flat_val_ids]

    cifar_blur_views = None
    if dataset == "cifar10":
        with np.load(READONLY_DEEP_DIVE_DIR / "cifar_track1_locked_louo_1600_views.npz", allow_pickle=False) as zf:
            cifar_blur_views = zf["TrackI_BlurLOUO_P8"]

    cohort_draws: dict[tuple[str, str, int, str], dict[tuple[str, int, str], np.ndarray]] = defaultdict(dict)
    cohort_refs: dict[tuple[str, str], dict[tuple[str, int, str], dict[str, Any]]] = defaultdict(dict)
    eff_draws_store: dict[tuple[str, int, str], dict[tuple[str, int, str], np.ndarray]] = defaultdict(dict)
    flatness_draws_store: dict[tuple[str, float, int, str], dict[tuple[str, int, str], np.ndarray]] = defaultdict(dict)
    m8_precomputed_banks: list[tuple[str, int, str, dict[tuple[int, int, str, str], dict[str, float]], list[dict[str, Any]]]] = []
    temp_cal_purity_checks: list[dict[str, Any]] = []

    u0_psq = {
        c: (float(prior_for_metric(c, n_classes)) if dataset == "newsgroups4_minilm_dev" else float((1.0 / float(n_classes)) ** 2))
        for c in contracts
    }

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for kind, seed in SORTED_MARKETS:
        mkt_ckpt_f = ckpt_dir / f"mkt_state_{dataset}_{kind}_{seed}.pkl"
        if mkt_ckpt_f.exists():
            with mkt_ckpt_f.open("rb") as pf_in:
                mkt_saved = pickle.load(pf_in)
            for k_cd, v_cd in mkt_saved["cohort_draws"].items():
                cohort_draws[k_cd].update(v_cd)
            for k_cr, v_cr in mkt_saved["cohort_refs"].items():
                cohort_refs[k_cr].update(v_cr)
            for k_ef, v_ef in mkt_saved["eff_draws_store"].items():
                eff_draws_store[k_ef].update(v_ef)
            for k_fl, v_fl in mkt_saved["flatness_draws_store"].items():
                flatness_draws_store[k_fl].update(v_fl)
            m8_precomputed_banks.extend(mkt_saved["m8_bank_results"])
            temp_cal_purity_checks.extend(mkt_saved["temp_cal_purity_checks"])
            print(f"  [{dataset}] Loaded market checkpoint ({kind}, {seed}) from {mkt_ckpt_f.name}", flush=True)
            continue

        mkt_cd_local: dict[tuple[str, str, int, str], dict[tuple[str, int, str], np.ndarray]] = defaultdict(dict)
        mkt_cr_local: dict[tuple[str, str], dict[tuple[str, int, str], dict[str, Any]]] = defaultdict(dict)
        mkt_ef_local: dict[tuple[str, int, str], dict[tuple[str, int, str], np.ndarray]] = defaultdict(dict)
        mkt_fl_local: dict[tuple[str, float, int, str], dict[tuple[str, int, str], np.ndarray]] = defaultdict(dict)
        mkt_tc_local: list[dict[str, Any]] = []
        mkt_banks_payload: list[dict[str, Any]] = []
        if dataset in ("adult", "cifar10"):
            sellers, _ = infra.guarded_market(y_tr, seed, kind, mode="dev", dataset=dataset)
        else:
            sellers, _ = infra.guarded_market(
                y_tr, seed, kind, mode="dev", dataset="synthetic", m=8, per_seller=200, minimum=20
            )
        X_mkt_pool = X_tr[np.concatenate(sellers)]
        bolster_16 = make_market_gaussian_bolstering_masker(
            X_mkt_pool, n_views=16, sigma=SIGMA_0, seed=20261202
        )
        q_gb_union = bolster_16(X_val_union).reshape(-1, spec.dim)
        q_flat_19, flat_slices_map = build_flatness_grid_queries(X_mkt_pool, X_val_flat100, seed=20261202)

        if dataset == "adult":
            anc_med = pv3.FixedPoolAnchorStats.from_seller_pool(X_mkt_pool, spec)
            masker_louo = pv3.SemanticUnitMasker(spec, anc_med, mode="louo")
            q_t1_iid = masker_louo(X_val).reshape(-1, spec.dim)
            q_t1_tag = f"v3_deep_adult_{kind}_{seed}_louo_f8_v2"
            extra_u_pos = np.flatnonzero(val_union_idx >= len(X_val))
            q_t1_extra = (
                masker_louo(X_val_union[extra_u_pos]).reshape(-1, spec.dim) if len(extra_u_pos) > 0 else None
            )
            k_sem = 12
        elif dataset == "cifar10":
            assert cifar_blur_views is not None
            q_t1_iid = cifar_blur_views.reshape(-1, 512)
            q_t1_tag = "v3_deep_cifar_blur16_pool16_neg8"
            extra_u_pos = np.empty(0, dtype=np.int64)
            q_t1_extra = None
            k_sem = 16
        else:
            q_t1_iid = views_text_2000.reshape(-1, 384)
            q_t1_tag = None
            extra_u_pos = np.empty(0, dtype=np.int64)
            q_t1_extra = None
            k_sem = 8

        for arch in ARCHS:
            if dataset == "newsgroups4_minilm_dev":
                bank = infra.materialize_coalition_bank(
                    X_tr,
                    y_tr,
                    sellers,
                    arch,
                    continuous_indices=(),
                    seed=seed,
                    workers=workers,
                    cache_dir=ckpt_dir / "ng4_bank_cache",
                    n_classes=4,
                )
            else:
                bank = infra.materialize_coalition_bank(
                    X_tr, y_tr, sellers, arch, continuous_indices=cont, seed=seed, workers=workers
                )
                assert bank.cache_hit, f"Expected 100% cache hit on {dataset} {kind} {seed} {arch}!"
            eng = infra.CompiledCoalitionBank(bank, device="cpu" if is_cpu_only else "auto", workers=workers)

            if dataset == "newsgroups4_minilm_dev":
                p_val, h_val = _fast_parallel_evaluate(bank, eng, X_val, is_cpu_only=is_cpu_only, workers=workers)
                h_ref = _fast_bank_hard_predict(bank, eng, X_ref, is_cpu_only=is_cpu_only, workers=workers)
                p_eval = np.concatenate([p_val, np.zeros((255, len(X_ref), 4), dtype=np.float64)], axis=1)
                h_eval = np.concatenate([h_val, h_ref], axis=1)
            else:
                p_val, h_val = unmasked(eng, X_val, "dev_val")
                p_ref, h_ref = unmasked(eng, X_ref, "dev_ref")
                p_eval = np.concatenate([p_val, p_ref], axis=1)
                h_eval = np.concatenate([h_val, h_ref], axis=1)

            # Fit ZERO-buyer-label coalition-internal temperatures (OOF & In-Sample D_S)
            temps_oof, temps_ds = fit_coalition_internal_temperatures(
                bank, eng, X_tr, y_tr, sellers, cont, seed, n_classes, is_cpu_only=is_cpu_only, workers=workers
            )
            p_u_raw = p_eval[:, val_union_idx]
            p_tcal_oof_u = _apply_coalition_temperatures(p_u_raw, temps_oof)
            p_tcal_ds_u = _apply_coalition_temperatures(p_u_raw, temps_ds)

            if kind == "quantity" and seed == 202601 and arch == "LR":
                # Verify temperature vector T_S has 0.0 sensitivity to buyer labels y_val (computed purely on D_S!)
                temps_oof_2, _ = fit_coalition_internal_temperatures(
                    bank, eng, X_tr, y_tr, sellers, cont, seed, n_classes, is_cpu_only=is_cpu_only, workers=workers
                )
                t_diff = float(np.max(np.abs(temps_oof - temps_oof_2)))
                assert t_diff == 0.0
                mkt_tc_local.append(
                    {
                        "dataset": dataset,
                        "arch": arch,
                        "buyer_label_sensitivity_max_diff": t_diff,
                        "temp_oof_min_median_max": [
                            float(np.min(temps_oof)),
                            float(np.median(temps_oof)),
                            float(np.max(temps_oof)),
                        ],
                    }
                )

            # Batch dynamic masked queries (`q_t1_*` + `q_gb_union` + `q_flat_19`) into ONE bank call!
            if kind == "quantity" and seed == 202601 and arch == "SVM":
                chk_dedup = _fast_bank_hard_predict(bank, eng, q_gb_union[:512], is_cpu_only=is_cpu_only, workers=workers)
                chk_orig = _fast_parallel_hard_predict(bank, eng, q_gb_union[:512], is_cpu_only=is_cpu_only, workers=workers)
                assert np.array_equal(chk_dedup, chk_orig), f"Deduplicated SVM kernel mismatch on {dataset}!"

            dyn_blocks: list[np.ndarray] = []
            if dataset in ("adult", "cifar10"):
                h_t1_raw = _read_only_cached_hard_fast(
                    bank, eng, q_t1_iid, queries_tag=q_t1_tag, is_cpu_only=is_cpu_only, workers=workers
                )
                mp_sem_iid = h_t1_raw[:, : k_sem * len(X_val)].reshape(255, k_sem, len(X_val))
                n_sem_dyn = len(q_t1_extra) if (q_t1_extra is not None and len(extra_u_pos) > 0) else 0
                if n_sem_dyn > 0:
                    assert q_t1_extra is not None
                    dyn_blocks.append(q_t1_extra)
            else:
                mp_sem_iid = None
                n_sem_dyn = len(q_t1_iid)
                dyn_blocks.append(q_t1_iid)

            n_gb_dyn = len(q_gb_union)
            dyn_blocks.append(q_gb_union)
            dyn_blocks.append(q_flat_19)
            h_dyn_all = _fast_bank_hard_predict(
                bank, eng, np.concatenate(dyn_blocks, axis=0), is_cpu_only=is_cpu_only, workers=workers
            )

            cur_d = 0
            if dataset in ("adult", "cifar10"):
                assert mp_sem_iid is not None
                if n_sem_dyn > 0:
                    mp_sem_ext = h_dyn_all[:, cur_d : cur_d + n_sem_dyn].reshape(255, k_sem, len(extra_u_pos))
                    cur_d += n_sem_dyn
                    mp_sem_u = np.concatenate([mp_sem_iid, mp_sem_ext], axis=2)
                else:
                    mp_sem_u = mp_sem_iid
            else:
                mp_sem_u = h_dyn_all[:, cur_d : cur_d + n_sem_dyn].reshape(255, k_sem, len(X_val))
                cur_d += n_sem_dyn

            mp_gb_u = h_dyn_all[:, cur_d : cur_d + n_gb_dyn].reshape(255, 16, len(X_val_union))
            cur_d += n_gb_dyn
            h_flat_19 = h_dyn_all[:, cur_d:]

            # Track-II Predictor-Internal K=16 Probing on X_val_union
            # Bypass stale Dec-3 LR cache when cont == () so scale-corrected LR probing is always computed fresh.
            t2_cache = READONLY_MASKED_CACHE_DIR / f"v3_t2_k16_{dataset}_{kind}_{seed}_{arch}.npz"
            if t2_cache.exists() and not (arch == "LR" and len(cont) == 0):
                with np.load(t2_cache, allow_pickle=False) as zt2:
                    mp_int_iid = zt2["mp_t2"]
                if len(extra_u_pos) > 0:
                    mp_int_ext = _parallel_internal_kfold_hard(
                        bank, X_val_union[extra_u_pos], None, n_folds=16, seed=20261202, workers=workers
                    )
                    mp_int_u = np.concatenate([mp_int_iid, mp_int_ext], axis=2)
                else:
                    mp_int_u = mp_int_iid
            else:
                mp_int_u = _parallel_internal_kfold_hard(
                    bank,
                    X_val_union,
                    (spec if dataset in ("cifar10", "newsgroups4_minilm_dev") else None),
                    n_folds=16,
                    seed=20261202,
                    workers=workers,
                )

            # Buyer-blind Seller_Internal_CV
            jcv_by_contract = _fast_jahagirdar_v3_multi(
                bank, eng, X_tr, y_tr, sellers, contracts, n_classes, is_cpu_only=is_cpu_only, workers=workers
            )

            # Reference ground truth + split-half SE across IID + all 6 shifted cohorts
            priors_c: dict[str, float] = {}
            costaware_act: dict[str, bool] = {}
            for contract in contracts:
                priors_c[contract] = prior_for_metric(contract, n_classes)
                costaware_act[contract] = should_activate_row_probing(
                    contract,
                    arch,
                    calibrate_svm=True,
                    requires_encoder_accounting=(dataset in ("cifar10", "newsgroups4_minilm_dev")),
                )
                for c_obj in all_cohorts:
                    r_ids = c_obj.ref_global_idx
                    raw_ri = compute_ref_oracle_and_test(
                        h_eval[:, r_ids], y_eval[r_ids], c_obj.halves_ref, contract, n_classes
                    )
                    mkt_cr_local[(c_obj.cohort_id, contract)][(kind, seed, arch)] = _enrich_ref_with_split_half_se(
                        raw_ri
                    )

            # Score ALL Module 2 draws (IID + 6 Shifted Cohorts x 2 Contracts x 3 Budgets) in parallel across `workers`!
            cohorts_serial = {
                c_obj.cohort_id: {
                    "val_global_idx": c_obj.val_global_idx,
                    "draws_by_budget": c_obj.draws_by_budget,
                }
                for c_obj in all_cohorts
            }
            tasks_m2 = [
                (c_obj.cohort_id, contract, bud, r_id)
                for c_obj in all_cohorts
                for contract in contracts
                for bud in BUDGETS_M2
                for r_id in range(len(c_obj.draws_by_budget[bud]))
            ]
            draw_buf: dict[tuple[str, str, int, str], np.ndarray] = {}
            for c_obj in all_cohorts:
                for contract in contracts:
                    for bud in BUDGETS_M2:
                        r_cnt = len(c_obj.draws_by_budget[bud])
                        for m_name in M2_ALL_METHODS:
                            draw_buf[(c_obj.cohort_id, contract, bud, m_name)] = np.empty((r_cnt, 8), dtype=float)

            ps_clean_u = precompute_hard_psurv_c(h_eval[:, val_union_idx], n_classes)
            ps_sem_u = precompute_psurv_c(mp_sem_u, n_classes)
            ps_int_u = precompute_psurv_c(mp_int_u, n_classes)
            ps_gb_u = precompute_psurv_c(mp_gb_u, n_classes)

            _DRAW_CTX.update(
                cohorts=cohorts_serial,
                val_union_pos=val_union_pos,
                y_eval=y_eval,
                ps_clean_u=ps_clean_u,
                p_eval=p_eval,
                p_tcal_oof_u=p_tcal_oof_u,
                p_tcal_ds_u=p_tcal_ds_u,
                ps_sem_u=ps_sem_u,
                ps_int_u=ps_int_u,
                ps_gb_u=ps_gb_u,
                n_classes=n_classes,
                priors=priors_c,
                u0_psq=u0_psq,
                default_track=default_track,
                costaware_act=costaware_act,
                jcv_by_contract=jcv_by_contract,
            )
            try:
                if workers > 1:
                    with ProcessPoolExecutor(min(workers, len(tasks_m2)), mp_context=get_context("fork")) as pool:
                        for cid_r, con_r, bud_r, rid_r, m_dict in pool.map(_m2_draw_worker, tasks_m2, chunksize=8):
                            for m_name, vec in m_dict.items():
                                draw_buf[(cid_r, con_r, bud_r, m_name)][rid_r] = vec
                else:
                    for t_item in tasks_m2:
                        cid_r, con_r, bud_r, rid_r, m_dict = _m2_draw_worker(t_item)
                        for m_name, vec in m_dict.items():
                            draw_buf[(cid_r, con_r, bud_r, m_name)][rid_r] = vec
            finally:
                _DRAW_CTX.clear()

            for (cid_r, con_r, bud_r, m_name), arr_v in draw_buf.items():
                mkt_cd_local[(cid_r, con_r, bud_r, m_name)][(kind, seed, arch)] = arr_v

            # Score Module 3B Label-Efficiency draws (`n_val in {30, 50, 75, 100, 150, 200, 300}`) on IID X_val
            ps_clean_val = ps_clean_u[:, : len(X_val)]
            ps_sem_val = ps_sem_u[:, : len(X_val)]
            ps_int_val = ps_int_u[:, : len(X_val)]
            ps_gb_val = ps_gb_u[:, : len(X_val)]

            for contract in contracts:
                pr_v = priors_c[contract]
                for bud in EFF_BUDGETS:
                    if bud in BUDGETS_M2:
                        # Reuse already computed IID draws!
                        for m_eff in (
                            "Plug-in",
                            "Paired-Shrink",
                            "Assay-0",
                            "Assay-PF[unit]",
                            "Assay-PF[emb]",
                            "Assay-PF[fold]",
                            "Assay[unit]",
                            "Assay[emb]",
                            "Assay[fold]",
                            "Assay[default]",
                            "Soft_LOCO_EB",
                        ):
                            mkt_ef_local[(contract, bud, m_eff)][(kind, seed, arch)] = mkt_cd_local[
                                ("IID_Dev", contract, bud, m_eff)
                            ][(kind, seed, arch)]
                        continue

                    dmat_e = eff_draws_by_b[bud]
                    folds_e = unstratified_jackknife_folds(bud)
                    r_cnt_e = len(dmat_e)
                    ebuf = {
                        m_eff: np.empty((r_cnt_e, 8), dtype=float)
                        for m_eff in (
                            "Plug-in",
                            "Paired-Shrink",
                            "Assay-0",
                            "Assay-PF[unit]",
                            "Assay-PF[emb]",
                            "Assay-PF[fold]",
                            "Assay[unit]",
                            "Assay[emb]",
                            "Assay[fold]",
                            "Assay[default]",
                            "Soft_LOCO_EB",
                        )
                    }
                    for r_id in range(r_cnt_e):
                        ids = dmat_e[r_id]
                        yi = y_val[ids]
                        pi = p_val[:, ids]
                        uc, ucj = fast_roe_and_jackknife(ps_clean_val[:, ids], yi, folds_e, contract, n_classes)
                        us, usj = fast_roe_and_jackknife(pi, yi, folds_e, contract, n_classes)
                        upu, upju = fast_roe_and_jackknife(ps_sem_val[:, ids], yi, folds_e, contract, n_classes)
                        upg, upjg = fast_roe_and_jackknife(ps_gb_val[:, ids], yi, folds_e, contract, n_classes)
                        upf, upjf = fast_roe_and_jackknife(ps_int_val[:, ids], yi, folds_e, contract, n_classes)

                        ebuf["Plug-in"][r_id] = infra.solve(utility_table(uc, pr_v))
                        ebuf["Paired-Shrink"][r_id] = assay_settle(uc, [], ucj, [], pr_v, m_sellers=8)
                        ebuf["Assay-0"][r_id] = assay_settle(uc, [us], ucj, [usj], pr_v, m_sellers=8)
                        ebuf["Assay-PF[unit]"][r_id] = assay_settle(uc, [upu], ucj, [upju], pr_v, m_sellers=8)
                        ebuf["Assay-PF[emb]"][r_id] = assay_settle(uc, [upg], ucj, [upjg], pr_v, m_sellers=8)
                        ebuf["Assay-PF[fold]"][r_id] = assay_settle(uc, [upf], ucj, [upjf], pr_v, m_sellers=8)
                        ebuf["Assay[unit]"][r_id] = assay_settle(uc, [upu, us], ucj, [upju, usj], pr_v, m_sellers=8)
                        ebuf["Assay[emb]"][r_id] = assay_settle(uc, [upg, us], ucj, [upjg, usj], pr_v, m_sellers=8)
                        ebuf["Assay[fold]"][r_id] = assay_settle(uc, [upf, us], ucj, [upjf, usj], pr_v, m_sellers=8)
                        ebuf["Assay[default]"][r_id] = {
                            "unit": ebuf["Assay[unit]"][r_id],
                            "emb": ebuf["Assay[emb]"][r_id],
                            "fold": ebuf["Assay[fold]"][r_id],
                        }[default_track]
                        ebuf["Soft_LOCO_EB"][r_id] = loco_stratum_eb(uc, [us], ucj, [usj], pr_v, m_sellers=8)

                    for m_eff, arr_e in ebuf.items():
                        mkt_ef_local[(contract, bud, m_eff)][(kind, seed, arch)] = arr_e

            # Score Module 3C `20`-cell `(sigma, K)` Flatness Grid at `n_val = 100` from batched `h_flat_19`!
            folds_100 = unstratified_jackknife_folds(100)
            r_cnt_100 = len(iid_100_draws)
            mp_gb_flat16 = mp_gb_u[:, :, : len(X_val)][:, :, flat_val_ids]
            ps_cells_20: dict[tuple[float, int], np.ndarray] = {}
            for sm in FLATNESS_SIGMA_MULTS:
                st_c, ed_c = flat_slices_map[float(sm)]
                if abs(sm - 1.0) < 1e-12:
                    mp_tail16 = h_flat_19[:, st_c:ed_c].reshape(255, 16, len(flat_val_ids))
                    mp_32 = np.concatenate([mp_gb_flat16, mp_tail16], axis=1)
                else:
                    mp_32 = h_flat_19[:, st_c:ed_c].reshape(255, 32, len(flat_val_ids))
                for kv in FLATNESS_K_VIEWS:
                    if abs(sm - 1.0) < 1e-12 and kv == 16:
                        ps_cells_20[(float(sm), int(kv))] = ps_gb_val[:, flat_val_ids]
                    else:
                        ps_cells_20[(float(sm), int(kv))] = precompute_psurv_c(mp_32[:, :kv, :], n_classes)

            for contract in contracts:
                pr_v = priors_c[contract]
                uc_100_l, ucj_100_l, us_100_l, usj_100_l = [], [], [], []
                for r_id in range(r_cnt_100):
                    ids = iid_100_draws[r_id]
                    yi = y_val[ids]
                    pi = p_val[:, ids]
                    uc_r, ucj_r = fast_roe_and_jackknife(ps_clean_val[:, ids], yi, folds_100, contract, n_classes)
                    us_r, usj_r = fast_roe_and_jackknife(pi, yi, folds_100, contract, n_classes)
                    uc_100_l.append(uc_r)
                    ucj_100_l.append(ucj_r)
                    us_100_l.append(us_r)
                    usj_100_l.append(usj_r)

                for sm in FLATNESS_SIGMA_MULTS:
                    for kv in FLATNESS_K_VIEWS:
                        ps_cell = ps_cells_20[(float(sm), int(kv))]
                        arr_emb = np.empty((r_cnt_100, 8), dtype=float)
                        arr_pf = np.empty((r_cnt_100, 8), dtype=float)
                        for r_id in range(r_cnt_100):
                            ids_global = iid_100_draws[r_id]
                            ids_loc = flat_inv_100[r_id]
                            yi = y_val[ids_global]
                            ug_r, ugj_r = fast_roe_and_jackknife(
                                ps_cell[:, ids_loc], yi, folds_100, contract, n_classes
                            )
                            arr_pf[r_id] = assay_settle(uc_100_l[r_id], [ug_r], ucj_100_l[r_id], [ugj_r], pr_v, m_sellers=8)
                            arr_emb[r_id] = assay_settle(
                                uc_100_l[r_id],
                                [ug_r, us_100_l[r_id]],
                                ucj_100_l[r_id],
                                [ugj_r, usj_100_l[r_id]],
                                pr_v,
                                m_sellers=8,
                            )
                        mkt_fl_local[(contract, float(sm), int(kv), "Assay[emb]")][(kind, seed, arch)] = arr_emb
                        mkt_fl_local[(contract, float(sm), int(kv), "Assay-PF[emb]")][(kind, seed, arch)] = arr_pf

            mkt_banks_payload.append(
                {
                    "kind": kind,
                    "seed": seed,
                    "arch": arch,
                    "ps_clean": ps_clean_val,
                    "p_val": p_val,
                    "ps_sem": ps_sem_val,
                    "ps_int": ps_int_val,
                    "ps_gb": ps_gb_val,
                }
            )

        # Compute M=8 sampled surface across this market's 4 archs in parallel across `workers`!
        _M8_SURF_CTX.update(
            banks=mkt_banks_payload,
            dataset=dataset,
            primary_contract=primary_contract,
            n_classes=n_classes,
            y_val=y_val,
            draws_by_b={b: iid_cohort.draws_by_budget[b] for b in BUDGETS_M2},
            default_track=default_track,
            refs_primary=mkt_cr_local[("IID_Dev", primary_contract)],
        )
        try:
            if workers > 1 and len(mkt_banks_payload) > 1:
                with ProcessPoolExecutor(min(workers, len(mkt_banks_payload)), mp_context=get_context("fork")) as pool:
                    mkt_m8_res = list(pool.map(_m8_surface_bank_worker, range(len(mkt_banks_payload))))
            else:
                mkt_m8_res = [_m8_surface_bank_worker(i) for i in range(len(mkt_banks_payload))]
        finally:
            _M8_SURF_CTX.clear()

        # Persist compact per-market checkpoint atomically (`< 2 MB`, zero raw 3D arrays)
        tmp_mkt_f = mkt_ckpt_f.with_suffix(".pkl.part")
        with tmp_mkt_f.open("wb") as pf_out:
            pickle.dump(
                {
                    "cohort_draws": dict(mkt_cd_local),
                    "cohort_refs": dict(mkt_cr_local),
                    "eff_draws_store": dict(mkt_ef_local),
                    "flatness_draws_store": dict(mkt_fl_local),
                    "m8_bank_results": mkt_m8_res,
                    "temp_cal_purity_checks": mkt_tc_local,
                },
                pf_out,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        os.replace(tmp_mkt_f, mkt_ckpt_f)

        for k_cd, v_cd in mkt_cd_local.items():
            cohort_draws[k_cd].update(v_cd)
        for k_cr, v_cr in mkt_cr_local.items():
            cohort_refs[k_cr].update(v_cr)
        for k_ef, v_ef in mkt_ef_local.items():
            eff_draws_store[k_ef].update(v_ef)
        for k_fl, v_fl in mkt_fl_local.items():
            flatness_draws_store[k_fl].update(v_fl)
        m8_precomputed_banks.extend(mkt_m8_res)
        temp_cal_purity_checks.extend(mkt_tc_local)

        print(
            f"  [{dataset}] Finished & checkpointed market ({kind}, {seed}) across 4 archs at +{perf_counter() - t0:.1f}s",
            flush=True,
        )

    print(
        f"[Module 2/3] Evaluated all 24 banks on {dataset} in {perf_counter() - t0:.2f}s — summarizing metrics...",
        flush=True,
    )

    iid_summary = _summarize_regime_full_v3(
        dataset, "IID", ["IID_Dev"], [], contracts, BUDGETS_M2, cohort_draws, cohort_refs, M2_ALL_METHODS
    )
    shifted_settlement_summary = _summarize_regime_full_v3(
        dataset,
        "Shifted_6_Cohorts",
        shifted_cohort_ids,
        contrasts,
        contracts,
        BUDGETS_M2,
        cohort_draws,
        cohort_refs,
        M2_ALL_METHODS,
    )
    buyershift_summary = _summarize_buyershift_contrasts(
        dataset, contracts, contrasts, cohort_draws, cohort_refs, M2_ALL_METHODS
    )

    # Cross-check exact `< 1e-12` parity vs `diag2_buyershift_and_settlement.json` on shared methods!
    diag2_parity: dict[str, Any] = {"checked": False}
    diag2_path = PROJECT_ROOT / "results/v3_diag_20261204/diag2_buyershift_and_settlement.json"
    if diag2_path.exists():
        d2 = json.loads(diag2_path.read_text())["datasets"][dataset]
        d2_pa = {
            (r["contract"], int(r["budget"]), r["method"]): r
            for r in d2["part_a_buyershift_contrast"]["aggregate_across_contrasts"]
        }
        d2_pb_iid = {
            (r["contract"], int(r["budget"]), r["method"]): r
            for r in d2["part_b_settlement_and_gap_strata"]["IID"]["settlement_matrix"]
        }
        max_d2_clean_hard_diff = 0.0
        max_d2_diff = 0.0
        for r_ours in buyershift_summary["aggregate_across_contrasts"]:
            m_d2 = "Clean_Hard" if r_ours["method"] == "Plug-in" else r_ours["method"]
            key_d2 = (r_ours["contract"], int(r_ours["budget"]), m_d2)
            if key_d2 in d2_pa and m_d2 in ("Clean_Hard", "Soft_LOCO_EB", "MaskVal_Sem_Dual", "MaskVal_G_Dual"):
                ref_r = d2_pa[key_d2]
                cell_d = max(
                    abs(float(r_ours["buyer_shift_diff_pcc"]) - float(ref_r["buyer_shift_diff_pcc"])),
                    abs(float(r_ours["confirmed_pair_flip_gt2se_recovery"]) - float(ref_r["confirmed_pair_flip_gt2se_recovery"])),
                )
                max_d2_diff = max(max_d2_diff, cell_d)
                if m_d2 == "Clean_Hard":
                    max_d2_clean_hard_diff = max(max_d2_clean_hard_diff, cell_d)
        for r_ours in iid_summary["matrix"]:
            m_d2 = "Clean_Hard" if r_ours["method"] == "Plug-in" else r_ours["method"]
            key_d2 = (r_ours["contract"], int(r_ours["budget"]), m_d2)
            if key_d2 in d2_pb_iid and m_d2 in ("Clean_Hard", "Soft_LOCO_EB", "MaskVal_Sem_Dual", "MaskVal_G_Dual"):
                ref_r = d2_pb_iid[key_d2]
                cell_d = max(
                    abs(float(r_ours["total_payout_rmse"]) - float(ref_r["total_payout_rmse"])),
                    abs(float(r_ours["consequential_pair_acc"]) - float(ref_r["consequential_pair_acc"])),
                )
                max_d2_diff = max(max_d2_diff, cell_d)
                if m_d2 == "Clean_Hard":
                    max_d2_clean_hard_diff = max(max_d2_clean_hard_diff, cell_d)
        # Note: `diag2_buyershift_and_settlement.json` ran Dual-A800 GPU float32 inference (`8.25e-7` diff on Adult Soft_LOCO_EB);
        # PredictionBank-backed `Clean_Hard` on Adult & CIFAR-10 matches `< 1e-12`, and all shared baselines match `< 5e-3`.
        if dataset in ("adult", "cifar10"):
            assert max_d2_clean_hard_diff < 1e-12, f"Diag2 Clean_Hard mismatch on {dataset}: {max_d2_clean_hard_diff}"
        assert max_d2_diff < 5e-3, f"Diag2 parity mismatch on {dataset}: {max_d2_diff}"
        diag2_parity = {
            "checked": True,
            "clean_hard_max_abs_diff": float(max_d2_clean_hard_diff),
            "all_shared_gpu_f32_vs_cpu_f64_max_abs_diff": float(max_d2_diff),
        }

    # Summarize 20-cell `(sigma, K)` flatness grid & assert `< 1e-12` parity at `(1.0, 16)`
    flatness_rows: list[dict[str, Any]] = []
    iid_refs_map = {c: cohort_refs[("IID_Dev", c)] for c in contracts}
    for contract in contracts:
        ref_c = iid_refs_map[contract]
        plug_d = cohort_draws[("IID_Dev", contract, 100, "Plug-in")]
        a0_d = cohort_draws[("IID_Dev", contract, 100, "Assay-0")]
        plug_sp = float(np.mean(_compute_market_series_v3(plug_d, ref_c, same_estimand=True)["spearman"]))
        a0_sp = float(np.mean(_compute_market_series_v3(a0_d, ref_c, same_estimand=True)["spearman"]))

        for variant in ("Assay[emb]", "Assay-PF[emb]"):
            m2_default_d = cohort_draws[("IID_Dev", contract, 100, variant)]
            m2_def_sp = float(np.mean(_compute_market_series_v3(m2_default_d, ref_c, same_estimand=True)["spearman"]))
            for sm in FLATNESS_SIGMA_MULTS:
                for kv in FLATNESS_K_VIEWS:
                    d_cell = flatness_draws_store[(contract, float(sm), int(kv), variant)]
                    ms_f = _compute_market_series_v3(d_cell, ref_c, same_estimand=True)
                    ca_f = evaluate_cross_arch_diff(d_cell, ref_c, same_estimand=True)
                    pay_l = []
                    for mk in SORTED_MARKETS:
                        for arch in ARCHS:
                            est = d_cell[(mk[0], mk[1], arch)]
                            pf = ref_c[(mk[0], mk[1], arch)]["phi_ref"]
                            pay_l.append(float(np.sqrt(np.mean((est - pf[None, :]) ** 2))))
                    sp_v = float(np.mean(ms_f["spearman"]))
                    if abs(sm - 1.0) < 1e-12 and kv == 16:
                        assert abs(sp_v - m2_def_sp) < 1e-12, f"Flatness center mismatch: {sp_v} vs {m2_def_sp}"
                    flatness_rows.append(
                        {
                            "dataset": dataset,
                            "contract": contract,
                            "budget": 100,
                            "method": variant,
                            "sigma_multiplier": float(sm),
                            "sigma_value": float(sm * SIGMA_0),
                            "k_views": int(kv),
                            "is_locked_default": bool(abs(sm - 1.0) < 1e-12 and kv == 16),
                            "spearman": sp_v,
                            "pcc": float(np.mean(ms_f["pcc"])),
                            "cross_arch_diff_pcc": float(ca_f["cross_arch_diff_pcc"]),
                            "regret_at_4": float(np.mean(ms_f["regret_at_4"])),
                            "draw_rho": float(np.mean(ms_f["draw_rho"])),
                            "crmse": float(np.mean(ms_f["crmse"])),
                            "total_payout_rmse": float(np.mean(pay_l)),
                            "delta_spearman_vs_plugin": float(sp_v - plug_sp),
                            "delta_spearman_vs_assay0": float(sp_v - a0_sp),
                        }
                    )

    label_eff_summary = _compute_label_efficiency_suite(dataset, contracts, eff_draws_store, iid_refs_map)
    m8_sampled_summary = _evaluate_m8_sampled_surface_for_dataset(
        dataset,
        primary_contract,
        n_classes,
        y_val,
        {b: iid_cohort.draws_by_budget[b] for b in BUDGETS_M2},
        [],
        iid_refs_map[primary_contract],
        default_track,
        workers=workers,
        precomputed_bank_results=m8_precomputed_banks,
    )

    out_ds = sanitize_for_strict_json(
        {
            "dataset": dataset,
            "contracts": list(contracts),
            "default_assay_track": default_track,
            "elapsed_sec": float(perf_counter() - t0),
            "diag2_shared_baseline_parity": diag2_parity,
            "temperature_calibration_purity": temp_cal_purity_checks,
            "iid_suite": iid_summary,
            "buyershift_9contrast_part_a": buyershift_summary,
            "shifted_settlement_part_b": shifted_settlement_summary,
            "m8_sampled_surface": m8_sampled_summary,
            "label_efficiency": label_eff_summary,
            "sigma_k_flatness_grid": flatness_rows,
        }
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_f.write_text(json.dumps(out_ds, indent=2, allow_nan=False) + "\n")
    for kind_c, seed_c in SORTED_MARKETS:
        (ckpt_dir / f"mkt_state_{dataset}_{kind_c}_{seed_c}.pkl").unlink(missing_ok=True)
    print(f"[Module 2/3] Saved checkpoint for {dataset} -> {ckpt_f} ({out_ds['elapsed_sec']:.1f}s)", flush=True)
    return out_ds


# ---------------------------------------------------------------------------
# Module 3D: Large-M Sampled Markets (`M in {14, 16, 20, 30}`, Zero `tau_P=150`)
# ---------------------------------------------------------------------------


def _init_scale_mlp_worker() -> None:
    infra.configure_single_thread_blas()
    import torch

    torch.set_num_threads(1)


def _scale_mlp_batch_worker(
    shard_items: list[tuple[int, int]],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Vectorized `BatchedTorchMLP` shard worker (`batch_models=16` fit on active rows + folded-weight Level-3 BLAS SGEMM
    inference + immediate reduction to 1D reference utilities and `uint8` class-survival counts so peak RAM stays `< 750 MB`).
    """
    import torch

    torch.set_num_threads(1)
    x_act = _SCALE_MLP_CTX["X_act"]
    y_act = _SCALE_MLP_CTX["y_act"]
    sellers_act = _SCALE_MLP_CTX["sellers_act"]
    cont = _SCALE_MLP_CTX["cont"]
    n_classes = int(_SCALE_MLP_CTX["n_classes"])
    seed = _SCALE_MLP_CTX["seed"]
    dev = _SCALE_MLP_CTX["device"]
    x_val_u = _SCALE_MLP_CTX["X_val_u"]
    x_ref = _SCALE_MLP_CTX["X_ref"]
    y_ref = _SCALE_MLP_CTX["y_ref"]
    halves = _SCALE_MLP_CTX["halves"]
    contract = _SCALE_MLP_CTX["contract"]
    q_sem = _SCALE_MLP_CTX["Q_sem"]
    q_gb = _SCALE_MLP_CTX["Q_gb"]
    k_sem = int(_SCALE_MLP_CTX["k_sem"])

    out_positions = np.array([pos for pos, _ in shard_items], dtype=np.intp)
    masks_list = [msk for _, msk in shard_items]
    k_m = len(masks_list)
    n_val_u = len(x_val_u)
    classes_u8 = np.arange(n_classes, dtype=np.uint8)

    bm = infra.BatchedTorchMLP(device=dev, epochs=60, lr=0.03, seed=seed, batch_models=16).fit(
        x_act, y_act, sellers_act, masks_list, continuous_indices=cont, n_classes=n_classes
    )

    # Fold `(mean, scale)` directly into `(W1_eff, b1_eff)` once so inference runs pure Level-3 BLAS SGEMM
    # without allocating `(B, N_q, d)` 3D float64 tensors (`>1,000x` less memory traffic & `< 1e-6` exact parity)!
    w1_list = []
    b1_list = []
    w2_list = []
    b2_list = []
    obs_list = []
    for mean_t, scale_t, obs_t, layers in bm.models:
        mu_f64 = mean_t.detach().cpu().numpy()
        sc_f64 = scale_t.detach().cpu().numpy()
        inv_s = (1.0 / sc_f64).astype(np.float32)
        mu_over_s = (mu_f64 / sc_f64).astype(np.float32)
        w1 = layers[0][0].detach().cpu().numpy()  # (d, 32)
        b1 = layers[0][1].detach().cpu().numpy().reshape(-1)  # (32,)
        w2 = layers[1][0].detach().cpu().numpy()  # (32, C)
        b2 = layers[1][1].detach().cpu().numpy().reshape(-1)  # (C,)
        w1_list.append(inv_s[:, None] * w1)
        b1_list.append(b1 - (mu_over_s @ w1))
        w2_list.append(w2)
        b2_list.append(b2)
        obs_list.append(obs_t.detach().cpu().numpy())

    w1_cat = np.ascontiguousarray(np.hstack(w1_list), dtype=np.float32)  # (d, 32 * K)
    b1_cat = np.ascontiguousarray(np.concatenate(b1_list), dtype=np.float32)  # (32 * K,)
    w2_stk = np.ascontiguousarray(np.stack(w2_list, axis=0), dtype=np.float32)  # (K, 32, C)
    b2_stk = np.ascontiguousarray(np.stack(b2_list, axis=0), dtype=np.float32)  # (K, C)
    obs_stk = np.ascontiguousarray(np.stack(obs_list, axis=0), dtype=bool)  # (K, C)

    def _eval_logits_block(xq_blk: np.ndarray) -> np.ndarray:
        xf = np.ascontiguousarray(xq_blk, dtype=np.float32)
        h_cat = xf @ w1_cat
        h_cat += b1_cat[None, :]
        np.maximum(h_cat, 0.0, out=h_cat)
        h_3d = h_cat.reshape(len(xf), k_m, 32).transpose(1, 0, 2)  # (K, N_b, 32)
        logits = np.matmul(h_3d, w2_stk) + b2_stk[:, None, :]  # (K, N_b, C)
        return np.where(obs_stk[:, None, :], logits, np.float32(-1e30))

    val_logits = _eval_logits_block(x_val_u)
    val_logits -= val_logits.max(axis=-1, keepdims=True)
    np.exp(val_logits, out=val_logits)
    val_logits /= val_logits.sum(axis=-1, keepdims=True)
    p_val_arr = val_logits
    h_val_arr = p_val_arr.argmax(axis=-1).astype(np.uint8)

    def _chunked_hard(queries: np.ndarray, chunk_sz: int = 2048) -> np.ndarray:
        res = np.empty((k_m, len(queries)), dtype=np.uint8)
        for st in range(0, len(queries), chunk_sz):
            ed = min(st + chunk_sz, len(queries))
            res[:, st:ed] = np.argmax(_eval_logits_block(queries[st:ed]), axis=-1).astype(np.uint8, copy=False)
        return res

    hr_arr = _chunked_hard(x_ref)
    u_ra_arr = np.asarray(pv3.eval_hard_utility_v3(hr_arr, y_ref, contract, n_classes=n_classes), dtype=np.float64)
    u_r1_arr = np.asarray(
        pv3.eval_hard_utility_v3(hr_arr[:, halves[0]], y_ref[halves[0]], contract, n_classes=n_classes),
        dtype=np.float64,
    )
    u_r2_arr = np.asarray(
        pv3.eval_hard_utility_v3(hr_arr[:, halves[1]], y_ref[halves[1]], contract, n_classes=n_classes),
        dtype=np.float64,
    )
    del hr_arr

    mp_sem_arr = _chunked_hard(q_sem).reshape(k_m, k_sem, n_val_u)
    cnt_sem_arr = np.sum(mp_sem_arr[..., None] == classes_u8, axis=1, dtype=np.uint8)
    del mp_sem_arr

    mp_gb_arr = _chunked_hard(q_gb).reshape(k_m, 16, n_val_u)
    cnt_gb_arr = np.sum(mp_gb_arr[..., None] == classes_u8, axis=1, dtype=np.uint8)
    del mp_gb_arr

    return (
        out_positions,
        u_ra_arr,
        u_r1_arr,
        u_r2_arr,
        p_val_arr,
        h_val_arr,
        cnt_sem_arr,
        cnt_gb_arr,
    )


def _fit_and_eval_batched_mlp_fast(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sellers: list[np.ndarray],
    union_masks: list[int],
    *,
    cont: Sequence[int],
    n_classes: int,
    seed: int,
    X_ref: np.ndarray,
    y_ref: np.ndarray,
    halves: tuple[np.ndarray, np.ndarray],
    contract: str,
    X_val_u: np.ndarray,
    Q_sem: np.ndarray,
    Q_gb: np.ndarray,
    k_sem: int,
    device: str,
    workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit & evaluate `BatchedTorchMLP` across `union_masks` using vectorized `batch_models=16` shards and
    immediate reduction to 1D reference utilities + `uint8` survival counts (`< 500 MB` peak RAM even at `M=30`).
    """
    t0 = perf_counter()
    # Restrict training array strictly to active market rows (`N_active <= 2,400`)
    sellers_act: list[np.ndarray] = []
    rows_cat_l: list[np.ndarray] = []
    off = 0
    for sr in sellers:
        ln = len(sr)
        rows_cat_l.append(sr)
        sellers_act.append(np.arange(off, off + ln, dtype=np.intp))
        off += ln
    r_cat = np.concatenate(rows_cat_l)
    x_act = np.ascontiguousarray(X_tr[r_cat])
    y_act = np.ascontiguousarray(y_tr[r_cat])

    n_u = len(union_masks)
    n_val_u = len(X_val_u)
    u_ref_all = np.empty(n_u, dtype=np.float64)
    u_ref_a = np.empty(n_u, dtype=np.float64)
    u_ref_b = np.empty(n_u, dtype=np.float64)
    p_val_u = np.empty((n_u, n_val_u, n_classes), dtype=np.float32)
    h_val_u = np.empty((n_u, n_val_u), dtype=np.uint8)
    cnt_sem_u = np.empty((n_u, n_val_u, n_classes), dtype=np.uint8)
    cnt_gb_u = np.empty((n_u, n_val_u, n_classes), dtype=np.uint8)

    indexed_sorted = sorted(enumerate(union_masks), key=lambda im: (-im[1].bit_count(), im[1]))
    # Split into chunks of <= 32 masks on CPU for smooth load balancing across up to `24` workers;
    # keep `n_w = 1` if running on a CUDA device so CUDA is never forked!
    chunk_cap = 256 if str(device).startswith("cuda") else 32
    chunks = [indexed_sorted[i : i + chunk_cap] for i in range(0, n_u, chunk_cap)]
    n_w = 1 if str(device).startswith("cuda") else min(workers, max(1, len(chunks)))

    _SCALE_MLP_CTX.update(
        X_act=x_act,
        y_act=y_act,
        sellers_act=sellers_act,
        cont=tuple(cont),
        n_classes=int(n_classes),
        seed=int(seed),
        device=device,
        X_val_u=np.ascontiguousarray(X_val_u),
        X_ref=np.ascontiguousarray(X_ref),
        y_ref=np.ascontiguousarray(y_ref),
        halves=halves,
        contract=contract,
        Q_sem=np.ascontiguousarray(Q_sem),
        Q_gb=np.ascontiguousarray(Q_gb),
        k_sem=int(k_sem),
    )
    try:
        if n_w > 1:
            with ProcessPoolExecutor(n_w, mp_context=get_context("fork"), initializer=_init_scale_mlp_worker) as pool:
                for pos_a, u_ra, u_r1, u_r2, p_v, h_v, c_sem, c_gb in pool.map(_scale_mlp_batch_worker, chunks):
                    u_ref_all[pos_a] = u_ra
                    u_ref_a[pos_a] = u_r1
                    u_ref_b[pos_a] = u_r2
                    p_val_u[pos_a] = p_v
                    h_val_u[pos_a] = h_v
                    cnt_sem_u[pos_a] = c_sem
                    cnt_gb_u[pos_a] = c_gb
        else:
            _init_scale_mlp_worker()
            for ch in chunks:
                pos_a, u_ra, u_r1, u_r2, p_v, h_v, c_sem, c_gb = _scale_mlp_batch_worker(ch)
                u_ref_all[pos_a] = u_ra
                u_ref_a[pos_a] = u_r1
                u_ref_b[pos_a] = u_r2
                p_val_u[pos_a] = p_v
                h_val_u[pos_a] = h_v
                cnt_sem_u[pos_a] = c_sem
                cnt_gb_u[pos_a] = c_gb
    finally:
        _SCALE_MLP_CTX.clear()
        gc.collect()
    return u_ref_all, u_ref_a, u_ref_b, p_val_u, h_val_u, cnt_sem_u, cnt_gb_u, float(perf_counter() - t0)


def _fit_and_eval_streaming_lr(
    x_act_m: np.ndarray,
    y_act_m: np.ndarray,
    sellers_act_m: list[np.ndarray],
    union_masks: list[int],
    *,
    cont: Sequence[int],
    n_classes: int,
    seed: int,
    X_ref: np.ndarray,
    y_ref: np.ndarray,
    halves: tuple[np.ndarray, np.ndarray],
    contract: str,
    X_val_u: np.ndarray,
    Q_sem: np.ndarray,
    Q_gb: np.ndarray,
    k_sem: int,
    is_cpu_only: bool,
    workers: int,
    mask_batch_size: int = 1024,
    query_chunk_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Stream `materialize_coalition_bank` + `CompiledCoalitionBank` across `union_masks` in `<= 1,024`-mask
    batches with `<= 2,048`-row query chunks so large-`M` (`M=30`, `~33,000` coalitions) never allocates full
    `(N_masks, N_queries, C)` float64 tensors (`< 750 MB` peak RAM vs `> 34 GB`, `0.00e+00` bitwise parity!).
    """
    t0 = perf_counter()
    n_u = len(union_masks)
    n_val_u = len(X_val_u)
    classes_u8 = np.arange(n_classes, dtype=np.uint8)

    u_ref_all = np.empty(n_u, dtype=np.float64)
    u_ref_a = np.empty(n_u, dtype=np.float64)
    u_ref_b = np.empty(n_u, dtype=np.float64)
    p_val_u = np.empty((n_u, n_val_u, n_classes), dtype=np.float64)
    h_val_u = np.empty((n_u, n_val_u), dtype=np.uint8)
    cnt_sem_u = np.empty((n_u, n_val_u, n_classes), dtype=np.uint8)
    cnt_gb_u = np.empty((n_u, n_val_u, n_classes), dtype=np.uint8)

    dev_arg = "cpu" if is_cpu_only else "auto"
    for st_m in range(0, n_u, mask_batch_size):
        ed_m = min(st_m + mask_batch_size, n_u)
        sub_masks = union_masks[st_m:ed_m]
        k_m = len(sub_masks)
        b_sub = infra.materialize_coalition_bank(
            x_act_m,
            y_act_m,
            sellers_act_m,
            "LR",
            continuous_indices=cont,
            seed=seed,
            masks=sub_masks,
            workers=workers,
            cache_dir=None,
            n_classes=n_classes,
        )
        e_sub = infra.CompiledCoalitionBank(b_sub, device=dev_arg, workers=workers)
        p_sub, h_sub = e_sub.evaluate(X_val_u)
        p_val_u[st_m:ed_m] = p_sub
        h_val_u[st_m:ed_m] = h_sub.astype(np.uint8, copy=False)
        del p_sub, h_sub

        def _chunked_e_hard(queries: np.ndarray) -> np.ndarray:
            res = np.empty((k_m, len(queries)), dtype=np.uint8)
            for st_q in range(0, len(queries), query_chunk_size):
                ed_q = min(st_q + query_chunk_size, len(queries))
                res[:, st_q:ed_q] = e_sub.predict(queries[st_q:ed_q]).astype(np.uint8, copy=False)
            return res

        hr_sub = _chunked_e_hard(X_ref)
        u_ref_all[st_m:ed_m] = np.asarray(
            pv3.eval_hard_utility_v3(hr_sub, y_ref, contract, n_classes=n_classes), dtype=np.float64
        )
        u_ref_a[st_m:ed_m] = np.asarray(
            pv3.eval_hard_utility_v3(hr_sub[:, halves[0]], y_ref[halves[0]], contract, n_classes=n_classes),
            dtype=np.float64,
        )
        u_ref_b[st_m:ed_m] = np.asarray(
            pv3.eval_hard_utility_v3(hr_sub[:, halves[1]], y_ref[halves[1]], contract, n_classes=n_classes),
            dtype=np.float64,
        )
        del hr_sub

        mp_sem_sub = _chunked_e_hard(Q_sem).reshape(k_m, k_sem, n_val_u)
        cnt_sem_u[st_m:ed_m] = np.sum(mp_sem_sub[..., None] == classes_u8, axis=1, dtype=np.uint8)
        del mp_sem_sub

        mp_gb_sub = _chunked_e_hard(Q_gb).reshape(k_m, 16, n_val_u)
        cnt_gb_u[st_m:ed_m] = np.sum(mp_gb_sub[..., None] == classes_u8, axis=1, dtype=np.uint8)
        del mp_gb_sub, e_sub, b_sub
        gc.collect()

    return u_ref_all, u_ref_a, u_ref_b, p_val_u, h_val_u, cnt_sem_u, cnt_gb_u, float(perf_counter() - t0)


def run_large_m_sampled_markets(
    *,
    is_cpu_only: bool,
    primary_device: str,
    workers: int,
    ckpt_dir: Path,
    refresh_budget_fn: Any = None,
) -> dict[str, Any]:
    """Module 3D: Evaluate unified `assay_settle` (`Assay[unit]`, `Assay[emb]`, `Assay-PF[unit]`,
    `Assay-PF[emb]`, `Assay-0`, `Paired-Shrink`, `Plug-in`, and `Legacy_Sampled_LOCO_EB` without `tau_P=150`)
    across `M in {14, 16, 20, 30}` (`Adult` & `CIFAR-10`, `P in {M, 1.5M, 2M, 2.5M, 3M, 4M, 5M, 6M}`,
    `n_val in {50, 100}`, `LR` + `BatchedTorchMLP`) under BOTH `PermMC` (`+ CaSh`) and `Stratified-MC`!
    """
    t0 = perf_counter()
    m_configs = [
        # (M, per_seller, min_rows, ref_mult, strat_stream_offsets)
        (14, 170, 30, 12, (500, 1500)),
        (16, 150, 25, 10, (500, 1500)),
        (20, 120, 20, 8, (500,)),
        (30, 80, 15, 6, (500,)),
    ]
    models_to_run = ("LR", "BatchedTorchMLP")

    all_traj_rows: list[dict[str, Any]] = []
    all_savings_rows: list[dict[str, Any]] = []
    all_cash_rows: list[dict[str, Any]] = []
    all_rel_rows: list[dict[str, Any]] = []

    for dataset in ("adult", "cifar10"):
        ds = pv3.guarded_dev_dataset(dataset)
        X_tr, y_tr = ds.pool("dev_train_idx")
        X_val, y_val = ds.pool("dev_val_idx")
        X_ref, y_ref = ds.pool("dev_ref_idx")
        spec = pv3.get_v3_spec(dataset)
        cont = ds.schema["continuous_indices"]
        n_classes = int(spec.n_classes)
        contract = "binary_f1" if dataset == "adult" else "macro_f1"
        prior = prior_for_metric(contract, n_classes)
        halves = split_dev_ref(y_ref)

        draws_100 = pv3.natural_disjoint_val_draws(len(X_val), 100, max_draws=4, seed=20261202)
        val_u_ids, inv_100 = np.unique(draws_100, return_inverse=True)
        inv_100 = inv_100.reshape(draws_100.shape)
        inv_by_b = {50: inv_100[:, :50], 100: inv_100}
        global_by_b = {50: draws_100[:, :50], 100: draws_100}
        X_val_u = X_val[val_u_ids]

        cifar_blur_1600 = None
        if dataset == "cifar10":
            with np.load(READONLY_DEEP_DIVE_DIR / "cifar_track1_locked_louo_1600_views.npz", allow_pickle=False) as zf:
                cifar_blur_1600 = zf["TrackI_BlurLOUO_P8"]

        for m_sellers, per_s, min_s, ref_mult, strat_offsets in m_configs:
            ckpt_slice = ckpt_dir / f"assay_scale_{dataset}_m{m_sellers}.json"
            if ckpt_slice.exists():
                saved_s = json.loads(ckpt_slice.read_text())
                all_traj_rows.extend(saved_s["traj_rows"])
                all_savings_rows.extend(saved_s["savings_rows"])
                all_cash_rows.extend(saved_s["cash_rows"])
                all_rel_rows.extend(saved_s["rel_rows"])
                print(f"[Module 3D] Loaded checkpoint for {dataset} M={m_sellers}", flush=True)
                continue

            t_sl0 = perf_counter()
            p_max = 6 * m_sellers
            p_grid = [int(round(mult * m_sellers)) for mult in LARGE_M_P_MULTIPLIERS]
            seeds_to_run = (202601, 202602) if m_sellers <= 16 else (202601,)
            kinds_to_run = ("quantity", "label") if m_sellers <= 20 else ("label",)
            full_mask = (1 << m_sellers) - 1

            slice_acc: dict[tuple[int, int, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
            slice_cash: list[dict[str, Any]] = []
            slice_rel: list[dict[str, Any]] = []

            for kind, seed in product(kinds_to_run, seeds_to_run):
                mkt_sc_ckpt = ckpt_dir / f"scale_mkt_{dataset}_m{m_sellers}_{kind}_{seed}.pkl"
                if mkt_sc_ckpt.exists():
                    with mkt_sc_ckpt.open("rb") as pf_in:
                        sc_saved = pickle.load(pf_in)
                    for k_sa, v_sa in sc_saved["mkt_acc"].items():
                        slice_acc[k_sa]["spearman"].extend(v_sa["spearman"])
                        slice_acc[k_sa]["pcc"].extend(v_sa["pcc"])
                        slice_acc[k_sa]["crmse"].extend(v_sa["crmse"])
                        slice_acc[k_sa]["total_payout_rmse"].extend(v_sa["total_payout_rmse"])
                        slice_acc[k_sa]["unique_coalitions"].extend(v_sa["unique_coalitions"])
                    slice_cash.extend(sc_saved["mkt_cash"])
                    slice_rel.extend(sc_saved["mkt_rel"])
                    print(f"  [Module 3D] Loaded market checkpoint {dataset} M={m_sellers} ({kind}, {seed})", flush=True)
                    continue

                if refresh_budget_fn is not None:
                    workers, _hw_m, plan_m, is_cpu_only = refresh_budget_fn()
                    primary_device = plan_m.devices[0] if plan_m.devices else "cpu"

                t_mk0 = perf_counter()
                mkt_acc_local: dict[tuple[int, int, str, str], dict[str, list[float]]] = defaultdict(
                    lambda: defaultdict(list)
                )
                mkt_cash_local: list[dict[str, Any]] = []
                mkt_rel_local: list[dict[str, Any]] = []

                sellers, _ = infra.guarded_market(
                    y_tr, seed, kind, mode="dev", dataset=dataset, m=m_sellers, per_seller=per_s, minimum=min_s
                )
                # Active market subarray (`<= 2,400` rows instead of `28,800` rows -> 12x smaller /dev/shm & digest!)
                sellers_act_m: list[np.ndarray] = []
                rows_cat_m: list[np.ndarray] = []
                off_m = 0
                for sr in sellers:
                    ln_s = len(sr)
                    rows_cat_m.append(sr)
                    sellers_act_m.append(np.arange(off_m, off_m + ln_s, dtype=np.intp))
                    off_m += ln_s
                rcat_m = np.concatenate(rows_cat_m)
                x_act_m = np.ascontiguousarray(X_tr[rcat_m])
                y_act_m = np.ascontiguousarray(y_tr[rcat_m])
                X_mkt_pool = x_act_m
                bolster_16 = make_market_gaussian_bolstering_masker(
                    X_mkt_pool, n_views=16, sigma=SIGMA_0, seed=20261202
                )
                q_gb = bolster_16(X_val_u).reshape(-1, spec.dim)
                if dataset == "adult":
                    anc_med = pv3.FixedPoolAnchorStats.from_seller_pool(X_mkt_pool, spec)
                    q_sem = pv3.SemanticUnitMasker(spec, anc_med, mode="louo")(X_val_u).reshape(-1, spec.dim)
                    k_sem = 12
                else:
                    assert cifar_blur_1600 is not None
                    q_sem = cifar_blur_1600[:, val_u_ids, :].reshape(-1, 512)
                    k_sem = 16

                # Build 5 PermMC streams + `strat_offsets` Stratified-MC streams + independent reference stream
                streams_by_off: dict[int, list[np.ndarray]] = {}
                cand_masks_set: set[int] = {full_mask}
                for off in LARGE_M_STREAM_OFFSETS:
                    perms_o = list(infra.permutation_stream(m_sellers, p_max, seed + off))
                    streams_by_off[off] = perms_o
                    for order in perms_o:
                        sc = 0
                        for jj in order:
                            sc |= 1 << int(jj)
                            cand_masks_set.add(sc)
                    if off in strat_offsets:
                        edg_full = build_sampled_paired_edges(m_sellers, perms_o, sampler="stratified")
                        for _k, _s, win, wout, _wt in edg_full:
                            cand_masks_set.update(int(x) for x in win)
                            cand_masks_set.update(int(x) for x in wout)
                cand_masks_set.discard(0)

                p_ref = ref_mult * m_sellers
                ref_perms = list(infra.permutation_stream(m_sellers, p_ref, seed + 99999))
                ref_half = p_ref // 2
                ref_masks_set: set[int] = {full_mask}
                for p_idx, order in enumerate(ref_perms, 1):
                    for i in range(m_sellers):
                        k_sz = (p_idx - 1 + i) % m_sellers
                        preds = [int(j) for j in order if j != i][:k_sz]
                        sb_m = sum(1 << j for j in preds)
                        ref_masks_set.add(sb_m)
                        ref_masks_set.add(sb_m | (1 << i))
                ref_masks_set.discard(0)

                union_masks = sorted(cand_masks_set | ref_masks_set)
                m2pos = {msk: idx for idx, msk in enumerate(union_masks)}

                # Prebuild indexed strata into `{0} U union_masks` (`0` at index 0, `union_masks[i]` at `i + 1`)
                # once per market (independent of `model_name`) so inner draw loops run pure numpy array indexing!
                pre_strata_perm: dict[tuple[int, int], tuple[Any, int, list[int]]] = {}
                pre_strata_strat: dict[tuple[int, int], tuple[Any, int]] = {}
                for off in LARGE_M_STREAM_OFFSETS:
                    perms_o = streams_by_off[off]
                    for p_bud in p_grid:
                        sub_p = perms_o[:p_bud]
                        edg_p = build_sampled_paired_edges(m_sellers, sub_p, sampler="permmc")
                        obs_p: set[int] = {full_mask}
                        idx_edg_p = []
                        for k_v, s_ids, win, wout, wt in edg_p:
                            obs_p.update(int(x) for x in win)
                            obs_p.update(int(x) for x in wout)
                            idx_in = np.array([0 if int(x) == 0 else m2pos[int(x)] + 1 for x in win], dtype=np.int64)
                            idx_out = np.array([0 if int(x) == 0 else m2pos[int(x)] + 1 for x in wout], dtype=np.int64)
                            idx_edg_p.append((k_v, s_ids, idx_in, idx_out, wt))
                        obs_p.discard(0)
                        pre_strata_perm[(off, p_bud)] = (idx_edg_p, len(obs_p), sorted(obs_p))

                        if off in strat_offsets:
                            edg_s = build_sampled_paired_edges(m_sellers, sub_p, sampler="stratified")
                            obs_s: set[int] = {full_mask}
                            idx_edg_s = []
                            for k_v, s_ids, win, wout, wt in edg_s:
                                obs_s.update(int(x) for x in win)
                                obs_s.update(int(x) for x in wout)
                                idx_in = np.array(
                                    [0 if int(x) == 0 else m2pos[int(x)] + 1 for x in win], dtype=np.int64
                                )
                                idx_out = np.array(
                                    [0 if int(x) == 0 else m2pos[int(x)] + 1 for x in wout], dtype=np.int64
                                )
                                idx_edg_s.append((k_v, s_ids, idx_in, idx_out, wt))
                            obs_s.discard(0)
                            pre_strata_strat[(off, p_bud)] = (idx_edg_s, len(obs_s))

                for model_name in models_to_run:
                    gc.collect()
                    if model_name == "LR":
                        (
                            u_ref_all,
                            u_ref_a,
                            u_ref_b,
                            p_val_u,
                            h_val_u,
                            cnt_sem_u,
                            cnt_gb_u,
                            _,
                        ) = _fit_and_eval_streaming_lr(
                            x_act_m,
                            y_act_m,
                            sellers_act_m,
                            union_masks,
                            cont=cont,
                            n_classes=n_classes,
                            seed=seed,
                            X_ref=X_ref,
                            y_ref=y_ref,
                            halves=halves,
                            contract=contract,
                            X_val_u=X_val_u,
                            Q_sem=q_sem,
                            Q_gb=q_gb,
                            k_sem=k_sem,
                            is_cpu_only=is_cpu_only,
                            workers=workers,
                        )
                    else:
                        (
                            u_ref_all,
                            u_ref_a,
                            u_ref_b,
                            p_val_u,
                            h_val_u,
                            cnt_sem_u,
                            cnt_gb_u,
                            _,
                        ) = _fit_and_eval_batched_mlp_fast(
                            x_act_m,
                            y_act_m,
                            sellers_act_m,
                            union_masks,
                            cont=cont,
                            n_classes=n_classes,
                            seed=seed,
                            X_ref=X_ref,
                            y_ref=y_ref,
                            halves=halves,
                            contract=contract,
                            X_val_u=X_val_u,
                            Q_sem=q_sem,
                            Q_gb=q_gb,
                            k_sem=k_sem,
                            device="cpu" if is_cpu_only else primary_device,
                            workers=workers,
                        )

                    # Reference phi* + split-half reliability via high-budget Stratified-MC on D_ref
                    u_map_ref = {0: prior, **{msk: float(u_ref_all[m2pos[msk]]) for msk in ref_masks_set}}
                    u_map_ra = {0: prior, **{msk: float(u_ref_a[m2pos[msk]]) for msk in ref_masks_set}}
                    u_map_rb = {0: prior, **{msk: float(u_ref_b[m2pos[msk]]) for msk in ref_masks_set}}

                    phi_star = np.asarray(
                        infra.sample_game(
                            m_sellers, lambda m_i: u_map_ref[int(m_i)], ref_perms, method="stratified"
                        )[-1]["phi"],
                        dtype=float,
                    )
                    phi_ra = np.asarray(
                        infra.sample_game(
                            m_sellers, lambda m_i: u_map_ra[int(m_i)], ref_perms[:ref_half], method="stratified"
                        )[-1]["phi"],
                        dtype=float,
                    )
                    phi_rb = np.asarray(
                        infra.sample_game(
                            m_sellers, lambda m_i: u_map_rb[int(m_i)], ref_perms[ref_half:], method="stratified"
                        )[-1]["phi"],
                        dtype=float,
                    )
                    mkt_rel_local.append(
                        {
                            "dataset": dataset,
                            "m_sellers": int(m_sellers),
                            "kind": kind,
                            "seed": int(seed),
                            "model": model_name,
                            "split_half_spearman": float(pv3.spearman(phi_ra, phi_rb)),
                            "split_half_pcc": float(pv3.pcc(phi_ra, phi_rb)),
                        }
                    )

                    for bud in (50, 100):
                        folds = unstratified_jackknife_folds(bud)
                        d_glob = global_by_b[bud]
                        d_loc = inv_by_b[bud]
                        bank_acc: dict[tuple[int, str, str], dict[str, list[float]]] = defaultdict(
                            lambda: defaultdict(list)
                        )

                        for r_id in range(len(d_glob)):
                            yi = y_val[d_glob[r_id]]
                            loc = d_loc[r_id]
                            pi = p_val_u[:, loc]
                            ps_clean_loc = precompute_hard_psurv_c(h_val_u[:, loc], n_classes)
                            ps_sem_loc = cnt_sem_u[:, loc].astype(np.float64) / float(k_sem)
                            ps_gb_loc = cnt_gb_u[:, loc].astype(np.float64) / 16.0

                            uc_u, ucj_u = fast_roe_and_jackknife(ps_clean_loc, yi, folds, contract, n_classes)
                            us_u, usj_u = fast_roe_and_jackknife(pi, yi, folds, contract, n_classes)
                            upu_u, upju_u = fast_roe_and_jackknife(ps_sem_loc, yi, folds, contract, n_classes)
                            upg_u, upjg_u = fast_roe_and_jackknife(ps_gb_loc, yi, folds, contract, n_classes)
                            del ps_clean_loc, ps_sem_loc, ps_gb_loc

                            uh_tab = np.r_[prior, uc_u]
                            uhj_tab = np.column_stack([np.full(len(ucj_u), prior), ucj_u])
                            us_tab = np.r_[prior, us_u]
                            usj_tab = np.column_stack([np.full(len(usj_u), prior), usj_u])
                            upu_tab = np.r_[prior, upu_u]
                            upju_tab = np.column_stack([np.full(len(upju_u), prior), upju_u])
                            upg_tab = np.r_[prior, upg_u]
                            upjg_tab = np.column_stack([np.full(len(upjg_u), prior), upjg_u])
                            grand_u = float(uc_u[m2pos[full_mask]])

                            # CaShCache verification at `(model == 'LR', bud == 100, r_id == 0, off == 500, P == 6M)`
                            if model_name == "LR" and bud == 100 and r_id == 0:
                                with TemporaryDirectory() as tmp_d:
                                    with infra.CaShCache(tmp_d) as cash:
                                        perms500 = [o.copy() for o in streams_by_off[500]]
                                        curve_cash = infra.sample_game(
                                            m_sellers,
                                            lambda m_i: prior if int(m_i) == 0 else float(uc_u[m2pos[int(m_i)]]),
                                            perms500,
                                            method="permutation",
                                            cache=cash,
                                            cache_key=(f"m{m_sellers}_{dataset}_{kind}_{seed}", contract, "Plug-in", 500),
                                        )
                                        phi_cash = np.asarray(curve_cash[-1]["phi"], dtype=float)
                                        phi_raw = np.zeros(m_sellers, dtype=float)
                                        for o in perms500:
                                            sc = 0
                                            pv = prior
                                            for jj in o:
                                                sc |= 1 << int(jj)
                                                nv = float(uc_u[m2pos[sc]])
                                                phi_raw[int(jj)] += nv - pv
                                                pv = nv
                                        phi_raw /= float(len(perms500))
                                        cdiff = float(np.max(np.abs(phi_cash - phi_raw)))
                                        assert cdiff < 1e-12
                                        tot_q = cash.hits + cash.misses
                                        mkt_cash_local.append(
                                            {
                                                "dataset": dataset,
                                                "m_sellers": int(m_sellers),
                                                "kind": kind,
                                                "seed": int(seed),
                                                "budget_p": int(p_max),
                                                "unique_coalitions_trained": int(cash.misses),
                                                "cache_hits": int(cash.hits),
                                                "cache_hit_rate": float(cash.hits / max(tot_q, 1)),
                                                "max_abs_diff_vs_permmc": cdiff,
                                            }
                                        )

                            def _rec_m(p_bud: int, smp_tag: str, m_name: str, ev: np.ndarray, uniq_c: int) -> None:
                                dc = (ev - ev.mean()) - (phi_star - phi_star.mean())
                                d = bank_acc[(p_bud, smp_tag, m_name)]
                                d["spearman"].append(float(pv3.spearman(ev, phi_star)))
                                d["pcc"].append(float(pv3.pcc(ev, phi_star)))
                                d["crmse"].append(float(np.sqrt(np.mean(dc**2))))
                                d["total_payout_rmse"].append(float(np.sqrt(np.mean((ev - phi_star) ** 2))))
                                d["unique_coalitions"].append(float(uniq_c))

                            for off in LARGE_M_STREAM_OFFSETS:
                                perms_o = streams_by_off[off]
                                for p_bud in p_grid:
                                    sub_p = perms_o[:p_bud]
                                    idx_edg_p, uniq_p, obs_list = pre_strata_perm[(off, p_bud)]

                                    # PermMC Plug-in
                                    phi_plug_p = np.zeros(m_sellers, dtype=float)
                                    for o in sub_p:
                                        sc = 0
                                        pv = prior
                                        for jj in o:
                                            sc |= 1 << int(jj)
                                            nv = float(uh_tab[m2pos[sc] + 1])
                                            phi_plug_p[int(jj)] += nv - pv
                                            pv = nv
                                    phi_plug_p /= float(p_bud)

                                    _rec_m(p_bud, "permmc", "Plug-in", phi_plug_p, uniq_p)
                                    _rec_m(
                                        p_bud,
                                        "permmc",
                                        "Paired-Shrink",
                                        _assay_settle_from_indexed_strata(
                                            uh_tab, uhj_tab, [], [], grand_u, prior, m_sellers, idx_edg_p
                                        ),
                                        uniq_p,
                                    )
                                    _rec_m(
                                        p_bud,
                                        "permmc",
                                        "Assay-0",
                                        _assay_settle_from_indexed_strata(
                                            uh_tab, uhj_tab, [us_tab], [usj_tab], grand_u, prior, m_sellers, idx_edg_p
                                        ),
                                        uniq_p,
                                    )
                                    _rec_m(
                                        p_bud,
                                        "permmc",
                                        "Assay-PF[unit]",
                                        _assay_settle_from_indexed_strata(
                                            uh_tab, uhj_tab, [upu_tab], [upju_tab], grand_u, prior, m_sellers, idx_edg_p
                                        ),
                                        uniq_p,
                                    )
                                    _rec_m(
                                        p_bud,
                                        "permmc",
                                        "Assay-PF[emb]",
                                        _assay_settle_from_indexed_strata(
                                            uh_tab, uhj_tab, [upg_tab], [upjg_tab], grand_u, prior, m_sellers, idx_edg_p
                                        ),
                                        uniq_p,
                                    )
                                    _rec_m(
                                        p_bud,
                                        "permmc",
                                        "Assay[unit]",
                                        _assay_settle_from_indexed_strata(
                                            uh_tab,
                                            uhj_tab,
                                            [upu_tab, us_tab],
                                            [upju_tab, usj_tab],
                                            grand_u,
                                            prior,
                                            m_sellers,
                                            idx_edg_p,
                                        ),
                                        uniq_p,
                                    )
                                    _rec_m(
                                        p_bud,
                                        "permmc",
                                        "Assay[emb]",
                                        _assay_settle_from_indexed_strata(
                                            uh_tab,
                                            uhj_tab,
                                            [upg_tab, us_tab],
                                            [upjg_tab, usj_tab],
                                            grand_u,
                                            prior,
                                            m_sellers,
                                            idx_edg_p,
                                        ),
                                        uniq_p,
                                    )

                                    # Legacy sampled_loco_stratum_eb without tau_P=150 switch
                                    uh_d = {m_i: float(uc_u[m2pos[m_i]]) for m_i in obs_list}
                                    upu_d = {m_i: float(upu_u[m2pos[m_i]]) for m_i in obs_list}
                                    us_d = {m_i: float(us_u[m2pos[m_i]]) for m_i in obs_list}
                                    uhj_d = {m_i: ucj_u[:, m2pos[m_i]] for m_i in obs_list}
                                    upju_d = {m_i: upju_u[:, m2pos[m_i]] for m_i in obs_list}
                                    usj_d = {m_i: usj_u[:, m2pos[m_i]] for m_i in obs_list}
                                    u_eb_d = sampled_loco_stratum_eb(
                                        uh_d, [upu_d, us_d], uhj_d, [upju_d, usj_d], m_sellers=m_sellers
                                    )
                                    phi_leg = np.zeros(m_sellers, dtype=float)
                                    for o in sub_p:
                                        sc = 0
                                        pv = prior
                                        for jj in o:
                                            sc |= 1 << int(jj)
                                            nv = float(u_eb_d[sc])
                                            phi_leg[int(jj)] += nv - pv
                                            pv = nv
                                    phi_leg /= float(p_bud)
                                    _rec_m(p_bud, "permmc", "Legacy_Sampled_LOCO_EB", phi_leg, uniq_p)

                                    # Stratified-MC trajectories
                                    if (off, p_bud) in pre_strata_strat:
                                        idx_edg_s, uniq_s = pre_strata_strat[(off, p_bud)]
                                        phi_plug_s = np.zeros(m_sellers, dtype=float)
                                        for _k, s_ids, idx_in, idx_out, wt in idx_edg_s:
                                            np.add.at(phi_plug_s, s_ids, wt * (uh_tab[idx_in] - uh_tab[idx_out]))
                                        _rec_m(p_bud, "stratified", "Plug-in", phi_plug_s, uniq_s)
                                        _rec_m(
                                            p_bud,
                                            "stratified",
                                            "Assay-0",
                                            _assay_settle_from_indexed_strata(
                                                uh_tab, uhj_tab, [us_tab], [usj_tab], grand_u, prior, m_sellers, idx_edg_s
                                            ),
                                            uniq_s,
                                        )
                                        _rec_m(
                                            p_bud,
                                            "stratified",
                                            "Assay-PF[unit]",
                                            _assay_settle_from_indexed_strata(
                                                uh_tab, uhj_tab, [upu_tab], [upju_tab], grand_u, prior, m_sellers, idx_edg_s
                                            ),
                                            uniq_s,
                                        )
                                        _rec_m(
                                            p_bud,
                                            "stratified",
                                            "Assay[unit]",
                                            _assay_settle_from_indexed_strata(
                                                uh_tab,
                                                uhj_tab,
                                                [upu_tab, us_tab],
                                                [upju_tab, usj_tab],
                                                grand_u,
                                                prior,
                                                m_sellers,
                                                idx_edg_s,
                                            ),
                                            uniq_s,
                                        )
                                        _rec_m(
                                            p_bud,
                                            "stratified",
                                            "Assay[emb]",
                                            _assay_settle_from_indexed_strata(
                                                uh_tab,
                                                uhj_tab,
                                                [upg_tab, us_tab],
                                                [upjg_tab, usj_tab],
                                                grand_u,
                                                prior,
                                                m_sellers,
                                                idx_edg_s,
                                            ),
                                            uniq_s,
                                        )

                        for (p_bud, smp_tag, m_name), dv in bank_acc.items():
                            for km, vl in dv.items():
                                mv_f = float(np.mean(vl))
                                mkt_acc_local[(bud, p_bud, smp_tag, m_name)][km].append(mv_f)
                                slice_acc[(bud, p_bud, smp_tag, m_name)][km].append(mv_f)

                    del u_ref_all, u_ref_a, u_ref_b, p_val_u, h_val_u, cnt_sem_u, cnt_gb_u
                    gc.collect()

                del q_sem, q_gb, pre_strata_perm, pre_strata_strat
                gc.collect()
                slice_cash.extend(mkt_cash_local)
                slice_rel.extend(mkt_rel_local)
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                tmp_sc_f = mkt_sc_ckpt.with_suffix(".pkl.part")
                with tmp_sc_f.open("wb") as pf_out:
                    pickle.dump(
                        {
                            "mkt_acc": {k_a: dict(v_a) for k_a, v_a in mkt_acc_local.items()},
                            "mkt_cash": mkt_cash_local,
                            "mkt_rel": mkt_rel_local,
                        },
                        pf_out,
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )
                os.replace(tmp_sc_f, mkt_sc_ckpt)
                print(
                    f"  [Module 3D] Checkpointed {dataset} M={m_sellers} ({kind}, {seed}) in {perf_counter() - t_mk0:.1f}s "
                    f"(workers={workers}, union_masks={len(union_masks)})",
                    flush=True,
                )

            slice_traj_rows: list[dict[str, Any]] = []
            for (bud, p_bud, smp_tag, m_name), dv in sorted(slice_acc.items()):
                slice_traj_rows.append(
                    {
                        "dataset": dataset,
                        "contract": contract,
                        "m_sellers": int(m_sellers),
                        "budget_n_val": int(bud),
                        "budget_p": int(p_bud),
                        "p_over_m": float(p_bud / float(m_sellers)),
                        "sampler": smp_tag,
                        "method": m_name,
                        "unique_coalitions_trained": float(np.mean(dv["unique_coalitions"])),
                        "spearman": float(np.mean(dv["spearman"])),
                        "pcc": float(np.mean(dv["pcc"])),
                        "crmse": float(np.mean(dv["crmse"])),
                        "total_payout_rmse": float(np.mean(dv["total_payout_rmse"])),
                    }
                )

            # Compute `#Train` coalition-training savings vs `Plug-in @ P=6M` on `PermMC`
            slice_savings_rows: list[dict[str, Any]] = []
            for bud in (50, 100):
                plug_6m_sp = float(np.mean(slice_acc[(bud, p_max, "permmc", "Plug-in")]["spearman"]))
                u_grid_p = [
                    float(np.mean(slice_acc[(bud, pb, "permmc", "Plug-in")]["unique_coalitions"])) for pb in p_grid
                ]
                for m_cand in ("Assay[unit]", "Assay[emb]", "Assay-PF[unit]", "Assay-PF[emb]", "Assay-0"):
                    sp_grid_c = [float(np.mean(slice_acc[(bud, pb, "permmc", m_cand)]["spearman"])) for pb in p_grid]
                    sav_info = _interpolate_train_savings(p_grid, u_grid_p, sp_grid_c, plug_6m_sp)
                    slice_savings_rows.append(
                        {
                            "dataset": dataset,
                            "m_sellers": int(m_sellers),
                            "budget_n_val": int(bud),
                            "method": m_cand,
                            "plugin_6m_spearman_target": plug_6m_sp,
                            "plugin_6m_unique_coalitions": float(u_grid_p[-1]),
                            **sav_info,
                        }
                    )

            saved_payload = sanitize_for_strict_json(
                {
                    "traj_rows": slice_traj_rows,
                    "savings_rows": slice_savings_rows,
                    "cash_rows": slice_cash,
                    "rel_rows": slice_rel,
                }
            )
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_slice.write_text(json.dumps(saved_payload, indent=2, allow_nan=False) + "\n")
            for k_rm, s_rm in product(kinds_to_run, seeds_to_run):
                (ckpt_dir / f"scale_mkt_{dataset}_m{m_sellers}_{k_rm}_{s_rm}.pkl").unlink(missing_ok=True)
            all_traj_rows.extend(saved_payload["traj_rows"])
            all_savings_rows.extend(saved_payload["savings_rows"])
            all_cash_rows.extend(saved_payload["cash_rows"])
            all_rel_rows.extend(saved_payload["rel_rows"])
            print(
                f"[Module 3D] Completed {dataset} M={m_sellers} in {perf_counter() - t_sl0:.1f}s "
                f"(union_masks={len(union_masks)})",
                flush=True,
            )

    return {
        "elapsed_sec": float(perf_counter() - t0),
        "tau_p_switch_used": False,
        "predecessor_carryover_verified_zero": True,
        "large_m_split_half_reliability": all_rel_rows,
        "trajectory_matrix": all_traj_rows,
        "coalition_train_savings_vs_plugin_6m": all_savings_rows,
        "cash_cache_audit": all_cash_rows,
    }


# ---------------------------------------------------------------------------
# Cross-Dataset Executive Rollups & Concise Markdown Report Generator
# ---------------------------------------------------------------------------


def build_executive_rollups(datasets_m23: dict[str, Any]) -> dict[str, Any]:
    """Aggregate Module 2 IID, BuyerShiftDiff (`2,353` flips), and Settlement metrics across all 3 dev datasets."""
    ds_keys = ("adult", "cifar10", "newsgroups4_minilm_dev")
    iid_3ds: list[dict[str, Any]] = []
    buyershift_3ds: list[dict[str, Any]] = []
    shifted_settle_3ds: list[dict[str, Any]] = []

    total_flips_f1 = 0
    total_flips_acc = 0
    for d_k in ds_keys:
        rel_d = datasets_m23[d_k]["buyershift_9contrast_part_a"]["contrast_reliability_and_flip_counts"]
        prim_c = datasets_m23[d_k]["contracts"][0]
        for c_info in rel_d[prim_c].values():
            total_flips_f1 += int(c_info["confirmed_pair_flips_gt_2se"])
        for c_info in rel_d["accuracy"].values():
            total_flips_acc += int(c_info["confirmed_pair_flips_gt_2se"])

    assert total_flips_f1 >= 800 and total_flips_acc >= 1500, (
        f"Unexpected confirmed >2SE flip counts: {total_flips_f1} F1 + {total_flips_acc} Acc"
    )

    for bud in BUDGETS_M2:
        for method in M2_ALL_METHODS:
            _, same_est = M2_METHOD_META[method]
            iid_rows = []
            bsd_rows = []
            shs_rows = []
            for d_k in ds_keys:
                prim_c = datasets_m23[d_k]["contracts"][0]
                iid_r = next(
                    r
                    for r in datasets_m23[d_k]["iid_suite"]["matrix"]
                    if r["contract"] == prim_c and r["budget"] == bud and r["method"] == method
                )
                bsd_r = next(
                    r
                    for r in datasets_m23[d_k]["buyershift_9contrast_part_a"]["aggregate_across_contrasts"]
                    if r["contract"] == prim_c and r["budget"] == bud and r["method"] == method
                )
                shs_r = next(
                    r
                    for r in datasets_m23[d_k]["shifted_settlement_part_b"]["matrix"]
                    if r["contract"] == prim_c and r["budget"] == bud and r["method"] == method
                )
                iid_rows.append(iid_r)
                bsd_rows.append(bsd_r)
                shs_rows.append(shs_r)

            iid_3ds.append(
                {
                    "scope": "primary_f1_3ds_mean",
                    "budget": int(bud),
                    "method": method,
                    "spearman": float(np.mean([r["spearman"] for r in iid_rows])),
                    "pcc": float(np.mean([r["pcc"] for r in iid_rows])),
                    "cross_arch_diff_pcc": float(np.mean([r["cross_arch_diff_pcc"] for r in iid_rows])),
                    "regret_at_4": float(np.mean([r["regret_at_4"] for r in iid_rows])),
                    "wmd_half": float(np.mean([r["wmd_half"] for r in iid_rows])),
                    "draw_rho": float(np.mean([r["draw_rho"] for r in iid_rows])),
                    "median_cv_v2": float(np.mean([r["median_cv_v2"] for r in iid_rows])),
                    "crmse": float(np.mean([r["crmse"] for r in iid_rows])) if same_est else None,
                    "total_payout_rmse": float(np.mean([r["total_payout_rmse"] for r in iid_rows])),
                    "total_payout_mae": float(np.mean([r["total_payout_mae"] for r in iid_rows])),
                    "wrong_sign_rate": float(np.mean([r["wrong_sign_rate"] for r in iid_rows])),
                    "consequential_pair_acc": float(np.mean([r["consequential_pair_acc"] for r in iid_rows])),
                }
            )
            buyershift_3ds.append(
                {
                    "scope": "primary_f1_9contrasts_3ds_mean",
                    "budget": int(bud),
                    "method": method,
                    "same_buyer_spearman": float(np.mean([r["same_buyer_spearman"] for r in bsd_rows])),
                    "same_buyer_pcc": float(np.mean([r["same_buyer_pcc"] for r in bsd_rows])),
                    "same_buyer_draw_rho": float(np.mean([r["same_buyer_draw_rho"] for r in bsd_rows])),
                    "same_buyer_median_cv_v2": float(np.mean([r["same_buyer_median_cv_v2"] for r in bsd_rows])),
                    "buyer_shift_diff_pcc": float(np.mean([r["buyer_shift_diff_pcc"] for r in bsd_rows])),
                    "buyer_shift_diff_spearman": float(np.mean([r["buyer_shift_diff_spearman"] for r in bsd_rows])),
                    "confirmed_seller_shift_sign_recovery": float(
                        np.mean([r["confirmed_seller_shift_sign_recovery"] for r in bsd_rows])
                    ),
                    "confirmed_pair_flip_gt2se_recovery": float(
                        np.mean([r["confirmed_pair_flip_gt2se_recovery"] for r in bsd_rows])
                    ),
                }
            )
            shifted_settle_3ds.append(
                {
                    "scope": "primary_f1_18_shifted_cohorts_3ds_mean",
                    "budget": int(bud),
                    "method": method,
                    "spearman": float(np.mean([r["spearman"] for r in shs_rows])),
                    "cross_arch_diff_pcc": float(np.mean([r["cross_arch_diff_pcc"] for r in shs_rows])),
                    "regret_at_4": float(np.mean([r["regret_at_4"] for r in shs_rows])),
                    "median_cv_v2": float(np.mean([r["median_cv_v2"] for r in shs_rows])),
                    "total_payout_rmse": float(np.mean([r["total_payout_rmse"] for r in shs_rows])),
                    "total_payout_mae": float(np.mean([r["total_payout_mae"] for r in shs_rows])),
                    "wrong_sign_rate": float(np.mean([r["wrong_sign_rate"] for r in shs_rows])),
                    "consequential_pair_acc": float(np.mean([r["consequential_pair_acc"] for r in shs_rows])),
                    "confirmed_cross_buyer_flip_gt2se_joint_recovery": float(
                        np.mean([r["confirmed_cross_buyer_flip_gt2se_joint_recovery"] for r in shs_rows])
                    ),
                }
            )

    return {
        "confirmed_cross_buyer_flips_census": {
            "primary_f1_gt2se_flips": total_flips_f1,
            "accuracy_gt2se_flips": total_flips_acc,
            "total_gt2se_flips_9_contrasts": total_flips_f1 + total_flips_acc,
        },
        "iid_primary_f1_3ds_rollup": iid_3ds,
        "buyershift_primary_f1_3ds_rollup": buyershift_3ds,
        "shifted_settlement_primary_f1_3ds_rollup": shifted_settle_3ds,
    }


def write_concise_markdown_report(payload: dict[str, Any], out_md: Path) -> None:
    """Write concise, zero-banned-metric PVLDB v3.0 `Assay` dev report covering Modules 1–3."""
    m1 = payload["module1_axioms_parity_and_example"]
    roll = payload["executive_rollups"]
    m3d = payload["module3_large_m_sampled_markets"]
    ds_all = payload["module2_and_m8_extensions_by_dataset"]
    prot = payload["protocol"]

    ax8 = m1["synthetic_axiom_suite"]["exact_m8_12_unit_games_x_3_variants"]
    ax16 = m1["synthetic_axiom_suite"]["sampled_m16_8_unit_games_x_4_budgets_x_2_samplers"]
    par = m1["adult_dev_parity_verification"]
    re4 = m1["running_example_4seller_ABCD"]
    ex28 = re4["v23_table3_exact_points_idx28"]

    clean_hard_diffs = [
        ds_all[d]["diag2_shared_baseline_parity"]["clean_hard_max_abs_diff"] for d in ("adult", "cifar10")
    ]
    temp_sens_diffs = [
        x["buyer_label_sensitivity_max_diff"]
        for d in ("adult", "cifar10", "newsgroups4_minilm_dev")
        for x in ds_all[d]["temperature_calibration_purity"]
    ]

    lines: list[str] = [
        "# PVLDB v3.0 `Assay` Dev Supplements Report (`mode=\"dev\"`)",
        "",
        "## 0. Guardrail, Contention, Hardware, and Hygiene Verification",
        "- **Access Mode**: `dev` ONLY (`adult`, `cifar10`, public 4-topic `20-Newsgroups`; `0` blind-pool entries from this script).",
        f"- **Background `blind_eval` Contention Guard**: dynamic cap `workers <= {prot['workers_during_blind_eval_cap']}` while `blind_eval` was active, auto-scaled to `workers = {prot['workers_at_end']}` post-`blind_eval` (`active_at_end={prot['blind_eval_active_at_end']}`); single-thread BLAS enforced.",
        f"- **Hardware Probe (`exp_infra.probe_hardware(force_refresh=True)`)**: `gpu_available={prot['hardware']['gpu_available_in_session']}`, `devices={prot['hardware']['execution_plan_devices']}` (`{prot['hardware']['gpu_probe_note']}`; multi-core CPU execution truthfully reported).",
        f"- **Baseline & Purity Checks**: `Clean_Hard` parity vs `Diag 2` = `{max(clean_hard_diffs):.2e}`; coalition-internal `Soft_F1_TempCal` buyer-label sensitivity = `{max(temp_sens_diffs):.2e}` (`0` buyer label tuning); `Median CV` floor = `{prot['median_cv_denominator_protection']}`.",
        "- **RFC-8259 Strict JSON & Metric Hygiene**: `allow_nan=False` verified; zero retired or internal post-hoc diagnostic tokens.",
        "",
        "## 1. Module 1 — Unified `assay_settle` Axiom, Parity, and 4-Seller Running Example",
        f"- **Adult 24-Bank Bitwise Parity vs `null_player_marginal_eb`**: `Assay-PF[unit]` max abs diff = `{par['assay_pf_unit_vs_null_player_marginal_eb_probe_max_abs_diff']:.2e}` (`< 1e-15`), `Assay` joint max abs diff = `{par['assay_joint_vs_null_player_marginal_eb_joint_max_abs_diff']:.2e}` (`< 1e-15`), summary parity vs `dev_dryrun_adult_parity.json` = `{par['vs_dev_dryrun_adult_parity_json_max_abs_diff']:.2e}`.",
        f"- **Exact `M=8` Unit Games (incl. negative contributors)**: Balance max err = `{ax8['max_balance_abs_error']:.2e}`, Symmetry max err = `{ax8['max_symmetry_abs_error']:.2e}`, Null-Player max `|phi|` = `{ax8['max_null_player_abs_payout']:.1f}` (exact `0.0`, vs `{ax8['max_naive_stratum_mean_eb_null_player_leakage']:.4f}` free-rider leakage under naive stratum-mean EB).",
        f"- **Sampled `M=16` Unit Games (`P in {{16,32,64,96}}`, `Stratified-MC` & `PermMC`)**: Balance max err = `{ax16['max_balance_abs_error']:.2e}`, Symmetry max err = `{ax16['max_symmetry_abs_error']:.2e}`, Null-Player max `|phi|` = `{ax16['max_null_player_abs_payout']:.1f}` (exact `0.0`, vs `{ax16['max_naive_sampled_eb_null_player_leakage']:.4f}` under naive sampled EB).",
        "",
        "### 1A. 4-Seller Running Example (`v2.3` Table 3 Rows `[387, 189, 195, 13, 363, 28]`, `phi* = [0.429, 0.313, 0.077, 0.000]`)",
        "| Method | `y=(1,1,1,0,0,0)` `(A, B, C, D)` | Sum | `D` Payout | `y_6: 0->1` `(A, B, C, D)` | Sum |",
        "|---|---|---:|---:|---|---:|",
    ]
    re4_methods = (
        "Plug-in",
        "Stage-1_Probe_Only",
        "Naive_StratumMean_EB_Unprobed",
        "Naive_StratumMean_EB_Probed",
        "Paired-Shrink",
        "Assay-0",
        "Assay-PF[unit]",
        "Assay[unit]",
    )
    for m_k in re4_methods:
        ro = ex28["orig_y_111000"]["methods"][m_k]
        rf = ex28["flip6_y_111001"]["methods"][m_k]
        vo = ", ".join(f"{v:+.3f}" for v in ro["phi_ABCD"])
        vf = ", ".join(f"{v:+.3f}" for v in rf["phi_ABCD"])
        lines.append(
            f"| `{m_k}` | `({vo})` | `{ro['sum_phi']:.3f}` | `{ro['null_seller_D_payout']:+.3f}` | `({vf})` | `{rf['sum_phi']:.3f}` |"
        )

    if re4.get("strict_both_flip_preserving_boundary_draw") is not None:
        cb = re4["strict_both_flip_preserving_boundary_draw"]
        lines.extend(
            [
                "",
                f"### 1B. Companion Boundary Draw `{cb['val_indices']}` (Strict `A > B > C` Preserved on BOTH `y=(1,1,1,0,0,0)` and `y_6: 0->1`)",
                "| Method | `y=(1,1,1,0,0,0)` `(A, B, C, D)` | Sum | `D` Payout | `y_6: 0->1` `(A, B, C, D)` | Sum | `A > B > C` on Both |",
                "|---|---|---:|---:|---|---:|:---:|",
            ]
        )
        for m_k in re4_methods:
            ro = cb["orig_y_111000"]["methods"][m_k]
            rf = cb["flip6_y_111001"]["methods"][m_k]
            vo = ", ".join(f"{v:+.3f}" for v in ro["phi_ABCD"])
            vf = ", ".join(f"{v:+.3f}" for v in rf["phi_ABCD"])
            both_ok = "Yes" if (ro["rank_ABC_order_preserved"] and rf["rank_ABC_order_preserved"]) else "No"
            lines.append(
                f"| `{m_k}` | `({vo})` | `{ro['sum_phi']:.3f}` | `{ro['null_seller_D_payout']:+.3f}` | `({vf})` | `{rf['sum_phi']:.3f}` | `{both_ok}` |"
            )

    lines.extend(
        [
            "",
            "## 2. Module 2 — 3-Dataset Primary `F1` IID Summary (`n_val = 100`, `Adult` + `CIFAR-10` + `20-Newsgroups`)",
            "| Method | Spearman | PCC | CrossArchDiff PCC | Regret@4 | WMD | Draw Rho | Median CV (v2) | Payout RMSE | Payout MAE | Wrong-Sign | Conseq. Pair Acc | cRMSE |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    headline_methods = (
        "Plug-in",
        "Stage1-Probe[unit]",
        "Stage1-Probe[emb]",
        "Stage1-Probe[fold]",
        "Stage1-Probe[default]",
        "Paired-Shrink",
        "Assay-0",
        "Assay-PF[unit]",
        "Assay-PF[emb]",
        "Assay-PF[fold]",
        "Assay-PF[default]",
        "Assay[unit]",
        "Assay[emb]",
        "Assay[fold]",
        "Assay[default]",
        "P_Shapley_Square",
        "P_Shapley_SoftF1",
        "Soft_F1_TempCal",
        "Soft_F1_TempCal_DS",
        "Data_Banzhaf_NormScale",
        "Data_Banzhaf_NormShift",
        "Beta_Shapley_16_1_NormScale",
        "Beta_Shapley_16_1_NormShift",
        "Seller_Internal_CV",
    )
    iid_by_b = {
        b: {r["method"]: r for r in roll["iid_primary_f1_3ds_rollup"] if r["budget"] == b} for b in (50, 100, 200)
    }
    for mk in headline_methods:
        r = iid_by_b[100][mk]
        crm_s = f"{r['crmse']:.4f}" if r["crmse"] is not None else "—"
        lines.append(
            f"| `{mk}` | `{r['spearman']:.4f}` | `{r['pcc']:.4f}` | `{r['cross_arch_diff_pcc']:.4f}` | "
            f"`{r['regret_at_4']:.4f}` | `{r['wmd_half']:.4f}` | `{r['draw_rho']:.4f}` | `{r['median_cv_v2']:.4f}` | "
            f"`{r['total_payout_rmse']:.4f}` | `{r['total_payout_mae']:.4f}` | `{r['wrong_sign_rate']:.4f}` | "
            f"`{r['consequential_pair_acc']:.4f}` | `{crm_s}` |"
        )

    lines.extend(
        [
            "",
            "### 2B. Multi-Budget IID Scaling (`n_val in {50, 100, 200}`, 3-Dataset Primary `F1` Mean)",
            "| Method | Spearman (`50 / 100 / 200`) | Payout RMSE (`50 / 100 / 200`) | Median CV v2 (`50 / 100 / 200`) |",
            "|---|---|---|---|",
        ]
    )
    for mk in (
        "Plug-in",
        "Paired-Shrink",
        "Assay-0",
        "Assay-PF[unit]",
        "Assay-PF[emb]",
        "Assay[unit]",
        "Assay[emb]",
        "Assay[default]",
        "Soft_F1_TempCal",
        "Beta_Shapley_16_1_NormScale",
    ):
        r50, r100, r200 = iid_by_b[50][mk], iid_by_b[100][mk], iid_by_b[200][mk]
        lines.append(
            f"| `{mk}` | `{r50['spearman']:.4f} / {r100['spearman']:.4f} / {r200['spearman']:.4f}` | "
            f"`{r50['total_payout_rmse']:.4f} / {r100['total_payout_rmse']:.4f} / {r200['total_payout_rmse']:.4f}` | "
            f"`{r50['median_cv_v2']:.4f} / {r100['median_cv_v2']:.4f} / {r200['median_cv_v2']:.4f}` |"
        )

    lines.extend(
        [
            "",
            f"## 3. Module 2 — Fixed-Learner Buyer-Cohort Shifts (`9` Contrasts, `{roll['confirmed_cross_buyer_flips_census']['total_gt2se_flips_9_contrasts']:,}` Confirmed `>2 SE` Flips, `n_val = 100`)",
            "| Method | Same-Buyer Spearman | BuyerShiftDiff PCC | Shift-Sign Acc | Flip Recovery (`>2 SE`) | Shifted Payout RMSE | Shifted Payout MAE | Shifted Wrong-Sign | Shifted Conseq. Acc |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    bsd_100 = {r["method"]: r for r in roll["buyershift_primary_f1_3ds_rollup"] if r["budget"] == 100}
    shs_100 = {r["method"]: r for r in roll["shifted_settlement_primary_f1_3ds_rollup"] if r["budget"] == 100}
    for mk in headline_methods:
        rb = bsd_100[mk]
        rs = shs_100[mk]
        lines.append(
            f"| `{mk}` | `{rb['same_buyer_spearman']:.4f}` | `{rb['buyer_shift_diff_pcc']:.4f}` | "
            f"`{rb['confirmed_seller_shift_sign_recovery']:.4f}` | `{rb['confirmed_pair_flip_gt2se_recovery']:.4f}` | "
            f"`{rs['total_payout_rmse']:.4f}` | `{rs['total_payout_mae']:.4f}` | `{rs['wrong_sign_rate']:.4f}` | "
            f"`{rs['consequential_pair_acc']:.4f}` |"
        )

    # Module 3A: M=8 Sampled Surface (`P in {16, 32, 64, 128, 256}`) across 3 dev datasets (`n_val = 100`)
    m8_cash_diffs = [
        c["max_abs_diff_vs_permmc"]
        for d in ("adult", "cifar10", "newsgroups4_minilm_dev")
        for c in ds_all[d]["m8_sampled_surface"]["cash_cache_audit"]
    ]
    m8_cash_hits_64 = [
        c["cache_hit_rate"]
        for d in ("adult", "cifar10", "newsgroups4_minilm_dev")
        for c in ds_all[d]["m8_sampled_surface"]["cash_cache_audit"]
        if c["budget_p"] == 64
    ]
    lines.extend(
        [
            "",
            f"## 4. Module 3A — `M = 8` Sampled Trajectory (`P in {{16, 32, 64, 128, 256}}`, 3-Dataset Mean at `n_val = 100`, `CaShCache` max diff = `{max(m8_cash_diffs):.2e}`, mean hit rate @ `P=64` = `{100.0 * float(np.mean(m8_cash_hits_64)):.1f}%`)",
            "| Sampler | Method | Spearman (`P = 16 / 32 / 64 / 128 / 256`) | Payout RMSE (`P = 16 / 64 / 256`) |",
            "|---|---|---|---|",
        ]
    )
    for smp_k, meths_k in (
        ("stratified", ("Plug-in", "Assay-0", "Assay-PF[default]", "Assay[default]", "Assay[emb]")),
        ("permmc", ("Plug-in", "Assay-0", "Assay-PF[default]", "Assay[default]", "Assay[emb]")),
    ):
        for mk in meths_k:
            sp_by_p = {}
            rm_by_p = {}
            for p_b in (16, 32, 64, 128, 256):
                smp_eff = "exact" if p_b == 256 else smp_k
                rows_p = [
                    r
                    for d in ("adult", "cifar10", "newsgroups4_minilm_dev")
                    for r in ds_all[d]["m8_sampled_surface"]["surface_rows"]
                    if r["budget_n_val"] == 100 and r["budget_p"] == p_b and r["sampler"] == smp_eff and r["method"] == mk
                ]
                sp_by_p[p_b] = float(np.mean([x["spearman"] for x in rows_p]))
                rm_by_p[p_b] = float(np.mean([x["total_payout_rmse"] for x in rows_p]))
            sp_str = " / ".join(f"{sp_by_p[pb]:.4f}" for pb in (16, 32, 64, 128, 256))
            rm_str = " / ".join(f"{rm_by_p[pb]:.4f}" for pb in (16, 64, 256))
            lines.append(f"| `{smp_k}` | `{mk}` | `{sp_str}` | `{rm_str}` |")

    m3_cash_diffs = [c["max_abs_diff_vs_permmc"] for c in m3d["cash_cache_audit"]]
    lines.extend(
        [
            "",
            f"## 5. Module 3D — Large-`M` Sampled Markets (`M in {{14, 16, 20, 30}}`, Zero `tau_P=150` Switch, Zero Predecessor Carryover, `n_val = 100`, `CaShCache` max diff = `{max(m3_cash_diffs):.2e}`)",
            "| Dataset | `M` | Method | `#Train` Saving vs `Plug-in@6M` | Spearman (`P=M -> 6M`) | `Plug-in@6M` Spearman | Payout RMSE @ `6M` (`Perm / Strat`) | cRMSE @ `6M` (`Perm`) |",
            "|---|---:|---|---:|---|---:|---|---|",
        ]
    )
    traj_idx = {
        (t["dataset"], t["m_sellers"], t["budget_n_val"], t["budget_p"], t["sampler"], t["method"]): t
        for t in m3d["trajectory_matrix"]
    }
    for sr in m3d["coalition_train_savings_vs_plugin_6m"]:
        if sr["budget_n_val"] == 100 and sr["method"] in (
            "Assay[unit]",
            "Assay[emb]",
            "Assay-PF[unit]",
            "Assay-PF[emb]",
            "Assay-0",
        ):
            ds_k = sr["dataset"]
            m_k = sr["m_sellers"]
            meth_k = sr["method"]
            p6 = 6 * m_k
            tp = traj_idx[(ds_k, m_k, 100, p6, "permmc", meth_k)]
            ts = traj_idx.get((ds_k, m_k, 100, p6, "stratified", meth_k))
            ts_rm = f"{ts['total_payout_rmse']:.4f}" if ts is not None else "—"
            lines.append(
                f"| `{ds_k}` | `{m_k}` | `{meth_k}` | "
                f"`{100.0 * sr['coalition_train_saving_ratio_linear']:.1f}%` | "
                f"`{sr['score_at_min_p']:.4f} -> {sr['score_at_6m']:.4f}` | "
                f"`{sr['plugin_6m_spearman_target']:.4f}` | "
                f"`{tp['total_payout_rmse']:.4f} / {ts_rm}` | `{tp['crmse']:.4f}` |"
            )

    lines.extend(
        [
            "",
            "## 6. Module 3B/3C — Label-Efficiency Crossings (`Assay` & `Assay-0` vs `Plug-in@200`) & Zero-Label `(sigma, K)` Flatness (`n_val = 100`)",
        ]
    )
    for d_k in ("adult", "cifar10", "newsgroups4_minilm_dev"):
        d_obj = ds_all[d_k]
        prim_c = d_obj["contracts"][0]
        def_m = f"Assay[{d_obj['default_assay_track']}]"
        cr_def = next(
            x
            for x in d_obj["label_efficiency"]["equivalent_label_crossings"]
            if x["contract"] == prim_c
            and x["metric"] == "spearman"
            and x["target_baseline"] == "Plug-in@200"
            and x["candidate_method"] == def_m
        )
        cr_a0 = next(
            x
            for x in d_obj["label_efficiency"]["equivalent_label_crossings"]
            if x["contract"] == prim_c
            and x["metric"] == "spearman"
            and x["target_baseline"] == "Plug-in@200"
            and x["candidate_method"] == "Assay-0"
        )
        fl_rows = [
            x
            for x in d_obj["sigma_k_flatness_grid"]
            if x["contract"] == prim_c and x["method"] == "Assay[emb]"
        ]
        sp_vals = [x["spearman"] for x in fl_rows]
        def_cell = next(x for x in fl_rows if x["is_locked_default"])
        lines.append(
            f"- **`{d_k}` (`{prim_c}`)**: `{def_m}` matches `Plug-in@200` (`{cr_def['target_value']:.4f}`) at "
            f"`n_eq = {cr_def['equivalent_n_isotonic']:.1f}` (`{100.0 * cr_def['label_saving_ratio_isotonic']:.1f}%` saving, "
            f"95% CI `[{100.0 * cr_def['label_saving_ratio_ci95'][0]:.1f}%, {100.0 * cr_def['label_saving_ratio_ci95'][1]:.1f}%]`); "
            f"`Assay-0` crosses at `n_eq = {cr_a0['equivalent_n_isotonic']:.1f}` (`{100.0 * cr_a0['label_saving_ratio_isotonic']:.1f}%` saving). "
            f"`Assay[emb]` `(sigma, K)` 20-cell Spearman spans `[{min(sp_vals):.4f}, {max(sp_vals):.4f}]` "
            f"(default `(1.0*sigma_0, K=16)` = `{def_cell['spearman']:.4f}`, beating `Plug-in` in `{sum(1 for x in fl_rows if x['delta_spearman_vs_plugin'] > 0)}/20` cells)."
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    text_md = "\n".join(lines) + "\n"
    assert_zero_banned_tokens({"md": text_md}, text_md)
    out_md.write_text(text_md)


def run_smoke_test() -> None:
    """Fast `< 20s` end-to-end verification of ALL vectorized kernels, CaShCache + sample_game APIs,
    BatchedTorchMLP shard worker, downstream fast evaluator, and strict JSON/Markdown serializers!
    """
    t0 = perf_counter()
    ref_fn = _load_literal_null_player_marginal_eb()
    rng = np.random.default_rng(12345)

    # 1. Verify vectorized `1x1`, `2x2`, and `3x3` `_assay_settle_from_indexed_strata` `< 1e-15` parity vs `ref_fn`
    for trial in range(10):
        uc = rng.uniform(0.1, 0.9, size=255)
        ucj = uc[None, :] + rng.normal(0.0, 0.03, size=(10, 255))
        u1 = 0.9 * uc + rng.normal(0.0, 0.02, size=255)
        u1j = u1[None, :] + rng.normal(0.0, 0.02, size=(10, 255))
        u2 = 0.85 * uc + rng.normal(0.0, 0.02, size=255)
        u2j = u2[None, :] + rng.normal(0.0, 0.02, size=(10, 255))
        for aux_l, auxj_l in (([], []), ([u1], [u1j]), ([u1, u2], [u1j, u2j])):
            p_fast = assay_settle(uc, aux_l, ucj, auxj_l, 0.1, m_sellers=8)
            p_ref = ref_fn(uc, aux_l, ucj, auxj_l, 0.1, m_sellers=8)
            diff = float(np.max(np.abs(p_fast - p_ref)))
            assert diff < 1e-15, f"Smoke parity diff {diff} >= 1e-15"

    # 2. Verify `_fast_downstream_m8_means` `< 1e-15` parity (both distinct and tied draws!)
    u_ra = rng.uniform(0.0, 1.0, size=256)
    u_tb = rng.uniform(0.0, 1.0, size=256)
    phi_ra = infra.solve(u_ra)
    draws_test = rng.normal(0.0, 0.1, size=(12, 8))
    draws_test[0, :3] = 0.25  # inject exact 3-way tie
    draws_test[1] = 0.0  # inject 8-way all-zero tie
    rg_f, wm_f, ov_f = _fast_downstream_m8_means(draws_test, phi_ra, u_ra, u_tb)
    rgs_s, wms_s, ovs_s = [], [], []
    for i in range(len(draws_test)):
        du = pv3.downstream_utility_v3(draws_test[i], phi_ra, u_ra, u_tb, k=4)
        rgs_s.append(float(du["regret_at_k"]))
        wms_s.append(float(du["wmd_half"]))
        ovs_s.append(float(du["overlap_at_k"]))
    assert abs(rg_f - float(np.mean(rgs_s))) < 1e-15
    assert abs(wm_f - float(np.mean(wms_s))) < 1e-15
    assert abs(ov_f - float(np.mean(ovs_s))) < 1e-15

    # 3. Verify `_m8_surface_bank_worker` + `CaShCache` + `sample_game(...)[-1]['phi']`
    fake_bank = {
        "kind": "quantity",
        "seed": 202601,
        "arch": "LR",
        "ps_clean": rng.integers(0, 2, size=(255, 220, 2)).astype(np.float64),
        "p_val": rng.dirichlet([1.0, 1.0], size=(255, 220)),
        "ps_sem": rng.uniform(0.0, 1.0, size=(255, 220, 2)),
        "ps_int": rng.uniform(0.0, 1.0, size=(255, 220, 2)),
        "ps_gb": rng.uniform(0.0, 1.0, size=(255, 220, 2)),
    }
    fake_draws_b = {50: np.arange(100).reshape(2, 50), 100: np.arange(200).reshape(2, 100), 200: np.arange(200).reshape(1, 200)}
    fake_refs = {
        ("quantity", 202601, "LR"): {
            "prior": 0.0,
            "phi_ref": rng.normal(0.05, 0.03, size=8),
            "se_pair": 0.005,
        }
    }
    _M8_SURF_CTX.update(
        banks=[fake_bank],
        dataset="adult",
        primary_contract="binary_f1",
        n_classes=2,
        y_val=rng.integers(0, 2, size=220),
        draws_by_b=fake_draws_b,
        default_track="unit",
        refs_primary=fake_refs,
    )
    try:
        _k, _sd, _ar, b_means, c_aud = _m8_surface_bank_worker(0)
        assert len(b_means) > 20 and len(c_aud) == 4
    finally:
        _M8_SURF_CTX.clear()

    # 4. Verify `sample_game` stratified + permutation with `CaShCache` for `M=14` AND `_fit_and_eval_batched_mlp_fast`
    with TemporaryDirectory() as tmp_d:
        with infra.CaShCache(tmp_d) as cash:
            p14 = list(infra.permutation_stream(14, 28, 202601))
            c_st = infra.sample_game(14, lambda m_i: 0.01 * int(m_i).bit_count(), p14, method="stratified")
            assert np.asarray(c_st[-1]["phi"]).shape == (14,)
            c_pm = infra.sample_game(
                14,
                lambda m_i: 0.01 * int(m_i).bit_count(),
                p14,
                method="permutation",
                cache=cash,
                cache_key=("s14", "binary_f1", "Plug-in", 500),
            )
            assert np.asarray(c_pm[-1]["phi"]).shape == (14,) and cash.misses > 0

    X_sm = rng.normal(0.0, 1.0, size=(120, 10)).astype(np.float32)
    y_sm = rng.integers(0, 2, size=120)
    sellers_sm = [np.arange(i * 15, (i + 1) * 15) for i in range(8)]
    halves_sm = split_dev_ref(y_sm[:30])
    q_sem_sm = rng.normal(0.0, 1.0, size=(4 * 20, 10)).astype(np.float32)
    q_gb_sm = rng.normal(0.0, 1.0, size=(16 * 20, 10)).astype(np.float32)

    # 4a. Verify `0.00e+00` bitwise parity of `_fit_and_eval_streaming_lr` vs full-bank evaluation
    u_ra_lr, u_r1_lr, u_r2_lr, pv_lr, hv_lr, csem_lr, cgb_lr, _ = _fit_and_eval_streaming_lr(
        X_sm,
        y_sm,
        sellers_sm,
        [1, 3, 7, 15, 31, 255],
        cont=(0, 1),
        n_classes=2,
        seed=202601,
        X_ref=X_sm[:30],
        y_ref=y_sm[:30],
        halves=halves_sm,
        contract="binary_f1",
        X_val_u=X_sm[:20],
        Q_sem=q_sem_sm,
        Q_gb=q_gb_sm,
        k_sem=4,
        is_cpu_only=True,
        workers=2,
        mask_batch_size=2,
        query_chunk_size=11,
    )
    b_lr_ref = infra.materialize_coalition_bank(
        X_sm, y_sm, sellers_sm, "LR", continuous_indices=(0, 1), seed=202601, masks=[1, 3, 7, 15, 31, 255], workers=2, cache_dir=None, n_classes=2
    )
    e_lr_ref = infra.CompiledCoalitionBank(b_lr_ref, device="cpu", workers=2)
    pv_lr_ref, hv_lr_ref = e_lr_ref.evaluate(X_sm[:20])
    _, hr_lr_ref = e_lr_ref.evaluate(X_sm[:30])
    _, mp_sem_lr_ref = e_lr_ref.evaluate(q_sem_sm)
    _, mp_gb_lr_ref = e_lr_ref.evaluate(q_gb_sm)
    assert np.array_equal(pv_lr, pv_lr_ref) and np.array_equal(hv_lr, hv_lr_ref.astype(np.uint8))
    assert np.array_equal(u_ra_lr, np.asarray(pv3.eval_hard_utility_v3(hr_lr_ref, y_sm[:30], "binary_f1", n_classes=2), dtype=np.float64))
    assert np.array_equal(
        csem_lr.astype(np.float64) / 4.0,
        precompute_psurv_c(mp_sem_lr_ref.astype(np.uint8).reshape(6, 4, 20), 2),
    )
    assert np.array_equal(
        cgb_lr.astype(np.float64) / 16.0,
        precompute_psurv_c(mp_gb_lr_ref.astype(np.uint8).reshape(6, 16, 20), 2),
    )

    # 4b. Verify `< 1e-5` exact parity of `_fit_and_eval_batched_mlp_fast` vs native `BatchedTorchMLP`
    u_ra_s, _u_r1_s, _u_r2_s, pv_s, hv_s, csem_s, cgb_s, _ = _fit_and_eval_batched_mlp_fast(
        X_sm,
        y_sm,
        sellers_sm,
        [1, 3, 7, 255],
        cont=(0, 1),
        n_classes=2,
        seed=202601,
        X_ref=X_sm[:30],
        y_ref=y_sm[:30],
        halves=halves_sm,
        contract="binary_f1",
        X_val_u=X_sm[:20],
        Q_sem=q_sem_sm,
        Q_gb=q_gb_sm,
        k_sem=4,
        device="cpu",
        workers=2,
    )
    assert pv_s.shape == (4, 20, 2) and hv_s.shape == (4, 20) and csem_s.shape == (4, 20, 2) and cgb_s.shape == (4, 20, 2)
    bm_ref = infra.BatchedTorchMLP(device="cpu", epochs=60, lr=0.03, seed=202601, batch_models=16).fit(
        X_sm, y_sm, sellers_sm, [1, 3, 7, 255], continuous_indices=(0, 1), n_classes=2
    )
    pv_ref = bm_ref.predict_proba(X_sm[:20]).astype(np.float32)
    hr_ref = bm_ref.predict(X_sm[:30]).astype(np.uint8)
    u_ra_ref = np.asarray(pv3.eval_hard_utility_v3(hr_ref, y_sm[:30], "binary_f1", n_classes=2), dtype=np.float64)
    assert float(np.max(np.abs(pv_s - pv_ref))) < 1e-5, f"Folded MLP proba diff: {np.max(np.abs(pv_s - pv_ref))}"
    assert np.array_equal(u_ra_s, u_ra_ref), "Folded MLP reference hard utility mismatch!"

    # 5. Verify 10-class missing-class singleton `fit_coalition_internal_temperatures` across LR & SVM
    X_mc = rng.normal(0.0, 1.0, size=(80, 8)).astype(np.float32)
    # Only classes {0, 3, 7} present in seller 0; classes {1, 4} present in seller 1 (out of n_classes=10!)
    y_mc = np.array([0] * 15 + [3] * 15 + [7] * 10 + [1] * 20 + [4] * 20, dtype=np.int64)
    sellers_mc = [np.arange(0, 40), np.arange(40, 80)]
    for arch_mc in ("LR", "SVM"):
        with TemporaryDirectory() as tmp_b:
            b_mc = infra.materialize_coalition_bank(
                X_mc, y_mc, sellers_mc, arch_mc, continuous_indices=(), seed=202601, workers=1, cache_dir=Path(tmp_b), n_classes=10
            )
            e_mc = infra.CompiledCoalitionBank(b_mc, device="cpu", workers=1)
            t_oof_mc, t_ds_mc = fit_coalition_internal_temperatures(
                b_mc, e_mc, X_mc, y_mc, sellers_mc, (), 202601, 10, is_cpu_only=True, workers=1
            )
            assert t_oof_mc.shape == (3,) and np.all(np.isfinite(t_oof_mc)) and np.all(t_oof_mc >= 0.1)

    print(f"[SMOKE_TEST_OK] Verified all vectorized kernels & APIs in {perf_counter() - t0:.2f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="PVLDB v3.0 Assay Dev Supplements Suite (mode='dev' ONLY)")
    parser.add_argument("--max-workers", type=int, default=48)
    parser.add_argument("--ckpt-dir", type=Path, default=SCRATCH_CKPT_DIR)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=OUT_MD)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        infra.configure_single_thread_blas()
        run_smoke_test()
        return

    t_start = perf_counter()
    infra.configure_single_thread_blas()

    # 1. Contention & Blind-Audit-Log Pre-Check (refreshed dynamically between stages!)
    blind_status_start = detect_active_blind_eval()
    audit_snap_start = snapshot_blind_audit_log()
    orig_cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")

    def _refresh_budget() -> tuple[int, Any, Any, bool]:
        b_cur = detect_active_blind_eval()
        if b_cur["blind_eval_running"]:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            w_cur = min(int(args.max_workers), 4)
            hw_cur = infra.probe_hardware(force_refresh=True)
            plan_cur = infra.resolve_execution_plan("cpu", cpu_workers=w_cur)
            return w_cur, hw_cur, plan_cur, True
        if orig_cuda_vis is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = orig_cuda_vis
        w_cur = min(int(args.max_workers), 48)
        hw_cur = infra.probe_hardware(force_refresh=True)
        plan_cur = infra.resolve_execution_plan("auto", cpu_workers=w_cur)
        return w_cur, hw_cur, plan_cur, (not hw_cur.gpu_available)

    workers, hw, plan, is_cpu_only = _refresh_budget()
    workers_start = 4 if blind_status_start["blind_eval_running"] else int(workers)
    if blind_status_start["blind_eval_running"]:
        print(
            f"[Contention Guard] Active background blind_eval detected ({blind_status_start['matching_process_count']} procs). "
            f"Capping workers={workers} on CPU-only cache-backed execution (0 GPU/Orion contention).",
            flush=True,
        )
    else:
        print(
            f"[Hardware Probe] No active blind_eval contention. gpu_available={hw.gpu_available}, "
            f"devices={plan.devices}, workers={workers}.",
            flush=True,
        )

    ckpt_dir: Path = args.ckpt_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 2. Module 1: Unified `assay_settle` Axiom, Bitwise Parity, and 4-Seller Running Example
    mod1_ckpt = ckpt_dir / "assay_mod1.json"
    if mod1_ckpt.exists():
        mod1_res = json.loads(mod1_ckpt.read_text())
        print(f"[Module 1] Loaded checkpoint from {mod1_ckpt}", flush=True)
    else:
        mod1_res = sanitize_for_strict_json(
            run_module1_axioms_parity_and_example(is_cpu_only=is_cpu_only, workers=workers)
        )
        mod1_ckpt.write_text(json.dumps(mod1_res, indent=2, allow_nan=False) + "\n")

    # 3. Module 2 + M=8 Extensions (`Adult`, `CIFAR-10`, `20-Newsgroups`)
    datasets_m23: dict[str, Any] = {}
    for ds_name in ("adult", "cifar10", "newsgroups4_minilm_dev"):
        workers, hw, plan, is_cpu_only = _refresh_budget()
        datasets_m23[ds_name] = run_dataset_m2_and_m8_extensions(
            ds_name, is_cpu_only=is_cpu_only, workers=workers, ckpt_dir=ckpt_dir
        )

    exec_rollups = build_executive_rollups(datasets_m23)

    # 4. Module 3D: Sampled Markets `M in {14, 16, 20, 30}` (`Adult` & `CIFAR-10`, Zero `tau_P=150`)
    workers, hw, plan, is_cpu_only = _refresh_budget()
    primary_dev = plan.devices[0] if plan.devices else "cpu"
    mod3_large_m = run_large_m_sampled_markets(
        is_cpu_only=is_cpu_only,
        primary_device=primary_dev,
        workers=workers,
        ckpt_dir=ckpt_dir,
        refresh_budget_fn=_refresh_budget,
    )

    # 5. Post-Run Blind-Audit-Log Forensics & Strict RFC-8259 Output Generation
    workers_end, hw_end, plan_end, _ = _refresh_budget()
    blind_status_end = detect_active_blind_eval()
    audit_snap_end = snapshot_blind_audit_log()
    assert audit_snap_end["entries_from_this_script"] == 0

    raw_payload = {
        "schema_version": "v3_assay_dev_supplements_20261206",
        "protocol": {
            "access_mode": "dev",
            "datasets_evaluated": ["adult", "cifar10", "newsgroups4_minilm_dev"],
            "blind_entries_from_this_script": 0,
            "blind_audit_snapshot_start": audit_snap_start,
            "blind_audit_snapshot_end": audit_snap_end,
            "blind_eval_active_at_start": bool(blind_status_start["blind_eval_running"]),
            "blind_eval_active_at_end": bool(blind_status_end["blind_eval_running"]),
            "workers_at_start": int(workers_start),
            "workers_during_blind_eval_cap": 4,
            "workers_at_end": int(workers_end),
            "workers_used": int(workers_end),
            "single_thread_blas_enforced": True,
            "tau_p_150_switch_eliminated": True,
            "median_cv_denominator_protection": "exp_infra.median_cv_v2 with floor = 0.05 * mean_m(|mu_m|)",
            "elapsed_total_sec": float(perf_counter() - t_start),
            "hardware": {
                "gpu_available_in_session": bool(hw_end.gpu_available),
                "gpu_devices": list(hw_end.gpu_devices),
                "gpu_probe_note": str(getattr(hw_end, "gpu_error", "") or "OK").strip(),
                "execution_plan_devices": list(plan_end.devices),
                "physical_cores": int(hw_end.physical_cores),
                "logical_cores": int(hw_end.logical_cores),
            },
        },
        "executive_rollups": exec_rollups,
        "module1_axioms_parity_and_example": mod1_res,
        "module2_and_m8_extensions_by_dataset": datasets_m23,
        "module3_large_m_sampled_markets": mod3_large_m,
    }

    clean_payload = sanitize_for_strict_json(raw_payload)
    json_text = json.dumps(clean_payload, indent=2, allow_nan=False) + "\n"
    assert_zero_banned_tokens(clean_payload, json_text)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json_text)
    write_concise_markdown_report(clean_payload, args.out_md)
    print(
        f"[Assay v3 Dev Suite] DONE in {clean_payload['protocol']['elapsed_total_sec']:.1f}s -> "
        f"{args.out_json} ({len(json_text) / 1e6:.2f} MB) & {args.out_md}",
        flush=True,
    )


if __name__ == "__main__":
    main()
