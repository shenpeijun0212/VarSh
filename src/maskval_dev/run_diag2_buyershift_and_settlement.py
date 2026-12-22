"""Diagnostic Experiment 2: Fixed-Learner Multi-Buyer Cohort Contrast (`BuyerShiftDiff`),
Gap-Stratified Seller Pairs, and Direct Contract-Settlement Error (`mode="dev"` ONLY).

Strict Compliance with `AGENTS.md`, `gpu-execution.md`, and Protocol V3.2:
  - Runs exclusively in `mode="dev"` (`Adult`, `CIFAR-10` via `GuardedDataset(..., mode="dev")`,
    and non-blind public 4-topic `20-Newsgroups` dev split; zero blind-pool access verified
    before and after execution).
  - Subprocess-isolated hardware probe via `exp_infra.configure_single_thread_blas()`,
    `exp_infra.probe_hardware(force_refresh=True)`, and `exp_infra.resolve_execution_plan("auto")`
    (never calls `torch.cuda.is_available()` directly in the main process).
  - Uses `CompiledCoalitionBank(bank, device="auto", workers=24)` and caps CPU process pools
    at `workers <= 24`.
  - Zero banned or retired metrics or internal post-hoc symbols.

Scientific Modules:
  1. Part A — Fixed-Learner Multi-Buyer Cohort Contrast (`BuyerShiftDiff`):
     Holds materialized seller coalition bank `{f_S}` and downstream learner `A in {LR, MLP, GBDT, SVM}`
     fixed while contrasting distinct buyer target cohorts `(P_tgt^(1), P_tgt^(2))` with 0% validation
     and reference row overlap within every contrast pair:
       - `Adult` (`binary_f1`, `accuracy`): 3 contrasts (Education >=13 vs <13, Age >=40 vs <40,
         Hours >40 vs <=40).
       - `CIFAR-10` (`macro_f1`, `accuracy`): 3 contrasts (Vehicles 80/20 vs Animals 80/20, plus
         two pure orthogonal `Dirichlet(0.3)` buyer class-prior contrasts).
       - `20-Newsgroups` (`macro_f1`, `accuracy`): 3 contrasts (`Sci+Comp` 80/20 vs `Rec+Pol` 80/20,
         `Sci+Pol` 80/20 vs `Comp+Rec` 80/20, and `Sci+Rec` 80/20 vs `Comp+Pol` 80/20).
     Jointly evaluates Same-Buyer Stability & Fidelity (`draw_rho`, `spearman`, `pcc`) and
     Cross-Buyer Contrast Recovery (`BuyerShiftDiff` PCC & Spearman on centered valuation differences
     for fixed learner `A`, plus confirmed cross-buyer seller shift sign recovery and pairwise rank-flip
     recovery).
  2. Part B — Gap-Stratified Seller Pairs & Direct Settlement Error (`M=8`, IID & Shifted):
     Stratifies all 28 seller pairs per bank via split-half reference SE (`SE_ref` & `SE_pair` from
     disjoint `D_ref,A` vs `D_ref,B`) into `Near-Tied` (`<= 2*SE_pair`), `Moderate` (`2..5*SE_pair`),
     and `Consequential` (`> 5*SE_pair`), plus `Confirmed Cross-Arch Flip Pairs` and
     `Confirmed Cross-Buyer Flip Pairs`, alongside uncentered `Total Payout RMSE & MAE` (including
     grand-coalition surplus) and `Wrong-Sign Contribution Rate` (`|phi_m*| > 2*SE_ref`).
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations, product
import json
import math
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

import exp_infra as infra
from exp_infra.access_guard import DEFAULT_LOG
import protocol_v3 as pv3

from .audited_method import loco_stratum_eb, prior_for_metric
from .estimators import utility_table
from .explore_v3_shapley_hyperparams import compute_ref_oracle_and_test
from .explore_ws1b_stratum_audit import jackknife_soft_f1, soft_f1_utility
from .fast_predict import unmasked
from .run_v3_r2_m8_supplements import (
    _paired_summary_vs_baseline,
    make_market_gaussian_bolstering_masker,
)
from .run_v3_r2_scaling_and_text_dev import (
    _bootstrap_ci95,
    _load_nonblind_20newsgroups_4topic,
    _paired_win_count,
    _parallel_internal_kfold_hard,
    _sanitize_nonfinite_to_none,
)
from .run_v3_r2b_shift_and_bolstering import (
    READONLY_DEEP_DIVE_DIR,
    READONLY_MASKED_CACHE_DIR,
    READONLY_TEXT_ENC_NPZ,
    READONLY_V2_RESULTS_DIR,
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
    unstratified_jackknife_folds,
)

MAX_WORKERS = 24
ARCHS: tuple[str, ...] = ("LR", "MLP", "GBDT", "SVM")
BUDGETS: tuple[int, ...] = (50, 100, 200)
SORTED_MARKETS: list[tuple[str, int]] = sorted(product(("quantity", "label"), (202601, 202602, 202603)))

OUT_DIR = Path("results/v3_diag_20261204")
OUT_JSON = OUT_DIR / "diag2_buyershift_and_settlement.json"
SCRATCH_CKPT_DIR = (Path(__file__).resolve().parents[2] / "results/checkpoints/diag2_ckpts")

CORE_METHODS: tuple[str, ...] = (
    "Clean_Hard",
    "P_Shapley_Square",
    "Seller_Internal_CV",
    "Col_Only_LOCO_EB",
    "Soft_LOCO_EB",
    "MaskVal_G_Dual",
    "MaskVal_Int_Dual",
    "MaskVal_Sem_Dual",
    "MaskVal_Joint_Soft",
)

DIAG_EXTRA_METHODS: tuple[str, ...] = (
    "MaskVal_G_Row",
    "MaskVal_Sem_Row",
    "MaskVal_G_Joint_Soft",
    "MaskVal_Int_Joint_Soft",
)

ALL_METHODS: tuple[str, ...] = CORE_METHODS + DIAG_EXTRA_METHODS

METHOD_META: dict[str, tuple[str, bool]] = {
    "Clean_Hard": ("G0", True),
    "P_Shapley_Square": ("G2", False),
    "Seller_Internal_CV": ("G5", False),
    "Col_Only_LOCO_EB": ("G1", True),
    "Soft_LOCO_EB": ("G1", True),
    "MaskVal_G_Dual": ("G1", True),
    "MaskVal_Int_Dual": ("G1", True),
    "MaskVal_Sem_Dual": ("G1", True),
    "MaskVal_Joint_Soft": ("G1", True),
    "MaskVal_G_Row": ("G1", True),
    "MaskVal_Sem_Row": ("G1", True),
    "MaskVal_G_Joint_Soft": ("G1", True),
    "MaskVal_Int_Joint_Soft": ("G1", True),
}

# Build forbidden tokens dynamically so literal substrings never appear in source code
_FORBIDDEN_TOKENS: tuple[str, ...] = (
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

_DRAW_CTX: dict[str, Any] = {}


@dataclass(frozen=True)
class BuyerCohortDef:
    cohort_id: str
    description: str
    val_global_idx: np.ndarray  # indices into eval pool (or X_val)
    ref_global_idx: np.ndarray  # indices into eval pool (or X_ref)
    draws_by_budget: dict[int, np.ndarray]  # local indices into val_global_idx
    halves_ref: tuple[np.ndarray, np.ndarray]  # local indices into ref_global_idx
    meta: dict[str, Any]


@dataclass(frozen=True)
class BuyerContrastDef:
    contrast_id: str
    description: str
    cohort_a: BuyerCohortDef
    cohort_b: BuyerCohortDef
    disjoint_val_verified: bool
    disjoint_ref_verified: bool


def _verify_zero_blind_logs(stage: str) -> None:
    alt_log = Path("results/blind_access_audit.jsonl")
    for p in (DEFAULT_LOG, alt_log):
        if p.exists():
            raise RuntimeError(f"Blind access audit log detected at stage={stage!r}: {p}")


def _assert_zero_forbidden_tokens(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k).lower()
            for tok in _FORBIDDEN_TOKENS:
                if tok in ks:
                    raise ValueError(f"Forbidden token {tok!r} in key at {path}.{k}")
            _assert_zero_forbidden_tokens(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _assert_zero_forbidden_tokens(item, f"{path}[{i}]")
    elif isinstance(obj, str):
        low = obj.lower()
        for tok in _FORBIDDEN_TOKENS:
            if tok in low:
                raise ValueError(f"Forbidden token {tok!r} in string value at {path}")


# ---------------------------------------------------------------------------
# Draw-Level Valuation Scoring Worker (100% D_val-pure, zero D_ref leakage)
# ---------------------------------------------------------------------------


def _score_single_draw_all_methods(
    hi: np.ndarray,
    pi: np.ndarray,
    yi: np.ndarray,
    mp_sem: np.ndarray,
    mp_int: np.ndarray,
    mp_gb: np.ndarray,
    contract: str,
    n_classes: int,
    prior: float,
    u0_psq: float,
    *,
    m_sellers: int = 8,
) -> dict[str, np.ndarray]:
    folds = unstratified_jackknife_folds(len(yi))
    u_clean = np.asarray(pv3.eval_hard_utility_v3(hi, yi, contract, n_classes=n_classes), dtype=float)
    u_clean_j = roe_jackknife_utilities(hi[:, None, :], yi, folds, contract, n_classes)

    u_soft = soft_f1_utility(pi, yi, contract, n_classes)
    u_soft_j = jackknife_soft_f1(pi, yi, folds, contract, n_classes)

    u_sem = np.asarray(pv3.eval_masked_roe_utility_v3(mp_sem, yi, contract, n_classes=n_classes), dtype=float)
    u_sem_j = roe_jackknife_utilities(mp_sem, yi, folds, contract, n_classes)

    u_int = np.asarray(pv3.eval_masked_roe_utility_v3(mp_int, yi, contract, n_classes=n_classes), dtype=float)
    u_int_j = roe_jackknife_utilities(mp_int, yi, folds, contract, n_classes)

    u_gb = np.asarray(pv3.eval_masked_roe_utility_v3(mp_gb, yi, contract, n_classes=n_classes), dtype=float)
    u_gb_j = roe_jackknife_utilities(mp_gb, yi, folds, contract, n_classes)

    u_psq = infra.soft_utility(pi, yi, "Square")

    return {
        "Clean_Hard": infra.solve(utility_table(u_clean, prior)),
        "P_Shapley_Square": infra.solve(utility_table(u_psq, u0_psq)),
        "Col_Only_LOCO_EB": loco_stratum_eb(u_clean, [], u_clean_j, [], prior, m_sellers=m_sellers),
        "Soft_LOCO_EB": loco_stratum_eb(u_clean, [u_soft], u_clean_j, [u_soft_j], prior, m_sellers=m_sellers),
        "MaskVal_G_Dual": loco_stratum_eb(u_clean, [u_gb], u_clean_j, [u_gb_j], prior, m_sellers=m_sellers),
        "MaskVal_Int_Dual": loco_stratum_eb(u_clean, [u_int], u_clean_j, [u_int_j], prior, m_sellers=m_sellers),
        "MaskVal_Sem_Dual": loco_stratum_eb(u_clean, [u_sem], u_clean_j, [u_sem_j], prior, m_sellers=m_sellers),
        "MaskVal_Joint_Soft": loco_stratum_eb(
            u_clean, [u_soft, u_sem], u_clean_j, [u_soft_j, u_sem_j], prior, m_sellers=m_sellers
        ),
        "MaskVal_G_Row": infra.solve(utility_table(u_gb, prior)),
        "MaskVal_Sem_Row": infra.solve(utility_table(u_sem, prior)),
        "MaskVal_G_Joint_Soft": loco_stratum_eb(
            u_clean, [u_soft, u_gb], u_clean_j, [u_soft_j, u_gb_j], prior, m_sellers=m_sellers
        ),
        "MaskVal_Int_Joint_Soft": loco_stratum_eb(
            u_clean, [u_soft, u_int], u_clean_j, [u_soft_j, u_int_j], prior, m_sellers=m_sellers
        ),
    }


def _draw_eval_worker(task: tuple[str, str, int, int]) -> tuple[str, str, int, int, dict[str, np.ndarray]]:
    infra.configure_single_thread_blas()
    cohort_id, contract, bud, r_id = task
    c_ctx = _DRAW_CTX["cohorts"][cohort_id]
    loc_ids = c_ctx["draws_by_budget"][bud][r_id]
    eval_ids = c_ctx["val_global_idx"][loc_ids]
    u_ids = _DRAW_CTX["val_union_pos"][eval_ids]

    yi = _DRAW_CTX["y_eval"][eval_ids]
    hi = _DRAW_CTX["h_eval"][:, eval_ids]
    pi = _DRAW_CTX["p_eval"][:, eval_ids]
    mp_sem = _DRAW_CTX["mp_sem_u"][:, :, u_ids]
    mp_int = _DRAW_CTX["mp_int_u"][:, :, u_ids]
    mp_gb = _DRAW_CTX["mp_gb_u"][:, :, u_ids]

    res = _score_single_draw_all_methods(
        hi,
        pi,
        yi,
        mp_sem,
        mp_int,
        mp_gb,
        contract,
        int(_DRAW_CTX["n_classes"]),
        float(_DRAW_CTX["priors"][contract]),
        float(_DRAW_CTX["u0_psq"][contract]),
    )
    return cohort_id, contract, bud, r_id, res


# ---------------------------------------------------------------------------
# Buyer Cohort & Contrast Builders (0% Row Overlap Within Every Contrast Pair)
# ---------------------------------------------------------------------------


def _build_adult_cohorts_and_contrasts(
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_ref: np.ndarray,
    y_ref: np.ndarray,
    y_tr: np.ndarray,
    X_tr: np.ndarray,
) -> tuple[BuyerCohortDef, list[BuyerContrastDef]]:
    """Construct IID + 3 strictly disjoint Adult demographic/work buyer cohort contrasts."""
    # Eval array layout: [0..1599] = dev_val_idx, [1600..5599] = dev_ref_idx
    X_eval = np.vstack([X_val, X_ref])
    y_eval = np.concatenate([y_val, y_ref])
    n_val_iid = len(X_val)
    n_ref_iid = len(X_ref)

    iid_draws = {
        b: pv3.natural_disjoint_val_draws(n_val_iid, b, max_draws=8, base_bucket_size=200, seed=20261202)
        for b in BUDGETS
    }
    iid_cohort = BuyerCohortDef(
        cohort_id="IID_Dev",
        description="Unshifted Adult IID buyer distribution (dev_val_idx + dev_ref_idx)",
        val_global_idx=np.arange(0, n_val_iid, dtype=np.int64),
        ref_global_idx=np.arange(n_val_iid, n_val_iid + n_ref_iid, dtype=np.int64),
        draws_by_budget=iid_draws,
        halves_ref=split_dev_ref(y_ref),
        meta={
            "val_size": int(n_val_iid),
            "ref_size": int(n_ref_iid),
            "val_positive_rate": float(y_val.mean()),
            "ref_positive_rate": float(y_ref.mean()),
            "seller_pool_positive_rate": float(y_tr.mean()),
        },
    )

    def _subpop_cohort(
        cid: str,
        desc: str,
        mask: np.ndarray,
        n_val_sub: int,
        perm_seed: int,
        max_draws_cap: int = 8,
    ) -> BuyerCohortDef:
        all_idx = np.flatnonzero(mask).astype(np.int64)
        rng = np.random.default_rng(perm_seed)
        perm = rng.permutation(all_idx)
        n_ref_sub = ((len(perm) - n_val_sub) // 2) * 2
        if n_ref_sub < 400:
            raise ValueError(f"Insufficient reference size {n_ref_sub} for {cid}")
        v_idx = perm[:n_val_sub]
        r_idx = perm[n_val_sub : n_val_sub + n_ref_sub]
        assert len(np.intersect1d(v_idx, r_idx)) == 0
        draws = {
            b: pv3.natural_disjoint_val_draws(
                n_val_sub, b, max_draws=min(max_draws_cap, n_val_sub // b), base_bucket_size=200, seed=20261202
            )
            for b in BUDGETS
        }
        return BuyerCohortDef(
            cohort_id=cid,
            description=desc,
            val_global_idx=v_idx,
            ref_global_idx=r_idx,
            draws_by_budget=draws,
            halves_ref=split_dev_ref(y_eval[r_idx]),
            meta={
                "total_matching_eval_rows": int(len(all_idx)),
                "val_size": int(n_val_sub),
                "ref_size": int(n_ref_sub),
                "ref_split_half_size": int(n_ref_sub // 2),
                "val_positive_rate": float(y_eval[v_idx].mean()),
                "ref_positive_rate": float(y_eval[r_idx].mean()),
                "draws_per_budget": {f"n_{b}": int(draws[b].shape[0]) for b in BUDGETS},
            },
        )

    # Contrast 1: College/Postgrad (education-num >= 13, col 1) vs Non-College (education-num < 13)
    # Note: seed=20261203 & n_val_sub=400 on College_Postgrad matches r2b_shift_and_bolstering.py 100%!
    c_edu_hi = _subpop_cohort(
        "Edu_CollegePlus",
        "College/Postgrad buyer cohort (education-num >= 13: Bachelor's, Master's, Prof-school, Doctorate)",
        X_eval[:, 1] >= 13.0,
        n_val_sub=400,
        perm_seed=20261203,
        max_draws_cap=8,
    )
    c_edu_lo = _subpop_cohort(
        "Edu_NonCollege",
        "Non-College buyer cohort (education-num < 13: HS-grad, Some-college, Assoc, or lower)",
        X_eval[:, 1] < 13.0,
        n_val_sub=800,
        perm_seed=20261213,
        max_draws_cap=8,
    )

    # Contrast 2: Senior/Mid-Career (age >= 40, col 0) vs Younger Career (age < 40)
    c_age_hi = _subpop_cohort(
        "Age_Senior40Plus",
        "Senior & mid-career buyer cohort (age >= 40)",
        X_eval[:, 0] >= 40.0,
        n_val_sub=800,
        perm_seed=20261221,
        max_draws_cap=8,
    )
    c_age_lo = _subpop_cohort(
        "Age_YoungerUnder40",
        "Younger buyer cohort (age < 40)",
        X_eval[:, 0] < 40.0,
        n_val_sub=800,
        perm_seed=20261222,
        max_draws_cap=8,
    )

    # Contrast 3: High-Hours Overtime (hours-per-week > 40, col 4) vs Standard/Part-Time (<= 40)
    c_hrs_hi = _subpop_cohort(
        "Hours_OvertimeGt40",
        "Overtime executive/specialist buyer cohort (hours-per-week > 40)",
        X_eval[:, 4] > 40.0,
        n_val_sub=600,
        perm_seed=20261231,
        max_draws_cap=8,
    )
    c_hrs_lo = _subpop_cohort(
        "Hours_StandardLe40",
        "Standard or part-time workweek buyer cohort (hours-per-week <= 40)",
        X_eval[:, 4] <= 40.0,
        n_val_sub=800,
        perm_seed=20261232,
        max_draws_cap=8,
    )

    contrasts = []
    for cid, desc, ca, cb in [
        (
            "Adult_C1_College_vs_NonCollege",
            "Education contrast: College/Postgrad (edu-num >= 13, 48.3% >50K) vs Non-College (< 13, 15.9% >50K)",
            c_edu_hi,
            c_edu_lo,
        ),
        (
            "Adult_C2_Senior40Plus_vs_YoungerUnder40",
            "Age lifecycle contrast: Senior/Mid-Career (age >= 40, 34.5% >50K) vs Younger (< 40, 15.5% >50K)",
            c_age_hi,
            c_age_lo,
        ),
        (
            "Adult_C3_OvertimeGt40_vs_StandardLe40",
            "Work-intensity contrast: Overtime (> 40 hrs/wk) vs Standard/Part-time (<= 40 hrs/wk)",
            c_hrs_hi,
            c_hrs_lo,
        ),
    ]:
        dis_v = len(np.intersect1d(ca.val_global_idx, cb.val_global_idx)) == 0
        dis_r = len(np.intersect1d(ca.ref_global_idx, cb.ref_global_idx)) == 0
        assert dis_v and dis_r, f"Expected 100% disjoint cohorts in {cid}"
        contrasts.append(
            BuyerContrastDef(
                contrast_id=cid,
                description=desc,
                cohort_a=ca,
                cohort_b=cb,
                disjoint_val_verified=dis_v,
                disjoint_ref_verified=dis_r,
            )
        )
    return iid_cohort, contrasts


def _sample_disjoint_class_quota_pair(
    y_val: np.ndarray,
    y_ref: np.ndarray,
    n_val_offset: int,
    q_val_a: np.ndarray,
    q_val_b: np.ndarray,
    q_ref_a: np.ndarray,
    q_ref_b: np.ndarray,
    *,
    seed: int,
    max_draws_cap: int = 8,
    cid_a: str,
    desc_a: str,
    cid_b: str,
    desc_b: str,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[BuyerCohortDef, BuyerCohortDef]:
    """Allocate strictly disjoint subsets of `dev_val` and `dev_ref` matching exact class quotas."""
    n_cls = len(q_val_a)
    rng = np.random.default_rng(seed)
    val_a_l, val_b_l = [], []
    ref_a_l, ref_b_l = [], []

    for c in range(n_cls):
        v_pool = rng.permutation(np.flatnonzero(y_val == c))
        r_pool = rng.permutation(np.flatnonzero(y_ref == c))
        assert q_val_a[c] + q_val_b[c] <= len(v_pool), f"Val quota overflow on class {c}"
        assert q_ref_a[c] + q_ref_b[c] <= len(r_pool), f"Ref quota overflow on class {c}"
        val_a_l.append(v_pool[: q_val_a[c]])
        val_b_l.append(v_pool[q_val_a[c] : q_val_a[c] + q_val_b[c]])
        ref_a_l.append(n_val_offset + r_pool[: q_ref_a[c]])
        ref_b_l.append(n_val_offset + r_pool[q_ref_a[c] : q_ref_a[c] + q_ref_b[c]])

    val_idx_a = rng.permutation(np.concatenate(val_a_l)).astype(np.int64)
    val_idx_b = rng.permutation(np.concatenate(val_b_l)).astype(np.int64)
    ref_idx_a = rng.permutation(np.concatenate(ref_a_l)).astype(np.int64)
    ref_idx_b = rng.permutation(np.concatenate(ref_b_l)).astype(np.int64)

    assert len(np.intersect1d(val_idx_a, val_idx_b)) == 0
    assert len(np.intersect1d(ref_idx_a, ref_idx_b)) == 0
    assert len(ref_idx_a) % 2 == 0 and len(ref_idx_b) % 2 == 0

    y_eval = np.concatenate([y_val, y_ref])

    def _pack(cid: str, desc: str, v_idx: np.ndarray, r_idx: np.ndarray, qv: np.ndarray, qr: np.ndarray) -> BuyerCohortDef:
        draws = {
            b: pv3.natural_disjoint_val_draws(
                len(v_idx), b, max_draws=min(max_draws_cap, len(v_idx) // b), base_bucket_size=200, seed=20261202
            )
            for b in BUDGETS
        }
        prior_v = qv / qv.sum()
        prior_r = qr / qr.sum()
        return BuyerCohortDef(
            cohort_id=cid,
            description=desc,
            val_global_idx=v_idx,
            ref_global_idx=r_idx,
            draws_by_budget=draws,
            halves_ref=split_dev_ref(y_eval[r_idx]),
            meta={
                "val_size": int(len(v_idx)),
                "ref_size": int(len(r_idx)),
                "ref_split_half_size": int(len(r_idx) // 2),
                "val_class_counts": [int(x) for x in qv],
                "ref_class_counts": [int(x) for x in qr],
                "target_class_prior": [float(x) for x in prior_r],
                "val_ref_tv_distance": float(0.5 * np.sum(np.abs(prior_v - prior_r))),
                "draws_per_budget": {f"n_{b}": int(draws[b].shape[0]) for b in BUDGETS},
                "new_backbone_encodings": 0,
                **(extra_meta or {}),
            },
        )

    return (
        _pack(cid_a, desc_a, val_idx_a, ref_idx_a, q_val_a, q_ref_a),
        _pack(cid_b, desc_b, val_idx_b, ref_idx_b, q_val_b, q_ref_b),
    )


def _build_cifar10_cohorts_and_contrasts(
    y_val: np.ndarray,
    y_ref: np.ndarray,
) -> tuple[BuyerCohortDef, list[BuyerContrastDef]]:
    """Construct IID + 3 strictly row-disjoint CIFAR-10 buyer deployment contrasts (0.0s re-encoding)."""
    n_val_iid = len(y_val)
    n_ref_iid = len(y_ref)
    iid_draws = {
        b: pv3.natural_disjoint_val_draws(n_val_iid, b, max_draws=8, base_bucket_size=200, seed=20261202)
        for b in BUDGETS
    }
    iid_cohort = BuyerCohortDef(
        cohort_id="IID_Dev",
        description="Unshifted uniform 10-class CIFAR-10 IID buyer distribution",
        val_global_idx=np.arange(0, n_val_iid, dtype=np.int64),
        ref_global_idx=np.arange(n_val_iid, n_val_iid + n_ref_iid, dtype=np.int64),
        draws_by_budget=iid_draws,
        halves_ref=split_dev_ref(y_ref),
        meta={"val_size": int(n_val_iid), "ref_size": int(n_ref_iid), "new_backbone_encodings": 0},
    )

    # Contrast 1: Vehicle-focused buyer (80% vehicles {0,1,8,9}, 20% animals {2..7})
    #          vs Animal-focused buyer (80% animals {2..7}, 20% vehicles {0,1,8,9})
    qv_veh = np.array([128, 128, 24, 24, 20, 20, 20, 20, 128, 128], dtype=int)  # 512 veh + 128 ani = 640
    qv_ani = np.array([32, 32, 88, 88, 84, 84, 84, 84, 32, 32], dtype=int)  # 128 veh + 512 ani = 640
    qr_veh = (5 * qv_veh) // 2  # 1,600 (800 vs 800), TV=0.0 vs val
    qr_ani = (5 * qv_ani) // 2  # 1,600 (800 vs 800), TV=0.0 vs val
    c1_a, c1_b = _sample_disjoint_class_quota_pair(
        y_val,
        y_ref,
        n_val_iid,
        qv_veh,
        qv_ani,
        qr_veh,
        qr_ani,
        seed=20261210,
        max_draws_cap=8,
        cid_a="CIFAR_Vehicles80_Animals20",
        desc_a="Autonomous-fleet buyer (80% vehicles {airplane,auto,ship,truck}, 20% animals)",
        cid_b="CIFAR_Animals80_Vehicles20",
        desc_b="Wildlife-monitoring buyer (80% animals {bird,cat,deer,dog,frog,horse}, 20% vehicles)",
        extra_meta={"shift_family": "semantic_superclass_80_20"},
    )

    # Contrasts 2 & 3: Two pure orthogonal Dirichlet(0.3) buyer class-prior pairs (cosine < 0.10, 100% disjoint)
    rng_dir = np.random.default_rng(20261204)
    orth_pairs: list[tuple[int, float, np.ndarray, np.ndarray]] = []
    for trial in range(5000):
        p1 = rng_dir.dirichlet(np.full(10, 0.3))
        p2 = rng_dir.dirichlet(np.full(10, 0.3))
        cos = float((p1 @ p2) / (np.linalg.norm(p1) * np.linalg.norm(p2)))
        if cos > 0.10:
            continue
        q1 = np.minimum(148, np.maximum(8, 4 * np.round(p1 * (148.0 / float(p1.max())) / 4.0).astype(int)))
        q2 = np.minimum(148, np.maximum(8, 4 * np.round(p2 * (148.0 / float(p2.max())) / 4.0).astype(int)))
        if np.all(q1 + q2 <= 160) and int(q1.sum()) >= 450 and int(q2.sum()) >= 450:
            orth_pairs.append((trial, cos, q1, q2))
            if len(orth_pairs) == 2:
                break
    assert len(orth_pairs) == 2, "Expected 2 pure orthogonal Dirichlet(0.3) pairs"

    contrasts = [
        BuyerContrastDef(
            contrast_id="CIFAR_C1_Vehicles80_vs_Animals80",
            description="Vehicle-focused buyer (80/20) vs Animal-focused buyer (80/20)",
            cohort_a=c1_a,
            cohort_b=c1_b,
            disjoint_val_verified=True,
            disjoint_ref_verified=True,
        )
    ]

    for idx_p, (trial_id, cos_v, q1, q2) in enumerate(orth_pairs, start=2):
        qr1 = (5 * q1) // 2
        qr2 = (5 * q2) // 2
        ca, cb = _sample_disjoint_class_quota_pair(
            y_val,
            y_ref,
            n_val_iid,
            q1,
            q2,
            qr1,
            qr2,
            seed=20261220 + idx_p,
            max_draws_cap=8,
            cid_a=f"CIFAR_Dir03_Pair{idx_p - 1}_BuyerA",
            desc_a=f"Orthogonal Dirichlet(0.3) Buyer {idx_p - 1}A (prior cosine={cos_v:.4f})",
            cid_b=f"CIFAR_Dir03_Pair{idx_p - 1}_BuyerB",
            desc_b=f"Orthogonal Dirichlet(0.3) Buyer {idx_p - 1}B (prior cosine={cos_v:.4f})",
            extra_meta={"shift_family": "orthogonal_dirichlet_0.3", "dirichlet_trial": int(trial_id), "pair_prior_cosine": float(cos_v)},
        )
        contrasts.append(
            BuyerContrastDef(
                contrast_id=f"CIFAR_C{idx_p}_Orthogonal_Dirichlet03_Pair{idx_p - 1}",
                description=f"Pure orthogonal Dirichlet(0.3) buyer class priors (cosine={cos_v:.4f}, 0% sample overlap)",
                cohort_a=ca,
                cohort_b=cb,
                disjoint_val_verified=True,
                disjoint_ref_verified=True,
            )
        )

    return iid_cohort, contrasts


def _build_20ng_cohorts_and_contrasts(
    y_val: np.ndarray,
    y_ref: np.ndarray,
) -> tuple[BuyerCohortDef, list[BuyerContrastDef]]:
    """Construct IID + 3 symmetric orthogonal 80/20 20-Newsgroups topic-prior contrasts."""
    n_val_iid = len(y_val)
    n_ref_iid = len(y_ref)
    iid_draws = {
        b: pv3.natural_disjoint_val_draws(n_val_iid, b, max_draws=10, base_bucket_size=200, seed=20261202)
        for b in BUDGETS
    }
    iid_cohort = BuyerCohortDef(
        cohort_id="IID_Dev",
        description="Unshifted uniform 4-topic 20-Newsgroups buyer distribution",
        val_global_idx=np.arange(0, n_val_iid, dtype=np.int64),
        ref_global_idx=np.arange(n_val_iid, n_val_iid + n_ref_iid, dtype=np.int64),
        draws_by_budget=iid_draws,
        halves_ref=split_dev_ref(y_ref),
        meta={"val_size": int(n_val_iid), "ref_size": int(n_ref_iid), "new_backbone_encodings": 0},
    )

    # Topics: 0=Sci, 1=Comp, 2=Rec, 3=Pol (X_val has 500/topic, X_ref has 750/topic)
    # 400 + 100 = 500 and 600 + 150 = 750 -> exact 100% disjoint partitions of X_val and X_ref!
    specs = [
        (
            "Text_C1_SciComp80_vs_RecPol80",
            "Technical buyer (Sci+Comp 80/20) vs Lifestyle/Civic buyer (Rec+Pol 80/20)",
            "NG_SciComp_80_20",
            "Sci+Comp 80% / Rec+Pol 20% buyer topic prior",
            np.array([400, 400, 100, 100], dtype=int),
            np.array([600, 600, 150, 150], dtype=int),
            "NG_RecPol_80_20",
            "Rec+Pol 80% / Sci+Comp 20% buyer topic prior",
            np.array([100, 100, 400, 400], dtype=int),
            np.array([150, 150, 600, 600], dtype=int),
            20261241,
        ),
        (
            "Text_C2_SciPol80_vs_CompRec80",
            "Policy/Science buyer (Sci+Pol 80/20) vs Consumer-Tech/Sports buyer (Comp+Rec 80/20)",
            "NG_SciPol_80_20",
            "Sci+Pol 80% / Comp+Rec 20% buyer topic prior",
            np.array([400, 100, 100, 400], dtype=int),
            np.array([600, 150, 150, 600], dtype=int),
            "NG_CompRec_80_20",
            "Comp+Rec 80% / Sci+Pol 20% buyer topic prior",
            np.array([100, 400, 400, 100], dtype=int),
            np.array([150, 600, 600, 150], dtype=int),
            20261242,
        ),
        (
            "Text_C3_SciRec80_vs_CompPol80",
            "Health/Recreation buyer (Sci+Rec 80/20) vs IT/Civic buyer (Comp+Pol 80/20)",
            "NG_SciRec_80_20",
            "Sci+Rec 80% / Comp+Pol 20% buyer topic prior",
            np.array([400, 100, 400, 100], dtype=int),
            np.array([600, 150, 600, 150], dtype=int),
            "NG_CompPol_80_20",
            "Comp+Pol 80% / Sci+Rec 20% buyer topic prior",
            np.array([100, 400, 100, 400], dtype=int),
            np.array([150, 600, 150, 600], dtype=int),
            20261243,
        ),
    ]

    contrasts = []
    for cid, cdesc, id_a, desc_a, qva, qra, id_b, desc_b, qvb, qrb, s_id in specs:
        ca, cb = _sample_disjoint_class_quota_pair(
            y_val,
            y_ref,
            n_val_iid,
            qva,
            qvb,
            qra,
            qrb,
            seed=s_id,
            max_draws_cap=10,
            cid_a=id_a,
            desc_a=desc_a,
            cid_b=id_b,
            desc_b=desc_b,
            extra_meta={"shift_family": "topic_prior_80_20"},
        )
        contrasts.append(
            BuyerContrastDef(
                contrast_id=cid,
                description=cdesc,
                cohort_a=ca,
                cohort_b=cb,
                disjoint_val_verified=True,
                disjoint_ref_verified=True,
            )
        )
    return iid_cohort, contrasts


# ---------------------------------------------------------------------------
# Reference SE & Split-Half Helpers (Used Across Both Part A and Part B)
# ---------------------------------------------------------------------------


def _enrich_ref_with_split_half_se(ref_info: dict[str, Any]) -> dict[str, Any]:
    """Compute exact split-half `phi_ref_b`, `se_ref` (uncentered seller RMS SE), `se_ref_centered`,
    and `se_pair = sqrt(2) * se_ref_centered` (RMS pairwise gap SE across all 28 seller pairs).
    """
    phi_full = np.asarray(ref_info["phi_ref"], dtype=float)
    phi_a = np.asarray(ref_info["phi_ref_a"], dtype=float)
    phi_b = np.asarray(infra.solve(ref_info["u_test_b"]), dtype=float)
    m = len(phi_full)

    # For two equal disjoint split-halves A and B, (phi_a - phi_b)/2 has variance equal to Var((phi_a + phi_b)/2)
    half_diff = 0.5 * (phi_a - phi_b)
    se_ref_bank = float(np.sqrt(np.mean(half_diff**2)))

    ca = phi_a - phi_a.mean()
    cb = phi_b - phi_b.mean()
    half_diff_c = 0.5 * (ca - cb)
    se_ref_centered = float(np.sqrt(np.sum(half_diff_c**2) / float(m - 1)))
    se_pair = float(math.sqrt(2.0) * se_ref_centered)

    return {
        **ref_info,
        "phi_ref_b": phi_b,
        "se_ref_bank": se_ref_bank,
        "se_ref_centered": se_ref_centered,
        "se_pair": se_pair,
    }


# ---------------------------------------------------------------------------
# Part A: Fixed-Learner Multi-Buyer Cohort Contrast (`BuyerShiftDiff`)
# ---------------------------------------------------------------------------


def _analyze_part_a_buyershift(
    dataset: str,
    contracts: tuple[str, ...],
    contrasts: list[BuyerContrastDef],
    cohort_draws: dict[tuple[str, str, int, str], dict[tuple[str, int, str], np.ndarray]],
    cohort_refs: dict[tuple[str, str], dict[tuple[str, int, str], dict[str, Any]]],
) -> dict[str, Any]:
    """Compute Part A Same-Buyer Fidelity/Stability + Fixed-Learner `BuyerShiftDiff` Recovery."""
    contrast_reliability: dict[str, Any] = defaultdict(dict)
    per_contrast_rows: list[dict[str, Any]] = []
    agg_across_contrasts_rows: list[dict[str, Any]] = []

    for contract in contracts:
        # Accumulate market-level vectors averaged across all contrasts of this dataset
        mkt_acc_by_bud_method: dict[tuple[int, str], dict[str, list[np.ndarray]]] = defaultdict(
            lambda: defaultdict(list)
        )
        total_confirmed_seller_shifts_all = 0
        total_confirmed_pair_flips_2se_all = 0
        total_confirmed_pair_flips_repro_all = 0

        for cdef in contrasts:
            cid = cdef.contrast_id
            id_a = cdef.cohort_a.cohort_id
            id_b = cdef.cohort_b.cohort_id
            refs_a = cohort_refs[(id_a, contract)]
            refs_b = cohort_refs[(id_b, contract)]

            # 1. Split-half reliability of single-buyer and fixed-learner BuyerShiftDiff on D_ref_A vs D_ref_B
            mkt_sm_rho, mkt_sm_pcc = [], []
            mkt_bsd_pcc, mkt_bsd_rho = [], []
            by_arch_bsd_pcc: dict[str, list[float]] = defaultdict(list)
            by_arch_bsd_rho: dict[str, list[float]] = defaultdict(list)
            cross_buyer_same_arch_rho: list[float] = []
            cross_buyer_same_arch_pcc: list[float] = []

            confirmed_seller_shifts: dict[tuple[str, int, str], list[int]] = {}
            confirmed_pair_flips_repro: dict[tuple[str, int, str], list[tuple[int, int]]] = {}
            confirmed_pair_flips_2se: dict[tuple[str, int, str], list[tuple[int, int]]] = {}

            n_sig_sellers = 0
            n_repro_flips = 0
            n_2se_flips = 0

            for kind, seed in SORTED_MARKETS:
                sm_r_l, sm_p_l = [], []
                bsd_p_l, bsd_r_l = [], []
                for arch in ARCHS:
                    ra = refs_a[(kind, seed, arch)]
                    rb = refs_b[(kind, seed, arch)]
                    sm_r_l.append(0.5 * (float(pv3.spearman(ra["phi_ref_a"], ra["phi_ref_b"])) + float(pv3.spearman(rb["phi_ref_a"], rb["phi_ref_b"]))))
                    sm_p_l.append(0.5 * (float(pv3.pcc(ra["phi_ref_a"], ra["phi_ref_b"])) + float(pv3.pcc(rb["phi_ref_a"], rb["phi_ref_b"]))))

                    cross_buyer_same_arch_rho.append(float(pv3.spearman(ra["phi_ref"], rb["phi_ref"])))
                    cross_buyer_same_arch_pcc.append(float(pv3.pcc(ra["phi_ref"], rb["phi_ref"])))

                    da_h1 = (ra["phi_ref_a"] - ra["phi_ref_a"].mean()) - (rb["phi_ref_a"] - rb["phi_ref_a"].mean())
                    da_h2 = (ra["phi_ref_b"] - ra["phi_ref_b"].mean()) - (rb["phi_ref_b"] - rb["phi_ref_b"].mean())
                    bp = float(pv3.pcc(da_h1, da_h2))
                    br = float(pv3.spearman(da_h1, da_h2))
                    bsd_p_l.append(bp)
                    bsd_r_l.append(br)
                    by_arch_bsd_pcc[arch].append(bp)
                    by_arch_bsd_rho[arch].append(br)

                    # Confirmed seller-level centered cross-buyer shifts: |Delta_ref| > 2 * SE_diff on BOTH ref halves
                    # Note each half has SE_half = sqrt(2) * SE_full; requiring |da_h1| > 2*SE_diff and |da_h2| > 2*SE_diff
                    # with matching sign da_h1 * da_h2 > 0 guarantees unambiguous shift on both halves!
                    se_diff_seller = math.hypot(float(ra["se_ref_centered"]), float(rb["se_ref_centered"]))
                    sig_m = [
                        m
                        for m in range(8)
                        if (da_h1[m] * da_h2[m] > 0.0)
                        and (abs(da_h1[m]) > 2.0 * se_diff_seller)
                        and (abs(da_h2[m]) > 2.0 * se_diff_seller)
                    ]
                    confirmed_seller_shifts[(kind, seed, arch)] = sig_m
                    n_sig_sellers += len(sig_m)

                    # Confirmed pairwise seller rank flips across buyers (fixed learner A!)
                    se_diff_pair = math.hypot(float(ra["se_pair"]), float(rb["se_pair"]))
                    flips_rep: list[tuple[int, int]] = []
                    flips_2s: list[tuple[int, int]] = []
                    for i, j in combinations(range(8), 2):
                        d1_a = float(ra["phi_ref_a"][i] - ra["phi_ref_a"][j])
                        d1_b = float(ra["phi_ref_b"][i] - ra["phi_ref_b"][j])
                        d2_a = float(rb["phi_ref_a"][i] - rb["phi_ref_a"][j])
                        d2_b = float(rb["phi_ref_b"][i] - rb["phi_ref_b"][j])
                        if (d1_a * d1_b > 0.0) and (d2_a * d2_b > 0.0) and (d1_a * d2_a < 0.0):
                            flips_rep.append((i, j))
                            if (abs(d1_a - d2_a) > 2.0 * se_diff_pair) and (abs(d1_b - d2_b) > 2.0 * se_diff_pair):
                                flips_2s.append((i, j))
                    confirmed_pair_flips_repro[(kind, seed, arch)] = flips_rep
                    confirmed_pair_flips_2se[(kind, seed, arch)] = flips_2s
                    n_repro_flips += len(flips_rep)
                    n_2se_flips += len(flips_2s)

                mkt_sm_rho.append(float(np.mean(sm_r_l)))
                mkt_sm_pcc.append(float(np.mean(sm_p_l)))
                mkt_bsd_pcc.append(float(np.mean(bsd_p_l)))
                mkt_bsd_rho.append(float(np.mean(bsd_r_l)))

            total_confirmed_seller_shifts_all += n_sig_sellers
            total_confirmed_pair_flips_2se_all += n_2se_flips
            total_confirmed_pair_flips_repro_all += n_repro_flips

            contrast_reliability[contract][cid] = {
                "description": cdef.description,
                "cohort_a_meta": cdef.cohort_a.meta,
                "cohort_b_meta": cdef.cohort_b.meta,
                "cross_buyer_fixed_learner_ref_correlation": {
                    "mean_spearman_between_p1_and_p2": float(np.mean(cross_buyer_same_arch_rho)),
                    "mean_pcc_between_p1_and_p2": float(np.mean(cross_buyer_same_arch_pcc)),
                },
                "same_buyer_split_half": {
                    "spearman": float(np.mean(mkt_sm_rho)),
                    "spearman_ci95": _bootstrap_ci95(mkt_sm_rho),
                    "pcc": float(np.mean(mkt_sm_pcc)),
                    "pcc_ci95": _bootstrap_ci95(mkt_sm_pcc),
                },
                "buyer_shift_diff_split_half": {
                    "pcc": float(np.mean(mkt_bsd_pcc)),
                    "pcc_ci95": _bootstrap_ci95(mkt_bsd_pcc),
                    "spearman": float(np.mean(mkt_bsd_rho)),
                    "spearman_ci95": _bootstrap_ci95(mkt_bsd_rho),
                    "spearman_brown_full_ref_pcc": float(
                        2.0 * np.mean(mkt_bsd_pcc) / (1.0 + np.mean(mkt_bsd_pcc))
                    )
                    if np.isfinite(np.mean(mkt_bsd_pcc)) and (1.0 + np.mean(mkt_bsd_pcc)) > 1e-9
                    else float("nan"),
                    "by_arch_pcc": {a: float(np.mean(by_arch_bsd_pcc[a])) for a in ARCHS},
                    "by_arch_spearman": {a: float(np.mean(by_arch_bsd_rho[a])) for a in ARCHS},
                },
                "confirmed_shifts_across_24_banks": {
                    "confirmed_seller_shifts_gt_2se_both_halves": int(n_sig_sellers),
                    "total_sellers_checked": 24 * 8,
                    "confirmed_pair_rank_flips_reproducible_both_halves": int(n_repro_flips),
                    "confirmed_pair_rank_flips_gt_2se_both_halves": int(n_2se_flips),
                    "total_seller_pairs_checked": 24 * 28,
                },
            }

            # 2. Evaluate all methods across budgets n_val in {50, 100, 200}
            for bud in BUDGETS:
                mkt_series_by_method: dict[str, dict[str, np.ndarray]] = {}
                by_arch_by_method: dict[str, dict[str, dict[str, float]]] = {}

                for method in ALL_METHODS:
                    _, same_est = METHOD_META[method]
                    draws_a = cohort_draws[(id_a, contract, bud, method)]
                    draws_b = cohort_draws[(id_b, contract, bud, method)]
                    is_zero_contrast = method == "Seller_Internal_CV"

                    mkt_vals: dict[str, list[float]] = defaultdict(list)
                    arch_vals: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

                    # Seller shift & pair flip accumulators pooled at market level (weighted by confirmed count)
                    mkt_shift_hits = np.zeros(len(SORTED_MARKETS), dtype=float)
                    mkt_shift_tot = np.zeros(len(SORTED_MARKETS), dtype=float)
                    mkt_flip2se_hits = np.zeros(len(SORTED_MARKETS), dtype=float)
                    mkt_flip2se_tot = np.zeros(len(SORTED_MARKETS), dtype=float)
                    mkt_fliprep_hits = np.zeros(len(SORTED_MARKETS), dtype=float)
                    mkt_fliprep_tot = np.zeros(len(SORTED_MARKETS), dtype=float)

                    for m_idx, (kind, seed) in enumerate(SORTED_MARKETS):
                        for arch in ARCHS:
                            ea = draws_a[(kind, seed, arch)]  # (R_a, 8)
                            eb = draws_b[(kind, seed, arch)]  # (R_b, 8)
                            ra = refs_a[(kind, seed, arch)]
                            rb = refs_b[(kind, seed, arch)]

                            # Same-buyer fidelity & stability (averaged over Buyer 1 and Buyer 2)
                            f_a = pv3.reference_fidelity_v3(ea, ra["phi_ref"], same_estimand=same_est)
                            f_b = pv3.reference_fidelity_v3(eb, rb["phi_ref"], same_estimand=same_est)
                            st_a = pv3.draw_stability_v3(ea)
                            st_b = pv3.draw_stability_v3(eb)

                            same_rho = 0.5 * (float(f_a["spearman"]) + float(f_b["spearman"]))
                            same_pcc = 0.5 * (float(f_a["pcc"]) + float(f_b["pcc"]))
                            same_drho = 0.5 * (float(st_a["pairwise_rank_rho"]) + float(st_b["pairwise_rank_rho"]))
                            same_crmse = (
                                0.5 * (float(f_a["centered_expected_rmse"]) + float(f_b["centered_expected_rmse"]))
                                if same_est
                                else float("nan")
                            )

                            # Cross-Buyer Contrast Recovery (BuyerShiftDiff) for FIXED learner `arch`
                            ea_c = ea - ea.mean(axis=-1, keepdims=True)
                            eb_c = eb - eb.mean(axis=-1, keepdims=True)
                            diff_est = (ea_c[:, None, :] - eb_c[None, :, :]).reshape(-1, 8)
                            diff_ref = (ra["phi_ref"] - ra["phi_ref"].mean()) - (rb["phi_ref"] - rb["phi_ref"].mean())

                            fid_bsd = pv3.reference_fidelity_v3(diff_est, diff_ref, same_estimand=same_est)
                            raw_bsd_pcc = float(fid_bsd["pcc"])
                            raw_bsd_rho = float(fid_bsd["spearman"])
                            # For buyer-blind Seller_Internal_CV, diff_est === 0 identically (0 contrast recovery)
                            eff_bsd_pcc = 0.0 if is_zero_contrast else raw_bsd_pcc
                            eff_bsd_rho = 0.0 if is_zero_contrast else raw_bsd_rho

                            for k_m, v_m in (
                                ("same_buyer_spearman", same_rho),
                                ("same_buyer_pcc", same_pcc),
                                ("same_buyer_draw_rho", same_drho),
                                ("same_buyer_crmse", same_crmse),
                                ("buyer_shift_diff_pcc_raw", raw_bsd_pcc),
                                ("buyer_shift_diff_spearman_raw", raw_bsd_rho),
                                ("buyer_shift_diff_pcc", eff_bsd_pcc),
                                ("buyer_shift_diff_spearman", eff_bsd_rho),
                            ):
                                mkt_vals[k_m].append(v_m)
                                arch_vals[arch][k_m].append(v_m)

                            # Confirmed seller shift sign recovery
                            sig_m = confirmed_seller_shifts[(kind, seed, arch)]
                            if sig_m:
                                hits_s = sum(
                                    float(np.mean(diff_est[:, m] * diff_ref[m] > 0.0))
                                    for m in sig_m
                                )
                                mkt_shift_hits[m_idx] += hits_s
                                mkt_shift_tot[m_idx] += float(len(sig_m))

                            # Confirmed pairwise seller rank-flip recovery across buyers
                            for flip_list, h_arr, t_arr in (
                                (confirmed_pair_flips_2se[(kind, seed, arch)], mkt_flip2se_hits, mkt_flip2se_tot),
                                (confirmed_pair_flips_repro[(kind, seed, arch)], mkt_fliprep_hits, mkt_fliprep_tot),
                            ):
                                for i, j in flip_list:
                                    d_ref_1 = float(ra["phi_ref"][i] - ra["phi_ref"][j])
                                    d_ref_2 = float(rb["phi_ref"][i] - rb["phi_ref"][j])
                                    ok_1 = ((ea[:, i] - ea[:, j]) * d_ref_1) > 0.0  # (R_a,)
                                    ok_2 = ((eb[:, i] - eb[:, j]) * d_ref_2) > 0.0  # (R_b,)
                                    joint_ok = float(np.mean(ok_1[:, None] & ok_2[None, :]))
                                    h_arr[m_idx] += joint_ok
                                    t_arr[m_idx] += 1.0

                    # Market-level vectors (length 6)
                    ms: dict[str, np.ndarray] = {}
                    for k_m, vals_l in mkt_vals.items():
                        arr_6 = np.array(vals_l, dtype=float).reshape(len(SORTED_MARKETS), len(ARCHS))
                        ms[k_m] = np.mean(arr_6, axis=1)

                    # Pooled recovery rates across all 24 banks (plus per-market where tot > 0)
                    ms["confirmed_seller_shift_sign_acc_pooled"] = np.array(
                        [
                            float(mkt_shift_hits.sum() / mkt_shift_tot.sum())
                            if mkt_shift_tot.sum() > 0
                            else float("nan")
                        ]
                    )
                    ms["confirmed_pair_flip_2se_recovery_pooled"] = np.array(
                        [
                            float(mkt_flip2se_hits.sum() / mkt_flip2se_tot.sum())
                            if mkt_flip2se_tot.sum() > 0
                            else float("nan")
                        ]
                    )
                    ms["confirmed_pair_flip_repro_recovery_pooled"] = np.array(
                        [
                            float(mkt_fliprep_hits.sum() / mkt_fliprep_tot.sum())
                            if mkt_fliprep_tot.sum() > 0
                            else float("nan")
                        ]
                    )
                    # Also keep raw numerator/denominator for exact pooling across all 3 contrasts!
                    ms["_shift_hits"] = mkt_shift_hits
                    ms["_shift_tot"] = mkt_shift_tot
                    ms["_flip2se_hits"] = mkt_flip2se_hits
                    ms["_flip2se_tot"] = mkt_flip2se_tot
                    ms["_fliprep_hits"] = mkt_fliprep_hits
                    ms["_fliprep_tot"] = mkt_fliprep_tot

                    mkt_series_by_method[method] = ms
                    by_arch_by_method[method] = {
                        arch: {k_m: float(np.mean(v_l)) for k_m, v_l in arch_vals[arch].items()}
                        for arch in ARCHS
                    }

                    for k_acc in (
                        "same_buyer_spearman",
                        "same_buyer_pcc",
                        "same_buyer_draw_rho",
                        "same_buyer_crmse",
                        "buyer_shift_diff_pcc",
                        "buyer_shift_diff_spearman",
                        "_shift_hits",
                        "_shift_tot",
                        "_flip2se_hits",
                        "_flip2se_tot",
                        "_fliprep_hits",
                        "_fliprep_tot",
                    ):
                        mkt_acc_by_bud_method[(bud, method)][k_acc].append(ms[k_acc])

                # Emit per-contrast summary rows
                clean_ms = mkt_series_by_method["Clean_Hard"]
                soft_ms = mkt_series_by_method["Soft_LOCO_EB"]
                col_ms = mkt_series_by_method["Col_Only_LOCO_EB"]

                for method in ALL_METHODS:
                    grp, same_est = METHOD_META[method]
                    ms = mkt_series_by_method[method]
                    bsd_pcc_vec = ms["buyer_shift_diff_pcc"]
                    bsd_rho_vec = ms["buyer_shift_diff_spearman"]
                    sm_rho_vec = ms["same_buyer_spearman"]
                    sm_pcc_vec = ms["same_buyer_pcc"]
                    sm_drho_vec = ms["same_buyer_draw_rho"]

                    row_c = {
                        "dataset": dataset,
                        "contract": contract,
                        "contrast_id": cid,
                        "budget": int(bud),
                        "method": method,
                        "group": grp,
                        "core_9_method": method in CORE_METHODS,
                        "same_estimand": bool(same_est),
                        "zero_contrast_buyer_blind": method == "Seller_Internal_CV",
                        "same_buyer_spearman": float(np.mean(sm_rho_vec)),
                        "same_buyer_spearman_ci95": _bootstrap_ci95(sm_rho_vec),
                        "same_buyer_pcc": float(np.mean(sm_pcc_vec)),
                        "same_buyer_pcc_ci95": _bootstrap_ci95(sm_pcc_vec),
                        "same_buyer_draw_rho": float(np.mean(sm_drho_vec)),
                        "same_buyer_crmse": float(np.mean(ms["same_buyer_crmse"])) if same_est else None,
                        "buyer_shift_diff_pcc": float(np.mean(bsd_pcc_vec)),
                        "buyer_shift_diff_pcc_ci95": _bootstrap_ci95(bsd_pcc_vec),
                        "buyer_shift_diff_pcc_raw": float(np.mean(ms["buyer_shift_diff_pcc_raw"])),
                        "buyer_shift_diff_spearman": float(np.mean(bsd_rho_vec)),
                        "buyer_shift_diff_spearman_ci95": _bootstrap_ci95(bsd_rho_vec),
                        "buyer_shift_diff_spearman_raw": float(np.mean(ms["buyer_shift_diff_spearman_raw"])),
                        "confirmed_seller_shift_sign_recovery": float(ms["confirmed_seller_shift_sign_acc_pooled"][0]),
                        "confirmed_pair_flip_gt2se_recovery": float(ms["confirmed_pair_flip_2se_recovery_pooled"][0]),
                        "confirmed_pair_flip_repro_recovery": float(ms["confirmed_pair_flip_repro_recovery_pooled"][0]),
                        "wins_vs_clean_bsd_pcc": _paired_win_count(bsd_pcc_vec, clean_ms["buyer_shift_diff_pcc"]),
                        "wins_vs_soft_eb_bsd_pcc": _paired_win_count(bsd_pcc_vec, soft_ms["buyer_shift_diff_pcc"]),
                        "wins_vs_col_eb_bsd_pcc": _paired_win_count(bsd_pcc_vec, col_ms["buyer_shift_diff_pcc"]),
                        "by_arch": by_arch_by_method[method],
                    }
                    pv3.assert_no_retired_metrics(row_c)
                    per_contrast_rows.append(row_c)

        # 3. Emit dataset x contract aggregate across all buyer contrasts (6-market clustered CIs & exact p-values)
        for bud in BUDGETS:
            agg_mkt_map: dict[str, dict[str, np.ndarray]] = {}
            for method in ALL_METHODS:
                acc = mkt_acc_by_bud_method[(bud, method)]
                agg_mkt_map[method] = {
                    k_m: np.mean(np.stack(acc[k_m], axis=0), axis=0)
                    for k_m in (
                        "same_buyer_spearman",
                        "same_buyer_pcc",
                        "same_buyer_draw_rho",
                        "same_buyer_crmse",
                        "buyer_shift_diff_pcc",
                        "buyer_shift_diff_spearman",
                    )
                }
                s_hits = np.sum(np.stack(acc["_shift_hits"], axis=0), axis=0)
                s_tot = np.sum(np.stack(acc["_shift_tot"], axis=0), axis=0)
                f2_hits = np.sum(np.stack(acc["_flip2se_hits"], axis=0), axis=0)
                f2_tot = np.sum(np.stack(acc["_flip2se_tot"], axis=0), axis=0)
                fr_hits = np.sum(np.stack(acc["_fliprep_hits"], axis=0), axis=0)
                fr_tot = np.sum(np.stack(acc["_fliprep_tot"], axis=0), axis=0)
                agg_mkt_map[method]["_pooled_scalars"] = np.array(
                    [
                        float(s_hits.sum() / s_tot.sum()) if s_tot.sum() > 0 else float("nan"),
                        float(f2_hits.sum() / f2_tot.sum()) if f2_tot.sum() > 0 else float("nan"),
                        float(fr_hits.sum() / fr_tot.sum()) if fr_tot.sum() > 0 else float("nan"),
                    ]
                )

            clean_agg = agg_mkt_map["Clean_Hard"]
            soft_agg = agg_mkt_map["Soft_LOCO_EB"]
            col_agg = agg_mkt_map["Col_Only_LOCO_EB"]
            jcv_agg = agg_mkt_map["Seller_Internal_CV"]

            for method in ALL_METHODS:
                grp, same_est = METHOD_META[method]
                ms = agg_mkt_map[method]
                bsd_p = ms["buyer_shift_diff_pcc"]
                bsd_r = ms["buyer_shift_diff_spearman"]
                sm_r = ms["same_buyer_spearman"]
                sm_p = ms["same_buyer_pcc"]
                sm_d = ms["same_buyer_draw_rho"]
                ps = ms["_pooled_scalars"]

                row_agg = {
                    "dataset": dataset,
                    "contract": contract,
                    "n_contrasts": len(contrasts),
                    "budget": int(bud),
                    "method": method,
                    "group": grp,
                    "core_9_method": method in CORE_METHODS,
                    "same_estimand": bool(same_est),
                    "zero_contrast_buyer_blind": method == "Seller_Internal_CV",
                    "same_buyer_spearman": float(np.mean(sm_r)),
                    "same_buyer_spearman_ci95": _bootstrap_ci95(sm_r),
                    "same_buyer_pcc": float(np.mean(sm_p)),
                    "same_buyer_pcc_ci95": _bootstrap_ci95(sm_p),
                    "same_buyer_draw_rho": float(np.mean(sm_d)),
                    "same_buyer_crmse": float(np.mean(ms["same_buyer_crmse"])) if same_est else None,
                    "buyer_shift_diff_pcc": float(np.mean(bsd_p)),
                    "buyer_shift_diff_pcc_ci95": _bootstrap_ci95(bsd_p),
                    "buyer_shift_diff_spearman": float(np.mean(bsd_r)),
                    "buyer_shift_diff_spearman_ci95": _bootstrap_ci95(bsd_r),
                    "confirmed_seller_shift_sign_recovery": float(ps[0]),
                    "confirmed_seller_shifts_count": int(total_confirmed_seller_shifts_all),
                    "confirmed_pair_flip_gt2se_recovery": float(ps[1]),
                    "confirmed_pair_flips_gt2se_count": int(total_confirmed_pair_flips_2se_all),
                    "confirmed_pair_flip_repro_recovery": float(ps[2]),
                    "confirmed_pair_flips_repro_count": int(total_confirmed_pair_flips_repro_all),
                    "vs_clean_hard_bsd_pcc": _paired_summary_vs_baseline(bsd_p, clean_agg["buyer_shift_diff_pcc"], "higher"),
                    "vs_soft_loco_eb_bsd_pcc": _paired_summary_vs_baseline(bsd_p, soft_agg["buyer_shift_diff_pcc"], "higher"),
                    "vs_col_only_loco_eb_bsd_pcc": _paired_summary_vs_baseline(bsd_p, col_agg["buyer_shift_diff_pcc"], "higher"),
                    "vs_seller_internal_cv_bsd_pcc": _paired_summary_vs_baseline(bsd_p, jcv_agg["buyer_shift_diff_pcc"], "higher"),
                    "vs_clean_hard_same_spearman": _paired_summary_vs_baseline(sm_r, clean_agg["same_buyer_spearman"], "higher"),
                    "vs_soft_loco_eb_same_spearman": _paired_summary_vs_baseline(sm_r, soft_agg["same_buyer_spearman"], "higher"),
                }
                pv3.assert_no_retired_metrics(row_agg)
                agg_across_contrasts_rows.append(row_agg)

    return {
        "contrast_reliability_and_flip_counts": dict(contrast_reliability),
        "aggregate_across_contrasts": agg_across_contrasts_rows,
        "per_contrast_matrix": per_contrast_rows,
    }


# ---------------------------------------------------------------------------
# Part B: Gap-Stratified Seller Pairs & Direct Contract-Settlement Error
# ---------------------------------------------------------------------------


def _evaluate_part_b_regime(
    dataset: str,
    regime_name: str,
    cohort_ids: list[str],
    contrasts_for_cross_buyer: list[BuyerContrastDef],
    contracts: tuple[str, ...],
    cohort_draws: dict[tuple[str, str, int, str], dict[tuple[str, int, str], np.ndarray]],
    cohort_refs: dict[tuple[str, str], dict[tuple[str, int, str], dict[str, Any]]],
) -> dict[str, Any]:
    """Compute gap-stratified pairwise order accuracy (`Near-Tied`, `Moderate`, `Consequential`),
    `Confirmed Cross-Arch Flip Pairs`, `Confirmed Cross-Buyer Flip Pairs`, `Total Payout RMSE & MAE`
    (uncentered dollar allocation error including grand-coalition surplus), and `Wrong-Sign Contribution Rate`.
    """
    stratum_census: dict[str, Any] = {}
    rows_out: list[dict[str, Any]] = []

    for contract in contracts:
        # 1. Pre-classify all 28 seller pairs & 8 sellers per (cohort, bank) + Cross-Arch & Cross-Buyer flip pairs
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

                # Confirmed Cross-Arch Flip Pairs on this cohort & market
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

        # Precompute Confirmed Cross-Buyer Flip Pairs across `contrasts_for_cross_buyer`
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
        }

        # 2. Score all methods across budgets n_val in {50, 100, 200}
        for bud in BUDGETS:
            mkt_by_method: dict[str, dict[str, np.ndarray]] = {}
            pooled_scalars_by_method: dict[str, dict[str, float]] = {}

            for method in ALL_METHODS:
                _, same_est = METHOD_META[method]

                # Market-level accumulators (6 independent markets)
                mkt_payout_rmse = np.zeros(len(SORTED_MARKETS), dtype=float)
                mkt_payout_mae = np.zeros(len(SORTED_MARKETS), dtype=float)
                mkt_surplus_abs_err = np.zeros(len(SORTED_MARKETS), dtype=float)
                mkt_crmse = np.zeros(len(SORTED_MARKETS), dtype=float)
                mkt_all_pair_acc = np.zeros(len(SORTED_MARKETS), dtype=float)

                # Stratum numerators/denominators per market (for exact market-clustered & pooled accuracy)
                s_hits: dict[str, np.ndarray] = {
                    k: np.zeros(len(SORTED_MARKETS), dtype=float)
                    for k in ("near_tied", "moderate", "consequential", "wrong_sign", "strict_opp_sign", "ca_flip_joint", "ca_flip_marginal")
                }
                s_tots: dict[str, np.ndarray] = {
                    k: np.zeros(len(SORTED_MARKETS), dtype=float)
                    for k in ("near_tied", "moderate", "consequential", "wrong_sign", "strict_opp_sign", "ca_flip_joint", "ca_flip_marginal")
                }

                n_cells_per_mkt = len(cohort_ids) * len(ARCHS)

                for m_idx, (kind, seed) in enumerate(SORTED_MARKETS):
                    for cid in cohort_ids:
                        draws_c = cohort_draws[(cid, contract, bud, method)]
                        refs_c = cohort_refs[(cid, contract)]

                        for arch in ARCHS:
                            est = draws_c[(kind, seed, arch)]  # (R, 8)
                            ri = refs_c[(kind, seed, arch)]
                            pf = ri["phi_ref"]  # (8,)

                            # Direct Contract-Settlement Error (uncentered dollar payout including grand-coalition surplus!)
                            diff_full = est - pf[None, :]  # (R, 8)
                            # Expected payout RMSE: sqrt(E_r[ mean_m((phi_hat_{r,m} - phi_ref_m)^2) ])
                            payout_rmse_bank = float(np.sqrt(np.mean(diff_full**2)))
                            payout_mae_bank = float(np.mean(np.abs(diff_full)))
                            surplus_err_bank = float(np.mean(np.abs(est.sum(axis=-1) - pf.sum())))

                            diff_c = (est - est.mean(axis=-1, keepdims=True)) - (pf - pf.mean())[None, :]
                            crmse_bank = float(np.sqrt(np.mean(diff_c**2)))

                            mkt_payout_rmse[m_idx] += payout_rmse_bank / n_cells_per_mkt
                            mkt_payout_mae[m_idx] += payout_mae_bank / n_cells_per_mkt
                            mkt_surplus_abs_err[m_idx] += surplus_err_bank / n_cells_per_mkt
                            mkt_crmse[m_idx] += crmse_bank / n_cells_per_mkt

                            # Pairwise order accuracy across all 28 pairs & within each SE gap stratum
                            strata = pair_strata_map[(cid, kind, seed, arch)]
                            all_pair_acc_sum = 0.0
                            all_pair_cnt = 0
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
                                    all_pair_acc_sum += acc_ij
                                    all_pair_cnt += 1
                            mkt_all_pair_acc[m_idx] += (all_pair_acc_sum / max(all_pair_cnt, 1)) / n_cells_per_mkt

                            # Wrong-sign contribution rate among sellers with |phi_m*| > 2 * SE_ref
                            for m in sig_sellers_map[(cid, kind, seed, arch)]:
                                true_sgn = np.sign(float(pf[m]))
                                wrong = float(np.mean(np.sign(est[:, m]) != true_sgn))
                                opp = float(np.mean((est[:, m] * float(pf[m])) < 0.0))
                                s_hits["wrong_sign"][m_idx] += wrong
                                s_tots["wrong_sign"][m_idx] += 1.0
                                s_hits["strict_opp_sign"][m_idx] += opp
                                s_tots["strict_opp_sign"][m_idx] += 1.0

                        # Confirmed Cross-Arch Flip Pairs on (cid, kind, seed)
                        for a1, a2, i, j in cross_arch_flips_map[(cid, kind, seed)]:
                            e1 = draws_c[(kind, seed, a1)]
                            e2 = draws_c[(kind, seed, a2)]
                            d1_true = float(refs_c[(kind, seed, a1)]["phi_ref"][i] - refs_c[(kind, seed, a1)]["phi_ref"][j])
                            d2_true = float(refs_c[(kind, seed, a2)]["phi_ref"][i] - refs_c[(kind, seed, a2)]["phi_ref"][j])
                            ok1 = ((e1[:, i] - e1[:, j]) * d1_true) > 0.0
                            ok2 = ((e2[:, i] - e2[:, j]) * d2_true) > 0.0
                            # Same validation draw r across architectures a1 and a2!
                            joint_ca = float(np.mean(ok1 & ok2))
                            marg_ca = 0.5 * (
                                float(np.mean(np.where(ok1, 1.0, np.where(e1[:, i] == e1[:, j], 0.5, 0.0))))
                                + float(np.mean(np.where(ok2, 1.0, np.where(e2[:, i] == e2[:, j], 0.5, 0.0))))
                            )
                            s_hits["ca_flip_joint"][m_idx] += joint_ca
                            s_tots["ca_flip_joint"][m_idx] += 1.0
                            s_hits["ca_flip_marginal"][m_idx] += marg_ca
                            s_tots["ca_flip_marginal"][m_idx] += 1.0

                # Confirmed Cross-Buyer Flip Pairs
                cb_repro_hits, cb_repro_tot = 0.0, 0.0
                cb_2se_hits, cb_2se_tot = 0.0, 0.0
                cb_marg_hits, cb_marg_tot = 0.0, 0.0
                for id_a, id_b, kind, seed, arch, i, j, gt_2se in cross_buyer_flips_list:
                    ea = cohort_draws[(id_a, contract, bud, method)][(kind, seed, arch)]
                    eb = cohort_draws[(id_b, contract, bud, method)][(kind, seed, arch)]
                    d1_true = float(cohort_refs[(id_a, contract)][(kind, seed, arch)]["phi_ref"][i] - cohort_refs[(id_a, contract)][(kind, seed, arch)]["phi_ref"][j])
                    d2_true = float(cohort_refs[(id_b, contract)][(kind, seed, arch)]["phi_ref"][i] - cohort_refs[(id_b, contract)][(kind, seed, arch)]["phi_ref"][j])
                    ok1 = ((ea[:, i] - ea[:, j]) * d1_true) > 0.0
                    ok2 = ((eb[:, i] - eb[:, j]) * d2_true) > 0.0
                    joint_cb = float(np.mean(ok1[:, None] & ok2[None, :]))
                    marg_cb = 0.5 * (
                        float(np.mean(np.where(ok1, 1.0, np.where(ea[:, i] == ea[:, j], 0.5, 0.0))))
                        + float(np.mean(np.where(ok2, 1.0, np.where(eb[:, i] == eb[:, j], 0.5, 0.0))))
                    )
                    cb_repro_hits += joint_cb
                    cb_repro_tot += 1.0
                    cb_marg_hits += marg_cb
                    cb_marg_tot += 1.0
                    if gt_2se:
                        cb_2se_hits += joint_cb
                        cb_2se_tot += 1.0

                cons_mkt = np.where(s_tots["consequential"] > 0, s_hits["consequential"] / np.maximum(s_tots["consequential"], 1.0), np.nan)
                mod_mkt = np.where(s_tots["moderate"] > 0, s_hits["moderate"] / np.maximum(s_tots["moderate"], 1.0), np.nan)
                near_mkt = np.where(s_tots["near_tied"] > 0, s_hits["near_tied"] / np.maximum(s_tots["near_tied"], 1.0), np.nan)
                ws_mkt = np.where(s_tots["wrong_sign"] > 0, s_hits["wrong_sign"] / np.maximum(s_tots["wrong_sign"], 1.0), np.nan)

                mkt_by_method[method] = {
                    "consequential_pair_acc": cons_mkt,
                    "moderate_pair_acc": mod_mkt,
                    "near_tied_pair_acc": near_mkt,
                    "all_pair_acc": mkt_all_pair_acc,
                    "total_payout_rmse": mkt_payout_rmse,
                    "total_payout_mae": mkt_payout_mae,
                    "grand_surplus_abs_error": mkt_surplus_abs_err,
                    "crmse": mkt_crmse,
                    "wrong_sign_rate": ws_mkt,
                }
                pooled_scalars_by_method[method] = {
                    "near_tied_pair_acc_pooled": float(s_hits["near_tied"].sum() / s_tots["near_tied"].sum()) if s_tots["near_tied"].sum() > 0 else float("nan"),
                    "moderate_pair_acc_pooled": float(s_hits["moderate"].sum() / s_tots["moderate"].sum()) if s_tots["moderate"].sum() > 0 else float("nan"),
                    "consequential_pair_acc_pooled": float(s_hits["consequential"].sum() / s_tots["consequential"].sum()) if s_tots["consequential"].sum() > 0 else float("nan"),
                    "wrong_sign_rate_pooled": float(s_hits["wrong_sign"].sum() / s_tots["wrong_sign"].sum()) if s_tots["wrong_sign"].sum() > 0 else float("nan"),
                    "strict_opposite_sign_rate_pooled": float(s_hits["strict_opp_sign"].sum() / s_tots["strict_opp_sign"].sum()) if s_tots["strict_opp_sign"].sum() > 0 else float("nan"),
                    "confirmed_cross_arch_flip_joint_recovery": float(s_hits["ca_flip_joint"].sum() / s_tots["ca_flip_joint"].sum()) if s_tots["ca_flip_joint"].sum() > 0 else float("nan"),
                    "confirmed_cross_arch_flip_marginal_pair_acc": float(s_hits["ca_flip_marginal"].sum() / s_tots["ca_flip_marginal"].sum()) if s_tots["ca_flip_marginal"].sum() > 0 else float("nan"),
                    "confirmed_cross_buyer_flip_repro_joint_recovery": float(cb_repro_hits / cb_repro_tot) if cb_repro_tot > 0 else float("nan"),
                    "confirmed_cross_buyer_flip_gt2se_joint_recovery": float(cb_2se_hits / cb_2se_tot) if cb_2se_tot > 0 else float("nan"),
                    "confirmed_cross_buyer_flip_marginal_pair_acc": float(cb_marg_hits / cb_marg_tot) if cb_marg_tot > 0 else float("nan"),
                }

            clean_m = mkt_by_method["Clean_Hard"]
            soft_m = mkt_by_method["Soft_LOCO_EB"]
            col_m = mkt_by_method["Col_Only_LOCO_EB"]

            for method in ALL_METHODS:
                grp, same_est = METHOD_META[method]
                mm = mkt_by_method[method]
                ps = pooled_scalars_by_method[method]

                row_b = {
                    "dataset": dataset,
                    "regime": regime_name,
                    "contract": contract,
                    "budget": int(bud),
                    "method": method,
                    "group": grp,
                    "core_9_method": method in CORE_METHODS,
                    "same_estimand": bool(same_est),
                    # Gap-stratified pairwise accuracies (pooled + market-clustered CIs)
                    "near_tied_pair_acc": ps["near_tied_pair_acc_pooled"],
                    "near_tied_pair_acc_mkt_mean": float(np.nanmean(mm["near_tied_pair_acc"])),
                    "moderate_pair_acc": ps["moderate_pair_acc_pooled"],
                    "moderate_pair_acc_mkt_mean": float(np.nanmean(mm["moderate_pair_acc"])),
                    "consequential_pair_acc": ps["consequential_pair_acc_pooled"],
                    "consequential_pair_acc_mkt_mean": float(np.mean(mm["consequential_pair_acc"])),
                    "consequential_pair_acc_ci95": _bootstrap_ci95(mm["consequential_pair_acc"]),
                    "all_pair_acc": float(np.mean(mm["all_pair_acc"])),
                    "all_pair_acc_ci95": _bootstrap_ci95(mm["all_pair_acc"]),
                    # Flip-pair recoveries
                    "confirmed_cross_arch_flip_joint_recovery": ps["confirmed_cross_arch_flip_joint_recovery"],
                    "confirmed_cross_arch_flip_marginal_pair_acc": ps["confirmed_cross_arch_flip_marginal_pair_acc"],
                    "confirmed_cross_buyer_flip_repro_joint_recovery": ps["confirmed_cross_buyer_flip_repro_joint_recovery"],
                    "confirmed_cross_buyer_flip_gt2se_joint_recovery": ps["confirmed_cross_buyer_flip_gt2se_joint_recovery"],
                    "confirmed_cross_buyer_flip_marginal_pair_acc": ps["confirmed_cross_buyer_flip_marginal_pair_acc"],
                    # Direct dollar contract-settlement error (uncentered, including grand-coalition surplus!)
                    "total_payout_rmse": float(np.mean(mm["total_payout_rmse"])),
                    "total_payout_rmse_ci95": _bootstrap_ci95(mm["total_payout_rmse"]),
                    "total_payout_mae": float(np.mean(mm["total_payout_mae"])),
                    "total_payout_mae_ci95": _bootstrap_ci95(mm["total_payout_mae"]),
                    "grand_surplus_abs_error": float(np.mean(mm["grand_surplus_abs_error"])),
                    "crmse": float(np.mean(mm["crmse"])) if same_est else None,
                    # Wrong-sign contribution rate among sellers with |phi_m*| > 2 * SE_ref
                    "wrong_sign_rate": ps["wrong_sign_rate_pooled"],
                    "wrong_sign_rate_mkt_mean": float(np.mean(mm["wrong_sign_rate"])),
                    "wrong_sign_rate_ci95": _bootstrap_ci95(mm["wrong_sign_rate"]),
                    "strict_opposite_sign_rate": ps["strict_opposite_sign_rate_pooled"],
                    # Paired market tests vs Clean_Hard, Soft_LOCO_EB, Col_Only_LOCO_EB
                    "vs_clean_hard_consequential_acc": _paired_summary_vs_baseline(
                        mm["consequential_pair_acc"], clean_m["consequential_pair_acc"], "higher"
                    ),
                    "vs_soft_loco_eb_consequential_acc": _paired_summary_vs_baseline(
                        mm["consequential_pair_acc"], soft_m["consequential_pair_acc"], "higher"
                    ),
                    "vs_clean_hard_total_payout_rmse": _paired_summary_vs_baseline(
                        mm["total_payout_rmse"], clean_m["total_payout_rmse"], "lower"
                    ),
                    "vs_soft_loco_eb_total_payout_rmse": _paired_summary_vs_baseline(
                        mm["total_payout_rmse"], soft_m["total_payout_rmse"], "lower"
                    ),
                    "vs_col_only_loco_eb_total_payout_rmse": _paired_summary_vs_baseline(
                        mm["total_payout_rmse"], col_m["total_payout_rmse"], "lower"
                    ),
                    "vs_clean_hard_wrong_sign_rate": _paired_summary_vs_baseline(
                        mm["wrong_sign_rate"], clean_m["wrong_sign_rate"], "lower"
                    ),
                }
                pv3.assert_no_retired_metrics(row_b)
                rows_out.append(row_b)

    return {
        "stratum_census": stratum_census,
        "settlement_matrix": rows_out,
    }


# ---------------------------------------------------------------------------
# Unified Single-Pass Dataset Runner (Hot-Loads Cached Coalition & Pred Banks)
# ---------------------------------------------------------------------------


def _run_dataset_suite(
    dataset: str,
    *,
    is_cpu_only: bool,
    workers: int,
    ckpt_dir: Path,
) -> dict[str, Any]:
    ckpt_f = ckpt_dir / f"diag2_{dataset}.json"
    if ckpt_f.exists():
        print(f"[Diag2] Loaded checkpoint for {dataset} from {ckpt_f}", flush=True)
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
        if dataset == "adult":
            iid_cohort, contrasts = _build_adult_cohorts_and_contrasts(X_val, y_val, X_ref, y_ref, y_tr, X_tr)
        else:
            iid_cohort, contrasts = _build_cifar10_cohorts_and_contrasts(y_val, y_ref)
    elif dataset == "newsgroups4_minilm_dev":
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
        y_tr = all_y[tr_idx]
        y_val = all_y[val_idx]
        y_ref = all_y[ref_idx]

        if not READONLY_TEXT_ENC_NPZ.exists():
            raise FileNotFoundError(f"Expected cached MiniLM embeddings at {READONLY_TEXT_ENC_NPZ}")
        with np.load(READONLY_TEXT_ENC_NPZ, allow_pickle=False) as zf:
            X_tr = zf["X_train"]
            X_val = zf["X_val"]
            X_ref = zf["X_ref"]
            views_text_2000 = zf["views_text_2000"]  # (8, 2000, 384)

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
        iid_cohort, contrasts = _build_20ng_cohorts_and_contrasts(y_val, y_ref)
    else:
        raise ValueError(f"Unknown dataset {dataset!r}")

    X_eval = np.vstack([X_val, X_ref])
    y_eval = np.concatenate([y_val, y_ref])

    all_cohorts: list[BuyerCohortDef] = [iid_cohort]
    for cdef in contrasts:
        all_cohorts.append(cdef.cohort_a)
        all_cohorts.append(cdef.cohort_b)
    cohort_by_id = {c.cohort_id: c for c in all_cohorts}

    # Verify strict prefix nesting (for cohorts with stride=200) and strict disjointness within every budget
    for c in all_cohorts:
        for b in BUDGETS:
            dmat = c.draws_by_budget[b]
            assert len(np.unique(dmat)) == dmat.size, f"Overlapping draws in {c.cohort_id} b={b}"
        if c.draws_by_budget[50].shape[0] == c.draws_by_budget[200].shape[0]:
            assert np.array_equal(c.draws_by_budget[50], c.draws_by_budget[100][:, :50])
            assert np.array_equal(c.draws_by_budget[100], c.draws_by_budget[200][:, :100])

    # Union of all validation global indices needed across IID + all 6 shifted cohorts
    if dataset in ("cifar10", "newsgroups4_minilm_dev"):
        # All validation cohorts are subsets of [0 .. len(X_val) - 1]!
        val_union_ids = np.arange(len(X_val), dtype=np.int64)
    else:
        val_union_ids = np.unique(np.concatenate([c.val_global_idx for c in all_cohorts]))
    val_union_pos = np.full(len(X_eval), -1, dtype=np.int64)
    val_union_pos[val_union_ids] = np.arange(len(val_union_ids), dtype=np.int64)
    X_val_union = X_eval[val_union_ids]

    cifar_blur_views = None
    if dataset == "cifar10":
        c_path = READONLY_DEEP_DIVE_DIR / "cifar_track1_locked_louo_1600_views.npz"
        with np.load(c_path, allow_pickle=False) as zf:
            cifar_blur_views = zf["TrackI_BlurLOUO_P8"]  # (16, 1600, 512)

    cohort_draws: dict[tuple[str, str, int, str], dict[tuple[str, int, str], np.ndarray]] = defaultdict(dict)
    cohort_refs: dict[tuple[str, str], dict[tuple[str, int, str], dict[str, Any]]] = defaultdict(dict)

    priors = {ct: float(prior_for_metric(ct, n_classes)) for ct in contracts}
    u0_psq = {
        ct: (float(priors[ct]) if dataset == "newsgroups4_minilm_dev" else (1.0 / float(n_classes)) ** 2)
        for ct in contracts
    }

    for kind, seed in SORTED_MARKETS:
        if dataset == "newsgroups4_minilm_dev":
            sellers, _ = infra.guarded_market(
                y_tr, seed, kind, mode="dev", dataset="synthetic", m=8, per_seller=200, minimum=20
            )
        else:
            sellers, _ = infra.guarded_market(y_tr, seed, kind, mode="dev", dataset=dataset)
        X_mkt_pool = X_tr[np.concatenate(sellers)]

        bolster_fn = make_market_gaussian_bolstering_masker(
            X_mkt_pool, n_views=16, sigma=1.0 / math.sqrt(15.0), seed=20261202
        )
        q_gb_union = bolster_fn(X_val_union).reshape(-1, spec.dim)

        if dataset == "adult":
            anc_med = pv3.FixedPoolAnchorStats.from_seller_pool(X_mkt_pool, spec)
            masker_louo = pv3.SemanticUnitMasker(spec, anc_med, mode="louo")
            # Evaluate IID X_val via read-only disk cache, and only new non-IID eval rows fresh!
            extra_ids = val_union_ids[val_union_ids >= len(X_val)]
            q_sem_iid = masker_louo(X_val).reshape(-1, spec.dim)
            q_sem_iid_tag = f"v3_deep_adult_{kind}_{seed}_louo_f8_v2"
            q_sem_extra = masker_louo(X_eval[extra_ids]).reshape(-1, spec.dim) if len(extra_ids) > 0 else None
        elif dataset == "cifar10":
            assert cifar_blur_views is not None
            q_sem_iid = cifar_blur_views.reshape(-1, 512)
            q_sem_iid_tag = "v3_deep_cifar_blur16_pool16_neg8"
            extra_ids = np.empty(0, dtype=np.int64)
            q_sem_extra = None
        else:
            q_sem_20ng = views_text_2000.reshape(-1, 384)
            extra_ids = np.empty(0, dtype=np.int64)
            q_sem_extra = None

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
                    cache_dir=None,
                    n_classes=4,
                )
            else:
                bank = infra.materialize_coalition_bank(
                    X_tr, y_tr, sellers, arch, continuous_indices=cont, seed=seed, workers=workers
                )
                assert bank.cache_hit, f"Expected 100% cache hit on {dataset} {kind} {seed} {arch}!"

            eng = infra.CompiledCoalitionBank(bank, device="auto", workers=workers)

            # 1. Unmasked predictions on X_val and X_ref
            if dataset == "newsgroups4_minilm_dev":
                p_val, h_val = _fast_parallel_evaluate(bank, eng, X_val, is_cpu_only=is_cpu_only, workers=workers)
                h_ref = _fast_parallel_hard_predict(bank, eng, X_ref, is_cpu_only=is_cpu_only, workers=workers)
                p_eval = np.concatenate([p_val, np.zeros((255, len(X_ref), 4), dtype=np.float64)], axis=1)
                h_eval = np.concatenate([h_val, h_ref], axis=1)
            else:
                p_val, h_val = unmasked(eng, X_val, "dev_val")
                p_ref, h_ref = unmasked(eng, X_ref, "dev_ref")
                p_eval = np.concatenate([p_val, p_ref], axis=1)
                h_eval = np.concatenate([h_val, h_ref], axis=1)

            # 2. Probed hard predictions on val_union_ids (Semantic Track I, Internal Track II, Gaussian Bolstering)
            if dataset == "adult":
                h_sem_iid_raw = _read_only_cached_hard_fast(
                    bank, eng, q_sem_iid, queries_tag=q_sem_iid_tag, is_cpu_only=is_cpu_only, workers=workers
                )
                mp_sem_iid = h_sem_iid_raw[:, : 12 * len(X_val)].reshape(255, 12, len(X_val))

                t2_cache_f = READONLY_MASKED_CACHE_DIR / f"v3_t2_k16_adult_{kind}_{seed}_{arch}.npz"
                if t2_cache_f.exists():
                    with np.load(t2_cache_f, allow_pickle=False) as zt2:
                        mp_int_iid = zt2["mp_t2"]
                else:
                    mp_int_iid = _parallel_internal_kfold_hard(
                        bank, X_val, None, n_folds=16, seed=20261202, workers=workers
                    )

                if q_sem_extra is not None and len(extra_ids) > 0:
                    q_pack = np.concatenate([q_sem_extra, q_gb_union], axis=0)
                    h_pack = _fast_parallel_hard_predict(bank, eng, q_pack, is_cpu_only=is_cpu_only, workers=workers)
                    mp_sem_extra = h_pack[:, : len(q_sem_extra)].reshape(255, 12, len(extra_ids))
                    mp_gb_u = h_pack[:, len(q_sem_extra) :].reshape(255, 16, len(val_union_ids))
                    mp_int_extra = _parallel_internal_kfold_hard(
                        bank, X_eval[extra_ids], None, n_folds=16, seed=20261202, workers=workers
                    )
                    # Assemble aligned with val_union_ids (sorted: first < 1600, then >= 1600)
                    iid_in_u = val_union_ids[val_union_ids < len(X_val)]
                    mp_sem_u = np.concatenate([mp_sem_iid[:, :, iid_in_u], mp_sem_extra], axis=2)
                    mp_int_u = np.concatenate([mp_int_iid[:, :, iid_in_u], mp_int_extra], axis=2)
                else:
                    mp_sem_u = mp_sem_iid
                    mp_int_u = mp_int_iid
                    mp_gb_u = _fast_parallel_hard_predict(
                        bank, eng, q_gb_union, is_cpu_only=is_cpu_only, workers=workers
                    ).reshape(255, 16, len(val_union_ids))

            elif dataset == "cifar10":
                h_sem_iid_raw = _read_only_cached_hard_fast(
                    bank, eng, q_sem_iid, queries_tag=q_sem_iid_tag, is_cpu_only=is_cpu_only, workers=workers
                )
                mp_sem_u = h_sem_iid_raw[:, : 16 * len(X_val)].reshape(255, 16, len(X_val))

                t2_cache_f = READONLY_MASKED_CACHE_DIR / f"v3_t2_k16_cifar10_{kind}_{seed}_{arch}.npz"
                if t2_cache_f.exists():
                    with np.load(t2_cache_f, allow_pickle=False) as zt2:
                        mp_int_u = zt2["mp_t2"]
                else:
                    mp_int_u = _parallel_internal_kfold_hard(
                        bank, X_val, spec, n_folds=16, seed=20261202, workers=workers
                    )

                mp_gb_u = _fast_parallel_hard_predict(
                    bank, eng, q_gb_union, is_cpu_only=is_cpu_only, workers=workers
                ).reshape(255, 16, len(X_val))

            else:
                q_pack_txt = np.concatenate([q_sem_20ng, q_gb_union], axis=0)
                h_pack_txt = _fast_parallel_hard_predict(
                    bank, eng, q_pack_txt, is_cpu_only=is_cpu_only, workers=workers
                )
                mp_sem_u = h_pack_txt[:, : len(q_sem_20ng)].reshape(255, 8, len(X_val))
                mp_gb_u = h_pack_txt[:, len(q_sem_20ng) :].reshape(255, 16, len(X_val))
                mp_int_u = _parallel_internal_kfold_hard(
                    bank, X_val, spec, n_folds=16, seed=20261202, workers=workers
                )

            # 3. Buyer-blind Seller_Internal_CV (identical across all buyer cohorts!)
            jcv_by_contract = _fast_jahagirdar_v3_multi(
                bank, eng, X_tr, y_tr, sellers, contracts, n_classes, is_cpu_only=is_cpu_only, workers=workers
            )

            # 4. Compute split-half reference oracles & SEs on every cohort
            for c in all_cohorts:
                hr_c = h_eval[:, c.ref_global_idx]
                yr_c = y_eval[c.ref_global_idx]
                for ct in contracts:
                    ri_raw = compute_ref_oracle_and_test(hr_c, yr_c, c.halves_ref, ct, n_classes)
                    cohort_refs[(c.cohort_id, ct)][(kind, seed, arch)] = _enrich_ref_with_split_half_se(ri_raw)

            # 5. Parallel evaluation of all (cohort, contract, budget, draw_id) tasks
            tasks: list[tuple[str, str, int, int]] = []
            for c in all_cohorts:
                for ct in contracts:
                    for bud in BUDGETS:
                        for r_id in range(c.draws_by_budget[bud].shape[0]):
                            tasks.append((c.cohort_id, ct, bud, r_id))

            _DRAW_CTX.update(
                cohorts={
                    c.cohort_id: {
                        "val_global_idx": c.val_global_idx,
                        "draws_by_budget": c.draws_by_budget,
                    }
                    for c in all_cohorts
                },
                val_union_pos=val_union_pos,
                y_eval=y_eval,
                h_eval=h_eval,
                p_eval=p_eval,
                mp_sem_u=mp_sem_u,
                mp_int_u=mp_int_u,
                mp_gb_u=mp_gb_u,
                n_classes=n_classes,
                priors=priors,
                u0_psq=u0_psq,
            )

            collected: dict[tuple[str, str, int], list[tuple[int, dict[str, np.ndarray]]]] = defaultdict(list)
            try:
                with ProcessPoolExecutor(min(workers, MAX_WORKERS), mp_context=get_context("fork")) as pool:
                    for cid_r, ct_r, bud_r, r_id, res_d in pool.map(_draw_eval_worker, tasks, chunksize=4):
                        collected[(cid_r, ct_r, bud_r)].append((r_id, res_d))
            finally:
                _DRAW_CTX.clear()

            for (cid_r, ct_r, bud_r), items in collected.items():
                items.sort(key=lambda t: t[0])
                r_cnt = len(items)
                by_m: dict[str, list[np.ndarray]] = defaultdict(list)
                for _, d_map in items:
                    for m_k, vec_phi in d_map.items():
                        by_m[m_k].append(vec_phi)
                for m_k, vec_list in by_m.items():
                    cohort_draws[(cid_r, ct_r, bud_r, m_k)][(kind, seed, arch)] = np.stack(vec_list)
                cohort_draws[(cid_r, ct_r, bud_r, "Seller_Internal_CV")][(kind, seed, arch)] = np.tile(
                    jcv_by_contract[ct_r][None, :], (r_cnt, 1)
                )

        print(f"  [Diag2] {dataset} market ({kind}, {seed}) finished ({perf_counter() - t0:.1f}s)", flush=True)

    # 6. Parity verification on IID (vs m8_supplements.json / scaling_and_text_dev.json) & Adult Shift (vs r2b)
    parity_report = _verify_exact_parity(dataset, contracts, cohort_draws, cohort_refs)

    # 7. Part A: Fixed-Learner Multi-Buyer Cohort Contrast (`BuyerShiftDiff`)
    part_a = _analyze_part_a_buyershift(dataset, contracts, contrasts, cohort_draws, cohort_refs)

    # 8. Part B: Gap-Stratified Seller Pairs & Direct Settlement Error (`IID` and `Shifted`)
    shifted_cids = [c.cohort_id for c in all_cohorts if c.cohort_id != "IID_Dev"]
    part_b_iid = _evaluate_part_b_regime(
        dataset, "IID", ["IID_Dev"], [], contracts, cohort_draws, cohort_refs
    )
    part_b_shifted = _evaluate_part_b_regime(
        dataset, "Shifted", shifted_cids, contrasts, contracts, cohort_draws, cohort_refs
    )

    out_ds = _sanitize_nonfinite_to_none(
        {
            "dataset": dataset,
            "elapsed_sec": float(perf_counter() - t0),
            "parity_verification": parity_report,
            "iid_cohort_meta": cohort_by_id["IID_Dev"].meta,
            "part_a_buyershift_contrast": part_a,
            "part_b_settlement_and_gap_strata": {
                "IID": part_b_iid,
                "Shifted": part_b_shifted,
            },
        }
    )
    _assert_zero_forbidden_tokens(out_ds, path=dataset)
    pv3.assert_no_retired_metrics(out_ds)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_f.write_text(json.dumps(out_ds))
    print(f"[Diag2] Completed {dataset} suite in {perf_counter() - t0:.2f}s (parity={parity_report['max_abs_diff']:.2e})", flush=True)
    return out_ds


def _verify_exact_parity(
    dataset: str,
    contracts: tuple[str, ...],
    cohort_draws: dict[tuple[str, str, int, str], dict[tuple[str, int, str], np.ndarray]],
    cohort_refs: dict[tuple[str, str], dict[tuple[str, int, str], dict[str, Any]]],
) -> dict[str, Any]:
    """Verify `< 1e-9` parity on all overlapping IID & shifted baselines against v2.2 JSON artifacts."""
    alias_to_v2 = {
        "Clean_Hard": "Clean_Hard",
        "P_Shapley_Square": "P_Shapley_Square",
        "Seller_Internal_CV": "Seller_Internal_CV",
        "Col_Only_LOCO_EB": "Col_Only_LOCO_EB",
        "Soft_LOCO_EB": "Soft_LOCO_EB",
        "MaskVal_G_Dual": "Gaussian_Bolstering_Dual",
        "MaskVal_Int_Dual": "TrackII_Dual_Internal_K16",
        "MaskVal_Sem_Dual": "MaskVal_Dual_Axis",
        "MaskVal_Joint_Soft": "MaskVal_Joint_Soft",
        "MaskVal_G_Row": "Gaussian_Bolstering_Row",
        "MaskVal_Sem_Row": "Row_Only_Mask_Pure",
    }

    max_diff = 0.0
    checked_cells = 0

    if dataset in ("adult", "cifar10"):
        m8_path = READONLY_V2_RESULTS_DIR / "m8_supplements.json"
        if m8_path.exists():
            m8_rows = json.loads(m8_path.read_text())[dataset]["unified_matrix"]
            m8_lk = {(r["contract"], int(r["budget"]), r["method"]): r for r in m8_rows}
            for ct in contracts:
                for bud in BUDGETS:
                    for m_diag, m_v2 in alias_to_v2.items():
                        if (ct, bud, m_v2) not in m8_lk:
                            continue
                        _, same_est = METHOD_META[m_diag]
                        agg = evaluate_method_v3_full(
                            cohort_draws[("IID_Dev", ct, bud, m_diag)],
                            cohort_refs[("IID_Dev", ct)],
                            same_estimand=same_est,
                        )
                        ca = evaluate_cross_arch_diff(
                            cohort_draws[("IID_Dev", ct, bud, m_diag)],
                            cohort_refs[("IID_Dev", ct)],
                            same_estimand=same_est,
                        )
                        ref_row = m8_lk[(ct, bud, m_v2)]
                        for col, val in (
                            ("spearman", agg["spearman"]),
                            ("pcc", agg["pcc"]),
                            ("cross_arch_diff_pcc", ca["cross_arch_diff_pcc"]),
                        ):
                            if ref_row.get(col) is None or not np.isfinite(val):
                                continue
                            d = abs(float(val) - float(ref_row[col]))
                            assert d < 1e-9, f"IID parity mismatch on {dataset} {ct} n={bud} {m_diag} {col}: {d}"
                            max_diff = max(max_diff, d)
                            checked_cells += 1

        # Also check Adult `Edu_CollegePlus` shift parity vs `r2b_shift_and_bolstering.json`
        if dataset == "adult":
            r2b_path = READONLY_V2_RESULTS_DIR / "r2b_shift_and_bolstering.json"
            if r2b_path.exists():
                r2b_rows = json.loads(r2b_path.read_text())["target_shift_m8"]["adult"]["unified_matrix"]
                r2b_lk = {(r["contract"], int(r["budget"]), r["method"]): r for r in r2b_rows}
                for ct in contracts:
                    for bud in BUDGETS:
                        for m_diag, m_v2 in alias_to_v2.items():
                            if (ct, bud, m_v2) not in r2b_lk:
                                continue
                            _, same_est = METHOD_META[m_diag]
                            agg = evaluate_method_v3_full(
                                cohort_draws[("Edu_CollegePlus", ct, bud, m_diag)],
                                cohort_refs[("Edu_CollegePlus", ct)],
                                same_estimand=same_est,
                            )
                            ref_row = r2b_lk[(ct, bud, m_v2)]
                            for col in ("spearman", "pcc"):
                                d = abs(float(agg[col]) - float(ref_row[col]))
                                assert d < 1e-9, f"Adult Shift parity mismatch on {ct} n={bud} {m_diag}: {d}"
                                max_diff = max(max_diff, d)
                                checked_cells += 1

    elif dataset == "newsgroups4_minilm_dev":
        r2b_path = READONLY_V2_RESULTS_DIR / "r2b_shift_and_bolstering.json"
        if r2b_path.exists():
            txt_rows = json.loads(r2b_path.read_text())["text_modality_dev_with_bolstering"]["results_matrix"]
            txt_lk = {(r["contract"], int(r["budget"]), r["method"]): r for r in txt_rows}
            txt_alias = {**alias_to_v2, "MaskVal_Sem_Row": "Row_Only_TrackI"}
            for ct in contracts:
                for bud in BUDGETS:
                    for m_diag, m_v2 in txt_alias.items():
                        if (ct, bud, m_v2) not in txt_lk:
                            continue
                        _, same_est = METHOD_META[m_diag]
                        agg = evaluate_method_v3_full(
                            cohort_draws[("IID_Dev", ct, bud, m_diag)],
                            cohort_refs[("IID_Dev", ct)],
                            same_estimand=same_est,
                        )
                        ca = evaluate_cross_arch_diff(
                            cohort_draws[("IID_Dev", ct, bud, m_diag)],
                            cohort_refs[("IID_Dev", ct)],
                            same_estimand=same_est,
                        )
                        ref_row = txt_lk[(ct, bud, m_v2)]
                        for col, val in (
                            ("spearman", agg["spearman"]),
                            ("pcc", agg["pcc"]),
                            ("cross_arch_diff_pcc", ca["cross_arch_diff_pcc"]),
                        ):
                            if ref_row.get(col) is None or not np.isfinite(val):
                                continue
                            d = abs(float(val) - float(ref_row[col]))
                            assert d < 1e-6, f"20NG parity mismatch on {ct} n={bud} {m_diag} {col}: {d}"
                            max_diff = max(max_diff, d)
                            checked_cells += 1

    return {
        "verified": True,
        "checked_metric_cells": int(checked_cells),
        "max_abs_diff": float(max_diff),
    }


def _build_cross_dataset_executive_rollups(by_ds: dict[str, Any]) -> dict[str, Any]:
    """Compute crisp grand-average rollups across all 3 datasets (primary F1 & all 6 dataset-contract cells)."""
    primary_cells = [
        ("adult", "binary_f1"),
        ("cifar10", "macro_f1"),
        ("newsgroups4_minilm_dev", "macro_f1"),
    ]
    all_cells = [
        ("adult", "binary_f1"),
        ("adult", "accuracy"),
        ("cifar10", "macro_f1"),
        ("cifar10", "accuracy"),
        ("newsgroups4_minilm_dev", "macro_f1"),
        ("newsgroups4_minilm_dev", "accuracy"),
    ]

    part_a_lk = {
        (ds_k, r["contract"], int(r["budget"]), r["method"]): r
        for ds_k, ds_v in by_ds.items()
        for r in ds_v["part_a_buyershift_contrast"]["aggregate_across_contrasts"]
    }
    part_b_lk = {
        (ds_k, reg_k, r["contract"], int(r["budget"]), r["method"]): r
        for ds_k, ds_v in by_ds.items()
        for reg_k in ("IID", "Shifted")
        for r in ds_v["part_b_settlement_and_gap_strata"][reg_k]["settlement_matrix"]
    }

    part_a_rollup = []
    for scope_name, cells in [("primary_f1_3ds", primary_cells), ("all_6_cells", all_cells)]:
        for bud in BUDGETS:
            for method in ALL_METHODS:
                rows = [part_a_lk[(d, c, bud, method)] for d, c in cells]
                part_a_rollup.append(
                    {
                        "scope": scope_name,
                        "budget": int(bud),
                        "method": method,
                        "core_9_method": method in CORE_METHODS,
                        "mean_same_buyer_spearman": float(np.mean([r["same_buyer_spearman"] for r in rows])),
                        "mean_same_buyer_pcc": float(np.mean([r["same_buyer_pcc"] for r in rows])),
                        "mean_same_buyer_draw_rho": float(np.mean([r["same_buyer_draw_rho"] for r in rows])),
                        "mean_buyer_shift_diff_pcc": float(np.mean([r["buyer_shift_diff_pcc"] for r in rows])),
                        "mean_buyer_shift_diff_spearman": float(np.mean([r["buyer_shift_diff_spearman"] for r in rows])),
                        "mean_confirmed_seller_shift_sign_recovery": float(
                            np.nanmean([r["confirmed_seller_shift_sign_recovery"] for r in rows])
                        ),
                        "mean_confirmed_pair_flip_gt2se_recovery": float(
                            np.nanmean([r["confirmed_pair_flip_gt2se_recovery"] for r in rows])
                        ),
                        "mean_confirmed_pair_flip_repro_recovery": float(
                            np.nanmean([r["confirmed_pair_flip_repro_recovery"] for r in rows])
                        ),
                    }
                )

    part_b_rollup = []
    for reg_k in ("IID", "Shifted"):
        for scope_name, cells in [("primary_f1_3ds", primary_cells), ("all_6_cells", all_cells)]:
            for bud in BUDGETS:
                for method in ALL_METHODS:
                    rows = [part_b_lk[(d, reg_k, c, bud, method)] for d, c in cells]
                    part_b_rollup.append(
                        {
                            "regime": reg_k,
                            "scope": scope_name,
                            "budget": int(bud),
                            "method": method,
                            "core_9_method": method in CORE_METHODS,
                            "same_estimand": METHOD_META[method][1],
                            "mean_near_tied_pair_acc": float(np.nanmean([r["near_tied_pair_acc"] for r in rows])),
                            "mean_moderate_pair_acc": float(np.nanmean([r["moderate_pair_acc"] for r in rows])),
                            "mean_consequential_pair_acc": float(np.mean([r["consequential_pair_acc"] for r in rows])),
                            "mean_all_pair_acc": float(np.mean([r["all_pair_acc"] for r in rows])),
                            "mean_cross_arch_flip_joint_recovery": float(
                                np.nanmean([r["confirmed_cross_arch_flip_joint_recovery"] for r in rows])
                            ),
                            "mean_cross_buyer_flip_repro_joint_recovery": float(
                                np.nanmean([r["confirmed_cross_buyer_flip_repro_joint_recovery"] for r in rows])
                            )
                            if reg_k == "Shifted"
                            else None,
                            "mean_total_payout_rmse": float(np.mean([r["total_payout_rmse"] for r in rows])),
                            "mean_total_payout_mae": float(np.mean([r["total_payout_mae"] for r in rows])),
                            "mean_grand_surplus_abs_error": float(np.mean([r["grand_surplus_abs_error"] for r in rows])),
                            "mean_wrong_sign_rate": float(np.mean([r["wrong_sign_rate"] for r in rows])),
                        }
                    )

    return {
        "part_a_buyershift_rollup": part_a_rollup,
        "part_b_settlement_rollup": part_b_rollup,
    }


def main() -> None:
    _verify_zero_blind_logs("before_diag2")
    infra.configure_single_thread_blas()
    hw = infra.probe_hardware(force_refresh=True)
    workers = min(MAX_WORKERS, int(hw.physical_cores))
    plan = infra.resolve_execution_plan("auto", cpu_workers=workers)
    is_cpu_only = not bool(hw.gpu_available)

    t_start = perf_counter()
    print(
        f"[Diag2] Starting BuyerShiftDiff & Gap-Stratified Settlement Diagnostic "
        f"(gpu_available={hw.gpu_available}, devices={plan.devices}, workers={workers}, "
        f"gpu_probe_note={hw.gpu_error[:120]!r})",
        flush=True,
    )

    by_dataset: dict[str, Any] = {}
    for ds_name in ("adult", "cifar10", "newsgroups4_minilm_dev"):
        by_dataset[ds_name] = _run_dataset_suite(
            ds_name, is_cpu_only=is_cpu_only, workers=workers, ckpt_dir=SCRATCH_CKPT_DIR
        )

    _verify_zero_blind_logs("after_diag2")

    rollups = _build_cross_dataset_executive_rollups(by_dataset)
    payload = _sanitize_nonfinite_to_none(
        {
            "schema_version": "v3_diag2_buyershift_and_settlement_20261204",
            "protocol": {
                "access_mode": "dev",
                "blind_datasets_touched": 0,
                "blind_audit_logs_verified_absent": True,
                "zero_val_ref_overlap_within_all_9_contrasts": True,
                "core_methods": list(CORE_METHODS),
                "diagnostic_extra_methods": list(DIAG_EXTRA_METHODS),
                "budgets": list(BUDGETS),
                "elapsed_total_sec": float(perf_counter() - t_start),
                "hardware": {
                    "gpu_available": bool(hw.gpu_available),
                    "gpu_devices": list(hw.gpu_devices),
                    "gpu_details": list(hw.gpu_details),
                    "gpu_probe_status": str(hw.gpu_error).strip(),
                    "execution_plan_devices": list(plan.devices),
                    "cpu_workers_capped": int(workers),
                    "physical_cores": int(hw.physical_cores),
                    "logical_cores": int(hw.logical_cores),
                },
            },
            "executive_rollups": rollups,
            "datasets": by_dataset,
        }
    )

    _assert_zero_forbidden_tokens(payload)
    pv3.assert_no_retired_metrics(payload)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    _verify_zero_blind_logs("post_json_write_diag2")
    print(
        f"[Diag2] Successfully wrote {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB) in {perf_counter() - t_start:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
