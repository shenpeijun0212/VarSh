"""De-engineered, parameter-free community-standard metric & utility suite for Protocol V3.

Clean Metric Hierarchy (aligned with AGENTS.md Section 4 & Blind-Audit Red Line 3):
  1. Primary Reference Fidelity (`D_ref`): `Spearman` rank correlation and `PCC` (Pearson linear
     correlation) — 100% invariant to common-mode masking score drop and positive linear scaling.
     Auxiliary optional reference for same-estimand SV methods: `Centered-RMSE` (`centered_expected_rmse`
     / `centered_rmse`) and exact parameter-free seller-centered Bias-Variance decomposition
     (`centered_expected_mse == centered_bias_sq + centered_variance`). Uncentered single-model
     `absRMSE` is retired from main tables.
  2. Downstream Buyer Utility (`D_test`): `Regret@k` for exact `M <= 14` (oracle selected strictly
     on `D_ref`, evaluated on `D_test`, exact expectation over ties) + `downstream_sampled_utility_v3`
     (`Test Utility@k`, `Delta U@k`) for `M >= 16` without requiring `2^M` dense tables.
  3. Cross-Draw Stability: parameter-free mean pairwise Spearman `pairwise_rank_rho` (with guard
     against degenerate-draw survivor bias) + per-market `all_zero_rate` & `cross_draw_sd`.
  4. Honest System Cost Ledger: enforced accounting of `t_train_sec + t_encode_sec + t_val_sec`.
  5. Ratio-of-Expectations Hard Survival Utilities (`eval_masked_roe_utility_v3`) & global-`C`
     `eval_hard_utility_v3`.

Permanently bans the retired truncated share metric.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from typing import Any, Callable, Mapping, Sequence
import numpy as np
from scipy.stats import rankdata, wilcoxon

from .fairness_guard import CostAccountingError
from .schema_v3 import DatasetSpecV3


def _safe_divide(num: np.ndarray | float, den: np.ndarray | float, fill: float = np.nan) -> np.ndarray:
    num_a, den_a = np.broadcast_arrays(np.asarray(num, dtype=float), np.asarray(den, dtype=float))
    out = np.full(num_a.shape, fill, dtype=float)
    valid = np.isfinite(num_a) & np.isfinite(den_a) & (den_a != 0.0)
    np.divide(num_a, den_a, out=out, where=valid)
    return out


def _resolve_n_classes(
    metric: str,
    spec: DatasetSpecV3 | None,
    n_classes: int | None,
) -> int | None:
    if spec is not None and n_classes is not None and spec.n_classes != n_classes:
        raise ValueError(f"Conflicting n_classes={n_classes} vs spec.n_classes={spec.n_classes}")
    resolved = spec.n_classes if spec is not None else n_classes
    if metric == "binary_f1":
        if resolved is not None and resolved != 2:
            raise ValueError(f"binary_f1 requires 2 classes, got n_classes={resolved}")
        return 2
    if metric == "macro_f1":
        if resolved is None or resolved < 2:
            raise ValueError(
                "macro_f1 in Protocol V3 requires explicit global `n_classes >= 2` (or `spec=DatasetSpecV3`) "
                "so missing classes in small cold-start draws are never silently dropped."
            )
        return int(resolved)
    if metric == "accuracy":
        return int(resolved) if resolved is not None else None
    raise ValueError(f"Unsupported V3 utility metric={metric!r}; expected 'accuracy', 'binary_f1', or 'macro_f1'")


def _validate_class_ids(arr: np.ndarray, name: str, n_classes: int | None) -> np.ndarray:
    a = np.asarray(arr)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values")
    a_int = np.rint(a).astype(np.int64)
    if a.size > 0 and np.max(np.abs(a - a_int)) > 1e-6:
        raise ValueError(f"{name} must contain integer class IDs")
    if n_classes is not None and a_int.size > 0:
        lo, hi = int(np.min(a_int)), int(np.max(a_int))
        if lo < 0 or hi >= n_classes:
            raise ValueError(
                f"{name} class IDs out of global range 0..{n_classes - 1} (got min={lo}, max={hi}); "
                "for Covertype Top-4 raw labels {1,2,3,7}, call remap_covertype_top4 first."
            )
    return a_int


def eval_hard_utility_v3(
    pred: np.ndarray,
    y: np.ndarray,
    metric: str = "accuracy",
    *,
    spec: DatasetSpecV3 | None = None,
    n_classes: int | None = None,
) -> np.ndarray | float:
    """Evaluate unmasked hard predictions `(..., N)` against `y` `(N,)` with fixed global `0..C-1`."""
    c_total = _resolve_n_classes(metric, spec, n_classes)
    y_int = _validate_class_ids(y, "y", c_total)
    p_int = _validate_class_ids(pred, "pred", c_total)
    if y_int.ndim != 1 or len(y_int) == 0:
        raise ValueError(f"y must be a non-empty 1D label array, got shape={y_int.shape}")
    if p_int.shape[-1:] != y_int.shape:
        raise ValueError(f"pred shape {p_int.shape} does not align with y shape {y_int.shape}")

    if metric == "accuracy":
        res = np.mean(p_int == y_int, axis=-1)
        return float(res) if res.ndim == 0 else res

    if metric == "binary_f1":
        tp = np.sum((p_int == 1) & (y_int == 1), axis=-1, dtype=np.float64)
        denom = np.sum(y_int == 1, axis=-1, dtype=np.float64) + np.sum(p_int == 1, axis=-1, dtype=np.float64)
        res = _safe_divide(2.0 * tp, denom, fill=0.0)
        return float(res) if res.ndim == 0 else res

    # macro_f1 over fixed global classes {0, ..., C - 1} with 0/0 -> 0.0
    assert c_total is not None
    classes = np.arange(c_total, dtype=np.int64)
    p_eq = p_int[..., None] == classes  # (..., N, C)
    y_eq = y_int[:, None] == classes  # (N, C)
    tp_c = np.sum(p_eq & y_eq, axis=-2, dtype=np.float64)
    denom_c = np.sum(p_eq, axis=-2, dtype=np.float64) + np.sum(y_eq, axis=-2, dtype=np.float64)
    f1_c = _safe_divide(2.0 * tp_c, denom_c, fill=0.0)
    res = np.mean(f1_c, axis=-1)
    return float(res) if res.ndim == 0 else res


def eval_masked_roe_utility_v3(
    masked_preds: np.ndarray,
    y: np.ndarray,
    metric: str = "accuracy",
    *,
    spec: DatasetSpecV3 | None = None,
    n_classes: int | None = None,
) -> np.ndarray | float:
    """Evaluate hard predictions on `K` masked views `(..., K, N)` via Ratio-of-Expectations (RoE).

    Implements Blind-Audit Red Line 3:
      - Sample-wise class survival rate `p_tilde_{S, c}(x_i) = (1/K) sum_k 1{y_hat_S(T_k(x_i)) == c}`
        depends strictly on `(x_i, f_S)` (100% sample-wise pure and temperature-scale invariant).
      - `binary_f1` (`F1^RoE`): `2 * sum_i y_i p_tilde_1(x_i) / (sum_i y_i + sum_i p_tilde_1(x_i))`.
      - `macro_f1`: average over fixed global `{0, ..., C - 1}` of per-class RoE F1 (`0/0 -> 0.0`),
        eliminating O(1/N) Jensen ratio bias and single-view `0/0` degeneracies.
    """
    c_total = _resolve_n_classes(metric, spec, n_classes)
    y_int = _validate_class_ids(y, "y", c_total)
    mp_int = _validate_class_ids(masked_preds, "masked_preds", c_total)
    if y_int.ndim != 1 or len(y_int) == 0:
        raise ValueError(f"y must be a non-empty 1D label array, got shape={y_int.shape}")
    if mp_int.ndim < 2 or mp_int.shape[-1] != len(y_int) or mp_int.shape[-2] < 1:
        raise ValueError(
            f"masked_preds must have shape (..., K >= 1, N={len(y_int)}), got {mp_int.shape}"
        )

    if metric == "accuracy":
        surv_correct = np.mean(mp_int == y_int, axis=-2, dtype=np.float64)  # (..., N)
        res = np.mean(surv_correct, axis=-1)
        return float(res) if res.ndim == 0 else res

    if metric == "binary_f1":
        p_surv = np.mean(mp_int == 1, axis=-2, dtype=np.float64)  # (..., N)
        y_f = (y_int == 1).astype(np.float64)
        tp_exp = np.sum(p_surv * y_f, axis=-1)
        denom_exp = np.sum(y_f) + np.sum(p_surv, axis=-1)
        res = _safe_divide(2.0 * tp_exp, denom_exp, fill=0.0)
        return float(res) if res.ndim == 0 else res

    assert c_total is not None
    classes = np.arange(c_total, dtype=np.int64)
    # mp_int[..., None]: (..., K, N, 1) == (C,) -> mean over K axis (-3) -> (..., N, C)
    p_surv_c = np.mean(mp_int[..., None] == classes, axis=-3, dtype=np.float64)
    y_eq_c = (y_int[:, None] == classes).astype(np.float64)  # (N, C)
    tp_exp_c = np.sum(p_surv_c * y_eq_c, axis=-2)
    denom_exp_c = np.sum(y_eq_c, axis=-2) + np.sum(p_surv_c, axis=-2)
    f1_roe_c = _safe_divide(2.0 * tp_exp_c, denom_exp_c, fill=0.0)
    res = np.mean(f1_roe_c, axis=-1)
    return float(res) if res.ndim == 0 else res


def pcc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation along the last axis; constant or non-finite vectors return `NaN`."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    a_arr, b_arr = np.broadcast_arrays(a_arr, b_arr)
    finite_vec = np.all(np.isfinite(a_arr), axis=-1) & np.all(np.isfinite(b_arr), axis=-1)
    a_safe = np.where(finite_vec[..., None], a_arr, 0.0)
    b_safe = np.where(finite_vec[..., None], b_arr, 0.0)
    a_c = a_safe - a_safe[..., :1]
    b_c = b_safe - b_safe[..., :1]
    a_c = a_c - a_c.mean(axis=-1, keepdims=True)
    b_c = b_c - b_c.mean(axis=-1, keepdims=True)
    num = (a_c * b_c).sum(axis=-1)
    den = np.linalg.norm(a_c, axis=-1) * np.linalg.norm(b_c, axis=-1)
    corr = _safe_divide(num, den, np.nan)
    return np.where(finite_vec, corr, np.nan)


def spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman rank correlation along the last axis; constant or non-finite vectors return `NaN`."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    a_arr, b_arr = np.broadcast_arrays(a_arr, b_arr)
    finite_vec = np.all(np.isfinite(a_arr), axis=-1) & np.all(np.isfinite(b_arr), axis=-1)
    a_safe = np.where(finite_vec[..., None], a_arr, 0.0)
    b_safe = np.where(finite_vec[..., None], b_arr, 0.0)
    ra = rankdata(a_safe, axis=-1)
    rb = rankdata(b_safe, axis=-1)
    corr = pcc(ra, rb)
    return np.where(finite_vec, corr, np.nan)


_MULTI_DRAW_ESTIMAND_KEYS: tuple[str, ...] = (
    "mae",
    "rmse",
    "expected_rmse",
    "centered_rmse",
    "centered_expected_rmse",
    "expected_mse",
    "bias_sq",
    "variance",
    "bias_var_identity_gap",
    "centered_expected_mse",
    "centered_bias_sq",
    "centered_variance",
    "centered_identity_gap",
)

_SINGLE_DRAW_ESTIMAND_KEYS: tuple[str, ...] = (
    "mae",
    "mse",
    "rmse",
    "mean_shift_bias2",
    "centered_mse",
    "centered_rmse",
)


def reference_fidelity_v3(
    estimates: np.ndarray,
    reference: np.ndarray,
    *,
    same_estimand: bool = True,
    has_draw_axis: bool | None = None,
    min_valid_draw_rate: float = 0.5,
) -> dict[str, Any]:
    """Compute Pillar 1 Reference Fidelity against `D_ref` ground-truth valuations.

    Primary metrics (all groups G0-G5): `spearman` and `pcc`.
    Guards against degenerate-draw survivor bias & silent NaN skipping:
      - Any literal `NaN`/`Inf` entry in `estimates` or `reference` propagates `NaN` to market summaries.
      - Whenever fewer than `min_valid_draw_rate` (default `0.5`, matching `draw_stability_v3`) of the
        `R` draws produce non-constant rankings, `spearman` / `pcc` return `NaN` so a 95%-all-zero
        estimator with 1 lucky draw can never achieve `1.0`.
    """
    if not (0.0 < min_valid_draw_rate <= 1.0):
        raise ValueError("min_valid_draw_rate must be in (0, 1]")
    est = np.asarray(estimates, dtype=float)
    ref = np.asarray(reference, dtype=float)
    if has_draw_axis is None:
        has_draw_axis = est.ndim == ref.ndim + 1

    if has_draw_axis:
        if est.shape[:-2] != ref.shape[:-1] or est.shape[-1] != ref.shape[-1]:
            raise ValueError(f"Incompatible multi-draw shapes: estimates={est.shape}, ref={ref.shape}")
        finite_market = np.all(np.isfinite(est), axis=(-2, -1)) & np.all(np.isfinite(ref), axis=-1)
        ref_exp = ref[..., None, :]
        rho = spearman(est, ref_exp)
        r_lin = pcc(est, ref_exp)
        valid_rho = np.isfinite(rho)
        valid_pcc = np.isfinite(r_lin)
        deg_rate = np.mean(~valid_rho, axis=-1)
        valid_draw_rate = np.mean(valid_rho, axis=-1)
        valid_pcc_rate = np.mean(valid_pcc, axis=-1)

        rho_raw = _safe_divide(np.nansum(rho, axis=-1), valid_rho.sum(axis=-1), np.nan)
        pcc_raw = _safe_divide(np.nansum(r_lin, axis=-1), valid_pcc.sum(axis=-1), np.nan)
        rho_mean = np.where(finite_market & (valid_draw_rate >= min_valid_draw_rate), rho_raw, np.nan)
        pcc_mean = np.where(finite_market & (valid_pcc_rate >= min_valid_draw_rate), pcc_raw, np.nan)

        if ref.ndim == 1:
            rho_mean = float(rho_mean)
            pcc_mean = float(pcc_mean)
            deg_rate = float(deg_rate)
            valid_draw_rate = float(valid_draw_rate)

        out: dict[str, Any] = {
            "spearman": rho_mean,
            "pcc": pcc_mean,
            "spearman_draws": np.where(finite_market[..., None], rho, np.nan),
            "pcc_draws": np.where(finite_market[..., None], r_lin, np.nan),
            "degeneracy_rate": deg_rate,
            "valid_draw_rate": valid_draw_rate,
        }
        if not same_estimand:
            nan_fill = np.full(ref.shape[:-1], np.nan, dtype=float)
            for k in _MULTI_DRAW_ESTIMAND_KEYS:
                out[k] = nan_fill.copy() if nan_fill.ndim > 0 else float("nan")
            return out

        est_safe = np.where(finite_market[..., None, None], est, 0.0)
        ref_safe = np.where(finite_market[..., None], ref, 0.0)
        diff = est_safe - ref_safe[..., None, :]
        per_draw_mse = (diff**2).mean(axis=-1)
        expected_mse = per_draw_mse.mean(axis=-1)
        mean_est = est_safe.mean(axis=-2)
        bias_sq = ((mean_est - ref_safe) ** 2).mean(axis=-1)
        variance = ((est_safe - mean_est[..., None, :]) ** 2).mean(axis=(-2, -1))

        # Seller-centered exact Bias-Variance identity (annihilates common-mode masking drop)
        est_c = est_safe - est_safe.mean(axis=-1, keepdims=True)
        ref_c = ref_safe - ref_safe.mean(axis=-1, keepdims=True)
        c_diff = est_c - ref_c[..., None, :]
        c_per_draw_mse = (c_diff**2).mean(axis=-1)
        c_expected_mse = c_per_draw_mse.mean(axis=-1)
        mean_est_c = est_c.mean(axis=-2)
        c_bias_sq = ((mean_est_c - ref_c) ** 2).mean(axis=-1)
        c_variance = ((est_c - mean_est_c[..., None, :]) ** 2).mean(axis=(-2, -1))

        def _mask_fin(val: np.ndarray) -> np.ndarray | float:
            masked = np.where(finite_market, val, np.nan)
            return float(masked) if ref.ndim == 1 else masked

        out.update(
            mae=_mask_fin(np.abs(diff).mean(axis=(-2, -1))),
            rmse=_mask_fin(np.sqrt(per_draw_mse).mean(axis=-1)),
            expected_rmse=_mask_fin(np.sqrt(expected_mse)),
            centered_rmse=_mask_fin(np.sqrt(c_per_draw_mse).mean(axis=-1)),
            centered_expected_rmse=_mask_fin(np.sqrt(c_expected_mse)),
            expected_mse=_mask_fin(expected_mse),
            bias_sq=_mask_fin(bias_sq),
            variance=_mask_fin(variance),
            bias_var_identity_gap=_mask_fin(np.abs(expected_mse - (bias_sq + variance))),
            centered_expected_mse=_mask_fin(c_expected_mse),
            centered_bias_sq=_mask_fin(c_bias_sq),
            centered_variance=_mask_fin(c_variance),
            centered_identity_gap=_mask_fin(np.abs(c_expected_mse - (c_bias_sq + c_variance))),
        )
        return out

    if est.shape != ref.shape:
        raise ValueError(f"Incompatible single-draw shapes: estimates={est.shape}, ref={ref.shape}")
    rho = spearman(est, ref)
    r_lin = pcc(est, ref)
    out = {
        "spearman": rho,
        "pcc": r_lin,
        "degeneracy_rate": (~np.isfinite(rho)).astype(float),
    }
    if not same_estimand:
        nan_fill = np.full(ref.shape[:-1], np.nan, dtype=float)
        for k in _SINGLE_DRAW_ESTIMAND_KEYS:
            out[k] = nan_fill.copy() if nan_fill.ndim > 0 else float("nan")
        return out

    diff = est - ref
    shift = diff.mean(axis=-1)
    c_mse = ((diff - shift[..., None]) ** 2).mean(axis=-1)
    mse = (diff**2).mean(axis=-1)
    out.update(
        mae=np.abs(diff).mean(axis=-1),
        mse=mse,
        rmse=np.sqrt(mse),
        mean_shift_bias2=shift**2,
        centered_mse=c_mse,
        centered_rmse=np.sqrt(c_mse),
    )
    return out


def draw_stability_v3(
    draws: np.ndarray,
    *,
    min_valid_pair_rate: float = 0.5,
) -> dict[str, np.ndarray | float]:
    """Compute Pillar 3 parameter-free stability across `R >= 2` disjoint validation draws.

    `pairwise_rank_rho` is strictly invariant under any positive affine transformation
    `a * draws + b` (`a > 0`). To block survivor bias when most draws collapse to constants/zeros
    (e.g., 18/20 all-zero draws leaving 1 identical non-zero pair), `pairwise_rank_rho` returns
    `NaN` whenever `valid_pair_rate < min_valid_pair_rate` (default `0.5`).
    """
    arr = np.asarray(draws, dtype=float)
    if arr.ndim < 2 or arr.shape[-2] < 2:
        raise ValueError(f"draws must have shape (..., R >= 2, M), got {arr.shape}")
    if not (0.0 < min_valid_pair_rate <= 1.0):
        raise ValueError("min_valid_pair_rate must be in (0, 1]")

    r_count = arr.shape[-2]
    idx_a, idx_b = np.triu_indices(r_count, k=1)
    pair_rho = spearman(arr[..., idx_a, :], arr[..., idx_b, :])
    finite_pairs = np.isfinite(pair_rho)
    valid_pair_rate = np.mean(finite_pairs, axis=-1)
    raw_mean_pair_rho = _safe_divide(np.nansum(pair_rho, axis=-1), finite_pairs.sum(axis=-1), np.nan)
    guarded_pair_rho = np.where(valid_pair_rate >= min_valid_pair_rate, raw_mean_pair_rho, np.nan)

    # Per-draw degeneracy and per-market all-zero rate (preserves leading market dimensions)
    self_rho = spearman(arr, arr)
    deg_draw_rate = np.mean(~np.isfinite(self_rho), axis=-1)
    all_zero_rate = np.mean(np.all(arr == 0.0, axis=-1), axis=-1)
    cross_draw_var = np.var(arr, axis=-2).mean(axis=-1)

    if arr.ndim == 2:
        return {
            "pairwise_rank_rho": float(guarded_pair_rho),
            "valid_pair_rate": float(valid_pair_rate),
            "cross_draw_sd": float(np.sqrt(cross_draw_var)),
            "degenerate_draw_rate": float(deg_draw_rate),
            "all_zero_rate": float(all_zero_rate),
        }

    return {
        "pairwise_rank_rho": guarded_pair_rho,
        "valid_pair_rate": valid_pair_rate,
        "cross_draw_sd": np.sqrt(cross_draw_var),
        "degenerate_draw_rate": deg_draw_rate,
        "all_zero_rate": all_zero_rate,
    }


def top_k_inclusion_probs(phi: np.ndarray, k: int) -> np.ndarray:
    """Exact O(M) seller marginal inclusion probabilities in Top-k under uniform tie-breaking."""
    vals = np.asarray(phi, dtype=float)
    if vals.ndim != 1 or not np.all(np.isfinite(vals)):
        raise ValueError("phi must be a finite 1D seller valuation vector")
    m = len(vals)
    if not 1 <= k <= m:
        raise ValueError(f"k={k} out of range 1..{m}")
    cutoff = np.sort(vals)[-k]
    above = vals > cutoff
    tied = vals == cutoff
    need = k - int(above.sum())
    probs = np.zeros(m, dtype=float)
    probs[above] = 1.0
    probs[tied] = float(need) / float(int(tied.sum()))
    return probs


def top_k_coalition_masks(
    phi: np.ndarray,
    k: int,
    *,
    max_combinations: int = 100_000,
) -> list[int]:
    """Return all bitmasks of size `k` tied for Top-k under `phi` (for exact `M <= 14` games)."""
    vals = np.asarray(phi, dtype=float)
    if vals.ndim != 1 or not np.all(np.isfinite(vals)):
        raise ValueError("phi must be a finite 1D seller valuation vector")
    m = len(vals)
    if not 1 <= k <= m:
        raise ValueError(f"k={k} out of range 1..{m}")
    cutoff = np.sort(vals)[-k]
    strictly_above = [int(i) for i in np.flatnonzero(vals > cutoff)]
    fixed_mask = sum(1 << i for i in strictly_above)
    ties = [int(i) for i in np.flatnonzero(vals == cutoff)]
    need = k - len(strictly_above)
    n_comb = math.comb(len(ties), need)
    if n_comb > max_combinations:
        raise ValueError(
            f"Exact tie enumeration requires C({len(ties)}, {need}) = {n_comb} > {max_combinations} "
            "coalitions; use sample_top_k_coalition_masks / downstream_sampled_utility_v3 for large M."
        )
    return [fixed_mask + sum(1 << i for i in combo) for combo in combinations(ties, need)]


def sample_top_k_coalition_masks(
    phi: np.ndarray,
    k: int,
    *,
    max_masks: int = 64,
    seed: int = 20261202,
) -> list[int]:
    """Return all Top-k bitmasks if `C(|ties|, need) <= max_masks`, else uniform random unique ties.

    Runs in O(max_masks * M) time and memory without materializing `C(M, k)` combinations at M >= 20.
    """
    vals = np.asarray(phi, dtype=float)
    if vals.ndim != 1 or not np.all(np.isfinite(vals)):
        raise ValueError("phi must be a finite 1D seller valuation vector")
    m = len(vals)
    if not 1 <= k <= m:
        raise ValueError(f"k={k} out of range 1..{m}")
    if max_masks < 1:
        raise ValueError("max_masks must be >= 1")
    cutoff = np.sort(vals)[-k]
    strictly_above = [int(i) for i in np.flatnonzero(vals > cutoff)]
    fixed_mask = sum(1 << i for i in strictly_above)
    ties = np.flatnonzero(vals == cutoff).astype(np.int64)
    need = k - len(strictly_above)

    n_comb = math.comb(len(ties), need)
    if n_comb <= max_masks:
        return [fixed_mask + sum(1 << int(i) for i in combo) for combo in combinations(ties.tolist(), need)]

    rng = np.random.default_rng(seed + 131 * k + m)
    sampled: list[int] = []
    seen: set[int] = set()
    while len(sampled) < max_masks:
        chosen = rng.choice(ties, size=need, replace=False)
        msk = fixed_mask + sum(1 << int(i) for i in chosen)
        if msk not in seen:
            seen.add(msk)
            sampled.append(msk)
    return sampled


def downstream_utility_v3(
    phi: np.ndarray,
    ref_phi: np.ndarray,
    u_ref: np.ndarray,
    u_test: np.ndarray,
    *,
    k: int | None = None,
) -> dict[str, Any]:
    """Compute Pillar 2 Exact Downstream `D_test` Buyer Utility (`M <= 14`, dense `2^M` tables)."""
    vals = np.asarray(phi, dtype=float)
    r_vals = np.asarray(ref_phi, dtype=float)
    u_r = np.asarray(u_ref, dtype=float)
    u_t = np.asarray(u_test, dtype=float)
    m = len(vals)
    if k is None:
        k = max(1, m // 2)
    if u_r.shape != (1 << m,) or u_t.shape != (1 << m,):
        raise ValueError(f"Expected dense coalition tables of length {1 << m}")

    def _subset_metrics(sz: int) -> tuple[float, float, float, float]:
        chosen = top_k_coalition_masks(vals, sz)
        ref_top = top_k_coalition_masks(r_vals, sz)
        all_sz = np.array([mask for mask in range(1 << m) if mask.bit_count() == sz], dtype=np.int64)
        best_ref_masks = all_sz[u_r[all_sz] == np.max(u_r[all_sz])]
        chosen_test = float(u_t[chosen].mean())
        oracle_test = float(u_t[best_ref_masks].mean())
        ref_sv_test = float(u_t[ref_top].mean())

        inc_c = top_k_inclusion_probs(vals, sz)
        inc_r = top_k_inclusion_probs(r_vals, sz)
        overlap = float((inc_c @ inc_r) / sz)
        return chosen_test, oracle_test - chosen_test, ref_sv_test - chosen_test, overlap

    u_k, regret_k, delta_u_k, overlap_k = _subset_metrics(k)
    acq_curve = np.array([_subset_metrics(sz)[0] for sz in range(1, m)], dtype=float)

    full = (1 << m) - 1
    drops = [
        (float(u_t[full]) - float(u_t[full ^ np.asarray(top_k_coalition_masks(vals, j))].mean())) / j
        for j in range(1, m)
    ]
    return {
        "k": int(k),
        "test_utility_at_k": u_k,
        "regret_at_k": regret_k,
        "delta_u_vs_ref_sv": delta_u_k,
        "overlap_at_k": overlap_k,
        "acquisition_curve": acq_curve,
        "wmd_half": float(sum(drops[: m // 2])),
        "wmd_full": float(sum(drops)),
    }


def downstream_sampled_utility_v3(
    phi: np.ndarray,
    u_test_lookup: Mapping[int, float] | Callable[[int], float],
    *,
    ref_phi: np.ndarray | None = None,
    u_ref_candidates: Mapping[int, float] | None = None,
    k: int | None = None,
    max_tie_evals: int = 64,
    seed: int = 20261202,
) -> dict[str, Any]:
    """Scalable Pillar 2 Downstream `D_test` Utility for `M >= 16` without `2^M` or `C(M, k)` blowup.

    Uses exact O(M) closed-form marginal inclusion probabilities for `overlap_at_k` (100% symmetric
    under ties) and bounded uniform random tie sampling (`sample_top_k_coalition_masks`) for `D_test`.
    """
    vals = np.asarray(phi, dtype=float)
    if vals.ndim != 1 or not np.all(np.isfinite(vals)):
        raise ValueError("phi must be a finite 1D seller valuation vector")
    m = len(vals)
    if k is None:
        k = max(1, m // 2)
    if not 1 <= k <= m:
        raise ValueError(f"k={k} out of range 1..{m}")
    if max_tie_evals < 1:
        raise ValueError("max_tie_evals must be >= 1")

    memo_test: dict[int, float] = {}

    def _eval_test(mask: int) -> float:
        if mask not in memo_test:
            val = float(u_test_lookup[mask] if isinstance(u_test_lookup, Mapping) else u_test_lookup(mask))
            memo_test[mask] = val
        return memo_test[mask]

    def _eval_masks(masks: list[int]) -> float:
        if len(masks) > max_tie_evals:
            rng = np.random.default_rng(seed + k)
            chosen_idx = rng.choice(len(masks), size=max_tie_evals, replace=False)
            masks = [masks[int(i)] for i in chosen_idx]
        return float(np.mean([_eval_test(int(msk)) for msk in masks]))

    chosen_masks = sample_top_k_coalition_masks(vals, k, max_masks=max_tie_evals, seed=seed)
    u_k = _eval_masks(chosen_masks)
    out: dict[str, Any] = {
        "k": int(k),
        "test_utility_at_k": u_k,
        "delta_u_vs_ref_sv": float("nan"),
        "overlap_at_k": float("nan"),
        "sampled_pool_regret_at_k": float("nan"),
        "n_test_coalitions_evaluated": 0,
    }

    if ref_phi is not None:
        r_vals = np.asarray(ref_phi, dtype=float)
        if r_vals.shape != (m,):
            raise ValueError(f"ref_phi shape {r_vals.shape} != ({m},)")
        ref_masks = sample_top_k_coalition_masks(r_vals, k, max_masks=max_tie_evals, seed=seed + 997)
        ref_u_k = _eval_masks(ref_masks)
        inc_c = top_k_inclusion_probs(vals, k)
        inc_r = top_k_inclusion_probs(r_vals, k)
        out["delta_u_vs_ref_sv"] = float(ref_u_k - u_k)
        out["overlap_at_k"] = float((inc_c @ inc_r) / k)

    if u_ref_candidates is not None:
        k_cands = [int(msk) for msk in u_ref_candidates.keys() if int(msk).bit_count() == k]
        if k_cands:
            best_val = max(float(u_ref_candidates[msk]) for msk in k_cands)
            best_masks = [msk for msk in k_cands if float(u_ref_candidates[msk]) == best_val]
            oracle_cand_test = _eval_masks(best_masks)
            out["sampled_pool_regret_at_k"] = float(oracle_cand_test - u_k)

    out["n_test_coalitions_evaluated"] = len(memo_test)
    return out


def _binary_auroc(scores: np.ndarray, pos_mask: np.ndarray) -> float:
    s = np.asarray(scores, dtype=float)
    p = np.asarray(pos_mask, dtype=bool)
    n_pos = int(p.sum())
    n_neg = int((~p).sum())
    if n_pos == 0 or n_neg == 0 or not np.all(np.isfinite(s)):
        return float("nan")
    ranks = rankdata(s)
    return float((ranks[p].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def adverse_robustness_v3(
    phi_clean: np.ndarray,
    phi_adv: np.ndarray,
    ref_clean: np.ndarray,
    ref_adv: np.ndarray,
    adv_targets: np.ndarray | list[int],
    u_test_adv: np.ndarray,
) -> dict[str, Any]:
    """Evaluate adverse/strategic seller robustness without arbitrary denominator floors."""
    c_est = np.asarray(phi_clean, dtype=float)
    a_est = np.asarray(phi_adv, dtype=float)
    c_ref = np.asarray(ref_clean, dtype=float)
    a_ref = np.asarray(ref_adv, dtype=float)
    u_t = np.asarray(u_test_adv, dtype=float)
    m = len(c_est)

    pos = np.zeros(m, dtype=bool)
    pos[np.asarray(adv_targets, dtype=np.int64)] = True
    if not pos.any():
        raise ValueError("adv_targets must be non-empty")

    est_shift = a_est[pos] - c_est[pos]
    ref_shift = a_ref[pos] - c_ref[pos]
    excess_shift = est_shift - ref_shift
    full = (1 << m) - 1
    dropped_low = np.asarray(top_k_coalition_masks(-a_est, int(pos.sum())), dtype=np.int64)
    clean_recovery = float(u_t[full ^ dropped_low].mean() - u_t[full])

    return {
        "detection_auroc": _binary_auroc(-a_est, pos),
        "delta_u_clean_recovery": clean_recovery,
        "raw_shift": est_shift,
        "reference_shift": ref_shift,
        "excess_shift": excess_shift,
        "excess_inflation_plus": np.maximum(0.0, excess_shift),
    }


@dataclass
class CostLedgerV3:
    """Honest end-to-end system cost ledger with mandatory re-encoding cost enforcement."""

    requires_encoder_accounting: bool = False
    unmasked_baseline: bool = False
    n_models_sharing_encoder: int = 1
    t_train_sec: float = 0.0
    t_encode_sec: float = 0.0
    t_val_sec: float = 0.0
    n_coalition_trains: int = 0
    n_unmasked_forwards: int = 0
    n_masked_forwards: int = 0
    n_encoder_forwards: int = 0

    def record_encoding(self, elapsed_sec: float, n_inputs: int) -> None:
        if not np.isfinite(elapsed_sec) or elapsed_sec < 0 or n_inputs < 0:
            raise ValueError("Encoding cost and input count must be finite and non-negative")
        self.t_encode_sec += float(elapsed_sec)
        self.n_encoder_forwards += int(n_inputs)

    def record_masked_forwards(self, n_inputs: int) -> None:
        if n_inputs < 0:
            raise ValueError("n_inputs must be non-negative")
        self.n_masked_forwards += int(n_inputs)

    @property
    def t_total_sec(self) -> float:
        return float(self.t_train_sec + self.t_encode_sec + self.t_val_sec)

    def validate(self) -> dict[str, float | int | bool]:
        times = (self.t_train_sec, self.t_encode_sec, self.t_val_sec)
        counts = (
            self.n_coalition_trains,
            self.n_unmasked_forwards,
            self.n_masked_forwards,
            self.n_encoder_forwards,
        )
        if not all(np.isfinite(v) and v >= 0.0 for v in times):
            raise CostAccountingError("Non-finite or negative runtime recorded in CostLedgerV3")
        if any(c < 0 for c in counts) or self.n_models_sharing_encoder < 1:
            raise CostAccountingError("Negative forward count or invalid n_models_sharing_encoder in CostLedgerV3")

        if self.requires_encoder_accounting:
            if self.unmasked_baseline and self.n_masked_forwards == 0 and self.n_encoder_forwards == 0:
                pass
            else:
                if self.t_encode_sec <= 0.0 or self.n_encoder_forwards <= 0:
                    raise CostAccountingError(
                        "Input-space masking over a frozen backbone (`requires_encoder_accounting=True`) "
                        "requires positive `t_encode_sec` and `n_encoder_forwards` (or explicit "
                        "`unmasked_baseline=True` when zero masked views are evaluated)."
                    )
                if self.n_masked_forwards > 0 and (
                    self.n_encoder_forwards * self.n_models_sharing_encoder < self.n_masked_forwards
                ):
                    raise CostAccountingError(
                        f"Under-reported encoder forwards: n_encoder_forwards={self.n_encoder_forwards} "
                        f"* n_models_sharing_encoder={self.n_models_sharing_encoder} < "
                        f"n_masked_forwards={self.n_masked_forwards}."
                    )

        return {
            "requires_encoder_accounting": self.requires_encoder_accounting,
            "unmasked_baseline": self.unmasked_baseline,
            "n_models_sharing_encoder": self.n_models_sharing_encoder,
            "t_train_sec": self.t_train_sec,
            "t_encode_sec": self.t_encode_sec,
            "t_val_sec": self.t_val_sec,
            "t_total_sec": self.t_total_sec,
            "n_coalition_trains": self.n_coalition_trains,
            "n_unmasked_forwards": self.n_unmasked_forwards,
            "n_masked_forwards": self.n_masked_forwards,
            "n_encoder_forwards": self.n_encoder_forwards,
        }


def holm_bonferroni(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Step-down Holm-Bonferroni adjusted p-values (`NaN` entries preserved as `NaN`)."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1:
        raise ValueError(f"Expected 1D p_values sequence, got shape={p.shape}")
    m_total = len(p)
    if m_total == 0:
        return p.copy()
    if np.any(np.isinf(p)):
        raise ValueError("p_values cannot contain Inf")
    finite_mask = np.isfinite(p)
    finite_vals = p[finite_mask]
    if np.any((finite_vals < 0.0) | (finite_vals > 1.0)):
        raise ValueError("Finite p_values must lie in [0.0, 1.0]")

    out = np.full(m_total, np.nan, dtype=float)
    m_fin = len(finite_vals)
    if m_fin == 0:
        return out
    order = np.argsort(finite_vals, kind="stable")
    ranked = np.minimum(1.0, np.maximum.accumulate((m_fin - np.arange(m_fin)) * finite_vals[order]))
    adj_fin = np.empty(m_fin, dtype=float)
    adj_fin[order] = ranked
    out[finite_mask] = adj_fin
    return out


def _aggregate_draws_to_markets(arr: np.ndarray, min_valid_draw_rate: float) -> np.ndarray:
    """Aggregate 2D `(S_mkt, R)` draw scores to 1D `(S_mkt,)` with the exact V3 validity threshold."""
    if arr.ndim == 1:
        return arr
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise ValueError(f"Expected 1D (S_mkt,) or 2D (S_mkt, R) scores, got shape={arr.shape}")
    has_inf = np.any(np.isinf(arr), axis=-1)
    finite = np.isfinite(arr)
    valid_rate = np.mean(finite, axis=-1)
    raw_mean = _safe_divide(np.nansum(arr, axis=-1), finite.sum(axis=-1), np.nan)
    return np.where((~has_inf) & (valid_rate >= min_valid_draw_rate), raw_mean, np.nan)


def market_level_inference_v3(
    scores_a: np.ndarray,
    scores_b: np.ndarray | None = None,
    *,
    n_boot: int = 2000,
    seed: int = 20261202,
    min_valid_draw_rate: float = 0.5,
) -> dict[str, Any]:
    """Aggregate within each market across draws FIRST, then infer across independent markets.

    Strict finite-value, 1D/2D parity & relative-spacing safeguards:
      - 2D `(S_mkt, R)` inputs (e.g., `fid["spearman_draws"]`) use the exact same `min_valid_draw_rate`
        per-market aggregation as `reference_fidelity_v3`, making 1D `fid["spearman"]` and 2D
        `fid["spearman_draws"]` 100% identical.
      - If any market entry in `target` is `NaN`/`Inf`, summary statistics and p-values return
        `NaN` (NEVER false-positive `p = 0.0`).
      - Uses relative floating-point spacing `4 * np.spacing(obs)` rather than hardcoded `1e-15`.
    """
    if not (0.0 < min_valid_draw_rate <= 1.0):
        raise ValueError("min_valid_draw_rate must be in (0, 1]")
    arr_a = np.asarray(scores_a, dtype=float)
    mkt_a = _aggregate_draws_to_markets(arr_a, min_valid_draw_rate)
    if mkt_a.ndim != 1 or len(mkt_a) < 2:
        raise ValueError("Expected at least 2 independent markets for market-level inference")

    if scores_b is None:
        target = mkt_a
    else:
        arr_b = np.asarray(scores_b, dtype=float)
        mkt_b = _aggregate_draws_to_markets(arr_b, min_valid_draw_rate)
        if mkt_b.shape != mkt_a.shape:
            raise ValueError("scores_a and scores_b must align on market count")
        target = mkt_a - mkt_b

    s_mkt = len(target)
    finite_mask = np.isfinite(target)
    n_finite = int(finite_mask.sum())

    if n_finite < s_mkt:
        out_nan: dict[str, Any] = {
            "n_markets": int(s_mkt),
            "n_finite_markets": n_finite,
            "has_nonfinite_markets": True,
            "market_values": target,
            "mean": float("nan"),
            "se": float("nan"),
            "ci95": (float("nan"), float("nan")),
        }
        if scores_b is not None:
            out_nan["p_sign_flip_exact"] = float("nan")
            out_nan["p_wilcoxon"] = float("nan")
        return out_nan

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, s_mkt, size=(n_boot, s_mkt))
    boot_means = target[boot_idx].mean(axis=1)
    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])

    out: dict[str, Any] = {
        "n_markets": int(s_mkt),
        "n_finite_markets": n_finite,
        "has_nonfinite_markets": False,
        "market_values": target,
        "mean": float(target.mean()),
        "se": float(target.std(ddof=1) / np.sqrt(s_mkt)),
        "ci95": (float(ci_low), float(ci_high)),
    }
    if scores_b is not None:
        obs = abs(float(target.mean()))
        tol = 0.0 if obs == 0.0 else 4.0 * float(np.spacing(obs))
        if s_mkt <= 20:
            signs = (
                ((np.arange(1 << s_mkt, dtype=np.int64)[:, None] >> np.arange(s_mkt)) & 1) * 2 - 1
            )
            null_means = np.abs((signs * target[None, :]).mean(axis=1))
            p_perm = float(np.mean(null_means >= obs - tol))
        else:
            signs = rng.choice((-1.0, 1.0), size=(10000, s_mkt))
            null_means = np.abs((signs * target[None, :]).mean(axis=1))
            p_perm = float((1 + np.sum(null_means >= obs - tol)) / (len(null_means) + 1))

        nonzero = target[target != 0.0]
        p_wilcoxon = (
            1.0
            if len(nonzero) == 0
            else float(wilcoxon(nonzero, zero_method="wilcox", mode="auto").pvalue)
        )
        out["p_sign_flip_exact"] = p_perm
        out["p_wilcoxon"] = p_wilcoxon
    return out


_RETIRED_TOKENS: tuple[str, ...] = (
    "l1" + " pp",
    "l1" + "_pp",
    "max(" + "phi, 0) / s_+",
    "max(" + "phi,0)/s_+",
)


def assert_no_retired_metrics(payload: Any) -> None:
    """Ensure no retired truncated-share metric keys or labels appear in any V3 output."""
    text = str(payload).lower()
    for tok in _RETIRED_TOKENS:
        if tok in text:
            raise ValueError(f"Detected permanently retired metric token in payload: {tok!r}")
