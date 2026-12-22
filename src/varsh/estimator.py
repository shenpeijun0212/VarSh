"""Core Algorithm 1 implementation for VarSh and comparison Shapley estimators.

Implements exact-enumeration and paired-sampling variance reduction on paired
marginal contributions within each coalition-size stratum (Sections 4.1-4.3
and Appendix A.1):
  1. Paired differencing on D_val before any stratum-specific weighting.
  2. Leave-one-seller-out (LOSO) ridge regression through the origin with
     non-negative slope clipping (Eq. 5).
  3. Block-Jackknife covariance estimation and stratum borrowing step lambda_k
     (Eq. 7), satisfying the deterministic sample adjustment bound (Lemma A.1).
  4. Origin damping multiplier gamma_k with Kubokawa positive-ratio fallback
     (Eq. 8 and Appendix A.1).
  5. Activity-weighted WLS projection restoring the observed total gain hat_B
     while preserving exact zero payoff for null sellers (Eq. 10).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .sampling import StratumEdges, build_exact_strata


@dataclass(frozen=True)
class VarShResult:
    """Detailed output of Algorithm 1 (The VarSh Estimator)."""

    payoffs: np.ndarray
    provisional_payoffs: np.ndarray
    activities: np.ndarray
    observed_gain: float
    prior_score: float
    lambda_weights: dict[int, float]
    gamma_weights: dict[int, float]
    used_kubokawa_fallback: bool


def prior_baseline_score(metric: str, n_classes: int = 2) -> float:
    """Empty-coalition baseline score u_0 (Section 3.1)."""
    if metric in ("binary_f1", "macro_f1"):
        return 0.0
    if metric == "accuracy":
        if n_classes < 2:
            raise ValueError(f"n_classes must be >= 2 for accuracy, got {n_classes}")
        return 1.0 / float(n_classes)
    raise ValueError(f"Unsupported metric={metric!r}; expected 'accuracy', 'binary_f1', or 'macro_f1'")


def balanced_jackknife_blocks(n_val: int, max_blocks: int = 10) -> np.ndarray:
    """Assign n_val examples to J = min(10, max(2, floor(n_val / 5))) balanced blocks (Appendix A.1)."""
    if n_val < 4:
        raise ValueError(f"Block Jackknife requires n_val >= 4 validation examples, got {n_val}")
    n_blocks = min(int(max_blocks), max(2, int(n_val) // 5))
    return np.arange(n_val, dtype=np.int64) % n_blocks


def _jackknife_scaled_residuals(replicates: np.ndarray) -> np.ndarray:
    """Scale centered delete-block replicates by sqrt((J - 1) / J) so r^T r' == Cov_JK(w, w')."""
    n_blocks = replicates.shape[0]
    if n_blocks < 2:
        raise ValueError("At least 2 Jackknife blocks are required")
    centered = replicates - np.mean(replicates, axis=0, keepdims=True)
    return np.sqrt((n_blocks - 1.0) / float(n_blocks)) * centered


def _normalize_coalition_tables(
    u_emp: np.ndarray | Mapping[int, float],
    u_emp_jack: np.ndarray | Mapping[int, np.ndarray],
    u_aux_list: Sequence[np.ndarray | Mapping[int, float]],
    u_aux_jack_list: Sequence[np.ndarray | Mapping[int, np.ndarray]],
    u0: float,
    m_sellers: int,
    strata: Sequence[StratumEdges] | None,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray], float, list[StratumEdges]]:
    """Normalize dense (2^M - 1,) arrays or sparse mask->score mappings into compact indexed tables."""
    if len(u_aux_list) != len(u_aux_jack_list):
        raise ValueError("u_aux_list and u_aux_jack_list must have identical length")
    full_mask = (1 << m_sellers) - 1

    if isinstance(u_emp, Mapping):
        if strata is None:
            raise ValueError("strata (sampled_edges) must be provided when u_emp is a sparse dict")
        if full_mask not in u_emp:
            raise ValueError(f"Grand coalition mask {full_mask} must be evaluated in u_emp")
        if not isinstance(u_emp_jack, Mapping):
            raise ValueError("u_emp_jack must be a mapping when u_emp is a mapping")

        mask_set: set[int] = {0, full_mask}
        for edge in strata:
            mask_set.update(int(x) for x in edge.mask_in)
            mask_set.update(int(x) for x in edge.mask_out)
        sorted_masks = sorted(mask_set)
        m2i = {msk: idx for idx, msk in enumerate(sorted_masks)}

        first_j = np.asarray(next(iter(u_emp_jack.values())), dtype=np.float64)
        n_blocks = first_j.shape[0]

        uh = np.empty(len(sorted_masks), dtype=np.float64)
        uhj = np.empty((n_blocks, len(sorted_masks)), dtype=np.float64)
        for msk, idx in m2i.items():
            if msk == 0:
                uh[idx] = u0
                uhj[:, idx] = u0
            else:
                uh[idx] = float(u_emp[msk])
                uhj[:, idx] = np.asarray(u_emp_jack[msk], dtype=np.float64)

        ua_list: list[np.ndarray] = []
        uaj_list: list[np.ndarray] = []
        for ua_d, uaj_d in zip(u_aux_list, u_aux_jack_list):
            if not isinstance(ua_d, Mapping) or not isinstance(uaj_d, Mapping):
                raise ValueError("Auxiliary tables must also be mappings when u_emp is a mapping")
            ua_vec = np.empty(len(sorted_masks), dtype=np.float64)
            uaj_mat = np.empty((n_blocks, len(sorted_masks)), dtype=np.float64)
            for msk, idx in m2i.items():
                if msk == 0:
                    ua_vec[idx] = u0
                    uaj_mat[:, idx] = u0
                else:
                    ua_vec[idx] = float(ua_d[msk])
                    uaj_mat[:, idx] = np.asarray(uaj_d[msk], dtype=np.float64)
            ua_list.append(ua_vec)
            uaj_list.append(uaj_mat)

        mapped = [
            StratumEdges(
                stratum_k=e.stratum_k,
                seller_ids=e.seller_ids,
                mask_in=np.array([m2i[int(x)] for x in e.mask_in], dtype=np.int64),
                mask_out=np.array([m2i[int(x)] for x in e.mask_out], dtype=np.int64),
                weights=e.weights,
            )
            for e in strata
        ]
        return uh, uhj, ua_list, uaj_list, float(u_emp[full_mask]), mapped

    u_emp_arr = np.asarray(u_emp, dtype=np.float64)
    u_emp_j_arr = np.asarray(u_emp_jack, dtype=np.float64)
    expected = full_mask
    if u_emp_arr.shape != (expected,):
        raise ValueError(f"Expected dense u_emp of shape ({expected},) for M={m_sellers}, got {u_emp_arr.shape}")
    if u_emp_j_arr.ndim != 2 or u_emp_j_arr.shape[1] != expected:
        raise ValueError(f"Expected u_emp_jack of shape (J, {expected}), got {u_emp_j_arr.shape}")

    n_blocks = u_emp_j_arr.shape[0]
    uh = np.r_[u0, u_emp_arr]
    uhj = np.column_stack([np.full(n_blocks, u0, dtype=np.float64), u_emp_j_arr])
    ua_list = [np.r_[u0, np.asarray(ua, dtype=np.float64)] for ua in u_aux_list]
    uaj_list = [
        np.column_stack([np.full(n_blocks, u0, dtype=np.float64), np.asarray(uaj, dtype=np.float64)])
        for uaj in u_aux_jack_list
    ]
    resolved_strata = list(build_exact_strata(m_sellers) if strata is None else strata)
    return uh, uhj, ua_list, uaj_list, float(u_emp_arr[-1]), resolved_strata


def varsh_payoffs(
    u_emp: np.ndarray | Mapping[int, float],
    u_emp_jack: np.ndarray | Mapping[int, np.ndarray],
    u_aux_list: Sequence[np.ndarray | Mapping[int, float]] = (),
    u_aux_jack_list: Sequence[np.ndarray | Mapping[int, np.ndarray]] = (),
    *,
    u0: float = 0.0,
    m_sellers: int = 8,
    sampled_edges: Sequence[StratumEdges] | None = None,
    return_details: bool = False,
) -> np.ndarray | VarShResult:
    """Execute Algorithm 1 (The VarSh Estimator).

    Parameters
    ----------
    u_emp : array of shape (2^M - 1,) or dict[mask, float]
        Empirical validation utility hat_u(S) for nonempty coalitions S (indexed by
        bitmask 1..2^M - 1 for dense arrays).
    u_emp_jack : array of shape (J, 2^M - 1) or dict[mask, ndarray]
        Delete-block Jackknife utilities hat_u^{(-ell)}(S) across J balanced blocks.
    u_aux_list : sequence of 0, 1, or 2 arrays/dicts
        Auxiliary channel scores tilde_u(S):
          - Dual-channel VarSh: [u_probe, u_prob] (or [u_prob, u_probe]; permutation-invariant)
          - Hard-label VarSh-PF: [u_probe]
          - Zero-view VarSh-0: [u_prob]
          - Paired-Shrink: []
    u_aux_jack_list : sequence of 0, 1, or 2 arrays/dicts
        Delete-block Jackknife replicates corresponding to u_aux_list.
    u0 : float
        Baseline score for the empty coalition (0 for F1, 1/C for C-class accuracy).
    m_sellers : int
        Number of sellers M.
    sampled_edges : optional sequence of StratumEdges
        Paired transitions from PermMC or Stratified-MC (Section 5.1). If None, runs
        exact enumeration across all M * 2^{M-1} paired transitions.
    return_details : bool
        If True, return a VarShResult containing stratum weights and intermediate quantities.
    """
    uh, uhj, ua_list, uaj_list, grand_u, strata = _normalize_coalition_tables(
        u_emp, u_emp_jack, u_aux_list, u_aux_jack_list, float(u0), int(m_sellers), sampled_edges
    )

    phi_pos = np.zeros(m_sellers, dtype=np.float64)
    phi_kub = np.zeros(m_sellers, dtype=np.float64)
    activity = np.zeros(m_sellers, dtype=np.float64)
    lambda_by_k: dict[int, float] = {}
    gamma_pos_by_k: dict[int, float] = {}
    gamma_kub_by_k: dict[int, float] = {}
    any_positive_gamma = False

    for edge in strata:
        k = int(edge.stratum_k)
        s_ids = edge.seller_ids
        idx_in = edge.mask_in
        idx_out = edge.mask_out
        w_sh = edge.weights

        x = uh[idx_in] - uh[idx_out]
        x_j = uhj[:, idx_in] - uhj[:, idx_out]
        n_k = len(x)
        if n_k == 0:
            continue

        rx = _jackknife_scaled_residuals(x_j)
        c_k = max(n_k - 2, 1) / float(n_k)

        act_k = np.abs(x).copy()
        z_cols: list[np.ndarray] = []
        rz_cols: list[np.ndarray] = []
        for ua_t, uaj_t in zip(ua_list, uaj_list):
            da = ua_t[idx_in] - ua_t[idx_out]
            daj = uaj_t[:, idx_in] - uaj_t[:, idx_out]
            act_k += np.abs(da)
            rda = _jackknife_scaled_residuals(daj)
            if float(np.sum(da * da)) > 1e-16:
                z_cols.append(da)
                rz_cols.append(rda)
        np.add.at(activity, s_ids, w_sh * act_k)

        g_k = x
        rg_k = rx
        lam_k = 0.0
        n_visited_sellers = int(len(np.unique(s_ids)))

        if z_cols and n_visited_sellers >= 2:
            x_aux = np.column_stack(z_cols)
            d_k = x_aux.shape[1]
            xtx_all = x_aux.T @ x_aux
            xty_all = x_aux.T @ x
            alpha_k = 0.05 * float(np.trace(xtx_all)) / float(d_k) + 1e-12
            rz_stack = np.stack(rz_cols, axis=0)
            z_k = np.empty(n_k, dtype=np.float64)
            rz_k = np.empty_like(rx)

            for m_id in range(m_sellers):
                is_m = s_ids == m_id
                if not np.any(is_m):
                    continue
                xm = x_aux[is_m]
                ym = x[is_m]
                xtx_other = xtx_all - (xm.T @ xm) + alpha_k * np.eye(d_k)
                xty_other = xty_all - (xm.T @ ym)
                beta_km = np.maximum(np.linalg.solve(xtx_other, xty_other), 0.0)
                z_k[is_m] = xm @ beta_km
                rz_k[:, is_m] = np.tensordot(beta_km, rz_stack[:, :, is_m], axes=(0, 0))

            cov_xz = float(np.sum(rx * rz_k))
            if float(np.sum(x * z_k) - cov_xz) > 0.0 and float(np.sum(z_k * z_k)) > 1e-16:
                delta = x - z_k
                r_delta = rx - rz_k
                v_hat = float(np.sum(rx * r_delta))
                norm_delta_sq = float(np.sum(delta * delta))
                var_delta = float(np.sum(r_delta * r_delta))
                lam_k = float(np.clip(max(0.0, v_hat) / max(norm_delta_sq, var_delta, 1e-12), 0.0, 1.0))
                g_k = x - lam_k * delta
                rg_k = rx - lam_k * r_delta

        norm_g_sq = float(np.sum(g_k * g_k))
        var_g = float(np.sum(rg_k * rg_k))
        gamma_pos = float(np.clip(1.0 - c_k * var_g / max(norm_g_sq, 1e-12), 0.0, 1.0)) if norm_g_sq > 1e-16 else 0.0
        gamma_kub = norm_g_sq / max(norm_g_sq + c_k * var_g, 1e-12) if norm_g_sq > 1e-16 else 0.0
        if gamma_pos > 0.0:
            any_positive_gamma = True

        lambda_by_k[k] = lam_k
        gamma_pos_by_k[k] = gamma_pos
        gamma_kub_by_k[k] = gamma_kub

        np.add.at(phi_pos, s_ids, w_sh * (gamma_pos * g_k))
        np.add.at(phi_kub, s_ids, w_sh * (gamma_kub * g_k))

    phi_bar = phi_pos if any_positive_gamma else phi_kub
    gamma_final = gamma_pos_by_k if any_positive_gamma else gamma_kub_by_k

    hat_b = float(grand_u - u0)
    residual = hat_b - float(np.sum(phi_bar))
    act_total = float(np.sum(activity))
    if act_total > 1e-15:
        phi_hat = phi_bar + residual * (activity / act_total)
    elif abs(residual) > 1e-15:
        phi_hat = np.full(m_sellers, hat_b / float(m_sellers), dtype=np.float64)
    else:
        phi_hat = phi_bar.copy()

    if return_details:
        return VarShResult(
            payoffs=phi_hat,
            provisional_payoffs=phi_bar,
            activities=activity,
            observed_gain=hat_b,
            prior_score=float(u0),
            lambda_weights=lambda_by_k,
            gamma_weights=gamma_final,
            used_kubokawa_fallback=not any_positive_gamma,
        )
    return phi_hat


def standard_shapley(
    u_emp: np.ndarray | Mapping[int, float],
    *,
    u0: float = 0.0,
    m_sellers: int = 8,
    sampled_edges: Sequence[StratumEdges] | None = None,
) -> np.ndarray:
    """Standard empirical Shapley estimator hat_phi^std (Section 3.1)."""
    if isinstance(u_emp, Mapping):
        if sampled_edges is None:
            raise ValueError("sampled_edges must be provided when u_emp is a sparse dict")
        phi = np.zeros(m_sellers, dtype=np.float64)
        for edge in sampled_edges:
            u_in = np.array([u0 if int(msk) == 0 else float(u_emp[int(msk)]) for msk in edge.mask_in])
            u_out = np.array([u0 if int(msk) == 0 else float(u_emp[int(msk)]) for msk in edge.mask_out])
            np.add.at(phi, edge.seller_ids, edge.weights * (u_in - u_out))
        return phi

    u_arr = np.r_[float(u0), np.asarray(u_emp, dtype=np.float64)]
    strata = build_exact_strata(m_sellers) if sampled_edges is None else sampled_edges
    phi = np.zeros(m_sellers, dtype=np.float64)
    for edge in strata:
        np.add.at(phi, edge.seller_ids, edge.weights * (u_arr[edge.mask_in] - u_arr[edge.mask_out]))
    return phi


def direct_probing_shapley(
    u_probe: np.ndarray | Mapping[int, float],
    *,
    u0: float = 0.0,
    m_sellers: int = 8,
    sampled_edges: Sequence[StratumEdges] | None = None,
) -> np.ndarray:
    """Unshrunk Direct Probing baseline plugging tilde_u directly into Eq. (2)."""
    return standard_shapley(u_probe, u0=u0, m_sellers=m_sellers, sampled_edges=sampled_edges)


def loco_utility_stratum_eb(
    u_emp: np.ndarray,
    u_emp_jack: np.ndarray,
    u_aux_list: Sequence[np.ndarray] = (),
    u_aux_jack_list: Sequence[np.ndarray] = (),
    *,
    u0: float = 0.0,
    m_sellers: int = 8,
) -> np.ndarray:
    """Utility-stratum shrinkage control (LOCO-EB, Table 2 & Table 6a) that smooths
    coalition scores u(S) toward stratum mean mu_k within each size k = |S| before differencing.
    """
    u_emp_arr = np.asarray(u_emp, dtype=np.float64)
    u_emp_j_arr = np.asarray(u_emp_jack, dtype=np.float64)
    n_coal = (1 << m_sellers) - 1
    if u_emp_arr.shape != (n_coal,):
        raise ValueError(f"Expected shape ({n_coal},), got {u_emp_arr.shape}")

    sizes = np.array([int(m).bit_count() for m in range(1, n_coal + 1)], dtype=np.int64)
    ua_arrs = [np.asarray(ua, dtype=np.float64) for ua in u_aux_list]
    uaj_arrs = [np.asarray(uaj, dtype=np.float64) for uaj in u_aux_jack_list]

    u_pos = u_emp_arr.copy()
    u_kub = u_emp_arr.copy()
    any_nonzero = False

    for k in range(1, m_sellers):
        idx = sizes == k
        n_k = int(np.sum(idx))
        if n_k <= 2:
            continue
        mu_k = float(np.mean(u_emp_arr[idx]))
        yh = u_emp_arr[idx] - mu_k
        ry = _jackknife_scaled_residuals(u_emp_j_arr[:, idx] - np.mean(u_emp_j_arr[:, idx], axis=1, keepdims=True))
        df = n_k - 1
        factor = max(df - 2, 1) / float(df)

        z_cols, rz_cols = [], []
        for ua, uaj in zip(ua_arrs, uaj_arrs):
            zk = ua[idx] - float(np.mean(ua[idx]))
            rzk = _jackknife_scaled_residuals(uaj[:, idx] - np.mean(uaj[:, idx], axis=1, keepdims=True))
            if float(np.sum(zk * zk)) > 1e-16:
                z_cols.append(zk)
                rz_cols.append(rzk)

        w_vec, rw_mat = yh, ry
        if z_cols:
            z_mat = np.column_stack(z_cols)
            p_dim = z_mat.shape[1]
            ztz = z_mat.T @ z_mat
            ridge = 0.05 * float(np.trace(ztz)) / float(p_dim) + 1e-12
            a_inv = np.linalg.inv(ztz + ridge * np.eye(p_dim))
            beta_full = a_inv @ (z_mat.T @ yh)
            a_inv_zt = a_inv @ z_mat.T
            h_lev = np.sum(z_mat.T * a_inv_zt, axis=0)
            resid_full = yh - (z_mat @ beta_full)
            beta_loco_pos = np.maximum(
                beta_full[:, None] - a_inv_zt * (resid_full / np.maximum(1.0 - h_lev, 1e-8))[None, :],
                0.0,
            )
            z_hat_raw = np.sum(z_mat * beta_loco_pos.T, axis=1)
            z_hat = z_hat_raw - float(np.mean(z_hat_raw))
            rz_stack = np.stack(rz_cols, axis=0)
            rz_hat_raw = np.sum(rz_stack * beta_loco_pos[:, None, :], axis=0)
            rz_hat = rz_hat_raw - np.mean(rz_hat_raw, axis=1, keepdims=True)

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
        gamma_pos = float(np.clip(1.0 - factor * tww / max(ww, 1e-12), 0.0, 1.0)) if ww > 1e-16 else 0.0
        gamma_kub = ww / max(ww + factor * tww, 1e-12) if ww > 1e-16 else 0.0
        if gamma_pos > 0.0:
            any_nonzero = True
        u_pos[idx] = mu_k + gamma_pos * w_vec
        u_kub[idx] = mu_k + gamma_kub * w_vec

    u_final = u_pos if any_nonzero else u_kub
    return standard_shapley(u_final, u0=u0, m_sellers=m_sellers)


def verify_adjustment_bound(
    x: np.ndarray,
    x_jack: np.ndarray,
    z: np.ndarray,
    z_jack: np.ndarray,
) -> dict[str, float | bool]:
    """Verify Lemma A.1 sample adjustment bounds on a stratum vector (x, z)."""
    x = np.asarray(x, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    rx = _jackknife_scaled_residuals(np.asarray(x_jack, dtype=np.float64))
    rz = _jackknife_scaled_residuals(np.asarray(z_jack, dtype=np.float64))
    n_k = len(x)
    c_k = max(n_k - 2, 1) / float(n_k)

    v_x = float(np.sum(rx * rx))
    cov_xz = float(np.sum(rx * rz))
    lam = 0.0
    if float(np.sum(x * z) - cov_xz) > 0.0 and float(np.sum(z * z)) > 1e-16:
        delta = x - z
        r_delta = rx - rz
        v_hat = float(np.sum(rx * r_delta))
        lam = float(np.clip(max(0.0, v_hat) / max(float(np.sum(delta * delta)), float(np.sum(r_delta * r_delta)), 1e-12), 0.0, 1.0))

    g = x - lam * (x - z)
    rg = rx - lam * (rx - rz)
    v_g = float(np.sum(rg * rg))
    norm_g_sq = float(np.sum(g * g))
    gamma = float(np.clip(1.0 - c_k * v_g / max(norm_g_sq, 1e-12), 0.0, 1.0)) if norm_g_sq > 1e-16 else 0.0

    lhs1 = float(np.sum((g - x) ** 2)) + v_g
    lhs2 = float(np.linalg.norm(gamma * g - x))
    rhs2 = float(np.sqrt((1.0 + c_k) * v_x))
    return {
        "lambda": lam,
        "gamma": gamma,
        "bound1_lhs": lhs1,
        "bound1_rhs": v_x,
        "bound1_holds": lhs1 <= v_x + 1e-12,
        "bound2_lhs": lhs2,
        "bound2_rhs": rhs2,
        "bound2_holds": lhs2 <= rhs2 + 1e-12,
    }
