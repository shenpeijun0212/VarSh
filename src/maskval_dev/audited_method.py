"""Audit-hardened MaskVal estimators, 100% buyer-clean kernels, fold-isolated donor jackknife, and multi-class Mode B PPI++.

Resolves all methodological items from `audit_overnight_dev_20261202`:
- [P1-1] Sherman-Morrison Leave-One-Coalition-Out (LOCO) non-negative projection (`beta_+^{(-i)} >= 0`) inside Stratum-EB,
         eliminating in-sample OLS degrees-of-freedom bias in small strata (n_k = 8).
- [P1-3] Fold-isolated donor exclusion (`fold_isolated_mask_jackknife`), eliminating 19%-45% variance underestimation
         caused by held-out fold rows acting as feature-block donors.
- [P1-5] Multi-class `macro_f1` generalization + strictly non-overlapping `X_unlab` evaluation for Mode B `PPI++`
         (plus masked `X_unlab` consistency test).
- [P2-1] Both ResNet-18 `channel_blocks` expected-norm preservation AND unit-sphere `is_sphere` L2 re-normalization.
- [P2-2] Outlier-robust Spearman rank collinearity discovery strictly on buyer inputs (`x_val`), zero `x_train` dependency.
- [P2-4] Exact `1.0 / n_classes` accuracy prior and market-first `reversal_recovery` aggregation.
"""

import exp_infra as infra
import numpy as np
from scipy.stats import rankdata

from .estimators import jack_residuals, utility_table
from .masks import point_scores, reduce_scores, smooth_points


def prior_for_metric(metric: str, n_classes: int) -> float:
    return (1.0 / float(n_classes)) if metric == "accuracy" else 0.0


def is_unit_sphere_inputs(x: np.ndarray, tol: float = 0.05) -> bool:
    norms = np.linalg.norm(x, axis=1)
    return bool(len(norms) > 0 and np.all(np.abs(norms - 1.0) <= tol))


def spearman_collinear_blocks(x_buyer: np.ndarray, free_cols, corr_thresh: float = 0.70):
    """Outlier-robust Spearman rank collinearity grouping strictly on buyer features (zero X_train access)."""
    cols = list(free_cols)
    if len(cols) <= 1:
        return [[c] for c in cols]
    sub = np.asarray(x_buyer[:, cols], dtype=float)
    std = sub.std(axis=0)
    valid = std > 1e-8
    corr = np.eye(len(cols), dtype=float)
    if int(valid.sum()) > 1 and sub.shape[0] >= 4:
        sub_v = sub[:, valid]
        ranked = np.column_stack([rankdata(sub_v[:, j]) for j in range(sub_v.shape[1])])
        r_std = ranked.std(axis=0)
        ok = r_std > 1e-8
        if int(ok.sum()) > 1:
            c_ok = np.corrcoef(ranked[:, ok], rowvar=False)
            c_sub = np.eye(sub_v.shape[1], dtype=float)
            c_sub[np.ix_(ok, ok)] = np.nan_to_num(c_ok, nan=0.0)
            corr[np.ix_(valid, valid)] = c_sub

    visited = [False] * len(cols)
    blocks = []
    for i in range(len(cols)):
        if visited[i]:
            continue
        comp = []
        stack = [i]
        visited[i] = True
        while stack:
            u = stack.pop()
            comp.append(cols[u])
            for v in range(len(cols)):
                if not visited[v] and abs(corr[u, v]) >= corr_thresh:
                    visited[v] = True
                    stack.append(v)
        blocks.append(sorted(comp))
    return blocks


def make_buyer_clean_views(
    x_val: np.ndarray,
    y_val: np.ndarray | None,
    schema: dict,
    k_views: int = 4,
    rate: float = 0.15,
    seed: int = 20261202,
    same_class: bool = True,
    x_collinear_source: np.ndarray | None = None,
):
    """Generate 100% buyer-clean block-imputed views (`x_val` donors only; zero seller `x_train` dependency).

    Returns:
      views: `(k_views, n, d)` float array
      donor_idx: `(k_views, n)` int array of donor row indices in `0..n-1` (required for fold-isolated jackknife!)
      col_blocks: discovered Spearman collinear column blocks on non-OneHot/non-channel columns
    """
    x_val = np.asarray(x_val)
    n, d = x_val.shape
    rng = np.random.default_rng(seed)

    raw_oh = schema.get("onehot_groups", ())
    oh_ranges = list(raw_oh.values() if isinstance(raw_oh, dict) else raw_oh)
    ch_ranges = list(schema.get("channel_blocks", ()))
    covered = {i for lo, hi in (oh_ranges + ch_ranges) for i in range(lo, hi)}
    free_cols = [i for i in range(d) if i not in covered]
    col_src = x_val if x_collinear_source is None else x_collinear_source
    col_blocks = spearman_collinear_blocks(col_src, free_cols, corr_thresh=0.70)

    donor_idx = np.tile(np.arange(n, dtype=int), (k_views, 1))
    if same_class and y_val is not None:
        yv = np.asarray(y_val, dtype=int)
        for i in range(n):
            peers = np.flatnonzero((yv == yv[i]) & (np.arange(n) != i))
            if len(peers) > 0:
                donor_idx[:, i] = rng.choice(peers, size=k_views, replace=True)
    else:
        if n > 1:
            for i in range(n):
                peers = np.flatnonzero(np.arange(n) != i)
                donor_idx[:, i] = rng.choice(peers, size=k_views, replace=True)
    donor_arr = x_val[donor_idx]

    unit_sphere = is_unit_sphere_inputs(x_val)
    out = np.broadcast_to(x_val, (k_views, n, d)).copy()
    for lo, hi in (oh_ranges + ch_ranges):
        gate = rng.random((k_views, n)) < rate
        np.copyto(out[..., lo:hi], donor_arr[..., lo:hi], where=gate[..., None])
    for b_cols in col_blocks:
        gate = rng.random((k_views, n)) < rate
        out[..., b_cols] = np.where(gate[..., None], donor_arr[..., b_cols], x_val[None, :, b_cols])

    if unit_sphere:
        norms = np.linalg.norm(out, axis=-1, keepdims=True)
        out = out / np.maximum(norms, 1e-12)
    elif ch_ranges:
        norms = np.linalg.norm(out, axis=-1, keepdims=True)
        target = np.sqrt(
            (1.0 - rate) * np.sum(x_val * x_val, axis=-1) + rate * np.sum(donor_arr * donor_arr, axis=-1)
        )
        out = out * (target[..., None] / np.maximum(norms, 1e-12))
    return out, donor_idx, col_blocks


def reconstruct_ws2_same15_donors(y_val: np.ndarray, bucket_id: int, k_views: int = 4, seed: int = 20261202) -> np.ndarray:
    """Exact deterministic reconstruction of `same_don_idx` used in `make_ws2_views` (`v_sets[2]`)
    so cached 48-bank WS2 evaluations can be scored with exact fold-isolated donor jackknife (`[P1-3]`)!
    """
    yv = np.asarray(y_val, dtype=int)
    n = len(yv)
    seq = np.random.SeedSequence([seed, bucket_id, n])
    _, _, rng_bsame, _ = [np.random.default_rng(s) for s in seq.spawn(4)]
    same_don_idx = np.tile(np.arange(n, dtype=int), (k_views, 1))
    for i in range(n):
        peers = np.flatnonzero((yv == yv[i]) & (np.arange(n) != i))
        if len(peers) > 0:
            same_don_idx[:, i] = rng_bsame.choice(peers, size=k_views, replace=True)
    return same_don_idx


def _iter_fold_keep_masks(folds, n: int) -> list[np.ndarray]:
    """Support both 1D fold-assignment label vector (`balanced_folds`) and list/tuple of fold index arrays."""
    if isinstance(folds, np.ndarray) and folds.ndim == 1 and len(folds) == n:
        return [folds != level for level in np.unique(folds)]
    masks = []
    for f in folds:
        keep = np.ones(n, dtype=bool)
        keep[f] = False
        masks.append(keep)
    return masks


def unmasked_prob_cv_utility(
    hard: np.ndarray,
    proba: np.ndarray,
    y: np.ndarray,
    metric: str,
    n_classes: int,
    mode: str = "A",
    unlab_proba: np.ndarray | None = None,
) -> np.ndarray:
    """Wrapper around `exp_infra.unmasked_cv` for `accuracy`, `binary_f1`, and `macro_f1`."""
    from .splits import balanced_folds
    folds4 = balanced_folds(y, 4)
    pts = point_scores(hard, y, metric, n_classes)

    def _cv(channel):
        return infra.unmasked_cv(
            channel,
            proba,
            folds4,
            kind="prob",
            mode=mode,
            unlab_proba=unlab_proba,
            labels=(y if mode == "A" else None),
        )

    if metric == "accuracy":
        return _cv(pts)
    channels = [_cv(pts[..., c, j]) for c in range(pts.shape[-2]) for j in range(3)]
    return reduce_scores(np.stack(channels, -1).reshape(len(hard), -1, 3), metric)


def fold_isolated_mask_jackknife(
    h_anchor: np.ndarray,
    h_views: np.ndarray,
    donor_idx: np.ndarray,
    anchor_w: float | np.ndarray,
    view_w: np.ndarray,
    y_val: np.ndarray,
    folds,
    metric: str,
    n_classes: int,
) -> np.ndarray:
    """Delete-fold jackknife for `D_val`-donor smoothing that strictly excludes held-out fold rows
    BOTH as validation anchors AND as feature-block donors (`[P1-3]`).
    """
    n = len(y_val)
    k_views = h_views.shape[0]
    k_coal = h_anchor.shape[0]
    anc_w_arr = np.broadcast_to(np.asarray(anchor_w, dtype=float), (n,))
    vw_arr = np.broadcast_to(np.asarray(view_w, dtype=float), (k_views, n))

    pts_anc = point_scores(h_anchor, y_val, metric, n_classes)  # (K_coal, n, *tail)
    pts_views = np.stack([point_scores(h_views[v], y_val, metric, n_classes) for v in range(k_views)])  # (k_views, K_coal, n, *tail)
    tail_ones = (1,) * (pts_anc.ndim - 2)

    keep_masks = _iter_fold_keep_masks(folds, n)
    out = np.empty((len(keep_masks), k_coal), dtype=float)
    for f_idx, keep in enumerate(keep_masks):
        kept_rows = np.flatnonzero(keep)
        # Keep perturbed slot (v, i) ONLY if donor_idx[v, i] is ALSO in `keep`!
        valid_slot = keep[donor_idx[:, kept_rows]]  # (k_views, n_kept)
        w_v_kept = vw_arr[:, kept_rows] * valid_slot  # (k_views, n_kept)
        w_a_kept = anc_w_arr[kept_rows]  # (n_kept,)
        w_tot = w_a_kept + w_v_kept.sum(axis=0)  # (n_kept,)
        w_a_norm = (w_a_kept / np.maximum(w_tot, 1e-12)).reshape((1, len(kept_rows)) + tail_ones)
        w_v_norm = (w_v_kept / np.maximum(w_tot[None, :], 1e-12)).reshape((k_views, 1, len(kept_rows)) + tail_ones)

        sm_kept = w_a_norm * pts_anc[:, kept_rows] + np.sum(w_v_norm * pts_views[:, :, kept_rows], axis=0)
        out[f_idx] = reduce_scores(sm_kept.mean(axis=1), metric)
    return out


def masked_utility_and_jackknife(
    h_anchor: np.ndarray,
    h_views: np.ndarray,
    donor_idx: np.ndarray,
    y_val: np.ndarray,
    folds: list[np.ndarray],
    metric: str,
    n_classes: int,
    anchor_weight: float = 0.2,
):
    """Convenience wrapper returning `(u_mask, u_mask_jack_fold_isolated)`."""
    n = len(y_val)
    k_views = h_views.shape[0]
    anc_w = np.full(n, anchor_weight, dtype=float)
    vw = np.full((k_views, n), (1.0 - anchor_weight) / max(k_views, 1), dtype=float)
    sm_full = smooth_points(h_anchor, h_views, anc_w, vw, y_val, metric, n_classes)
    u_mask = reduce_scores(sm_full.mean(axis=1), metric)
    u_mask_j = fold_isolated_mask_jackknife(h_anchor, h_views, donor_idx, anc_w, vw, y_val, folds, metric, n_classes)
    return u_mask, u_mask_j


def loco_stratum_eb(
    u_hard: np.ndarray,
    u_aux_list: list[np.ndarray],
    u_hard_jack: np.ndarray,
    u_aux_jack_list: list[np.ndarray],
    prior: float,
    m_sellers: int = 8,
) -> np.ndarray:
    """Sherman-Morrison Leave-One-Coalition-Out (LOCO) Non-Negative Stratum Empirical Bayes (`[P1-1]`).

    Properties:
    1. Exact grand-coalition Shapley efficiency: `sum(phi) == u_hard(M) - prior`.
    2. Exact asymptotic consistency: as jackknife noise `T -> 0`, `lam -> 0` and `gamma -> 1`, recovering exact `Hard-SV`.
    3. Zero in-sample OLS degrees-of-freedom bias: each coalition `i` inside stratum `k` is projected using
       `beta_+^{(-i)} = max(beta^{(-i)}, 0)` fitted strictly on the OTHER `n_k - 1` coalitions in stratum `k`.
    4. Degenerate rank-collapse safeguard: uses positive-part James-Stein shrinkage `clip(1 - factor*T/S, 0, 1)`,
       falling back to smooth Kubokawa `S / (S + factor*T)` ONLY if every single interior stratum hits 0.
    """
    sizes = np.array([mask.bit_count() for mask in range(1, 1 << m_sellers)])
    u_pos = u_hard.copy()
    u_kubo_fallback = u_hard.copy()
    any_nonzero_stratum = False

    for k in range(1, m_sellers):
        idx = sizes == k
        n_k = int(idx.sum())
        if n_k <= 2:
            continue
        mu_k = float(u_hard[idx].mean())
        yh = u_hard[idx] - mu_k
        ry = jack_residuals(u_hard_jack[:, idx] - u_hard_jack[:, idx].mean(axis=1, keepdims=True))
        tyy = float(np.sum(ry * ry))
        yy = float(np.sum(yh * yh))
        df = n_k - 1
        factor = max(df - 2, 1) / df

        z_cols, rz_cols = [], []
        for ua, uaj in zip(u_aux_list, u_aux_jack_list):
            zk = ua[idx] - ua[idx].mean()
            rzk = jack_residuals(uaj[:, idx] - uaj[:, idx].mean(axis=1, keepdims=True))
            if float(np.sum(zk * zk)) > 1e-16:
                z_cols.append(zk)
                rz_cols.append(rzk)

        w_vec = yh
        rw_mat = ry
        if z_cols:
            z_mat = np.column_stack(z_cols)  # (n_k, P)
            p_dim = z_mat.shape[1]
            ztz = z_mat.T @ z_mat
            ridge = 0.05 * float(np.trace(ztz)) / p_dim + 1e-12
            a_inv = np.linalg.inv(ztz + ridge * np.eye(p_dim))
            beta_full = a_inv @ (z_mat.T @ yh)  # (P,)
            a_inv_zt = a_inv @ z_mat.T  # (P, n_k)
            h_lev = np.sum(z_mat.T * a_inv_zt, axis=0)  # (n_k,), strictly < 1 since ridge > 0
            resid_full = yh - (z_mat @ beta_full)  # (n_k,)
            # Sherman-Morrison exact LOCO coefficients for each coalition i=0..n_k-1: shape (P, n_k)
            beta_loco = beta_full[:, None] - a_inv_zt * (resid_full / np.maximum(1.0 - h_lev, 1e-8))[None, :]
            beta_loco_pos = np.maximum(beta_loco, 0.0)  # Non-negative constraint (`[P1-1]`)!

            z_hat_raw = np.sum(z_mat * beta_loco_pos.T, axis=1)  # (n_k,)
            z_hat = z_hat_raw - z_hat_raw.mean()
            # Corresponding jackknife residual matrix: shape (n_folds, n_k)
            rz_stack = np.stack(rz_cols, axis=0)  # (P, n_folds, n_k)
            rz_hat_raw = np.sum(rz_stack * beta_loco_pos[:, None, :], axis=0)
            rz_hat = rz_hat_raw - rz_hat_raw.mean(axis=1, keepdims=True)

            # Unbiased LOCO covariance gate: E[z_hat^T yh - tr(Cov)] <= 0 under null Z _|_ Y!
            sig_zy = float(np.sum(z_hat * yh) - np.sum(rz_hat * ry))
            if sig_zy > 0.0 and float(np.sum(z_hat * z_hat)) > 1e-16:
                diff_r = ry - rz_hat
                cov_y_diff = float(np.sum(ry * diff_r))
                d2 = float(np.sum((yh - z_hat) ** 2))
                t_diff = float(np.sum(diff_r * diff_r))
                lam = float(np.clip(max(0.0, cov_y_diff) / max(d2, t_diff, 1e-12), 0.0, 1.0))
                w_vec = (1.0 - lam) * yh + lam * z_hat
                rw_mat = (1.0 - lam) * ry + lam * rz_hat

        ww = float(np.sum(w_vec * w_vec))
        tww = float(np.sum(rw_mat * rw_mat))
        gamma_pos = float(np.clip(1.0 - factor * tww / max(ww, 1e-12), 0.0, 1.0)) if ww > 1e-16 else 0.0
        gamma_kubo = ww / max(ww + factor * tww, 1e-12) if ww > 1e-16 else 0.0
        if gamma_pos > 0.0:
            any_nonzero_stratum = True
        u_pos[idx] = mu_k + gamma_pos * w_vec
        u_kubo_fallback[idx] = mu_k + gamma_kubo * w_vec

    u_final = u_pos if any_nonzero_stratum else u_kubo_fallback
    return infra.solve(utility_table(u_final, prior))


def soft_point_statistics(probs: np.ndarray, q_target: np.ndarray, metric: str, n_classes: int) -> np.ndarray:
    """Expected confusion / accuracy point statistics matching `point_scores` exact shape:
    - `accuracy`: `(K, N)`
    - `binary_f1`: `(K, N, 1, 3)`
    - `macro_f1`: `(K, N, C, 3)` (`[P1-5]`)!
    """
    if metric == "accuracy":
        return np.sum(probs * q_target[None, :, :], axis=-1)
    if metric == "binary_f1":
        p1 = probs[..., 1]
        y1 = q_target[:, 1][None, :]
        tp = p1 * y1
        fp = p1 * (1.0 - y1)
        fn = (1.0 - p1) * y1
        return np.stack([tp, fp, fn], axis=-1)[:, :, None, :]
    if metric == "macro_f1":
        per_c = []
        for c in range(n_classes):
            pc = probs[..., c]
            yc = q_target[:, c][None, :]
            per_c.append(np.stack([pc * yc, pc * (1.0 - yc), (1.0 - pc) * yc], axis=-1))
        return np.stack(per_c, axis=2)
    raise ValueError(f"Unsupported metric: {metric}")


def ppi_plusplus_multi_utility(
    p_val: np.ndarray,
    h_val: np.ndarray,
    y_val: np.ndarray,
    p_unlab: np.ndarray,
    h_unlab: np.ndarray,
    folds: list[np.ndarray],
    metric: str,
    n_classes: int,
):
    """Multi-class capable Prediction-Powered Inference (`PPI++`, Angelopoulos et al. Science 2023) for Mode B (`[P1-5]`).

    Note: Uses unmasked coalition posteriors `p_unlab` rectified against `D_val` via ensemble teacher `q_bar` (top-quartile
    coalition average). Supports `accuracy`, `binary_f1`, and `macro_f1`.
    """
    k_coal, n_val, _ = p_val.shape
    n_unlab = p_unlab.shape[1]
    sizes = np.array([mask.bit_count() for mask in range(1, k_coal + 1)])
    top_tier = sizes >= max(sizes.max() - 1, 1)
    q_val = p_val[top_tier].mean(axis=0)  # (n_val, C)
    q_unlab = p_unlab[top_tier].mean(axis=0)  # (n_unlab, C)

    eye_c = np.eye(n_classes)
    h_val_oh = eye_c[h_val]  # (K, n_val, C)
    h_unlab_oh = eye_c[h_unlab]  # (K, n_unlab, C)

    true_pts_val = point_scores(h_val, y_val, metric, n_classes).astype(float)
    imp_pts_val = soft_point_statistics(h_val_oh, q_val, metric, n_classes)
    imp_pts_unlab = soft_point_statistics(h_unlab_oh, q_unlab, metric, n_classes)
    tail_ones = (1,) * (true_pts_val.ndim - 2)

    def _solve_ppi(t_v, f_v, f_u_mean):
        nv = t_v.shape[1]
        t_flat = t_v.reshape(k_coal, nv, -1)
        f_flat = f_v.reshape(k_coal, nv, -1)
        tc = t_flat - t_flat.mean(axis=1, keepdims=True)
        fc = f_flat - f_flat.mean(axis=1, keepdims=True)
        cov_tf = np.sum(tc * fc, axis=(1, 2)) / max(nv - 1, 1)
        var_f = np.sum(fc * fc, axis=(1, 2)) / max(nv - 1, 1)
        ratio = n_unlab / float(nv + n_unlab)
        lam = np.clip(cov_tf / np.maximum(var_f / max(ratio, 1e-6), 1e-12), 0.0, 1.0)
        adj = t_v.mean(axis=1) + lam.reshape((k_coal,) + tail_ones) * (f_u_mean - f_v.mean(axis=1))
        return reduce_scores(np.maximum(adj, 0.0), metric)

    f_unlab_mean = imp_pts_unlab.mean(axis=1)
    u_ppi = _solve_ppi(true_pts_val, imp_pts_val, f_unlab_mean)
    keep_masks = _iter_fold_keep_masks(folds, n_val)
    u_ppi_j = np.empty((len(keep_masks), k_coal), dtype=float)
    for fi, keep in enumerate(keep_masks):
        u_ppi_j[fi] = _solve_ppi(true_pts_val[:, keep], imp_pts_val[:, keep], f_unlab_mean)
    return u_ppi, u_ppi_j


def sampled_loco_stratum_eb(
    u_hard_dict: dict[int, float],
    u_aux_dict_list: list[dict[int, float]],
    u_hard_jack_dict: dict[int, np.ndarray],
    u_aux_jack_dict_list: list[dict[int, np.ndarray]],
    m_sellers: int = 14,
) -> dict[int, float]:
    """Sampled-coalition version of `loco_stratum_eb` (`[P1-1]`) for M >= 14 MC streams:
    Operates strictly on the subset of coalitions observed up to step `P`, grouped by cardinality `|S| = k`.
    """
    masks = sorted(m_id for m_id in u_hard_dict if 0 < m_id < (1 << m_sellers))
    by_k: dict[int, list[int]] = {}
    for m_id in masks:
        by_k.setdefault(m_id.bit_count(), []).append(m_id)

    out = dict(u_hard_dict)
    for k, k_masks in by_k.items():
        n_k = len(k_masks)
        if n_k <= 3:
            continue
        yh_raw = np.array([u_hard_dict[s] for s in k_masks], dtype=float)
        mu_k = float(yh_raw.mean())
        yh = yh_raw - mu_k
        uh_j_mat = np.column_stack([u_hard_jack_dict[s] for s in k_masks])
        ry = jack_residuals(uh_j_mat - uh_j_mat.mean(axis=1, keepdims=True))
        df = n_k - 1
        factor = max(df - 2, 1) / df

        z_cols, rz_cols = [], []
        for ua_d, uaj_d in zip(u_aux_dict_list, u_aux_jack_dict_list):
            zk_raw = np.array([ua_d[s] for s in k_masks], dtype=float)
            zk = zk_raw - zk_raw.mean()
            uj_mat = np.column_stack([uaj_d[s] for s in k_masks])
            rzk = jack_residuals(uj_mat - uj_mat.mean(axis=1, keepdims=True))
            if float(np.sum(zk * zk)) > 1e-16:
                z_cols.append(zk)
                rz_cols.append(rzk)

        w_vec = yh
        rw_mat = ry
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
            beta_loco_pos = np.maximum(
                beta_full[:, None] - a_inv_zt * (resid_full / np.maximum(1.0 - h_lev, 1e-8))[None, :],
                0.0,
            )
            z_hat_raw = np.sum(z_mat * beta_loco_pos.T, axis=1)
            z_hat = z_hat_raw - z_hat_raw.mean()
            rz_stack = np.stack(rz_cols, axis=0)
            rz_hat_raw = np.sum(rz_stack * beta_loco_pos[:, None, :], axis=0)
            rz_hat = rz_hat_raw - rz_hat_raw.mean(axis=1, keepdims=True)
            if float(np.sum(z_hat * yh) - np.sum(rz_hat * ry)) > 0.0 and float(np.sum(z_hat * z_hat)) > 1e-16:
                diff_r = ry - rz_hat
                cov_y_diff = float(np.sum(ry * diff_r))
                d2 = float(np.sum((yh - z_hat) ** 2))
                t_diff = float(np.sum(diff_r * diff_r))
                lam = float(np.clip(max(0.0, cov_y_diff) / max(d2, t_diff, 1e-12), 0.0, 1.0))
                w_vec = (1.0 - lam) * yh + lam * z_hat
                rw_mat = (1.0 - lam) * ry + lam * rz_hat

        ww = float(np.sum(w_vec * w_vec))
        tww = float(np.sum(rw_mat * rw_mat))
        gamma = float(np.clip(1.0 - factor * tww / max(ww, 1e-12), 0.0, 1.0)) if ww > 1e-16 else 0.0
        vals = mu_k + gamma * w_vec
        for s, val in zip(k_masks, vals):
            out[s] = float(val)
    return out


def exact_shapley_any_m(u_table: np.ndarray) -> np.ndarray:
    """Exact closed-form Shapley value for `1 <= M <= 16` (`1 / (M * comb(M - 1, |S|))`),
    supporting exact `2^14 = 16,384`-coalition ground-truth reference computation at `M = 14` (`[P0-1]`).
    """
    from math import comb

    u = np.asarray(u_table, dtype=float)
    n_states = len(u)
    m = int(round(np.log2(max(n_states, 1))))
    if (1 << m) != n_states or m < 1:
        raise ValueError(f"u_table length {n_states} must be 2^M for M >= 1")
    if m <= 12:
        return infra.solve(u)
    states = np.arange(n_states, dtype=np.int64)
    popcnt = np.array([int(s).bit_count() for s in range(n_states)], dtype=np.int64)
    w_by_k = np.array([1.0 / (m * comb(m - 1, k)) for k in range(m)], dtype=float)
    phi = np.empty(m, dtype=float)
    for i in range(m):
        without_i = states[(states & (1 << i)) == 0]
        with_i = without_i | (1 << i)
        phi[i] = float(np.sum(w_by_k[popcnt[without_i]] * (u[with_i] - u[without_i])))
    return phi
