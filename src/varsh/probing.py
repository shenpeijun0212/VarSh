"""Section 4.4 Auxiliary Signals: Probability and Perturbation View Scoring.

All input perturbations depend only on each validation example x_i, fixed seeds,
and pooled seller-market statistics, maintaining sample-wise independence across
D_val and exact invariance across coalitions.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

SIGMA_0: float = 1.0 / math.sqrt(15.0)


def _score_class_rates(
    rates: np.ndarray,
    y_val: np.ndarray,
    metric: str,
    n_classes: int,
) -> np.ndarray:
    """Compute accuracy or ratio-of-expectations F1 from (N_coal, n_val, C) class weights."""
    y = np.asarray(y_val, dtype=np.int64)
    if metric == "accuracy":
        corr = np.take_along_axis(rates, y[None, :, None], axis=2)[..., 0]
        return np.mean(corr, axis=-1)

    if metric == "binary_f1":
        p1 = rates[:, :, 1]
        y1 = (y == 1).astype(np.float64)
        tp = np.sum(p1 * y1[None, :], axis=-1)
        denom = float(np.sum(y1)) + np.sum(p1, axis=-1)
        return np.where(denom > 0.0, 2.0 * tp / np.where(denom > 0.0, denom, 1.0), 0.0)

    if metric == "macro_f1":
        acc = np.zeros(rates.shape[0], dtype=np.float64)
        for c in range(n_classes):
            pc = rates[:, :, c]
            yc = (y == c).astype(np.float64)
            tp = np.sum(pc * yc[None, :], axis=-1)
            denom = float(np.sum(yc)) + np.sum(pc, axis=-1)
            acc += np.where(denom > 0.0, 2.0 * tp / np.where(denom > 0.0, denom, 1.0), 0.0)
        return acc / float(n_classes)

    raise ValueError(f"Unsupported metric={metric!r}; expected 'accuracy', 'binary_f1', or 'macro_f1'")


def _score_with_jackknife(
    rates: np.ndarray,
    y_val: np.ndarray,
    blocks: np.ndarray,
    metric: str,
    n_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    full = _score_class_rates(rates, y_val, metric, n_classes)
    uniq = np.unique(blocks)
    jack = np.empty((len(uniq), rates.shape[0]), dtype=np.float64)
    for idx, blk in enumerate(uniq):
        keep = blocks != blk
        jack[idx] = _score_class_rates(rates[:, keep, :], y_val[keep], metric, n_classes)
    return full, jack


def eval_empirical_and_jackknife(
    hard_preds: np.ndarray,
    y_val: np.ndarray,
    blocks: np.ndarray,
    metric: str,
    n_classes: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate empirical scores hat_u(S) and delete-block replicates from (N_coal, n_val) labels."""
    preds = np.asarray(hard_preds, dtype=np.int64)
    classes = np.arange(n_classes, dtype=np.int64)
    one_hot = (preds[..., None] == classes).astype(np.float64)
    return _score_with_jackknife(one_hot, y_val, blocks, metric, n_classes)


def eval_probability_and_jackknife(
    class_probs: np.ndarray,
    y_val: np.ndarray,
    blocks: np.ndarray,
    metric: str,
    n_classes: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate zero-pass probability channel scores and delete-block replicates from (N_coal, n_val, C)."""
    probs = np.asarray(class_probs, dtype=np.float64)
    return _score_with_jackknife(probs, y_val, blocks, metric, n_classes)


def eval_probed_and_jackknife(
    view_hard_preds: np.ndarray,
    y_val: np.ndarray,
    blocks: np.ndarray,
    metric: str,
    n_classes: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate perturbation-probed scores tilde_u(S) via Eq. (11) from (N_coal, K', n_val) labels."""
    vpreds = np.asarray(view_hard_preds, dtype=np.int64)
    if vpreds.ndim != 3:
        raise ValueError(f"Expected view_hard_preds of shape (N_coal, K_prime, n_val), got {vpreds.shape}")
    classes = np.arange(n_classes, dtype=np.int64)
    tilde_p = np.mean(vpreds[..., None] == classes, axis=1, dtype=np.float64)
    return _score_with_jackknife(tilde_p, y_val, blocks, metric, n_classes)


def generate_tabular_block_views(
    X_val: np.ndarray,
    X_seller_pool: np.ndarray,
    attribute_blocks: Sequence[Sequence[int]],
    continuous_indices: Sequence[int],
    *,
    view_budget_k: int = 16,
) -> np.ndarray:
    """Generate K' = min(K, G) single-block tabular masks using seller-pool medians and category priors."""
    if view_budget_k <= 0:
        return np.empty((0, *X_val.shape), dtype=X_val.dtype)
    xv = np.asarray(X_val, dtype=np.float32)
    xp = np.asarray(X_seller_pool, dtype=np.float64)
    cont_set = set(int(c) for c in continuous_indices)

    anchor = np.mean(xp, axis=0)
    if cont_set:
        cont_cols = sorted(cont_set)
        anchor[cont_cols] = np.median(xp[:, cont_cols], axis=0)
    anchor_f32 = anchor.astype(np.float32)

    blocks = list(attribute_blocks)
    k_prime = min(int(view_budget_k), len(blocks))
    selected = blocks[:k_prime]
    views = np.broadcast_to(xv[None, :, :], (k_prime, *xv.shape)).copy()
    for r, cols in enumerate(selected):
        col_idx = np.asarray(list(cols), dtype=np.int64)
        views[r][:, col_idx] = anchor_f32[None, col_idx]
    return views


def generate_embedding_gaussian_views(
    X_val: np.ndarray,
    X_seller_pool: np.ndarray,
    *,
    view_budget_k: int = 16,
    sigma: float = SIGMA_0,
    seed: int = 20261201,
) -> np.ndarray:
    """Generate K' = K shared Gaussian perturbations on cached embeddings scaled by seller-pool std."""
    if view_budget_k <= 0:
        return np.empty((0, *X_val.shape), dtype=X_val.dtype)
    xv = np.asarray(X_val, dtype=np.float32)
    xp = np.asarray(X_seller_pool, dtype=np.float64)
    coord_std = np.maximum(np.std(xp, axis=0, ddof=0), 1e-8).astype(np.float32)
    rng = np.random.default_rng(int(seed))
    noise = rng.normal(0.0, float(sigma), size=(int(view_budget_k), *xv.shape)).astype(np.float32)
    return xv[None, :, :] + noise * coord_std[None, None, :]
