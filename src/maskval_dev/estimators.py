"""Exact coalition valuation and paired delete-fold calibration."""

import numpy as np
from exp_infra import (
    hard_utility,
    shrinkage_only,
    soft_utility,
    solve,
    uncalibrated_mask,
    unmasked_cv,
)

from .masks import VARIANTS, point_scores, reduce_scores, smooth_points
from .splits import balanced_folds

OTHER_ESTIMANDS = {
    "P_Shapley_Raw",
    "P_Shapley_Mish",
    "Neg_Brier_SV",
    "Beta_Shapley_16_1",
    "Data_Banzhaf",
}


def utility_table(values, prior):
    return np.r_[prior, values]


def jackknife(points, folds, metric, prior):
    """Leave whole anchor folds out, keeping donor selection fixed."""
    total = points.sum(axis=1, dtype=float)
    estimates = []
    for level in np.unique(folds):
        left = folds == level
        mean = (total - points[:, left].sum(axis=1)) / (~left).sum()
        estimates.append(solve(utility_table(reduce_scores(mean, metric), prior)))
    return np.stack(estimates)


def jack_residuals(jack):
    return (jack - jack.mean(0)) * np.sqrt((len(jack) - 1) / len(jack))


def eb_anchor(hard, aux, hard_jack, aux_jack):
    def center(v):
        return v - v.mean(-1, keepdims=True)

    ch, ca = center(hard), center(aux)
    h = jack_residuals(center(hard_jack))
    diff = h - jack_residuals(center(aux_jack))
    denominator = max(np.sum((ch - ca) ** 2), np.sum(diff**2), 1e-12)
    lam = np.clip(max(0.0, np.sum(h * diff)) / denominator, 0.0, 1.0)
    return hard.mean() + (1 - lam) * ch + lam * ca, lam


def estimate(hard, proba, views, anchor, weights, y, metric, n_classes):
    prior = 1 / n_classes if metric == "accuracy" else 0.0

    def table(u):
        return utility_table(u, prior)

    base = table(hard_utility(hard, y, metric, n_classes))
    phi = {"Vanilla_Hard": solve(base)}
    ph = phi["Vanilla_Hard"]
    points = point_scores(hard, y, metric, n_classes)
    folds = balanced_folds(y, 4)
    for kind, name in (("prob", "Unmasked_Prob_CV"), ("margin", "Unmasked_Margin_CV")):

        def cv(channel, kind=kind):
            return unmasked_cv(channel, proba, folds, kind=kind, mode="A", labels=y)

        if metric == "accuracy":
            values = cv(points)
        else:
            channels = [
                cv(points[..., c, j]) for c in range(points.shape[-2]) for j in range(3)
            ]
            values = reduce_scores(
                np.stack(channels, -1).reshape(len(hard), -1, 3), metric
            )
        phi[name] = solve(table(values))
    folds = balanced_folds(y, min(10, len(y) // 5))
    hj = jackknife(points, folds, metric, prior)
    noise = np.sum(jack_residuals(hj) ** 2, axis=0).mean()
    phi["Shrinkage_EB"] = shrinkage_only(ph, noise_variance=noise)
    marginal = [hard_utility(h, y, metric, n_classes) for h in views[0]]
    phi[VARIANTS[0]] = solve(table(uncalibrated_mask(np.stack(marginal, -1))))
    diagnostics = {}
    cal_names = {
        "Mask_LocalBlock_Same": "MaskVal_EB_Cal",
        "Mask_LocalStruct_Same": "MaskStruct_EB_Cal",
        "Mask_LocalGent15_Same": "MaskGent15_EB_Cal",
    }
    for name, predictions in zip(VARIANTS[1:], views[1:], strict=True):
        smooth = smooth_points(hard, predictions, anchor, weights, y, metric, n_classes)
        aux = solve(table(reduce_scores(smooth.mean(1), metric)))
        phi[name] = aux
        if name in cal_names:
            cal = cal_names[name]
            phi[cal], diagnostics[cal] = eb_anchor(
                ph, aux, hj, jackknife(smooth, folds, metric, prior)
            )
    for name, kind in (
        ("P_Shapley_Raw", "Raw"),
        ("P_Shapley_Mish", "Mish"),
        ("Neg_Brier_SV", "neg_brier"),
    ):
        phi[name] = solve(table(soft_utility(proba, y, kind)))
    true_prob = np.take_along_axis(proba, y[None, :, None], axis=2)[..., 0]
    pj = jackknife(true_prob, folds, "accuracy", prior)
    phi["Prob_EB_Cal"], diagnostics["Prob_EB_Cal"] = eb_anchor(
        ph, phi["P_Shapley_Raw"], hj, pj
    )
    phi["Beta_Shapley_16_1"] = solve(base, "beta", 16, 1)
    phi["Data_Banzhaf"] = solve(base, "banzhaf")
    return phi, diagnostics
