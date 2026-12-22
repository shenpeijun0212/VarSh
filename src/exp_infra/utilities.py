import numpy as np
from scipy.special import expit
from scipy.stats import rankdata


def divide(a, b, fill=0.0):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.full(a.shape, fill, dtype=float), where=b != 0)


def confusion(pred, y, classes=(1,), *, per_point=False):
    p = np.asarray(pred)[..., None] == np.asarray(classes)
    t = np.asarray(y)[..., None] == np.asarray(classes)
    data = np.stack((p & t, p & ~t, ~p & t), axis=-1)
    return data if per_point else data.sum(axis=-3)


def f1(counts):
    t, p, n = np.moveaxis(np.maximum(counts, 0), -1, 0)
    return divide(2 * t, 2 * t + p + n)


def hard_utility(pred, y, metric="accuracy", n_classes=None):
    if metric == "accuracy":
        return np.mean(np.asarray(pred) == y, axis=-1)
    if metric == "binary_f1":
        return f1(confusion(pred, y))[..., 0]
    if metric == "macro_f1":
        if n_classes is None:
            n_classes = int(max(np.max(pred), np.max(y))) + 1
        return f1(confusion(pred, y, np.arange(n_classes))).mean(-1)
    raise ValueError(metric)


def binary_auc(scores, positive):
    scores = np.asarray(scores)
    positive = np.broadcast_to(np.asarray(positive, bool), scores.shape)
    m = positive.sum(-1)
    ranks = rankdata(scores, axis=-1)
    return divide(
        (ranks * positive).sum(-1) - m * (m + 1) / 2, m * (scores.shape[-1] - m), np.nan
    )


def soft_utility(p, y, metric="Raw"):
    p = np.asarray(p)
    labels = np.eye(p.shape[-1])[y]
    true = (p * labels).sum(-1)
    if metric == "auroc":
        auc = binary_auc(p.swapaxes(-1, -2), labels.swapaxes(-1, -2).astype(bool))
        return divide(np.nansum(auc, -1), np.isfinite(auc).sum(-1), np.nan)
    if metric == "neg_brier":
        return -((p - labels) ** 2).sum(-1).mean(-1)
    funcs = dict(
        raw=lambda x: x,
        square=np.square,
        mish=lambda x: x * np.tanh(np.logaddexp(0, x)),
        swish=lambda x: x * expit(x),
        neg_logloss=lambda x: np.log(np.clip(x, 1e-15, 1)),
    )
    return funcs[metric.lower()](true).mean(-1)


def calibrated_f1(points, controls, population_mean, folds, correction="jackknife"):
    """Arrays (..., N, 3), (..., N, D). Fit multivariate slopes on complementary folds."""
    a, z = np.asarray(points, float), np.asarray(controls, float)
    folds = np.asarray(folds)
    adjusted = np.empty_like(a)
    if len(np.unique(folds)) < 2 or len(folds) != a.shape[-2]:
        raise ValueError("Need at least two folds")
    for fold in np.unique(folds):
        test = folds == fold
        u, v = z[..., ~test, :], a[..., ~test, :]
        slope = np.linalg.pinv(u - u.mean(-2, keepdims=True)) @ (
            v - v.mean(-2, keepdims=True)
        )
        adjusted[..., test, :] = (
            a[..., test, :]
            - (z[..., test, :] - np.atleast_1d(population_mean)[..., None, :]) @ slope
        )
    n = a.shape[-2]
    mean = adjusted.mean(-2)
    plug = f1(mean)
    if correction == "jackknife":
        corrected = n * plug - (n - 1) * f1(
            (n * mean[..., None, :] - adjusted) / (n - 1)
        ).mean(-1)
    elif correction == "delta":
        projected = np.maximum(mean, 0)
        deviations = (adjusted - mean[..., None, :]) * (mean > 0)[..., None, :]
        du = 2 * deviations[..., 0]
        dv = du + deviations[..., 1:].sum(-1)
        den = 2 * projected[..., 0] + projected[..., 1:].sum(-1)
        bias = divide(plug * (dv**2).sum(-1) - (du * dv).sum(-1), n * (n - 1) * den**2)
        corrected = plug - bias
    else:
        raise ValueError(correction)
    return np.where(plug == 0, 0, np.clip(corrected, 0, 1))
