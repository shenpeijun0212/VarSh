import numpy as np
from scipy.optimize import linprog
from scipy.spatial.distance import cdist
from scipy.sparse import eye, kron, vstack
from .utilities import divide


def unmasked_cv(
    hard,
    proba,
    folds,
    kind="prob",
    mode="A",
    unlab_proba=None,
    gate_z=1.645,
    labels=None,
):
    """Predict correctness from label-free confidence using nested held-out squared risk."""
    hard = np.asarray(hard, float)

    def feature(p):
        if labels is not None:
            if mode != "A":
                raise ValueError("Unlabeled controls cannot depend on the true class")
            indicator = np.eye(p.shape[-1], dtype=bool)[labels]
            true = np.sum(p * indicator, axis=-1)
            if kind == "prob":
                return true
            if kind == "margin":
                return true - np.max(np.where(indicator, -np.inf, p), axis=-1)
            raise ValueError(kind)
        ordered = np.sort(p, axis=-1)
        if kind == "prob":
            return ordered[..., -1]
        if kind == "margin":
            return ordered[..., -1] - ordered[..., -2]
        raise ValueError(kind)

    z = feature(proba)
    folds = np.asarray(folds)
    levels = np.unique(folds)
    if len(levels) < 3:
        raise ValueError("At least three folds needed for nested gating")
    if mode not in ("A", "B") or (mode == "B") != (unlab_proba is not None):
        raise ValueError("Mode and unlabeled controls disagree")
    mu = feature(unlab_proba).mean(-1, keepdims=True) if mode == "B" else None

    def fit(train):
        x, y = z[..., train], hard[..., train]
        xm, ym = x.mean(-1, keepdims=True), y.mean(-1, keepdims=True)
        slope = divide(
            ((x - xm) * (y - ym)).sum(-1, keepdims=True),
            ((x - xm) ** 2).sum(-1, keepdims=True),
        )
        return xm, ym, slope

    out = np.empty_like(hard)
    for level in levels:
        test = folds == level
        gain = np.empty_like(hard)
        for inner in levels[levels != level]:
            val = folds == inner
            xm, ym, slope = fit(~(test | val))
            target = hard[..., val]
            pred = ym + slope * (z[..., val] - xm)
            gain[..., val] = (ym - target) ** 2 - (pred - target) ** 2
        g = gain[..., ~test]
        gate = g.mean(-1, keepdims=True) >= gate_z * g.std(-1, keepdims=True) / np.sqrt(
            g.shape[-1]
        )
        xm, ym, slope = fit(~test)
        if mode == "B":
            candidate = hard[..., test] - slope * (z[..., test] - mu)
        else:
            smooth = ym + slope * (z[..., test] - xm)
            candidate = hard[..., test] + (smooth - hard[..., test]) / np.sqrt(
                len(folds)
            )
        out[..., test] = np.where(gate, candidate, hard[..., test])
    return out.mean(-1)


def shrinkage_only(phi, strength=0.1, noise_variance=None):
    phi = np.asarray(phi)
    center = phi.mean(-1, keepdims=True)
    if noise_variance is not None:
        strength = np.clip(divide(noise_variance, phi.var(-1, keepdims=True), 1), 0, 1)
    return phi + strength * (center - phi)


def uncalibrated_mask(masked_utilities):
    return np.mean(masked_utilities, axis=-1)


def ridge_logdet(x, ridge=1.0):
    if ridge <= 0:
        raise ValueError(ridge)
    x = np.asarray(x, float)
    gram = x @ x.T if len(x) < x.shape[1] else x.T @ x
    return 0.5 * np.linalg.slogdet(np.eye(len(gram)) + gram / ridge)[1]


def lava_class_distances(x, y, v, t):
    result = {}
    for a in np.unique(y):
        for b in np.unique(t):
            costs = cdist(x[y == a], v[t == b])
            n, m = costs.shape
            constraints = vstack(
                [kron(eye(n), np.ones((1, m))), kron(np.ones((1, n)), eye(m))]
            )
            opt = linprog(
                costs.ravel(),
                A_eq=constraints,
                b_eq=np.r_[np.full(n, 1 / n), np.full(m, 1 / m)],
            )
            if not opt.success:
                raise RuntimeError(opt.message)
            result[int(a), int(b)] = opt.fun
    return result


def kernel_blocks(x, y, gamma, device="cpu"):
    if device != "cpu":
        import torch
        from .hardware import resolve_execution_plan

        device = resolve_execution_plan(device).devices[0]
        a, b = (torch.as_tensor(z, device=device, dtype=torch.float64) for z in (x, y))
        return torch.exp(-gamma * torch.cdist(a, b).square()).cpu().numpy()
    return np.exp(-gamma * cdist(x, y, "sqeuclidean"))


def kairos_terms(kxx, kxy, kyy, conditional_x, conditional_y):
    """Columns are conditional kernel-mean weights at common conditioning queries."""
    a, b = conditional_x, conditional_y
    cond = (a * (kxx @ a)).sum(0) + (b * (kyy @ b)).sum(0) - 2 * (a * (kxy @ b)).sum(0)
    return np.sqrt(max(0, kxx.mean() + kyy.mean() - 2 * kxy.mean())), np.sqrt(
        np.maximum(cond, 0)
    ).mean()
