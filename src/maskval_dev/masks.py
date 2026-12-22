"""Training-frozen distances, slice-local masks, and per-anchor utility channels."""

import numpy as np
from exp_infra import MaskProber
from exp_infra.utilities import confusion, f1
from scipy.spatial.distance import cdist

VARIANTS = (
    "Mask_TrainMarginal_Uncal",
    "Mask_LocalMixup_Same",
    "Mask_LocalBlock_Same",
    "Mask_LocalStruct_Same",
    "Mask_LocalGent15_Same",
)


def closed_form_p(n_val, p0=0.45):
    return min(0.50, p0 * np.sqrt(50.0 / n_val))


def _ranges(groups):
    return tuple(groups.values() if isinstance(groups, dict) else groups)


def fit_distance_spec(x_train, schema):
    x = np.asarray(x_train, float)
    continuous = list(schema.get("continuous_indices", ()))
    sigma = []
    ordinal = []
    for i in continuous:
        col = x[:, i]
        lo, hi = np.percentile(col, [5, 95])
        scale = hi - lo if hi - lo >= 1e-6 else np.ptp(col)
        sigma.append(scale if scale >= 1e-8 else 0.0)
        if np.max(abs(col - col.round())) < 1e-5 and 2 <= len(np.unique(col)) <= 32:
            ordinal.append(i)
    sphere = (
        x.shape[1] >= 8
        and np.max(abs(np.linalg.norm(x, axis=1) - 1)) < 1e-3
        and not np.all((x == 0) | (x == 1))
    )
    return {
        "continuous_indices": continuous,
        "sigma": np.array(sigma),
        "ordinal_cols": ordinal,
        "onehot_groups": _ranges(schema.get("onehot_groups", ())),
        "channel_blocks": _ranges(schema.get("channel_blocks", ())),
        "is_sphere": bool(sphere),
    }


def select_same_class_donors(x_val, y_val, dist_spec, k=5):
    x = np.asarray(x_val, float)
    labels = np.asarray(y_val)
    if k < 1:
        raise ValueError("Need at least one donor slot")
    if dist_spec["onehot_groups"] or dist_spec["continuous_indices"]:
        dist = np.zeros((len(x), len(x)))
        for lo, hi in dist_spec["onehot_groups"]:
            dist += 0.5 * cdist(x[:, lo:hi], x[:, lo:hi], "cityblock")
        for i, scale in zip(dist_spec["continuous_indices"], dist_spec["sigma"]):
            if scale:
                dist += abs(x[:, None, i] - x[None, :, i]) / scale
    else:
        norms = np.linalg.norm(x, axis=1)
        dist = 1 - (x @ x.T) / np.maximum(norms[:, None] * norms, 1e-12)
    donors = []
    for i, row in enumerate(dist):
        ids = np.flatnonzero((labels == labels[i]) & (np.arange(len(x)) != i))
        donors.append(
            ids[np.argsort(row[ids], kind="stable")[:k]] if ids.size else np.array([i])
        )
    return donors


def _structured_block_views(x, donor, indices, spec, p, block_rng, ordinal_rng):
    mix = (1 - p) * x + p * donor
    block = np.broadcast_to(x, donor.shape).copy()
    groups = spec["onehot_groups"] or spec["channel_blocks"]
    for lo, hi in groups:
        gate = block_rng.random(indices.shape) < p
        np.copyto(block[..., lo:hi], donor[..., lo:hi], where=gate[..., None])
    cols = spec["continuous_indices"]
    block[..., cols] = mix[..., cols]
    struct = block.copy()
    for col in spec["ordinal_cols"]:
        struct[..., col] = np.where(
            ordinal_rng.random(indices.shape) < p, donor[..., col], x[:, col]
        )
    if spec["channel_blocks"]:
        norm = np.linalg.norm(block, axis=-1, keepdims=True)
        if spec["is_sphere"]:
            block = np.where(norm < 1e-8, x, block / np.maximum(norm, 1e-8))
            struct = block.copy()
        else:
            target = np.sqrt(
                (1 - p) * np.sum(x * x, axis=-1) + p * np.sum(donor * donor, axis=-1)
            )
            struct *= target[..., None] / np.maximum(norm, 1e-12)
    return mix, block, struct


def make_views(x_train, x, y, spec, bucket_id, seed=20261201, p=None):
    """Return dense view slots and their weights. Zero-weight slots need no inference."""
    p_gent = closed_form_p(len(y), p0=0.22) if p is None else p
    p = closed_form_p(len(y), p0=0.45) if p is None else p
    sequence = np.random.SeedSequence([seed, bucket_id, len(y)])
    marginal_seed, block_seed, ordinal_seed, gent_b_seed, gent_o_seed = sequence.spawn(5)
    rng, ordinal_rng, g_rng, go_rng = map(
        np.random.default_rng, (block_seed, ordinal_seed, gent_b_seed, gent_o_seed)
    )
    prober = MaskProber(
        x_train,
        onehot_groups=spec["onehot_groups"],
        channel_blocks=spec["channel_blocks"],
        unit_sphere=spec["is_sphere"],
        seed=marginal_seed,
    )
    marginal = np.stack(list(prober.views(x, k=5, rate=0.15, fill="marginal")))
    ids = select_same_class_donors(x, y, spec)
    indices = np.tile(np.arange(len(y)), (5, 1))
    weights = np.zeros(indices.shape)
    for i, neighbors in enumerate(ids):
        if neighbors[0] != i:
            indices[: len(neighbors), i] = neighbors
            weights[: len(neighbors), i] = (5 / 6) / len(neighbors)
    donor = x[indices]
    mix, block, struct = _structured_block_views(
        x, donor, indices, spec, p, rng, ordinal_rng
    )
    _, _, gent = _structured_block_views(
        x, donor, indices, spec, p_gent, g_rng, go_rng
    )
    return (marginal, mix, block, struct, gent), 1 - weights.sum(0), weights


def point_scores(hard, labels, metric, n_classes):
    if metric == "accuracy":
        return hard == labels
    if metric not in ("binary_f1", "macro_f1"):
        raise ValueError(metric)
    classes = (1,) if metric == "binary_f1" else np.arange(n_classes)
    return confusion(hard, labels, classes, per_point=True)


def reduce_scores(mean_points, metric):
    return mean_points if metric == "accuracy" else f1(mean_points).mean(-1)


def smooth_points(
    h_unmasked, h_views_list, anchor_weight, donor_weights, y_val, metric, n_classes
):
    points = point_scores(h_unmasked, y_val, metric, n_classes)

    def weighted(values, weights):
        return values * np.broadcast_to(weights, len(y_val)).reshape(
            (len(y_val),) + (1,) * (points.ndim - 2)
        )

    result = weighted(points, anchor_weight).astype(float)
    for h, w in zip(h_views_list, donor_weights, strict=True):
        result += weighted(point_scores(h, y_val, metric, n_classes), w)
    return result


def smooth_hard_utility(
    h_unmasked, h_views_list, anchor_weight, donor_weights, y_val, metric, n_classes
):
    points = smooth_points(
        h_unmasked, h_views_list, anchor_weight, donor_weights, y_val, metric, n_classes
    )
    return reduce_scores(points.mean(1), metric)
