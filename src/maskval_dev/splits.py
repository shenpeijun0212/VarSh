"""Partitions use row indices relative to the guarded pool."""

import numpy as np


def hamilton_quota(counts, n):
    counts = np.asarray(counts, dtype=np.int64)
    if counts.ndim != 1 or np.any(counts < 0) or not 0 <= n <= counts.sum():
        raise ValueError("Invalid population or sample size")
    if not n:
        return np.zeros_like(counts)
    alloc, rem = np.divmod(n * counts, counts.sum())
    alloc[np.argsort(-rem, kind="stable")[: n - alloc.sum()]] += 1
    return alloc


def build_dev_buckets(y_val, r=8, budgets=(50, 100, 200), seed=20261201):
    """Allocate full buckets first, then construct nested prefixes in each."""
    budgets = sorted(set(budgets))
    if (
        r < 1
        or len(y_val) % r
        or not budgets
        or not 0 < budgets[0] <= budgets[-1] <= len(y_val) // r
    ):
        raise ValueError("Invalid bucket sizes")
    requested = set(budgets)
    if len(y_val) // r == 200 and requested <= {50, 100, 200}:
        budgets = [50, 100, 200]
    rng = np.random.default_rng(seed)
    _, labels, counts = np.unique(y_val, return_inverse=True, return_counts=True)
    pools = [rng.permutation(np.flatnonzero(labels == c)) for c in range(len(counts))]
    remaining = counts.copy()
    result = []
    for _ in range(r):
        size = len(y_val) // r
        # Re-apportion remaining seats when integer population totals preclude
        # identical full buckets (adult has 383 positives across eight buckets).
        capacity = hamilton_quota(remaining, size)
        used = np.zeros_like(counts)
        start = counts - remaining
        remaining -= capacity
        prefix = np.empty(0, dtype=int)
        bucket = {}
        for n in budgets:
            quota = capacity if n == size else hamilton_quota(counts, n)
            if np.any(quota < used) or np.any(quota > capacity):
                raise ValueError("Infeasible nested class quotas")
            extra = np.concatenate(
                [pool[a:b] for pool, a, b in zip(pools, start + used, start + quota)]
            )
            prefix = np.concatenate((prefix, rng.permutation(extra)))
            if n in requested:
                bucket[n] = prefix
            used = quota
        result.append(bucket)
    return result


def split_dev_ref(y_ref, seed=20261201):
    half = len(y_ref) // 2
    a, b = build_dev_buckets(y_ref, 2, [half], seed)
    return a[half], b[half]


def balanced_folds(y, count):
    folds = np.empty(len(y), dtype=int)
    folds[np.argsort(y, kind="stable")] = np.arange(len(y)) % count
    return folds
