"""Natural validation sampling & chronological split protocols for Protocol V3.

Retires V2's deterministic Hamilton largest-remainder integer-quota buckets in favor of
genuine simple random disjoint sampling without replacement (Natural i.i.d.) as primary,
with randomized stratified disjoint splits provided solely for sensitivity checks.
"""

from __future__ import annotations

import numpy as np


def natural_disjoint_val_draws(
    pool_size_or_indices: int | np.ndarray,
    n_val: int,
    *,
    max_draws: int = 20,
    seed: int = 20261202,
    base_bucket_size: int = 200,
    group_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Draw strictly disjoint validation slices via simple random sampling without replacement.

    For cold-start budgets `n_val <= base_bucket_size` (e.g., 50, 100, 200 with base 200),
    slices prefixes `[:n_val]` of `R = min(max_draws, N // base_bucket_size)` disjoint
    200-sample buckets from a single permutation so `50 subset 100 subset 200` holds
    while preserving natural binomial/multinomial class-ratio fluctuations.

    For larger budgets `n_val > base_bucket_size` (e.g., 400, 800, 1600), partitions the
    same permuted pool into `R = min(max_draws, N // n_val)` strictly non-overlapping slices.

    When `group_ids` is provided (e.g., multi-comment CivilComments articles), whole groups are
    assigned sequentially to buckets without splitting any group across two validation buckets.
    """
    if n_val <= 0 or max_draws <= 0 or base_bucket_size <= 0:
        raise ValueError("n_val, max_draws, and base_bucket_size must be positive integers")
    if isinstance(pool_size_or_indices, (int, np.integer)):
        pool = np.arange(int(pool_size_or_indices), dtype=np.int64)
    else:
        pool = np.asarray(pool_size_or_indices, dtype=np.int64)
        if pool.ndim != 1 or len(np.unique(pool)) != len(pool):
            raise ValueError("pool_size_or_indices must be a 1D array of unique indices")

    n_total = len(pool)
    max_possible_at_nval = min(max_draws, n_total // n_val)
    if max_possible_at_nval < 1:
        raise ValueError(
            f"Validation pool of size {n_total} cannot form even 1 disjoint slice of n_val={n_val}"
        )
    if n_val <= base_bucket_size and (n_total // base_bucket_size) >= max_possible_at_nval:
        stride = base_bucket_size
    else:
        stride = n_val
    rng = np.random.default_rng(seed)

    if group_ids is None:
        n_draws = min(max_draws, n_total // stride)
        perm = pool[rng.permutation(n_total)]
        buckets = perm[: n_draws * stride].reshape(n_draws, stride)
        return np.ascontiguousarray(buckets[:, :n_val])

    groups = np.asarray(group_ids, dtype=np.int64)
    if groups.shape != (n_total,):
        raise ValueError(f"group_ids shape {groups.shape} must match pool length {n_total}")

    uniq_g, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    edges = np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1, len(inv)]
    perm_g = rng.permutation(len(uniq_g))

    built_buckets: list[np.ndarray] = []
    g_cursor = 0
    while len(built_buckets) < max_draws and g_cursor < len(perm_g):
        cur: list[int] = []
        while len(cur) < stride and g_cursor < len(perm_g):
            gid_idx = perm_g[g_cursor]
            g_cursor += 1
            members = pool[order[edges[gid_idx] : edges[gid_idx + 1]]]
            if len(members) > 1:
                members = members[rng.permutation(len(members))]
            need = stride - len(cur)
            cur.extend(int(x) for x in members[:need])
            # Any leftover members of the boundary group are discarded to keep buckets 100% group-disjoint
        if len(cur) == stride:
            arr_cur = np.asarray(cur, dtype=np.int64)
            built_buckets.append(arr_cur[rng.permutation(stride)])

    if not built_buckets:
        raise ValueError(
            f"Validation pool of size {n_total} ({len(uniq_g)} groups) cannot form 1 group-disjoint slice of stride {stride}"
        )
    stacked = np.stack(built_buckets, axis=0)
    return np.ascontiguousarray(stacked[:, :n_val])


def stratified_disjoint_val_draws(
    pool_indices: np.ndarray,
    y_pool: np.ndarray,
    n_val: int,
    *,
    max_draws: int = 20,
    seed: int = 20261202,
    base_bucket_size: int = 200,
) -> np.ndarray:
    """Randomized stratified disjoint slices (secondary sensitivity check only, non-Hamilton).

    Interleaves classes proportionally across the entire pool via randomized jittered quantile
    keys `(rank_in_class + U(0,1)) / class_count`, deals consecutive rounds of `n_draws` items
    randomly across buckets of size `stride`, and shuffles within nested chunks so:
      1. Every class (including minority classes at `n_val=50` and all 10 classes on CIFAR-10)
         is represented proportionally across all `R` buckets without deterministic integer quotas;
      2. Slices are strictly disjoint across buckets AND prefix-nested (`50 subset 100 subset 200`).
    """
    pool = np.asarray(pool_indices, dtype=np.int64)
    y = np.asarray(y_pool)
    if pool.ndim != 1 or len(pool) != len(y) or len(np.unique(pool)) != len(pool):
        raise ValueError("pool_indices and y_pool must be 1D aligned unique arrays")
    if n_val <= 0 or max_draws <= 0 or base_bucket_size <= 0:
        raise ValueError("n_val, max_draws, and base_bucket_size must be positive")

    n_total = len(pool)
    max_possible_at_nval = min(max_draws, n_total // n_val)
    if max_possible_at_nval < 1:
        raise ValueError(f"Pool of size {n_total} cannot support n_val={n_val}")

    if n_val <= base_bucket_size and (n_total // base_bucket_size) >= max_possible_at_nval:
        stride = base_bucket_size
    else:
        stride = n_val
    n_draws = min(max_draws, n_total // stride)

    rng = np.random.default_rng(seed)
    all_rows: list[np.ndarray] = []
    all_cls: list[np.ndarray] = []
    all_keys: list[np.ndarray] = []
    for cls_rank, cls in enumerate(np.unique(y)):
        cls_rows = pool[y == cls]
        m_c = len(cls_rows)
        shuffled_cls = cls_rows[rng.permutation(m_c)]
        # Jittered proportional quantile key in (0, 1) interleaves all classes uniformly from 0..N
        keys_c = (np.arange(m_c, dtype=np.float64) + rng.random(m_c)) / float(m_c)
        all_rows.append(shuffled_cls)
        all_cls.append(np.full(m_c, cls_rank, dtype=np.int64))
        all_keys.append(keys_c)

    concat_rows = np.concatenate(all_rows)
    concat_cls = np.concatenate(all_cls)
    concat_keys = np.concatenate(all_keys)
    sort_idx = np.argsort(concat_keys, kind="mergesort")
    usable = concat_rows[sort_idx][: n_draws * stride]
    usable_cls = concat_cls[sort_idx][: n_draws * stride]

    # Deal each canonical nested segment in class-grouped randomized round-robin across `n_draws`
    # buckets so every bucket has stratified (+/- 1) class counts AND 50 subset 100 subset 200 holds.
    boundaries = sorted({0, stride} | {cut for cut in (50, 100, 200) if cut < stride})
    buckets = np.empty((n_draws, stride), dtype=np.int64)
    for seg_idx, (start, stop) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        seg_len = stop - start
        seg_slice = slice(start * n_draws, stop * n_draws)
        seg_rows = usable[seg_slice]
        seg_cls = usable_cls[seg_slice]
        cls_order = np.argsort(seg_cls, kind="stable")
        seg_sorted = seg_rows[cls_order]

        seg_rng = np.random.default_rng(seed + 7919 * (seg_idx + 1))
        bucket_perm = seg_rng.permutation(n_draws)
        # Reshape `(seg_len, n_draws)` column-wise round-robin across permuted buckets
        dealt = seg_sorted.reshape(seg_len, n_draws).T  # (n_draws, seg_len)
        buckets[bucket_perm, start:stop] = dealt

    for r in range(n_draws):
        row_rng = np.random.default_rng(seed + 10007 * (r + 1))
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            seg = buckets[r, start:stop]
            buckets[r, start:stop] = seg[row_rng.permutation(len(seg))]

    return np.ascontiguousarray(buckets[:, :n_val])


def chronological_campaign_split(
    temporal_order: np.ndarray,
    group_ids: np.ndarray | None = None,
    *,
    train_size: int = 6000,
    val_pool_size: int = 4000,
    ref_half_size: int = 5000,
    test_size: int = 5000,
    seed: int = 20261202,
) -> dict[str, np.ndarray]:
    """Construct a strict temporal split (e.g., Bank Marketing) with zero cross-split group leakage.

    Design:
      1. Validate finite `temporal_order` and sort records strictly by timestamp (earliest -> latest).
      2. Seller training pool (`train_pool_idx`) takes the earliest `train_size` records (`t <= t_cutoff`).
      3. Buyer target era enforces **strict inequality `t > t_cutoff`** (dropping any remaining
         same-timestamp records tied at `t == t_cutoff`) AND excludes any `group_ids` visited in
         `train_pool_idx`, then partitions unique future groups randomly across `val_pool_idx`,
         `ref_A_idx`, `ref_B_idx`, and `test_idx`.
    """
    t_ord = np.asarray(temporal_order)
    if t_ord.ndim != 1 or len(t_ord) == 0:
        raise ValueError("temporal_order must be a non-empty 1D array")
    if np.issubdtype(t_ord.dtype, np.number) and not np.all(np.isfinite(t_ord)):
        raise ValueError("temporal_order contains NaN or Inf values")
    if any(sz <= 0 for sz in (train_size, val_pool_size, ref_half_size, test_size)):
        raise ValueError("All split target sizes must be positive integers")

    n = len(t_ord)
    groups = np.arange(n, dtype=np.int64) if group_ids is None else np.asarray(group_ids, dtype=np.int64)
    if groups.shape != (n,):
        raise ValueError("group_ids must match temporal_order shape")

    # Sort row indices chronologically (ties broken deterministically by row index)
    chrono_rows = np.argsort(t_ord, kind="stable")
    if n < train_size:
        raise ValueError(f"Insufficient rows ({n}) for train_size={train_size}")

    train_arr = np.asarray(chrono_rows[:train_size], dtype=np.int64)
    t_cutoff = t_ord[train_arr].max()
    train_groups = set(groups[train_arr].tolist())

    # Future buyer era: STRICTLY t > t_cutoff AND strictly group-disjoint from train_arr
    post_mask = t_ord[chrono_rows] > t_cutoff
    candidate_future = chrono_rows[post_mask]
    future_rows = np.asarray(
        [int(r) for r in candidate_future if int(groups[r]) not in train_groups],
        dtype=np.int64,
    )
    if len(future_rows) == 0:
        raise ValueError(
            f"No strictly future group-disjoint rows exist with timestamp > t_cutoff ({t_cutoff!r})"
        )
    future_groups = groups[future_rows]

    # Partition future groups randomly without splitting any identical-feature group across pools
    rng = np.random.default_rng(seed)
    uniq_g, inv = np.unique(future_groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    edges = np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1, len(inv)]
    perm_g = rng.permutation(len(uniq_g))

    targets = (
        ("val_pool_idx", val_pool_size),
        ("ref_A_idx", ref_half_size),
        ("ref_B_idx", ref_half_size),
        ("test_idx", test_size),
    )
    out: dict[str, np.ndarray] = {"train_pool_idx": train_arr}
    g_cursor = 0
    for key, req in targets:
        bucket: list[int] = []
        while len(bucket) < req:
            if g_cursor >= len(perm_g):
                raise ValueError(
                    f"Insufficient post-cutoff (t > {t_cutoff!r}) unique-group rows while filling {key} "
                    f"(got {len(bucket)}/{req})"
                )
            gid_idx = perm_g[g_cursor]
            g_cursor += 1
            g_member_rows = future_rows[order[edges[gid_idx] : edges[gid_idx + 1]]]
            if len(g_member_rows) > 1:
                g_member_rows = g_member_rows[rng.permutation(len(g_member_rows))]
            need = req - len(bucket)
            bucket.extend(int(x) for x in g_member_rows[:need])
            # Surplus members of a partially consumed group are discarded so the group never leaks
        arr_bucket = np.asarray(bucket, dtype=np.int64)
        out[key] = arr_bucket[rng.permutation(len(arr_bucket))]

    out["ref_idx"] = np.concatenate([out["ref_A_idx"], out["ref_B_idx"]])
    max_train_t = t_ord[train_arr].max()
    min_buyer_t = min(
        t_ord[out["val_pool_idx"]].min(),
        t_ord[out["ref_idx"]].min(),
        t_ord[out["test_idx"]].min(),
    )
    if not (max_train_t < min_buyer_t):
        raise AssertionError(
            f"Chronological invariant violated: max_train_time={max_train_t!r} >= min_buyer_time={min_buyer_t!r}"
        )
    out["max_train_time"] = np.asarray(max_train_t)
    out["min_buyer_time"] = np.asarray(min_buyer_t)
    return out
