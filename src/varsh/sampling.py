"""Section 5.1 Paired-Edge Sampling, Within-Query Memoization, and CaSh Direct Mapping.

Implements:
  - Exact stratum pair tables for exhaustive enumeration (M * 2^{M-1} transitions).
  - Permutation Monte Carlo (PermMC) and cyclic Latin-square Paired Stratified
    Monte Carlo (Stratified-MC) with unbiased stratum weights Eq. (12).
  - Full within-query hash memoization and O(1) combinadic CaSh Direct Mapping
    for boundary strata |S| <= L and |S| >= M - L.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from math import comb
from typing import Callable, Generic, Sequence, TypeVar

import numpy as np

T = TypeVar("T")


@dataclass(frozen=True)
class StratumEdges:
    """Paired marginal transitions (S, S U {m}) grouped within coalition size k = |S|."""

    stratum_k: int
    seller_ids: np.ndarray
    mask_in: np.ndarray
    mask_out: np.ndarray
    weights: float | np.ndarray


_EXACT_CACHE: dict[int, tuple[StratumEdges, ...]] = {}


def build_exact_strata(m_sellers: int) -> tuple[StratumEdges, ...]:
    """Construct exact paired transitions across all M coalition-size strata."""
    if m_sellers < 2:
        raise ValueError(f"m_sellers must be >= 2, got {m_sellers}")
    if m_sellers in _EXACT_CACHE:
        return _EXACT_CACHE[m_sellers]

    out: list[StratumEdges] = []
    for k in range(m_sellers):
        s_ids: list[int] = []
        m_in: list[int] = []
        m_out: list[int] = []
        for m in range(m_sellers):
            bit_m = 1 << m
            for mask in range(1 << m_sellers):
                if (mask & bit_m) == 0 and mask.bit_count() == k:
                    s_ids.append(m)
                    m_in.append(mask | bit_m)
                    m_out.append(mask)
        w = 1.0 / float(m_sellers * comb(m_sellers - 1, k))
        out.append(
            StratumEdges(
                stratum_k=k,
                seller_ids=np.asarray(s_ids, dtype=np.int64),
                mask_in=np.asarray(m_in, dtype=np.int64),
                mask_out=np.asarray(m_out, dtype=np.int64),
                weights=w,
            )
        )
    res = tuple(out)
    _EXACT_CACHE[m_sellers] = res
    return res


def sample_paired_edges(
    m_sellers: int,
    n_passes: int,
    *,
    sampler: str = "permmc",
    seed: int = 0,
    permutations: Sequence[np.ndarray] | None = None,
) -> tuple[list[StratumEdges], set[int]]:
    """Sample P passes (P * M paired transitions) under PermMC or Stratified-MC (Section 5.1).

    Returns (strata_edges, required_nonempty_masks) including the grand coalition mask 2^M - 1.
    """
    if m_sellers < 2:
        raise ValueError(f"m_sellers must be >= 2, got {m_sellers}")
    if n_passes < 1:
        raise ValueError(f"n_passes must be >= 1, got {n_passes}")

    rng = np.random.default_rng(int(seed))
    edges_mk: list[list[list[tuple[int, int]]]] = [[[] for _ in range(m_sellers)] for _ in range(m_sellers)]
    visited_nonempty: set[int] = {(1 << m_sellers) - 1}

    if sampler == "permmc":
        perms = [rng.permutation(m_sellers) for _ in range(n_passes)] if permutations is None else list(permutations)
        for order in perms:
            s_out = 0
            for j in order:
                m = int(j)
                k = s_out.bit_count()
                s_in = s_out | (1 << m)
                edges_mk[m][k].append((s_in, s_out))
                visited_nonempty.add(s_in)
                s_out = s_in
    elif sampler == "stratified":
        # Appendix A.3: cycle c = floor((p - 1) / M) draws pi_c ~ Unif(S_M) so each seller
        # visits all M strata once per M-pass cycle.
        cycle_pis: dict[int, np.ndarray] = {}
        for p_idx in range(1, n_passes + 1):
            c_idx = (p_idx - 1) // m_sellers
            if c_idx not in cycle_pis:
                cycle_pis[c_idx] = rng.permutation(m_sellers)
            pi_c = cycle_pis[c_idx]
            order = rng.permutation(m_sellers) if permutations is None else permutations[p_idx - 1]
            for m in range(m_sellers):
                k = int((p_idx - 1 + int(pi_c[m])) % m_sellers)
                preds = islice((int(j) for j in order if int(j) != m), k)
                s_out = sum(1 << j for j in preds)
                s_in = s_out | (1 << m)
                edges_mk[m][k].append((s_in, s_out))
                visited_nonempty.add(s_in)
                if s_out > 0:
                    visited_nonempty.add(s_out)
    else:
        raise ValueError(f"Unsupported sampler={sampler!r}; expected 'permmc' or 'stratified'")

    visited_strata_count = [sum(1 for k in range(m_sellers) if len(edges_mk[m][k]) > 0) for m in range(m_sellers)]
    strata_out: list[StratumEdges] = []
    for k in range(m_sellers):
        s_ids_l: list[int] = []
        m_in_l: list[int] = []
        m_out_l: list[int] = []
        wt_l: list[float] = []
        for m in range(m_sellers):
            emk = edges_mk[m][k]
            if not emk:
                continue
            w_mk = 1.0 / float(visited_strata_count[m] * len(emk))
            for s_in, s_out in emk:
                s_ids_l.append(m)
                m_in_l.append(s_in)
                m_out_l.append(s_out)
                wt_l.append(w_mk)
        if s_ids_l:
            strata_out.append(
                StratumEdges(
                    stratum_k=k,
                    seller_ids=np.asarray(s_ids_l, dtype=np.int64),
                    mask_in=np.asarray(m_in_l, dtype=np.int64),
                    mask_out=np.asarray(m_out_l, dtype=np.int64),
                    weights=np.asarray(wt_l, dtype=np.float64),
                )
            )
    return strata_out, visited_nonempty


def combinadic_rank(mask: int, m_sellers: int) -> int:
    """Combinadic rank in [0, comb(M, |S|)) of a bitmask S subseteq {0..M-1}."""
    rank = 0
    seen = 0
    for bit in range(m_sellers):
        if (mask >> bit) & 1:
            seen += 1
            rank += comb(bit, seen)
    return rank


def combinadic_slot(mask: int, m_sellers: int, boundary_l: int) -> int | None:
    """Map boundary coalitions (1 <= |S| <= L or M - L <= |S| <= M) to a contiguous O(1) slot."""
    k = mask.bit_count()
    if k == 0 or k > m_sellers:
        return None
    full_mask = (1 << m_sellers) - 1
    low_sizes = [s for s in range(1, min(boundary_l, m_sellers) + 1)]
    high_sizes = [s for s in range(max(boundary_l + 1, m_sellers - boundary_l), m_sellers + 1)]
    eligible = low_sizes + high_sizes
    if k not in eligible:
        return None

    offset = 0
    for s in eligible:
        if s == k:
            break
        offset += comb(m_sellers, s)
    if k <= boundary_l:
        return offset + combinadic_rank(mask, m_sellers)
    comp = (~mask) & full_mask
    return offset + combinadic_rank(comp, m_sellers)


class CaShDirectCache(Generic[T]):
    """O(1) direct-mapped combinadic boundary cache (Tang et al., PVLDB 2026) integrated with VarSh."""

    def __init__(self, m_sellers: int, boundary_l: int = 5) -> None:
        self.m_sellers = int(m_sellers)
        self.boundary_l = int(boundary_l)
        low_sizes = range(1, min(self.boundary_l, self.m_sellers) + 1)
        high_sizes = range(max(self.boundary_l + 1, self.m_sellers - self.boundary_l), self.m_sellers + 1)
        self.num_slots = sum(comb(self.m_sellers, s) for s in low_sizes) + sum(
            comb(self.m_sellers, s) for s in high_sizes
        )
        self._slots: list[T | None] = [None] * self.num_slots
        self.hits = 0
        self.misses = 0
        self.bypassed_interior = 0

    def get_or_compute(self, mask: int, compute_fn: Callable[[int], T]) -> T:
        slot = combinadic_slot(mask, self.m_sellers, self.boundary_l)
        if slot is None:
            self.bypassed_interior += 1
            return compute_fn(mask)
        cached = self._slots[slot]
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1
        val = compute_fn(mask)
        self._slots[slot] = val
        return val


class FullQueryMemoCache(Generic[T]):
    """Full within-query coalition mask memoization table."""

    def __init__(self) -> None:
        self._store: dict[int, T] = {}
        self.hits = 0
        self.misses = 0

    @property
    def distinct_fits(self) -> int:
        return len(self._store)

    def get_or_compute(self, mask: int, compute_fn: Callable[[int], T]) -> T:
        if mask in self._store:
            self.hits += 1
            return self._store[mask]
        self.misses += 1
        val = compute_fn(mask)
        self._store[mask] = val
        return val
