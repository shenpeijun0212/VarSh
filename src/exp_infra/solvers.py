from functools import lru_cache
from itertools import islice
from math import comb
from time import perf_counter
import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import betaln


@lru_cache(maxsize=64)
def weights(m, method="shapley", alpha=1.0, beta=1.0):
    if not 1 <= m <= 12 or min(alpha, beta) <= 0:
        raise ValueError("Invalid enumeration parameters")
    w = np.zeros((m, 1 << m))
    for i in range(m):
        for s in range(1 << m):
            if s & (1 << i):
                continue
            k = s.bit_count()
            if method == "shapley":
                v = 1 / (m * comb(m - 1, k))
            elif method == "beta":
                v = np.exp(betaln(k + beta, m - 1 - k + alpha) - betaln(alpha, beta))
            elif method == "banzhaf":
                v = 2.0 ** (1 - m)
            elif method == "loo":
                v = float(k == m - 1)
            elif method == "individual":
                v = float(k == 0)
            else:
                raise ValueError(method)
            w[i, s] -= v
            w[i, s | (1 << i)] += v
    w.flags.writeable = False
    return w


def solve(u, method="shapley", alpha=1.0, beta=1.0):
    u = np.asarray(u, float)
    m = u.shape[-1].bit_length() - 1
    if u.shape[-1] != 1 << m:
        raise ValueError("Incomplete utility table")
    if method == "leastcore":
        return np.stack([least_core(row) for row in u.reshape(-1, 1 << m)]).reshape(
            *u.shape[:-1], m
        )
    return u @ weights(m, method, alpha, beta).T


def least_core(u):
    u = np.asarray(u, float) - u[0]
    m = len(u).bit_length() - 1
    if m == 1:
        return u[-1:]
    incidence = ((np.arange(1, len(u) - 1)[:, None] >> np.arange(m)) & 1).astype(float)
    v = u[1:-1]
    lp = linprog(
        [0] * m + [1],
        A_ub=-np.column_stack([incidence, np.ones(len(v))]),
        b_ub=-v,
        A_eq=[[1] * m + [0]],
        b_eq=[u[-1]],
        bounds=(None, None),
        method="highs",
    )
    if not lp.success:
        raise RuntimeError(lp.message)
    floor = v - lp.fun
    qp = minimize(
        lambda p: p @ p / 2,
        lp.x[:-1],
        jac=lambda p: p,
        method="SLSQP",
        constraints=[
            dict(type="eq", fun=lambda p: p.sum() - u[-1], jac=lambda p: np.ones(m)),
            dict(
                type="ineq",
                fun=lambda p: incidence @ p - floor,
                jac=lambda p: incidence,
            ),
        ],
        options=dict(ftol=1e-12, maxiter=500),
    )
    if not qp.success:
        if np.max(floor - incidence @ qp.x) > 1e-8 or abs(qp.x.sum() - u[-1]) > 1e-8:
            raise RuntimeError(qp.message)
        # Degenerate active constraints can stall SLSQP. Check first-order optimality.
        cert = linprog(
            qp.x,
            A_ub=-incidence,
            b_ub=-floor,
            A_eq=[np.ones(m)],
            b_eq=[u[-1]],
            bounds=(None, None),
        )
        if not cert.success or qp.x @ qp.x - cert.fun > 1e-8:
            raise RuntimeError(qp.message)
    return qp.x


def permutation_stream(m, count, seed):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        yield rng.permutation(m)


def sample_game(
    m,
    utility,
    permutations,
    method="permutation",
    tau_stop=None,
    tmc_tol=0.0,
    cache=None,
    cache_key=None,
    reference=None,
    regret=None,
):
    """utility(mask) may materialize on demand. cache_key identifies slice, metric, estimator, seed."""
    if tau_stop not in (None, 0.05, 0.08, 0.10) or method not in (
        "permutation",
        "stratified",
        "tmc",
    ):
        raise ValueError("Invalid sampling configuration")
    seen, trained = set(), set()
    started = perf_counter()

    def query(s):
        if s:
            seen.add(s)

        def evaluate():
            result = utility(s)
            # A pre-materialized model bank can explicitly report its cache status.
            value, fitted = result if isinstance(result, tuple) else (result, True)
            if fitted and s:
                trained.add(s)
            return value

        return evaluate() if cache is None else cache.get(s, *cache_key, evaluate)

    base = query(0)
    grand = query((1 << m) - 1) if method == "tmc" else None
    means, squares = np.zeros(m), np.zeros(m)
    ncell = np.zeros((m, m), int)
    sums = np.zeros((m, m))
    sum2 = np.zeros_like(sums)
    curve = []
    for p, order in enumerate(permutations, 1):
        if sorted(order) != list(range(m)):
            raise ValueError("Invalid permutation")
        s, prev = 0, base
        sample = np.zeros(m)
        if method == "stratified":
            # Each seller samples every predecessor cardinality once per M draws.
            # Removing i from a uniform permutation gives a uniform order of M-1 sellers.
            for i in range(m):
                k = (p - 1 + i) % m
                predecessors = (int(j) for j in order if j != i)
                s = sum(1 << j for j in islice(predecessors, k))
                sample[i] = query(s | (1 << i)) - query(s)
                ncell[i, k] += 1
                sums[i, k] += sample[i]
                sum2[i, k] += sample[i] ** 2
        else:
            for i in order:
                s |= 1 << int(i)
                val = query(s)
                sample[i] = val - prev
                prev = val
                if method == "tmc" and abs(val - grand) <= tmc_tol:
                    break
        delta = sample - means
        means += delta / p
        squares += delta * (sample - means)
        estimate = means.copy()
        se = np.sqrt(np.maximum(squares, 0) / (p * max(1, p - 1)))
        if method == "stratified":
            occupied = ncell > 0
            cellmean = sums / np.maximum(ncell, 1)
            estimate = cellmean.sum(1) / occupied.sum(1)
            var = np.maximum(sum2 - sums * cellmean, 0) / np.maximum(ncell - 1, 1)
            se = np.sqrt((var / np.maximum(ncell, 1)).sum(1)) / m
            se[np.any(ncell < 2, axis=1)] = np.inf
        scale = np.mean(abs(estimate))
        error = se.max() / scale if scale else np.inf
        point = dict(
            permutations=p,
            unique_train=len(trained),
            unique_requested=len(seen),
            wall_seconds=perf_counter() - started,
            phi=estimate,
            normalized_se=error,
        )
        if reference is not None:
            point["rmse"] = np.mean((estimate - reference) ** 2) ** 0.5
        if regret is not None:
            point["regret"] = regret(estimate)
        curve.append(point)
        if tau_stop is not None and p >= 2 * m and error <= tau_stop:
            break
    return curve


def sample_cache_matrix(
    m,
    hard,
    maskval,
    *,
    count,
    seed,
    cache,
    slice_id,
    metric,
    mask_seed,
    method="permutation",
    tau_stop=None,
    reference=None,
    regret=None,
):
    """Run the same permutation stream in the four M5 cells.

    Include bank identity and draw membership in slice_id. A fresh cache measures
    cold traffic. Reusing that cache measures warm utility lookups. Each evaluator
    can return (scalar, did_fit) to account for training in its own model bank.
    """
    matrix = {}
    for estimator, utility in (("Hard", hard), ("MaskVal", maskval)):
        for enabled in (False, True):
            previous = (cache.hits, cache.misses, cache.hot_seconds, cache.cold_seconds)
            curve = sample_game(
                m,
                utility,
                permutation_stream(m, count, seed),
                method=method,
                tau_stop=tau_stop,
                cache=cache if enabled else None,
                cache_key=(slice_id, metric, estimator, mask_seed),
                reference=reference,
                regret=regret,
            )
            hits, misses, hot, cold = (
                a - b
                for a, b in zip(
                    (cache.hits, cache.misses, cache.hot_seconds, cache.cold_seconds),
                    previous,
                )
            )
            matrix[(estimator, "CaSh" if enabled else "NoCache")] = dict(
                anytime=curve,
                hits=hits,
                misses=misses,
                hit_rate=hits / max(1, hits + misses),
                cold_latency=cold / max(1, misses),
                hot_latency=hot / max(1, hits),
            )
    return matrix
