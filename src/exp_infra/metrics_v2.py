from dataclasses import dataclass
from itertools import combinations
import numpy as np
from scipy.stats import rankdata, wilcoxon
from sklearn.isotonic import IsotonicRegression
from .utilities import binary_auc, divide


def pcc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a - a[..., :1], b - b[..., :1]
    a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    return divide(
        (a * b).sum(-1), np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), np.nan
    )


def spearman(a, b):
    return pcc(rankdata(a, axis=-1), rankdata(b, axis=-1))


def mae(a, b):
    return np.abs(np.subtract(a, b)).mean(-1)


def fidelity(a, b):
    diff = np.subtract(a, b)
    shift = diff.mean(-1)
    centered = ((diff - shift[..., None]) ** 2).mean(-1)
    rho = spearman(a, b)
    return dict(
        pcc=pcc(a, b),
        spearman=rho,
        degeneracy_rate=np.mean(~np.isfinite(rho)),
        mae=abs(diff).mean(-1),
        mse=(diff**2).mean(-1),
        mean_shift_bias2=shift**2,
        centered_mse=centered,
        centered_rmse=np.sqrt(centered),
    )


def reversal_recovery(ref_a, ref_b, se_a, se_b, est):
    """Inputs are architecture × pair signed contrasts and their paired SE."""
    a, b, e = map(np.asarray, (ref_a, ref_b, est))

    def candidates(v, se):
        return (v[0] * v[1] < 0) & (abs(v) > 2 * np.asarray(se)).all(0)

    screen = candidates(a, se_a)
    confirmed = screen & candidates(b, se_b) & (np.sign(a) == np.sign(b)).all(0)
    return dict(
        screened=int(screen.sum()),
        confirmed=int(confirmed.sum()),
        recovery=divide(
            ((np.sign(e) == np.sign(b)).all(0) & confirmed).sum(),
            confirmed.sum(),
            np.nan,
        ),
    )


def median_cv_v2(draws, n_val=None, n_pool=None):
    draws = np.asarray(draws, float)
    mu, sd = abs(draws.mean(-2)), draws.std(-2)
    floor = 0.05 * mu.mean(-1, keepdims=True)
    denom = np.maximum(floor, mu)
    cv = divide(sd, denom, np.nan)
    raw = divide(sd, mu, np.inf)
    raw = np.where((sd == 0) & (mu == 0), np.nan, raw)
    if (n_val is None) != (n_pool is None) or (
        n_pool is not None and not 0 < n_val < n_pool
    ):
        raise ValueError("Finite population correction requires 0 < n_val < n_pool")
    corr = 1 if n_pool is None else (1 - n_val / n_pool) ** -0.5
    r, s = np.triu_indices(draws.shape[-2], 1)
    rho = spearman(draws[..., r, :], draws[..., s, :])
    return dict(
        median_cv=np.median(cv, -1) * corr,
        unfloored=np.median(raw, -1) * corr,
        floor_rate=(mu < floor).mean(-1),
        all_zero_rate=np.all(draws == 0, axis=(-2, -1)).mean(),
        mean_draw_rho=divide(np.nansum(rho, -1), np.isfinite(rho).sum(-1), np.nan),
    )


def top_masks(phi, k):
    phi = np.asarray(phi, float)
    if not np.all(np.isfinite(phi)):
        raise ValueError("Non-finite valuation")
    if not 1 <= k <= len(phi):
        raise ValueError(k)
    cutoff = np.sort(phi)[-k]
    fixed = sum(1 << int(i) for i in np.flatnonzero(phi > cutoff))
    return [
        fixed + sum(1 << int(i) for i in ids)
        for ids in combinations(np.flatnonzero(phi == cutoff), k - fixed.bit_count())
    ]


def procurement(phi, reference, k, u_ref, u_eval):
    chosen, ref = top_masks(phi, k), top_masks(reference, k)
    sizes = np.array([i for i in range(1 << len(phi)) if i.bit_count() == k])
    u_ref, u_eval = np.asarray(u_ref), np.asarray(u_eval)
    best = sizes[u_ref[sizes] == np.max(u_ref[sizes])]
    score = u_eval[chosen].mean()

    def inclusion(masks):
        return np.mean((np.asarray(masks)[:, None] >> np.arange(len(phi))) & 1, 0)

    return dict(
        regret=u_eval[best].mean() - score,
        delta_u=u_eval[ref].mean() - score,
        overlap=inclusion(chosen) @ inclusion(ref) / k,
    )


def wmd(phi, u_eval):
    full = (1 << len(phi)) - 1
    u = np.asarray(u_eval)
    drops = [
        (u[full] - u[full ^ np.array(top_masks(phi, j))].mean()) / j
        for j in range(1, len(phi))
    ]
    return dict(half=sum(drops[: len(phi) // 2]), full=sum(drops))


def adverse(original, changed, targets, u_eval):
    orig, changed = np.asarray(original), np.asarray(changed)
    pos = np.zeros(len(orig), bool)
    pos[targets] = True
    if not pos.any():
        raise ValueError("Empty adverse targets")
    scale = np.maximum(abs(orig[pos]), 0.05 * np.mean(abs(orig)))
    delta = changed[pos] - orig[pos]
    full = (1 << len(orig)) - 1
    removed = np.array(top_masks(-changed, int(pos.sum())))
    return dict(
        inflation_plus=divide(np.maximum(0, delta), scale, np.nan),
        relconch=divide(delta, scale, np.nan),
        detection_auroc=binary_auc(-changed, pos),
        delta_u_clean=np.asarray(u_eval)[full ^ removed].mean() - u_eval[full],
    )


def equivalent_labels(values, target, budget=None, higher=True, method_budget=None):
    n = np.asarray([50, 100, 200, 400, 800, 1600] if budget is None else budget)
    sign = 1 if higher else -1
    y = IsotonicRegression().fit_transform(np.log2(n), sign * np.asarray(values))
    t = sign * target
    idx = np.searchsorted(y, t)
    if t < y[0]:
        eq, bound = float(n[0]), "<="
    elif t > y[-1]:
        eq, bound = float(n[-1]), ">="
    elif y[idx] == t:
        eq, bound = float(n[idx]), ""
    else:
        eq = 2 ** np.interp(t, y[idx - 1 : idx + 1], np.log2(n[idx - 1 : idx + 1]))
        bound = ""
    return dict(
        n_eq=eq,
        bound=bound,
        saving_rate=None if method_budget is None else 1 - method_budget / eq,
    )


@dataclass
class CostLedger:
    train_seconds: float = 0
    validation_seconds: float = 0
    other_seconds: float = 0
    unique_train: int = 0
    unmasked_forwards: int = 0
    k_eff: int = 0
    encoding_seconds: float = 0
    calibration_seconds: float = 0
    peak_bytes: int = 0

    def snapshot(self, cache=None):
        micro = dict(
            unmasked_forwards=self.unmasked_forwards,
            k_eff=self.k_eff,
            encoding_seconds=self.encoding_seconds,
            calibration_seconds=self.calibration_seconds,
            peak_bytes=self.peak_bytes,
            validation_seconds=self.validation_seconds,
        )
        macro = dict(
            unique_train=self.unique_train,
            train_seconds=self.train_seconds,
            validation_seconds=self.validation_seconds,
            other_seconds=self.other_seconds,
            end_to_end_seconds=self.end_to_end_seconds,
        )
        if cache is not None:
            macro.update(cache.statistics)
        return dict(validation=micro, end_to_end=macro)

    @property
    def end_to_end_seconds(self):
        return self.train_seconds + self.validation_seconds + self.other_seconds


def aggregate(values):
    markets = np.asarray(values).mean(1)
    return markets, markets.mean(0)


def cluster_bootstrap(values, B=2000, seed=202601):
    v = np.asarray(values)
    s, r = v.shape[:2]
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0, B, 64):
        b = min(64, B - start)
        markets = rng.integers(s, size=(b, s, 1))
        draws = rng.integers(r, size=(b, s, r))
        out.append(v[markets, draws].mean((1, 2)))
    return np.concatenate(out)


def paired_tests(differences):
    d = np.asarray(differences, float)
    if d.ndim == 2:
        d = d.mean(1)
    if d.ndim != 1 or not 1 <= len(d) <= 16:
        raise ValueError("Exact test requires 1 to 16 paired markets")
    if not np.all(np.isfinite(d)):
        return dict(sign_flip=float("nan"), wilcoxon=float("nan"))
    signs = 2 * ((np.arange(1 << len(d))[:, None] >> np.arange(len(d))) & 1) - 1
    null = abs((signs * d).sum(1))
    return dict(
        sign_flip=np.mean(null >= abs(d.sum()) - np.spacing(abs(d.sum())) * 4),
        wilcoxon=1.0 if np.all(d == 0) else wilcoxon(d).pvalue,
    )


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    result = np.empty(len(p))
    result[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return result
