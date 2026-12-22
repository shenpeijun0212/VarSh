from time import perf_counter
import numpy as np
from scipy.spatial.distance import cdist


class MaskProber:
    def __init__(
        self,
        train,
        *,
        onehot_groups=(),
        channel_blocks=(),
        collinear_blocks=(),
        train_y=None,
        unit_sphere=False,
        seed=202601,
    ):
        self.train, self.train_y = np.asarray(train), train_y
        self.unit_sphere, self.seed = unit_sphere, seed
        groups = [{i} for i in range(self.train.shape[1])]
        for blocks, ranges in (
            (onehot_groups, True),
            (channel_blocks, True),
            (collinear_blocks, False),
        ):
            for block in blocks.values() if isinstance(blocks, dict) else blocks:
                merged = set(range(*block) if ranges else block)
                if not merged or min(merged) < 0 or max(merged) >= self.train.shape[1]:
                    raise ValueError(block)
                keep = []
                for g in groups:
                    if g & merged:
                        merged.update(g)
                    else:
                        keep.append(g)
                groups = keep + [merged]
        self.groups = [sorted(g) for g in groups]

    def views(self, x, k, rate=0.15, fill="marginal", y=None):
        if k < 1 or not 0 <= rate <= 1:
            raise ValueError("Invalid mask budget or rate")
        x = np.asarray(x)
        rng = np.random.default_rng(self.seed)
        if fill == "nearest":
            if y is None or self.train_y is None:
                raise ValueError("Labeled donors and queries required")
            choices = []
            for row, label in zip(x, y, strict=True):
                ids = np.flatnonzero(self.train_y == label)
                if not len(ids):
                    raise ValueError("Missing donor class")
                choices.append(
                    ids[np.argsort(cdist(row[None], self.train[ids])[0])[:5]]
                )
        elif fill != "marginal":
            raise ValueError(fill)
        for _ in range(k):
            v = x.copy()
            for group in self.groups:
                selected = np.flatnonzero(rng.random(len(x)) < rate)
                donors = (
                    rng.integers(len(self.train), size=len(selected))
                    if fill == "marginal"
                    else [rng.choice(choices[i]) for i in selected]
                )
                if len(selected):
                    v[np.ix_(selected, group)] = self.train[np.ix_(donors, group)]
            if self.unit_sphere:
                norm = np.linalg.norm(v, axis=1, keepdims=True)
                v = np.divide(v, norm, out=np.zeros_like(v), where=norm > 0)
            yield v

    def run(self, x, evaluate, k=16, min_k=4, tolerance=None, **kwargs):
        start = perf_counter()
        avg = var = 0.0
        for i, v in enumerate(self.views(x, k, **kwargs), 1):
            value = np.asarray(evaluate(v), float)
            delta = value - avg
            avg = avg + delta / i
            var = var + delta * (value - avg)
            if (
                tolerance is not None
                and i >= max(2, min_k)
                and np.max(var / (i * (i - 1))) <= tolerance**2
            ):
                break
        return avg, dict(k_eff=i, t_val=perf_counter() - start)
