import importlib.metadata
import inspect
from threading import local
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sklearn
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from benchmark_v2.market_synth import CoalitionModel
from .cache import CACHE, digest, atomic_file, file_lock
from .parallel import SharedMemoryArena, lpt_parallel_map

_state = local()


def fit_one(kind, x, y, continuous, seed, calibrate_svm=True):
    model = CoalitionModel(kind, continuous, seed, calibrate_svm=calibrate_svm)
    if kind != "KNN" or len(np.unique(y)) == 1:
        return model.fit(x, y)
    if len(continuous):
        model.scaler = StandardScaler().fit(x[:, continuous])
    model.model = KNeighborsClassifier(n_neighbors=min(15, len(y)), weights="distance")
    model.model.fit(model.transform(x), y)
    return model


def _setup(x, y, sellers, kind, continuous, seed, calibrate_svm):
    global _state
    _state.data = (x.attach(), y.attach(), sellers, kind, continuous, seed, calibrate_svm)


def _fit(mask):
    (_, x), (_, y), sellers, kind, continuous, seed, calibrate_svm = _state.data
    rows = np.concatenate([s for i, s in enumerate(sellers) if mask & (1 << i)])
    return fit_one(kind, x[rows], y[rows], continuous, seed, calibrate_svm)


@dataclass
class CoalitionBank:
    masks: tuple
    models: list
    n_classes: int
    signature: str
    cache_hit: bool = False


def materialize_coalition_bank(
    x,
    y,
    sellers,
    kind="LR",
    *,
    continuous_indices=(),
    seed=202601,
    masks=None,
    calibrate_svm=True,
    workers=48,
    cache_dir=CACHE,
    n_classes=None,
):
    global _state
    x, y = np.asarray(x), np.asarray(y)
    sellers = tuple(np.asarray(s, dtype=np.intp) for s in sellers)
    continuous = list(map(int, continuous_indices))
    calibrate_svm = bool(calibrate_svm)
    if kind not in ("LR", "SVM", "GBDT", "MLP", "KNN"):
        raise ValueError(kind)
    if len(sellers) > 12 and masks is None:
        raise ValueError("Supply sampled coalition masks")
    masks = tuple(
        sorted(
            set(map(int, masks if masks is not None else range(1, 1 << len(sellers))))
        )
    )
    if not masks or masks[0] <= 0 or masks[-1] >= 1 << len(sellers):
        raise ValueError("Invalid coalition masks")
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or any(
            s.ndim != 1 or not len(s) or s.min() < 0 or s.max() >= len(x)
            for s in sellers
        )
    ):
        raise ValueError("Invalid training market")
    n_classes = int(y.max()) + 1 if n_classes is None else int(n_classes)
    if y.dtype.kind not in "iu" or y.min() < 0 or n_classes <= y.max():
        raise ValueError("Labels must index global classes")
    versions = [
        np.__version__,
        sklearn.__version__,
        importlib.metadata.version("scipy"),
    ]
    config = (inspect.getsource(CoalitionModel), inspect.getsource(fit_one))
    signature = digest(
        config,
        x,
        y,
        *sellers,
        masks,
        kind,
        continuous,
        seed,
        calibrate_svm,
        n_classes,
        versions,
    )
    sizes = [len(s) for s in sellers]

    def build():
        exponent = {"SVM": 2.2, "GBDT": 1.3, "MLP": 1.3}.get(kind, 1)

        def cost(mask):
            return sum(n for i, n in enumerate(sizes) if mask & (1 << i)) ** exponent

        with SharedMemoryArena() as arena:
            try:
                models = lpt_parallel_map(
                    _fit,
                    masks,
                    cost_fn=cost,
                    workers=workers,
                    initializer=_setup,
                    initargs=(
                        arena.put(x),
                        arena.put(y),
                        sellers,
                        kind,
                        continuous,
                        seed,
                        calibrate_svm,
                    ),
                )
            finally:
                if hasattr(_state, "data"):
                    del _state.data
        return CoalitionBank(masks, models, n_classes, signature)

    if cache_dir is None:
        return build()
    path = Path(cache_dir) / (signature + ".pkl")
    with file_lock(path):
        if path.exists():
            with path.open("rb") as f:
                bank = pickle.load(f)
            bank.cache_hit = True
            return bank
        bank = build()
        with atomic_file(path) as f:
            pickle.dump(bank, f, protocol=5)
        return bank


from .compiled import CompiledCoalitionBank
