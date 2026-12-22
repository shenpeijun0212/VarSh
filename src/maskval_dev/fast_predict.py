"""Cached predictions in coalition-mask order."""

from pathlib import Path
from threading import local

import numpy as np
from exp_infra import (
    PredictionBank,
    SharedMemoryArena,
    configure_single_thread_blas,
    lpt_parallel_map,
)
from exp_infra.cache import atomic_file, digest, file_lock

_worker = local()


def unmasked(engine, queries, pool):
    data = PredictionBank().get(engine, queries, pool)
    return data["proba"], data["hard_pred"]


def _attach(ref):
    _worker.query = ref.attach()


def _predict(model):
    return model.predict(_worker.query[1]).astype(np.uint8)


def predict_hard_only(bank, engine, queries, workers=48):
    if bank.models[0].kind != "SVM":
        return engine.predict(queries)
    configure_single_thread_blas()
    with SharedMemoryArena() as arena:
        try:
            rows = lpt_parallel_map(
                _predict,
                bank.models,
                workers=workers,
                initializer=_attach,
                initargs=(arena.put(queries),),
                cost_fn=lambda m: (
                    1
                    if not hasattr(m.model, "support_")
                    else int(m.model.support_.size)
                ),
            )
        finally:
            if hasattr(_worker, "query"):
                _worker.query[0].close()
                del _worker.query
    return np.stack(rows)


def cached_hard(bank, engine, queries, masked_cache_dir, queries_tag=None, workers=48):
    key = digest(bank.signature, queries if queries_tag is None else queries_tag)
    path = Path(masked_cache_dir) / (key + ".npz")
    with file_lock(path):
        if path.exists():
            with np.load(path, allow_pickle=False) as stored:
                return stored["hard"]
        hard = predict_hard_only(bank, engine, queries, workers).astype(
            np.uint8, copy=False
        )
        with atomic_file(path) as stream:
            np.savez_compressed(stream, hard=hard)
        return hard
