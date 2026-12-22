import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time

import numpy as np

CACHE = Path(__file__).resolve().parents[2] / "results/exp_infra_cache"


def digest(*parts):
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, np.ndarray):
            a = np.ascontiguousarray(p)
            h.update(json.dumps([a.shape, a.dtype.str]).encode() + b"\0")
            h.update(memoryview(a).cast("B") if a.size else b"")
        else:
            data = json.dumps(p, sort_keys=True, allow_nan=False).encode()
            h.update(len(data).to_bytes(8, "big") + data)
    return h.hexdigest()


@contextlib.contextmanager
def file_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextlib.contextmanager
def atomic_file(path):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".part", delete=False
    ) as f:
        tmp = Path(f.name)
        try:
            yield f
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


class PredictionBank:
    """Aligned unmasked predictions and the top-two probability margin."""

    def __init__(self, root=CACHE):
        self.root = Path(root)

    def path_for(self, signature, x, pool_id, dtype="float64"):
        return self.root / ("pred-" + digest(signature, dtype, pool_id, x) + ".npz")

    def load(self, signature, x, pool_id, dtype="float64"):
        """Read a committed prediction bank without loading any coalition models."""
        with np.load(self.path_for(signature, x, pool_id, dtype), allow_pickle=False) as data:
            return dict(data)

    def get(self, bank, x, pool_id):
        path = self.path_for(bank.signature, x, pool_id, bank.dtype)
        with file_lock(path):
            if not path.exists():
                p, hard = bank.evaluate(x)
                top = np.sort(p, axis=-1)
                margin = top[..., -1] - (top[..., -2] if top.shape[-1] > 1 else 0.0)
                with atomic_file(path) as f:
                    np.savez(f, proba=p, hard_pred=hard, margin=margin)
            with np.load(path, allow_pickle=False) as data:
                return dict(data)


class CaShCache:
    """Use a distinct slice_id for each market, fitted bank and evaluation slice."""

    def __init__(self, root=CACHE):
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.db = sqlite3.connect(
            root / "cash.sqlite", timeout=120, check_same_thread=False
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS utility(mask BLOB,slice TEXT,metric TEXT,est TEXT,"
            "seed TEXT,value REAL NOT NULL,PRIMARY KEY(mask,slice,metric,est,seed))"
        )
        self.hits = self.misses = 0
        self.cold_seconds = self.hot_seconds = 0.0

    def get(self, mask, slice_id, metric, estimator_id, mask_seed, compute):
        start = time.perf_counter()
        if isinstance(mask, (int, np.integer)):
            mask = int(mask)
            mask = mask.to_bytes(max(1, (mask.bit_length() + 7) // 8), "big")
        if not isinstance(mask, (bytes, bytearray, memoryview)):
            raise TypeError("mask must be an integer or canonical mask bytes")
        fields = (slice_id, metric, estimator_id, mask_seed)
        key = (
            bytes(mask),
            *(
                json.dumps(
                    v.item() if isinstance(v, np.generic) else v,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                for v in fields
            ),
        )
        with self._lock:
            row = self.db.execute(
                "SELECT value FROM utility WHERE mask=? AND slice=? AND metric=? "
                "AND est=? AND seed=?",
                key,
            ).fetchone()
            if row:
                self.hits += 1
                self.hot_seconds += time.perf_counter() - start
                return row[0]
        value = float(compute())
        with self._lock:
            with self.db:
                cursor = self.db.execute(
                    "INSERT OR IGNORE INTO utility VALUES(?,?,?,?,?,?)", (*key, value)
                )
                if cursor.rowcount == 0:
                    (value,) = self.db.execute(
                        "SELECT value FROM utility WHERE mask=? AND slice=? AND "
                        "metric=? AND est=? AND seed=?",
                        key,
                    ).fetchone()
            self.misses += 1
            self.cold_seconds += time.perf_counter() - start
        return value

    @property
    def hit_rate(self):
        return self.hits / max(1, self.hits + self.misses)

    @property
    def statistics(self):
        return dict(
            hits=self.hits,
            misses=self.misses,
            hit_rate=self.hit_rate,
            cold_latency=self.cold_seconds / max(self.misses, 1),
            hot_latency=self.hot_seconds / max(self.hits, 1),
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.db.close()
