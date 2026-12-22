import atexit
import multiprocessing as mp
import os
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory

import numpy as np
from .hardware import configure_single_thread_blas


@dataclass(frozen=True)
class ShmRef:
    name: str
    shape: tuple
    dtype: str

    def attach(self):
        block = SharedMemory(name=self.name)
        array = np.ndarray(self.shape, dtype=self.dtype, buffer=block.buf)
        array.flags.writeable = False
        return block, array


class SharedMemoryArena:
    def __init__(self):
        self.blocks = []
        self.owner = os.getpid()
        atexit.register(self.close)

    def put(self, array):
        array = np.asarray(array)
        if array.dtype.hasobject or array.dtype.fields:
            raise TypeError("Numeric arrays required")
        block = SharedMemory(
            name="maskval_" + uuid.uuid4().hex, create=True, size=max(1, array.nbytes)
        )
        self.blocks.append(block)
        np.ndarray(array.shape, dtype=array.dtype, buffer=block.buf)[...] = array
        return ShmRef(block.name, array.shape, array.dtype.str)

    def close(self):
        if os.getpid() == self.owner:
            while self.blocks:
                block = self.blocks.pop()
                try:
                    block.unlink()
                finally:
                    block.close()
            atexit.unregister(self.close)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _initialize(fn, args):
    configure_single_thread_blas()
    if fn is not None:
        fn(*args)


def lpt_parallel_map(
    fn, items, *, cost_fn=None, workers=48, use_fork=True, initializer=None, initargs=()
):
    items = list(items)
    if not items:
        return []
    if workers < 1:
        raise ValueError(workers)
    order = sorted(
        range(len(items)),
        key=lambda i: cost_fn(items[i]) if cost_fn else 1,
        reverse=True,
    )
    jobs = [items[i] for i in order]
    torch = sys.modules.get("torch")
    fork = (
        use_fork
        and "fork" in mp.get_all_start_methods()
        and not (torch and torch.cuda.is_initialized())
    )
    if workers == 1:
        _initialize(initializer, initargs)
        values = list(map(fn, jobs))
    else:
        method = "fork" if fork else "spawn"
        if fork and len(os.listdir("/proc/self/task")) > 1:
            method = "forkserver"
            mp.set_forkserver_preload(["exp_infra.coalition_bank"])
        ctx = mp.get_context(method)
        with ctx.Pool(
            min(workers, len(items)), _initialize, (initializer, initargs)
        ) as pool:
            values = list(pool.imap(fn, jobs, chunksize=1))
    result = [None] * len(items)
    for i, value in zip(order, values):
        result[i] = value
    return result


class MultiGPUDispatcher:
    def __init__(self, devices):
        self.devices = tuple(devices)
        if not self.devices:
            raise ValueError("Specify at least one device")

    def map_shards(self, fn, items, cost_fn=lambda item: 1):
        items = list(items)
        costs = list(map(cost_fn, items))
        loads = [0] * len(self.devices)
        shards = [[] for _ in loads]
        for i in sorted(range(len(items)), key=costs.__getitem__, reverse=True):
            j = min(range(len(loads)), key=loads.__getitem__)
            shards[j].append(i)
            loads[j] += costs[i]
        result = [None] * len(items)
        with ThreadPoolExecutor(len(loads)) as pool:
            futures = [
                (ids, pool.submit(fn, self.devices[j], [items[i] for i in ids]))
                for j, ids in enumerate(shards)
                if ids
            ]
            for ids, future in futures:
                for i, value in zip(ids, future.result(), strict=True):
                    result[i] = value
        return result
