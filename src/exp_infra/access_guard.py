import copy
import fcntl
import json
import os
import traceback
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from benchmark_v2.loader import Dataset
from benchmark_v2.market_synth import market


class BlindPoolAccessError(PermissionError):
    pass


class AccessMode(str, Enum):
    DEV = "dev"
    BLIND_EVAL = "blind_eval"


DEFAULT_LOG = (
    Path(__file__).resolve().parents[2]
    / "results/exp_infra_cache/blind_access_audit.jsonl"
)
DEV_KEYS = frozenset(("dev_pool_idx", "dev_train_idx", "dev_val_idx", "dev_ref_idx"))


def _authorize(mode, name, key, allow, reason, path):
    mode = AccessMode(mode)
    if mode is AccessMode.DEV:
        if name not in ("adult", "cifar10") or key not in DEV_KEYS:
            raise BlindPoolAccessError((name, key))
    else:
        if allow is not True or not isinstance(reason, str) or not reason.strip():
            raise BlindPoolAccessError(
                "Explicit authorization and audit reason required"
            )
        record = dict(
            utc=datetime.now(timezone.utc).isoformat(),
            dataset=name,
            key=key,
            audit_reason=reason,
            stack=traceback.format_stack(limit=6),
        )
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            os.fsync(stream.fileno())


class GuardedDataset:
    def __init__(
        self,
        name,
        mode="dev",
        *,
        allow_blind=False,
        audit_reason="",
        audit_log_path=DEFAULT_LOG,
    ):
        self._name = name
        self._mode = AccessMode(mode)
        self._auth = allow_blind, audit_reason, audit_log_path
        _authorize(
            self._mode,
            name,
            "dev_pool_idx" if self._mode is AccessMode.DEV else "open",
            *self._auth,
        )
        self.__dataset = Dataset(name)

    @property
    def schema(self):
        return copy.deepcopy(self.__dataset.schema)

    def indices(self, key):
        _authorize(self._mode, self._name, key, *self._auth)
        return self.__dataset.indices(key)

    def pool(self, key):
        rows = self.indices(key)
        return self.__dataset.X[rows], self.__dataset.y[rows]


def guarded_market(
    y,
    seed,
    kind,
    mode="dev",
    *,
    allow_custom_dev_seed=False,
    allow_blind=False,
    audit_reason="",
    audit_log_path=DEFAULT_LOG,
    dataset=None,
    **kwargs,
):
    mode = AccessMode(mode)
    synthetic = dataset in (None, "synthetic")
    if not synthetic or mode is AccessMode.BLIND_EVAL:
        _authorize(
            mode,
            dataset or "synthetic",
            "dev_train_idx" if mode == "dev" else f"market:{seed}",
            allow_blind,
            audit_reason,
            audit_log_path,
        )
    if mode == "dev" and (
        202701 <= seed <= 202712
        or (
            seed not in range(202601, 202604)
            and not (synthetic and allow_custom_dev_seed)
        )
    ):
        raise BlindPoolAccessError(seed)
    return market(y, seed, kind, **kwargs)
