"""Only the disposable probe process may initialize CUDA during discovery."""

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from threadpoolctl import threadpool_limits

_MARK = "__EXP_INFRA_HW_JSON__:"
_SCRIPT = """
import torch, json
devices = []
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        d = f'cuda:{i}'
        x = torch.ones((16, 16), device=d)
        assert (x @ x).sum().item() == 4096
        p = torch.cuda.get_device_properties(i)
        devices.append([d, p.name, p.total_memory // 2**20])
print('__EXP_INFRA_HW_JSON__:' + json.dumps(devices), flush=True)
"""
_cached = None


@dataclass(frozen=True)
class HardwareProfile:
    gpu_available: bool
    gpu_devices: list
    gpu_details: list
    gpu_error: str
    physical_cores: int
    logical_cores: int
    numa_nodes: int
    available_memory_bytes: int
    shm_free_bytes: int


def configure_single_thread_blas():
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    return threadpool_limits(1)


def probe_hardware(force_refresh=False, timeout=8.0):
    global _cached
    if _cached is not None and not force_refresh:
        return _cached
    details, error = [], ""
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-c", _SCRIPT],
            capture_output=True,
            timeout=timeout,
            text=True,
            errors="replace",
        )
        lines = [
            s[len(_MARK) :] for s in result.stdout.splitlines() if s.startswith(_MARK)
        ]
        if result.returncode or not lines:
            raise ValueError(
                f"exit={result.returncode}, missing successful probe: {result.stderr[-800:]}"
            )
        details = json.loads(lines[-1])
        if not details:
            error = "No available CUDA device. " + result.stderr[-800:]
    except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
        error = f"{exc} {getattr(exc, 'stderr', '') or ''}"[-1200:]
    cpus = os.sched_getaffinity(0)
    syscpu = Path("/sys/devices/system/cpu")
    cores = {
        tuple(
            (syscpu / f"cpu{i}/topology" / key).read_text().strip()
            for key in ("physical_package_id", "core_id")
        )
        for i in cpus
    }
    memory = next(
        s
        for s in Path("/proc/meminfo").read_text().splitlines()
        if s.startswith("MemAvailable:")
    )
    available = int(memory.split()[1]) * 1024
    cgroup = Path("/sys/fs/cgroup")
    if (cgroup / "memory.max").is_file():
        limit = (cgroup / "memory.max").read_text().strip()
        if limit.isdigit():
            available = min(
                available,
                max(0, int(limit) - int((cgroup / "memory.current").read_text())),
            )
    _cached = HardwareProfile(
        bool(details),
        [d[0] for d in details],
        [dict(device=d, model=model, memory_mb=mb) for d, model, mb in details],
        error,
        len(cores),
        len(cpus),
        len(list(Path("/sys/devices/system/node").glob("node[0-9]*"))),
        available,
        shutil.disk_usage("/dev/shm").free,
    )
    return _cached


@dataclass(frozen=True)
class ExecutionPlan:
    devices: list
    cpu_workers: int


def resolve_execution_plan(device="auto", cpu_workers=None):
    hw = probe_hardware()
    if device in ("auto", "multi-gpu"):
        devices = hw.gpu_devices or ["cpu"]
    else:
        devices = [device] if isinstance(device, str) else list(device)
        if not hw.gpu_available:
            devices = ["cpu" for _ in devices]
        if any(d != "cpu" and d not in hw.gpu_devices for d in devices):
            raise ValueError(devices)
    workers = hw.physical_cores if cpu_workers is None else cpu_workers
    if not devices or workers < 1:
        raise ValueError("Empty execution plan")
    return ExecutionPlan(devices, workers)
