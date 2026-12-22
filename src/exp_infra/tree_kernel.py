"""Optional native CPU evaluator of the same arrays used by the tensor backend."""

import ctypes
from functools import lru_cache
from pathlib import Path
import os
import platform
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from .cache import CACHE, digest, file_lock


@lru_cache(maxsize=1)
def cpu_kernel():
    source = Path(__file__).with_suffix(".c")
    cc = shutil.which("cc")
    if cc is None:
        return None
    path = CACHE / (
        "trees-"
        + digest(source.read_text(), platform.machine(), os.uname().sysname)
        + ".so"
    )
    with file_lock(path):
        if not path.exists():
            with TemporaryDirectory(dir=path.parent) as tmp:
                output = Path(tmp) / "trees.so"
                result = subprocess.run(
                    [cc, "-O3", "-fPIC", "-shared", str(source), "-o", str(output)],
                    env={**os.environ, "TMPDIR": tmp},
                    capture_output=True,
                )
                if result.returncode:
                    return None
                os.replace(output, path)
    fn = ctypes.CDLL(str(path)).evaluate_trees
    contiguous = lambda dtype: np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")
    fn.argtypes = [
        contiguous("float32"),
        *[contiguous("int64")] * 3,
        *[contiguous("float64")] * 3,
        *[ctypes.c_size_t] * 6,
        ctypes.c_double,
    ]
    fn.restype = None
    return fn
