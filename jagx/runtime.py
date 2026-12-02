"""Thread control for constrained containers.

PyTorch defaults to one thread per *host* core. Inside a container with a small
CPU quota that oversubscribes badly and can deadlock in the OpenMP/ATen thread
pool (observed: 71 threads, futex wait, 0% CPU). Every entry point imports this
module first so the thread count is set before torch is used.

Override with JAGX_THREADS=<n>.
"""

from __future__ import annotations

import os


def configure_threads(default: int = 1) -> int:
    n = int(os.environ.get("JAGX_THREADS", default))
    n = max(1, n)
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = str(n)
    try:
        import torch

        torch.set_num_threads(n)
        torch.set_num_interop_threads(1)
    except (ImportError, RuntimeError):
        pass
    return n
