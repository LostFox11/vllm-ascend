# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serialize CATLASS cache misses across workers sharing a filesystem."""

import fcntl
import os
import tempfile
from pathlib import Path


def _compile_lock_path() -> Path:
    # CATLASS resolves its cache as CATLASS_DSL_CACHE_DIR, then
    # XDG_CACHE_HOME/catlass, then ~/.cache/catlass.
    cache_dir = os.environ.get("CATLASS_DSL_CACHE_DIR")
    if cache_dir:
        lock_dir = Path(cache_dir).expanduser().resolve()
    elif xdg_cache := os.environ.get("XDG_CACHE_HOME"):
        lock_dir = (Path(xdg_cache) / "catlass").expanduser().resolve()
    else:
        lock_dir = (Path.home() / ".cache" / "catlass").resolve()
    try:
        lock_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        lock_dir = Path(tempfile.gettempdir())
    return lock_dir / f"vllm-ascend-catlass-{os.getuid()}.lock"


def compile_kernel(compiler, *args, **kwargs):
    # CATLASS 2.3.0 compiles through shared, subsequently removed LLVM files.
    # Keep the lock beside those shared files so workers with different TMPDIR
    # settings still serialize cache-miss builds.
    # Lock only cache misses; graph replay and cached executors never enter here.
    # Per-user locking also protects bitcode templates shared by different kernels.
    lock_path = _compile_lock_path()
    with lock_path.open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            return compiler(*args, **kwargs)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
