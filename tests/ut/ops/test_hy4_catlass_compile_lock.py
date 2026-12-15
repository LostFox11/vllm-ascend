# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys

from vllm_ascend.ops.catlass.hy_v4_flash import sparse_catlass_compile


def test_compile_lock_follows_shared_catlass_cache_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("CATLASS_DSL_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "worker-tmp"))
    expected = (tmp_path / "cache").resolve() / f"vllm-ascend-catlass-{os.getuid()}.lock"
    assert sparse_catlass_compile._compile_lock_path() == expected


def test_compile_lock_serializes_workers_with_different_tmpdirs(tmp_path):
    shared_cache = tmp_path / "catlass-cache"
    events = tmp_path / "events.txt"
    barrier = tmp_path / "barrier"
    barrier.mkdir()
    script = """
import importlib.util
import os
import time
from pathlib import Path

spec = importlib.util.spec_from_file_location("catlass_compile", os.environ["LOCK_MODULE"])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

barrier = Path(os.environ["LOCK_BARRIER"])
barrier.joinpath("ready-" + os.environ["LOCK_LABEL"]).touch()
deadline = time.monotonic() + 30
while not (barrier / "ready-a").exists() or not (barrier / "ready-b").exists():
    if time.monotonic() > deadline:
        raise SystemExit("barrier timeout")
    time.sleep(0.01)

def compiler():
    with Path(os.environ["LOCK_EVENTS"]).open("a") as handle:
        handle.write(os.environ["LOCK_LABEL"] + " start " + str(time.time_ns()) + "\\n")
    time.sleep(0.2)
    with Path(os.environ["LOCK_EVENTS"]).open("a") as handle:
        handle.write(os.environ["LOCK_LABEL"] + " end " + str(time.time_ns()) + "\\n")

module.compile_kernel(compiler)
"""
    base_env = os.environ.copy()
    base_env["LOCK_MODULE"] = sparse_catlass_compile.__file__
    base_env["LOCK_EVENTS"] = str(events)
    base_env["LOCK_BARRIER"] = str(barrier)
    base_env["CATLASS_DSL_CACHE_DIR"] = str(shared_cache)
    children = []
    for label in ("a", "b"):
        env = base_env.copy()
        env["LOCK_LABEL"] = label
        env["TMPDIR"] = str(tmp_path / f"worker-tmp-{label}")
        children.append(subprocess.Popen([sys.executable, "-c", script], env=env))
    for child in children:
        assert child.wait(timeout=30) == 0

    intervals = {}
    for line in events.read_text().splitlines():
        label, kind, stamp = line.split()
        intervals.setdefault(label, {})[kind] = int(stamp)
    assert set(intervals) == {"a", "b"}
    first, second = (intervals[label] for label in ("a", "b"))
    assert first["end"] <= second["start"] or second["end"] <= first["start"]
