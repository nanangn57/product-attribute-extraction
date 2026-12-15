"""Machine-wide GPU (Metal/MPS) lock so parallel method tracks never share the GPU (plan R13).

Usage:
    from src.gpu_lock import gpu_lock
    with gpu_lock("qwen_base zero-shot") as lk:   # blocks until the GPU is free
        ...                                        # lk.wait_s = seconds spent waiting
Implementation: an exclusive fcntl.flock on results/.gpu.lock (released automatically if the
process dies). The holder writes "pid / tag / since" into the file so waiters can log who holds it.
Wait time is logged via the `gpu_lock` logger (and returned) so timing rows can exclude it.
"""
from __future__ import annotations

import fcntl
import logging
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "results" / ".gpu.lock"
log = logging.getLogger("gpu_lock")


@dataclass
class LockInfo:
    tag: str
    path: Path
    wait_s: float = 0.0
    acquired_at: float = 0.0


@contextmanager
def gpu_lock(tag: str = "", path: str | Path | None = None, timeout_s: float | None = None, poll_s: float = 0.5):
    """Hold the exclusive GPU lock for the duration of the block.

    timeout_s=None waits forever; otherwise raises TimeoutError after `timeout_s` seconds.
    """
    path = Path(path) if path else LOCK_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    info = LockInfo(tag=tag or f"pid{os.getpid()}", path=path)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    t0 = time.perf_counter()
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = os.pread(fd, 512, 0).decode(errors="replace").strip() or "unknown"
            log.info("[gpu_lock] %s waiting for %s (held by: %s)", info.tag, path, holder)
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if timeout_s is not None and time.perf_counter() - t0 >= timeout_s:
                        raise TimeoutError(f"gpu_lock: {info.tag} waited {timeout_s}s for {path} (held by: {holder})")
                    time.sleep(poll_s)
        info.wait_s = time.perf_counter() - t0
        info.acquired_at = time.time()
        os.ftruncate(fd, 0)
        os.pwrite(fd, f"pid={os.getpid()} tag={info.tag} since={time.strftime('%Y-%m-%dT%H:%M:%S')}\n".encode(), 0)
        log.info("[gpu_lock] %s acquired %s after waiting %.2fs", info.tag, path, info.wait_s)
        try:
            yield info
        finally:
            os.ftruncate(fd, 0)
            fcntl.flock(fd, fcntl.LOCK_UN)
            log.info("[gpu_lock] %s released after %.2fs", info.tag, time.time() - info.acquired_at)
    finally:
        os.close(fd)
