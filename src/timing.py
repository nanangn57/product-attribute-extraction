"""Timing / memory harness (plan step 2.2): warm-up excluded, p50/p95 latency, throughput,
peak RSS (psutil sampler) and optional MPS memory, plus the 1M-product extrapolation.

Row format matches results/metrics/efficiency.csv (EFFICIENCY_COLUMNS).
"""
from __future__ import annotations

import statistics
import threading
import time
from contextlib import contextmanager
from typing import Callable, Iterable

import psutil

EFFICIENCY_COLUMNS = [
    "method", "variant", "n_products", "warmup", "batch_size",
    "latency_p50_ms", "latency_p95_ms", "latency_mean_ms", "throughput_per_s",
    "peak_rss_mb", "mps_allocated_mb", "hours_per_1M", "energy_kwh_per_1M", "cost_usd_per_1M",
]
ASSUMED_POWER_W = 25.0  # assumption unless measured (plan 4.2)
USD_PER_KWH = 0.15
HARDWARE_USD = 599.0
HARDWARE_YEARS = 3.0


@contextmanager
def wall_time():
    """`with wall_time() as t: ...` then `t.seconds`."""
    class _T:
        seconds = 0.0

    t = _T()
    t0 = time.perf_counter()
    try:
        yield t
    finally:
        t.seconds = time.perf_counter() - t0


class PeakRSS:
    """Samples process RSS in a thread; `.peak_mb` is the max seen (includes the start value)."""

    def __init__(self, interval_s: float = 0.02):
        self.interval_s = interval_s
        self._proc = psutil.Process()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_mb = 0.0

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak_mb = max(self.peak_mb, self._proc.memory_info().rss / 1e6)
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "PeakRSS":
        self.peak_mb = self._proc.memory_info().rss / 1e6
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self.peak_mb = max(self.peak_mb, self._proc.memory_info().rss / 1e6)


def mps_allocated_mb() -> float | None:
    try:
        import torch

        if torch.backends.mps.is_available():
            return torch.mps.driver_allocated_memory() / 1e6
    except Exception:  # noqa: BLE001
        pass
    return None


def percentile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return float("nan")
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def extrapolate_1m(throughput_per_s: float, power_w: float = ASSUMED_POWER_W) -> dict:
    """Hours / energy / cost per 1M products at the measured throughput (assumptions in constants above)."""
    hours = 1e6 / throughput_per_s / 3600 if throughput_per_s > 0 else float("inf")
    kwh = power_w * hours / 1000
    hw = HARDWARE_USD / (HARDWARE_YEARS * 365 * 24) * hours
    return {"hours_per_1M": hours, "energy_kwh_per_1M": kwh, "cost_usd_per_1M": kwh * USD_PER_KWH + hw}


def benchmark(
    fn: Callable,
    items: Iterable,
    method: str = "",
    variant: str = "",
    warmup: int = 10,
    batch_size: int = 1,
) -> tuple[dict, list]:
    """Run `fn(item)` per item (batch_size 1) or `fn(list_of_items)` (batch_size > 1).

    The first `warmup` items are run but excluded from the stats. Returns (row, outputs of timed items).
    For batch_size > 1, latency is per batch and throughput counts products.
    """
    items = list(items)
    chunks = [items[i : i + batch_size] for i in range(0, len(items), batch_size)] if batch_size > 1 else [[x] for x in items]
    n_warm_chunks = -(-warmup // batch_size) if warmup else 0
    lat_ms: list[float] = []
    outputs: list = []
    n_timed = 0
    with PeakRSS() as mem:
        for i, ch in enumerate(chunks):
            t0 = time.perf_counter()
            out = fn(ch if batch_size > 1 else ch[0])
            dt = time.perf_counter() - t0
            if i < n_warm_chunks:
                continue
            lat_ms.append(dt * 1000)
            n_timed += len(ch)
            outputs.append(out)
    total_s = sum(lat_ms) / 1000
    thr = n_timed / total_s if total_s > 0 else float("inf")
    row = {
        "method": method, "variant": variant, "n_products": n_timed, "warmup": warmup, "batch_size": batch_size,
        "latency_p50_ms": percentile(lat_ms, 0.5), "latency_p95_ms": percentile(lat_ms, 0.95),
        "latency_mean_ms": statistics.fmean(lat_ms) if lat_ms else float("nan"),
        "throughput_per_s": thr, "peak_rss_mb": mem.peak_mb, "mps_allocated_mb": mps_allocated_mb(),
        **extrapolate_1m(thr),
    }
    return row, outputs
