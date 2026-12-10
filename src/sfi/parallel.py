"""Bounded process pools: at most `MAX_WORKERS` workers, refuse to start when free RAM is low, recycle workers.

Each worker holds the six partition pipelines (about 0.9 GB). Running many workers at once once exhausted a 16 GB
laptop, so every experiment goes through `run_pool`, and experiments run one at a time (scripts/reproduce.py).
"""
from __future__ import annotations

import ctypes
import logging
import os
import sys
from multiprocessing import Pool
from typing import Callable, Iterable, Iterator, List, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")
MAX_WORKERS = int(os.environ.get("SFI_MAX_WORKERS", "6"))
GB_PER_WORKER = 0.9
RESERVE_GB = 3.0


def free_gb() -> float:
    """Free physical memory in GB (Windows API, /proc/meminfo on Linux, or os.sysconf as a fallback)."""
    if sys.platform == "win32":
        class MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MemStatus()
        m.dwLength = ctypes.sizeof(MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 2 ** 30
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable"):
                    return int(line.split()[1]) / 2 ** 20
    except OSError:
        pass
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30


def safe_workers(requested: int) -> int:
    """Cap the request at MAX_WORKERS and at what free RAM allows; exit instead of risking memory exhaustion."""
    fg = free_gb()
    allowed = min(MAX_WORKERS, int((fg - RESERVE_GB) / GB_PER_WORKER))
    if allowed < 1:
        sys.exit(f"refusing to start: free RAM {fg:.1f} GB is below the {RESERVE_GB + GB_PER_WORKER:.1f} GB minimum")
    w = min(requested, allowed)
    logger.info("free RAM %.1f GB, workers %d (cap %d)", fg, w, allowed)
    return w


def run_pool(fn: Callable[[T], object], tasks: Iterable[T], workers: int, chunksize: int = 1,
             maxtasksperchild: int = 40) -> Iterator:
    """Yield results of fn over tasks (unordered); workers = 1 runs in-process, which is handy for debugging."""
    tasks: List[T] = list(tasks)
    w = safe_workers(workers)
    if w == 1:
        for t in tasks:
            yield fn(t)
        return
    with Pool(w, maxtasksperchild=maxtasksperchild) as pool:
        yield from pool.imap_unordered(fn, tasks, chunksize=chunksize)
