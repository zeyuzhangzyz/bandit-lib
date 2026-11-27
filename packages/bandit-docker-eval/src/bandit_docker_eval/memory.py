"""Low-overhead process RSS sampling for benchmark efficiency reports."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

_MIB = 1024.0 * 1024.0


def _windows_rss() -> Optional[int]:
    try:
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        get_memory_info = psapi.GetProcessMemoryInfo
        get_memory_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        get_memory_info.restype = wintypes.BOOL
        process = kernel32.GetCurrentProcess()
        ok = get_memory_info(
            process,
            ctypes.byref(counters),
            counters.cb,
        )
        return int(counters.WorkingSetSize) if ok else None
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def current_rss_bytes() -> Tuple[Optional[int], str]:
    """Return current resident memory and the measurement backend."""
    if sys.platform.startswith("linux"):
        try:
            resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
            return resident_pages * int(os.sysconf("SC_PAGE_SIZE")), "proc_statm"
        except (IndexError, OSError, TypeError, ValueError):
            pass
    if sys.platform == "win32":
        value = _windows_rss()
        if value is not None:
            return value, "windows_working_set"
    try:
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if sys.platform == "darwin":
            return peak, "resource_peak_fallback"
        return peak * 1024, "resource_peak_fallback"
    except (ImportError, OSError, TypeError, ValueError):
        return None, "unavailable"


def _cgroup_peak_bytes() -> Optional[int]:
    for path in (
        Path("/sys/fs/cgroup/memory.peak"),
        Path("/sys/fs/cgroup/memory/memory.max_usage_in_bytes"),
    ):
        try:
            raw = path.read_text(encoding="utf-8").strip()
            if raw and raw != "max":
                return int(raw)
        except (OSError, TypeError, ValueError):
            continue
    return None


class ProcessMemorySampler:
    """Sample this process's RSS while one agent is constructed and evaluated."""

    def __init__(self, interval_seconds: float = 0.01):
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        self.interval_seconds = float(interval_seconds)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._baseline: Optional[int] = None
        self._peak: Optional[int] = None
        self._backend = "unavailable"
        self._samples = 0

    def start(self) -> "ProcessMemorySampler":
        if self._thread is not None:
            raise RuntimeError("memory sampler is already running")
        self._baseline, self._backend = current_rss_bytes()
        self._peak = self._baseline
        self._samples = int(self._baseline is not None)
        if self._baseline is not None:
            self._thread = threading.Thread(
                target=self._sample_loop,
                name="bandit-rss-sampler",
                daemon=True,
            )
            self._thread.start()
        return self

    def _sample_once(self) -> None:
        value, backend = current_rss_bytes()
        if value is None:
            return
        self._backend = backend
        self._samples += 1
        self._peak = value if self._peak is None else max(self._peak, value)

    def _sample_loop(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample_once()

    def stop(self) -> Dict[str, Any]:
        self._sample_once()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(0.1, 4 * self.interval_seconds))
            self._thread = None
        cgroup_peak = _cgroup_peak_bytes()
        supported = self._baseline is not None and self._peak is not None
        return {
            "supported": supported,
            "measurement": self._backend,
            "sample_interval_seconds": self.interval_seconds,
            "samples": self._samples,
            "baseline_rss_mib": None if self._baseline is None else self._baseline / _MIB,
            "peak_rss_mib": None if self._peak is None else self._peak / _MIB,
            "peak_rss_delta_mib": (
                None if not supported else max(0, self._peak - self._baseline) / _MIB
            ),
            "cgroup_peak_mib": None if cgroup_peak is None else cgroup_peak / _MIB,
        }


__all__ = ["ProcessMemorySampler", "current_rss_bytes"]
