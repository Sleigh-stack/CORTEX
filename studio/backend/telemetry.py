"""Real process telemetry for the Studio status bar.

No fabricated numbers: CPU time comes from the interpreter's own counters and
resident memory from the operating system.
"""

from __future__ import annotations

import ctypes
import os
import sys
import time

import cortex


class ProcessTelemetry:
    def __init__(self) -> None:
        self._last_wall = time.perf_counter()
        self._last_cpu = time.process_time()
        self._rss_kb = 0
        self._reader = self._make_rss_reader()

    def _make_rss_reader(self):
        if sys.platform == "win32":
            class ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            query = getattr(kernel32, "K32GetProcessMemoryInfo", None)
            if query is None:
                psapi = ctypes.WinDLL("psapi", use_last_error=True)
                query = psapi.GetProcessMemoryInfo
            query.argtypes = [ctypes.c_void_p, ctypes.POINTER(ProcessMemoryCounters), ctypes.c_ulong]
            query.restype = ctypes.c_int
            process = kernel32.GetCurrentProcess()

            def read() -> int:
                counters = ProcessMemoryCounters()
                counters.cb = ctypes.sizeof(counters)
                if query(process, ctypes.byref(counters), counters.cb):
                    return int(counters.WorkingSetSize // 1024)
                return 0

            return read

        def read_linux() -> int:
            try:
                with open("/proc/self/status", "r", encoding="utf-8") as handle:
                    for line in handle:
                        if line.startswith("VmRSS:"):
                            return int(line.split()[1])
            except OSError:
                return 0
            return 0

        return read_linux

    def sample(self) -> dict:
        now_wall = time.perf_counter()
        now_cpu = time.process_time()
        wall = max(1e-9, now_wall - self._last_wall)
        cpu = now_cpu - self._last_cpu
        cores = max(1, os.cpu_count() or 1)
        cpu_percent = min(100.0 * (cpu / wall) / cores, 100.0)
        self._last_wall = now_wall
        self._last_cpu = now_cpu
        try:
            rss = self._reader()
        except Exception:
            rss = 0
        stats = cortex.memory_stats()
        return {
            "cpu_percent": round(cpu_percent, 1),
            "process_cpu_seconds": round(now_cpu, 2),
            "rss_mb": round(rss / 1024.0, 1),
            "tensor_bytes": stats["allocated_bytes"],
            "peak_tensor_bytes": stats["peak_bytes"],
            "live_buffers": stats["live_buffers"],
            "engine_threads": cortex.num_threads(),
            "hardware_threads": cortex.hardware_threads(),
        }


__all__ = ["ProcessTelemetry"]
