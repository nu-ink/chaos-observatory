"""Standard-library resource metrics with explicit platform provenance."""

import ctypes
import os
import platform
import shutil
import time
from ctypes import wintypes
from pathlib import Path


def process_resources():
    if os.name != "nt":
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        return {
            "user_cpu_seconds": usage.ru_utime,
            "system_cpu_seconds": usage.ru_stime,
            "peak_rss_kib": (
                usage.ru_maxrss / 1024
                if platform.system() == "Darwin"
                else usage.ru_maxrss
            ),
            "swap_count": usage.ru_nswap,
            "resource_method": "getrusage(RUSAGE_SELF)",
            "swap_note": "ru_nswap may be unsupported by the kernel; zero is not proof of no swap I/O",
        }

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t)
            for name in (
                "peak",
                "working",
                "ppq",
                "pq",
                "pnpq",
                "npq",
                "page",
                "peak_page",
            )
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    handle = kernel.GetCurrentProcess()
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(Counters),
        wintypes.DWORD,
    ]
    memory_ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
    times = [wintypes.FILETIME() for _ in range(4)]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [
        ctypes.POINTER(wintypes.FILETIME)
    ] * 4
    cpu_ok = kernel.GetProcessTimes(handle, *(ctypes.byref(value) for value in times))

    def seconds(value):
        return ((value.dwHighDateTime << 32) + value.dwLowDateTime) / 10_000_000

    return {
        "user_cpu_seconds": seconds(times[3]) if cpu_ok else None,
        "system_cpu_seconds": seconds(times[2]) if cpu_ok else None,
        "peak_rss_kib": counters.peak / 1024 if memory_ok else None,
        "swap_count": None,
        "swap_note": "not available through these Windows APIs",
        "resource_method": "Windows GetProcessTimes / PeakWorkingSetSize",
    }


def environment_metadata(directory: Path):
    memory = None
    if os.name == "nt":

        class Memory(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
                (name, ctypes.c_ulonglong)
                for name in (
                    "physical",
                    "available",
                    "page",
                    "available_page",
                    "virtual",
                    "available_virtual",
                    "extended",
                )
            ]

        status = Memory()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            memory = status.physical
    elif hasattr(os, "sysconf"):
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return {
        "python": platform.python_version(),
        "os": platform.system(),
        "os_release": platform.release(),
        "architecture": platform.machine(),
        "logical_processors": os.cpu_count(),
        "memory_capacity_bytes": memory,
        "disk_available_bytes": shutil.disk_usage(directory).free,
        "scheduling_clock_resolution_seconds": time.get_clock_info(
            "perf_counter"
        ).resolution,
    }
