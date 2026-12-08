"""Observed process peaks, not an enforced memory sandbox or total-system measurement."""
import ctypes as c
import sys


def process_peaks():
    if sys.platform != 'win32':
        return {'memory_measurement': 'NOT RUN: Windows process counters unavailable'}
    from ctypes import wintypes as w
    class Counters(c.Structure):
        _fields_ = [('cb', w.DWORD), ('PageFaultCount', w.DWORD)] + [(name, c.c_size_t) for name in (
            'PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage',
            'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
    kernel = c.WinDLL('kernel32', use_last_error=True)
    psapi = c.WinDLL('psapi', use_last_error=True)
    kernel.GetCurrentProcess.restype = w.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [w.HANDLE, c.POINTER(Counters), w.DWORD]
    psapi.GetProcessMemoryInfo.restype = w.BOOL
    counters = Counters()
    counters.cb = c.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), c.byref(counters), counters.cb):
        raise c.WinError(c.get_last_error())
    return {'peak_working_set_mib': round(counters.PeakWorkingSetSize / 1024**2, 2),
            'peak_pagefile_usage_mib': round(counters.PeakPagefileUsage / 1024**2, 2),
            'memory_measurement': 'Windows GetProcessMemoryInfo lifetime worker peak, not total system RAM/VRAM'}
