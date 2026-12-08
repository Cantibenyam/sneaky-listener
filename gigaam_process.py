"""Own a Windows Job for GigaAM's venv redirector and its real Python child.
A lifecycle boundary, NOT a security sandbox. No unrelated process enumeration/kill.
"""
import ctypes
from ctypes import wintypes as W
import subprocess
import time


class _Accounting(ctypes.Structure):
    _fields_ = [('user', ctypes.c_int64), ('kernel', ctypes.c_int64),
                ('period_user', ctypes.c_int64), ('period_kernel', ctypes.c_int64),
                ('faults', W.DWORD), ('total', W.DWORD), ('active', W.DWORD), ('terminated', W.DWORD)]


class _BasicLimits(ctypes.Structure):
    _fields_ = [('process_time', ctypes.c_int64), ('job_time', ctypes.c_int64), ('flags', W.DWORD),
                ('min_working_set', ctypes.c_size_t), ('max_working_set', ctypes.c_size_t),
                ('active_limit', W.DWORD), ('affinity', ctypes.c_size_t), ('priority', W.DWORD), ('scheduling', W.DWORD)]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [('basic', _BasicLimits), ('io', ctypes.c_uint64 * 6),
                ('process_memory', ctypes.c_size_t), ('job_memory', ctypes.c_size_t),
                ('peak_process_memory', ctypes.c_size_t), ('peak_job_memory', ctypes.c_size_t)]


class OwnedJob:
    def __init__(self):
        self.api = ctypes.WinDLL('kernel32', use_last_error=True)
        self.api.CreateJobObjectW.argtypes = [ctypes.c_void_p, W.LPCWSTR]
        self.api.CreateJobObjectW.restype = W.HANDLE
        self.api.AssignProcessToJobObject.argtypes = [W.HANDLE, W.HANDLE]
        self.api.AssignProcessToJobObject.restype = W.BOOL
        self.api.QueryInformationJobObject.argtypes = [W.HANDLE, ctypes.c_int, ctypes.c_void_p, W.DWORD, ctypes.c_void_p]
        self.api.QueryInformationJobObject.restype = W.BOOL
        self.api.TerminateJobObject.argtypes = [W.HANDLE, W.UINT]
        self.api.TerminateJobObject.restype = W.BOOL
        self.api.SetInformationJobObject.argtypes = [W.HANDLE, ctypes.c_int, ctypes.c_void_p, W.DWORD]
        self.api.SetInformationJobObject.restype = W.BOOL
        self.api.CloseHandle.argtypes = [W.HANDLE]
        self.api.CloseHandle.restype = W.BOOL
        self.handle = self.api.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = _ExtendedLimits()
        limits.basic.flags = 0x00002000 | 0x00000008  # KILL_ON_JOB_CLOSE | ACTIVE_PROCESS
        limits.basic.active_limit = 2  # venv redirector + native Python; no model subprocesses
        if not self.api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            error = ctypes.get_last_error()
            self.api.CloseHandle(self.handle)
            raise ctypes.WinError(error)
        self.closed = False

    def active(self):
        value = _Accounting()
        if not self.api.QueryInformationJobObject(self.handle, 1, ctypes.byref(value), ctypes.sizeof(value), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return value.active

    def close(self, process):
        if self.closed:
            return
        # Terminate only our Job, including venv redirector descendants. Do not rely on root exit.
        if self.active() and not self.api.TerminateJobObject(self.handle, 130):
            raise ctypes.WinError(ctypes.get_last_error())
        until = time.monotonic() + 15
        while self.active():
            if time.monotonic() >= until:
                raise RuntimeError('GigaAM Job descendants still active; cleanup NOT confirmed')
            time.sleep(0.02)
        process.wait(timeout=15)
        if not self.api.CloseHandle(self.handle):
            raise ctypes.WinError(ctypes.get_last_error())
        self.closed = True


def spawn(argv, **kwargs):
    owner = OwnedJob()
    process = None
    try:
        # Assign while suspended: the redirector cannot create an unowned child before assignment.
        kwargs['creationflags'] = kwargs.get('creationflags', 0) | 0x00000004
        process = subprocess.Popen(argv, **kwargs)
        if not owner.api.AssignProcessToJobObject(owner.handle, int(process._handle)):
            raise ctypes.WinError(ctypes.get_last_error())
        ntdll = ctypes.WinDLL('ntdll')
        ntdll.NtResumeProcess.argtypes = [W.HANDLE]
        ntdll.NtResumeProcess.restype = W.LONG
        status = ntdll.NtResumeProcess(int(process._handle))
        if status != 0:
            raise RuntimeError(f'GigaAM suspended-process resume failed: NTSTATUS {status}')
        return process, owner
    except BaseException:
        if process is not None:
            if process.poll() is None:
                process.kill()
            owner.close(process)
        elif owner.handle:
            owner.api.CloseHandle(owner.handle)
        raise
