# SPDX-License-Identifier: Apache-2.0
"""Per-process Windows commitment guard. Never modifies any other process."""
import ctypes as C
from ctypes import wintypes as W


def limit_this_process(cap=380_000_000):
    class Basic(C.Structure):
        _fields_ = [
            ("process_time", C.c_int64),
            ("job_time", C.c_int64),
            ("flags", W.DWORD),
            ("min_working_set", C.c_size_t),
            ("max_working_set", C.c_size_t),
            ("max_processes", W.DWORD),
            ("affinity", C.c_size_t),
            ("priority", W.DWORD),
            ("schedule", W.DWORD),
        ]

    class Extended(C.Structure):
        _fields_ = [
            ("basic", Basic),
            ("io", C.c_uint64 * 6),
            ("process_memory", C.c_size_t),
            ("job_memory", C.c_size_t),
            ("peak_process", C.c_size_t),
            ("peak_job", C.c_size_t),
        ]

    k = C.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.argtypes = [C.c_void_p, W.LPCWSTR]
    k.CreateJobObjectW.restype = W.HANDLE
    k.SetInformationJobObject.argtypes = [W.HANDLE, C.c_int, C.c_void_p, W.DWORD]
    k.AssignProcessToJobObject.argtypes = [W.HANDLE, W.HANDLE]
    k.GetCurrentProcess.restype = W.HANDLE
    job = k.CreateJobObjectW(None, None)
    if not job:
        raise C.WinError(C.get_last_error())
    limits = Extended()
    limits.basic.flags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    limits.process_memory = cap
    if not k.SetInformationJobObject(job, 9, C.byref(limits), C.sizeof(limits)):
        raise C.WinError(C.get_last_error())
    if not k.AssignProcessToJobObject(job, k.GetCurrentProcess()):
        raise C.WinError(C.get_last_error())
    return job  # Keep the handle open until process exit.
