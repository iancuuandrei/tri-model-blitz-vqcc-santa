# SPDX-License-Identifier: Apache-2.0
"""Cross-platform peak RSS tracking and optional Windows working-set cap."""
import ctypes as ct
import os
import sys

if sys.platform == "win32":
    class Counters(ct.Structure):
        _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32), ("peak", ct.c_size_t), ("other", ct.c_size_t * 7)]

    def peak_rss():
        buf = Counters()
        buf.size = ct.sizeof(buf)
        if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(buf), buf.size):
            raise ct.WinError()
        return buf.peak

    def limit_rss(mib):
        if os.path.basename(sys.argv[0]) not in ("train.py", "experiment.py", "accelerate.py"):
            mib = min(mib, 330)
        k = ct.WinDLL("kernel32", use_last_error=True)
        if not k.SetProcessWorkingSetSizeEx(ct.c_void_p(-1), ct.c_size_t(4 * 1024**2), ct.c_size_t(mib * 1024**2), 4):
            raise ct.WinError(ct.get_last_error())
else:
    import resource

    def peak_rss():
        # Linux ru_maxrss is in KiB; macOS is in bytes.
        val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(val * 1024 if sys.platform.startswith("linux") else val)

    def limit_rss(mib):
        return None
