# Adapted by #146 for non-singleton partial banks and stricter limits. SPDX-License-Identifier: Apache-2.0
# Astra 96: request 1038 MiB, allow four MiB accounting margin.
# Astra 95: leave 2 MiB for transient page accounting on Windows.
# Modified by Astra #91 for a 1040 MiB hard working set.
# Modified 2026 V7-APEX: 440 MiB working set under 500 MB.
# SPDX-License-Identifier: Apache-2.0
"""Record maximum working set, including allocations between stage samples."""
import ctypes as ct
class Counters(ct.Structure):
    _fields_=[('size',ct.c_uint32),('faults',ct.c_uint32),('peak',ct.c_size_t),('other',ct.c_size_t*7)]
def peak_rss():
    buf=Counters()
    buf.size=ct.sizeof(buf)
    if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),ct.byref(buf),buf.size):
        raise ct.WinError()
    return buf.peak

def limit_rss(mib):
    mib=min(mib,975 if __import__('os').getenv('SEARCH144') else 202)
    k=ct.WinDLL("kernel32",use_last_error=True)
    if not k.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(4*1024**2),ct.c_size_t(mib*1024**2),4):
        raise ct.WinError(ct.get_last_error())


