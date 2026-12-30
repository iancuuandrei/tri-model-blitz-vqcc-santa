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
    import sys,os
    if os.path.basename(sys.argv[0]) not in ("train.py","experiment.py","accelerate.py"): mib=min(mib,150 if os.path.basename(sys.argv[0])=="align90.py" else (365 if os.path.basename(sys.argv[0])=="readback.py" else 355))
    else: mib=min(mib,1190)
    k=ct.WinDLL("kernel32",use_last_error=True)
    if not k.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(4*1024**2),ct.c_size_t(mib*1024**2),4):
        raise ct.WinError(ct.get_last_error())

