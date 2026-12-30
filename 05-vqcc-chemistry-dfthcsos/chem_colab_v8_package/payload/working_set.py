# SPDX-License-Identifier: Apache-2.0
import os,sys,warnings,ctypes
MIB=1024**2
def limit_rss(*_):
    return int(os.getenv("COLAB_MAX_RSS_MIB","32000"))*MIB
def peak_rss():
    if os.name=='nt':
        class Counters(ctypes.Structure):
            _fields_=[('size',ctypes.c_ulong),('faults',ctypes.c_ulong),('peak',ctypes.c_size_t),('other',ctypes.c_size_t*7)]
        c=Counters()
        c.size=ctypes.sizeof(c)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(c),c.size):
            raise ctypes.WinError()
        peak=c.peak
    else:
        import resource
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    if peak>limit_rss():
        warnings.warn("CPU RSS exceeded COLAB_MAX_RSS_MIB",RuntimeWarning)
    return peak
