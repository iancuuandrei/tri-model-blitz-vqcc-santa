# SPDX-License-Identifier: Apache-2.0
"""Record the actual peak working set of each native verification process."""
import ctypes,sys,time,json,runpy,os
from pathlib import Path
from ctypes import wintypes as W
def peak():
    if os.name!='nt':
        import resource
        return 1024*resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    class Stats(ctypes.Structure):
        _fields_=[('size',W.DWORD),('faults',W.DWORD)]+[(s,ctypes.c_size_t) for s in
            ('peak','resident','pp','p','pn','n','swap','maxswap')]
    kernel=ctypes.WinDLL('kernel32')
    kernel.GetCurrentProcess.restype=W.HANDLE
    fn=ctypes.WinDLL('psapi').GetProcessMemoryInfo
    fn.argtypes=[W.HANDLE,ctypes.POINTER(Stats),W.DWORD]
    pm=Stats()
    pm.size=ctypes.sizeof(pm)
    assert fn(kernel.GetCurrentProcess(),ctypes.byref(pm),pm.size)
    return int(pm.peak)
if __name__=='__main__':
    dest=Path(sys.argv[1])
    sys.argv=sys.argv[2:]
    record=dict(args=list(sys.argv),python=sys.executable)
    begin=time.monotonic()
    runpy.run_path(sys.argv[0],run_name='__main__')
    record.update(seconds=time.monotonic()-begin,peak_working_set_bytes=peak())
    assert record['peak_working_set_bytes']<=(2<<30)
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(record,indent=2)+'\n')
    print(record,flush=True)
