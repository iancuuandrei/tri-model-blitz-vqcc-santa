# SPDX-License-Identifier: Apache-2.0
"""Measure a Python script on exit, constrain the workload to one compute thread."""
import guard
from pathlib import Path
import sys,os,ctypes,runpy,time
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
sys.dont_write_bytecode=True
def peak_bytes():
    if os.name=='nt':
        from ctypes import wintypes as w
        class Memory(ctypes.Structure):
            _fields_=[('size',w.DWORD),('faults',w.DWORD),('peak',ctypes.c_size_t),('other',ctypes.c_size_t*7)]
        c=Memory()
        assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(c),ctypes.sizeof(c))
        return c.peak
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
if __name__=='__main__':
    start=time.perf_counter();sys.argv.pop(0)
    path=Path(sys.argv[0]).resolve()
    sys.path.insert(0,str(path.parent))
    runpy.run_path(str(path),run_name='__main__')
    p=peak_bytes()
    print('peak_bytes',p,'seconds',round(time.perf_counter()-start,3),flush=True)
    assert p<=500000000
