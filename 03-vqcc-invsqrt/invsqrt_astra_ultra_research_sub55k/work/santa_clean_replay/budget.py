# SPDX-License-Identifier: Apache-2.0
"""Standard-library helpers for a read-only source audit. Launch Python with -B."""
import os,sys,hashlib,ctypes
from pathlib import Path
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[v]='1'
PROJECT=Path(os.environ.get('SANTA_ROOT',r'D:\tri-model-blitz\03-santa-2026-elf-calc'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(65536),b''):h.update(chunk)
    return h.hexdigest()
if os.name=='nt':
    from ctypes import wintypes as w
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    setws=k.SetProcessWorkingSetSizeEx;setws.argtypes=[w.HANDLE,ctypes.c_size_t,ctypes.c_size_t,w.DWORD]
    setws.restype=w.BOOL
    assert setws(ctypes.c_void_p(-1),1024**2,424*1024**2,4),ctypes.get_last_error()
    class Memory(ctypes.Structure):
        _fields_=[('size',w.DWORD),('faults',w.DWORD),('peak',ctypes.c_size_t),('other',ctypes.c_size_t*7)]
def check_rss():
    if os.name=='nt':
        m=Memory();assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(m),ctypes.sizeof(m))
        size=m.peak
    else:
        import resource
        size=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    assert size<500000000,size
    return size
