# SPDX-License-Identifier: Apache-2.0
"""Bound working set before imports for local CPU checks."""
import os,sys,ctypes,runpy
from pathlib import Path
w=Path(__file__).resolve().parent
os.chdir(w)
os.environ['CUDA_VISIBLE_DEVICES']=''
for n in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[n]='1'
for k in ('TMP','TEMP','TMPDIR','TORCH_HOME','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','CUDA_CACHE_PATH'):
    os.environ[k]=str(w)
sys.dont_write_bytecode=True
if os.name=='nt':
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    if not kernel.SetProcessWorkingSetSizeEx(ctypes.c_void_p(-1),ctypes.c_size_t(1048576),ctypes.c_size_t(287000000),4):
        raise ctypes.WinError(ctypes.get_last_error())
    def peak():
        a=(ctypes.c_size_t*10)()
        assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),a,ctypes.sizeof(a))
        return int(a[1])
else:
    import resource
    def peak():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
sys.path.insert(0,str(w/'colab_v9_sub200m'))
sys.modules['guard']=sys.modules[__name__]
if __name__=='__main__':
    sys.argv=sys.argv[1:]
    try: runpy.run_path(sys.argv[0],run_name='__main__')
    finally:
        n=peak()
        print('peak_bytes',n,flush=True)
        with (w/'rss.log').open('a') as log:print(n,*sys.argv,file=log)
        assert n<310000000

