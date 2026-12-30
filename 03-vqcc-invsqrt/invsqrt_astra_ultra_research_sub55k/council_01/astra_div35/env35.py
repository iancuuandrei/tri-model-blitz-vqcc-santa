# SPDX-License-Identifier: Apache-2.0
"""Local setup. Import before all numerical code."""
import os, sys, ctypes, hashlib, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
KEY = BASE/'work'/'key13'
ARENA = BASE.parents[2]/'00-alphaevolve-arena'
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('MKL','OPENBLAS','OMP','BLIS','NUMEXPR','RAYON','VECLIB_MAXIMUM'):
    os.environ[k+'_NUM_THREADS']='1'
for k in ('TEMP','TMP','TMPDIR','XDG_CACHE_HOME','PIP_CACHE_DIR','NUMBA_CACHE_DIR','MPLCONFIGDIR','QHDL_WORK','PYTHONPYCACHEPREFIX'):
    os.environ[k]=str(HERE)
os.environ['QHDL_SCRIPTS']=str(ARENA/'research/sota_repos/manwithacat-tools/scripts')
os.environ['QHDL_INVSQRT_REF_CACHE']=str(HERE/'reference.npz')
sys.path.insert(0,str(BASE/'research'))
import guard
sys.path.pop(0)
sys.path.insert(0,str(KEY))
sys.path.insert(0,str(ARENA/'council_invsqrt_v2/scripts_astra/_km'))
import numpy as np
from core import Tape, K, NW, A, root, norm_root, ONE
from vendor import imodel as M
import front, build
N=3133452
def peak():
    if os.name=='nt':
        from ctypes import wintypes as w
        class Counters(ctypes.Structure):
            _fields_=[('size',w.DWORD),('faults',w.DWORD),('peak',ctypes.c_size_t),('other',ctypes.c_size_t*7)]
        c=Counters()
        assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(c),ctypes.sizeof(c))
        ret=c.peak
    else:
        import resource
        ret=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    assert ret<500000000,ret
    return ret
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def digest(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()
def chunks(size):
    for i in range(1,N+1,size):
        yield np.arange(i,min(N+1,i+size),dtype=np.int64)
def ref(x):
    k,n,q,dr=M.norm_root(x)
    for i,g in enumerate(norm_root.SMALL_N,1):
        m=x==i
        n[m]=g
        k[m]=8
        q[m]=int(g**0.5)//8
        dr[m]=g-(8*q[m]+4)**2
    s,_=M.div1(q,dr)
    D=M.div2_dividend(s,np.zeros_like(k))
    return k,n,q,dr,D
if __name__=='__main__':
    print(HERE,BASE,KEY,ARENA,os.environ.get('TEMP'),peak())
    for i in range(1,13):
        print(i, [NW.plan(i,c)[1] for c in range(3,10)])
    for k in (35,36):
        c=Tape(k)
        try:
            print(front.front_start(c))
        except Exception as e:print(e)
    print(Path(os.environ['QHDL_SCRIPTS'],'qhdl_bitsim.py').exists())
