"""Shared Windows-only, single-process diagnostic helpers."""
import os,sys,ctypes,json,math,hashlib,time
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'_km'))
import numpy as np
start=time.perf_counter()
N=3133452
U=np.uint64
I=np.int64
MASK=(1<<64)-1
ROOT=HERE.parents[2]
BASE=ROOT/'04-google-quantum-vqcc'
VER=BASE/'data/official/verifiers/invsqrt/verify_submission_invsqrt.py'
S=BASE/'sota_strike'
LOW=S/'invsqrt_astra_reflection_inplace_sub48k'
CH=S/'invsqrt_neon_xhigh_sub52k_breaker'
OUT=CH/'isolated/output'
SRC=CH/'src_cr'
def fingerprint(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def rss():
    from ctypes import wintypes as w
    class PC(ctypes.Structure):
        _fields_=[('size',w.DWORD),('faults',w.DWORD),('peak',ctypes.c_size_t),('other',ctypes.c_size_t*7)]
    a=PC()
    assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(a),ctypes.sizeof(a))
    return a.peak
def dump(name,d,refs=()):
    d.update(peak_working_set_bytes=rss(),seconds=round(time.perf_counter()-start,3),sha256={str(p.relative_to(ROOT)):fingerprint(p) for p in (Path(__file__).resolve(),Path(sys.argv[0]).resolve(),VER,*refs)})
    assert d['peak_working_set_bytes']<250_000_000
    dest=HERE/(name+'.json')
    dest.write_text(json.dumps(d,indent=2,default=lambda v:int(v))+'\n',encoding='utf-8')
    print(name,d['peak_working_set_bytes'],d['seconds'],fingerprint(dest),flush=True)
def chunks(size=32768):
    for a in range(1,N+1,size):
        yield np.arange(a,min(a+size,N+1),dtype=I)
def reference(x):
    rs=[math.isqrt((1<<130)//v) for v in x.tolist()]
    return np.array([((i+1)>>1)&MASK for i in rs],U),np.array([i>>25 for i in rs],I)
def norm(x):
    n=x.copy()
    k=np.zeros_like(n)
    for _ in range(10):
        t=n<1<<20
        n[t]<<=2
        k+=t
    assert np.all((n>=1<<20)&(n<1<<22))
    return n,k
def sx(x,b): return ((x+(1<<(b-1)))&((1<<b)-1))-(1<<(b-1))
def price(margin,R,direct=0):
    return None if margin<=0 else direct/4+R*(.56*math.log2(2**64*R/(math.pi*margin))+5.3)/4
def check(out,label,x,actual,ref):
    target,tol=ref
    err=(actual.astype(U)-target).view(I)
    assert not np.any(err==np.iinfo(I).min)
    slack=tol-np.abs(err)
    idx=int(slack.argmin())
    a=out.setdefault(label,dict(failures=0,margin=1<<65,count=0))
    a['count']+=len(x)
    a['failures']+=int((slack<0).sum())
    if int(slack[idx])<a['margin']: a.update(margin=int(slack[idx]),argmin=int(x[idx]))
def table(out,label,cond,x):
    fail=np.flatnonzero(cond)
    a=out.setdefault(label,dict(failures=0,count=0))
    a['count']+=len(x)
    a['failures']+=len(fail)
    if len(fail) and 'first' not in a:a['first']=int(x[fail[0]])
def load(f): return json.loads(f.read_text(encoding='utf-8-sig'))
