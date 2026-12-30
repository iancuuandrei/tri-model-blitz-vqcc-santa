"""CPU-only domain and verifier-scale utilities for the direct digit tests."""
import os,sys,pathlib,math,time,hashlib,json,ctypes
ROOT=pathlib.Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.update(CUDA_VISIBLE_DEVICES='',TMP=str(ROOT),TEMP=str(ROOT),TMPDIR=str(ROOT),
                  OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                  NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
sys.dont_write_bytecode=True
import numpy as np
start=time.perf_counter()
N=3133452
U=np.uint64
I=np.int64
MASK=(1<<64)-1
def peak():
    if os.name=='nt':
        class Mem(ctypes.Structure):
            _fields_=[('cb',ctypes.c_ulong),('Faults',ctypes.c_ulong)]+[(s,ctypes.c_size_t) for s in 'peak work a b c d e f'.split()]
        m=Mem()
        assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(m),ctypes.sizeof(m))
        return int(m.peak)
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
def digest(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def save(name,data,sources):
    data.update(rss_bytes=peak(),seconds=round(time.perf_counter()-start,3),sources={str(s):digest(s) for s in sources})
    assert data['rss_bytes'] < 500_000_000
    pathlib.Path(name+'.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
    print(name,data['seconds'],data['rss_bytes'],flush=True)
def chunks(step=131072):
    for i in range(1,N+1,step):yield np.arange(i,min(i+step,N+1),dtype=I)
def reference(x):
    rs=[math.isqrt((1<<130)//v) for v in x.tolist()]
    return np.array([((r+1)>>1)&MASK for r in rs],U),np.array([r>>25 for r in rs],I)
def scale(x):
    k=np.zeros_like(x)
    for i in range(1,11): k+=(x<(1<<(22-2*i)))
    return k, x<<(2*k)
def check(d,x,phase,ref):
    target,tol=ref
    used=np.abs((phase.astype(U)-target).view(I)).view(U)
    assert np.all(used<1<<63)
    slack=tol-used.astype(I)
    pct=used/tol
    i,j=int(slack.argmin()),int(pct.argmax())
    if int(slack[i])<d.get('margin_units',1<<65):d.update(margin_units=int(slack[i]),margin_x=int(x[i]))
    if float(pct[j])>d.get('max_ratio',-1.):d.update(max_ratio=float(pct[j]),worst_x=int(x[j]))
    d.update(count=d.get('count',0)+len(x),fails=d.get('fails',0)+int((slack<0).sum()))
def score(Q,C,rot,direct,margin):
    if margin <=0:return {}
    eps=math.pi*float(margin)/2**64/rot
    charge=(rot*(0.56*math.log2(1/eps)+5.3)+direct)/4
    return dict(eps=eps,rotation_and_T_equivalent=charge,total_equivalent=C+charge,score=Q*(C+charge))
def kickmix():
    sys.path.insert(0,str(pathlib.Path(os.environ.get('KICKMIX_DIR',r'D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_astra\_km'))))
    import kickmix
    return kickmix


