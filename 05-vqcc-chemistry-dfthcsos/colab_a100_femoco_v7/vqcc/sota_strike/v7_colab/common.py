# SPDX-License-Identifier: Apache-2.0
import os,sys,ctypes as ct,hashlib,json,time,math,shutil
from pathlib import Path
sys.dont_write_bytecode=True
os.environ['CUDA_VISIBLE_DEVICES']=''
for env in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[env]='1'
HERE=Path(__file__).resolve().parent
os.chdir(HERE)
for env in ['TMP','TEMP','TMPDIR']: os.environ[env]=str(HERE)
if sys.platform=='win32':
    k=ct.WinDLL("kernel32",use_last_error=True)
    if not k.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(4<<20),ct.c_size_t(444<<20),4):
        raise ct.WinError(ct.get_last_error())
    class Counter(ct.Structure):
        _fields_=[('size',ct.c_uint32),('faults',ct.c_uint32),('peak',ct.c_size_t),('other',ct.c_size_t*7)]
    def rss():
        buf=Counter()
        buf.size=ct.sizeof(buf)
        if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1),ct.byref(buf),buf.size): raise ct.WinError()
        return buf.peak
else:
    import resource
    def rss():
        val=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(val*1024 if sys.platform.startswith('linux') else val)
import numpy as np
OFFICIAL=HERE.parents[1]/'data/official/verifiers/dfthcsos'
sys.path.insert(0,str(OFFICIAL.parent))
from dfthcsos.scoreinfra import dfthc_math as dm,reference as ref
def sha(f):
    with open(f,'rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def save(f,x):
    Path(f).write_text(json.dumps(x,indent=2,default=lambda v:v.item(),allow_nan=False)+'\n',encoding='utf8')
N=76
step=np.pi/64
I,J=np.tril_indices(N)
sc=np.sqrt(1.+(I!=J))
def pack(x):return x[...,I,J]*sc
def unit(u):return u/np.maximum(np.linalg.norm(u,axis=-1,keepdims=True),1.e-30)
def tensor(u,w):
    p=np.asarray(u).reshape(*w.shape[:2],N)
    return (w.transpose(0,2,1)@(p[:,:,I]*p[:,:,J]*sc)).reshape(-1,len(I))
def loadcase(case):
    z=np.load('inputs/'+case+'.npz',allow_pickle=False)
    return unit(z['u']),z['w'],z['o'],z['balanced'],z['skew']
def angles(u,edges):
    v=u.copy()
    th=np.empty((len(v),N-1))
    for k in range(N-2,-1,-1):
        a,b=edges[k]
        th[:,k]=np.arctan2(v[:,b],v[:,a])
        v[:,a]=np.hypot(v[:,b],v[:,a])
    return th
def snap(u,edges):return np.rint(angles(u,edges)/step).astype('int64')%128
def decode(q,edges):return unit(dm.reconstruct_u_vectors(q.astype('float64')/64.,edges))
def stiffness(u,w):
    ur=u.reshape(*w.shape[:2],N)
    z=w.transpose(0,2,1)@((ur@ur.transpose(0,2,1))**2)@w
    return np.maximum(np.einsum('ijk,ijk->ij',w@z,w).ravel(),0.)
def support(edges):
    m=np.eye(N)
    sub=np.empty((N-1,N))
    for k in range(74,-1,-1):
        a,b=edges[k]
        m[a]+=m[b]
        sub[k]=m[a]
    assert np.all(sub[0]==1)
    return sub
def shifts():
    fixed=ref.load_fixed_shifts()
    s=dm.symmetric_from_lower(fixed['Hsym_lower'],N).astype(float)
    beta=float(fixed['H1_I'].item())-np.trace(s)/2
    return s,beta
def base_h():
    return np.load('cache/base.npy')
def h1(u,w,o):
    h=base_h()
    h-=np.einsum('rc,rcpq->pq',o,dm.reconstruct_x(u.reshape(*w.shape[:2],N),w),optimize=True)
    return h
def e2(u,w):
    y=tensor(unit(u),w)
    d=y.T@y
    d-=np.load('cache/M.npy',mmap_mode='r')
    return 1000*np.linalg.norm(d)
def check():
    assert 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']==''
    peak=rss()
    print('peak RSS',peak,flush=True)
    cap=500_000_000 if sys.platform=='win32' else 2_000_000_000
    assert peak<cap
    return peak

