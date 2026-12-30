# SPDX-License-Identifier: Apache-2.0
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,ctypes as ct,glob,json,hashlib,time,math,psutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
sys.dont_write_bytecode=True
for k in ('TMP','TEMP','TMPDIR'): os.environ[k]=str(ROOT)
K=ct.WinDLL('kernel32',use_last_error=True)
K.SetProcessWorkingSetSizeEx.argtypes=(ct.c_void_p,ct.c_size_t,ct.c_size_t,ct.c_uint32)
assert K.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),4*1024**2,272*1024**2,4),ct.get_last_error()
import numpy as np
start=time.perf_counter()
proc=psutil.Process()
def peak():return proc.memory_info().peak_wset
def log(*x):print(round(time.perf_counter()-start,2),peak(),*x,flush=True)
def save(file,dat):
    f=Path(file); tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(dat,indent=2,allow_nan=False)); tmp.replace(f)
def sha(f):
    with open(f,'rb') as a:return hashlib.file_digest(a,'sha256').hexdigest()
MROOT=ROOT.parent/'chem_v9_105_gpu_lm_shape_strike'
VER=ROOT.parents[1]/'data'/'official'/'verifiers'/'dfthcsos'
sys.path.insert(0,str(VER/'scoreinfra'))
N=76; P=2926
I,J=np.tril_indices(N);S=np.where(I==J,1.,2**.5)
def unpack(v):
    r=np.empty((*v.shape[:-1],N,N))
    r[...,I,J]=r[...,J,I]=v/S
    return r
def proj(u):
    r=np.empty((len(u),P))
    for j in range(0,len(u),64):
        v=u[j:j+64]; r[j:j+64]=v[:,I]*v[:,J]*S
    return r
def matrix():
    a=np.load(MROOT/'M.npy',mmap_mode='r')
    assert a.shape==(P,P) and a.dtype==np.float64 and not a.flags.writeable
    return a
def eig(A):
    assert A.flags.c_contiguous and A.flags.writeable and A.dtype==np.float64
    dll=ct.CDLL(glob.glob(np.__path__[0]+'.libs/*blas*.dll')[0])
    n=ct.c_int64(len(A)); w=np.empty(n.value); work=np.empty(128*n.value); size=ct.c_int64(work.size);info=ct.c_int64()
    dll.scipy_dsyev_64_(b'V',b'L',ct.byref(n),ct.c_void_p(A.ctypes.data),ct.byref(n),ct.c_void_p(w.ctypes.data),ct.c_void_p(work.ctypes.data),ct.byref(size),ct.byref(info))
    assert info.value==0
    return w
if __name__=='__main__':
    md={k:sha(MROOT/k) for k in ('M.npy','context.npz')}
    assert md['M.npy']=='2d00d701075aa8e1ef9c32d0cbe5a20534386c4ff3027b9f2e4287843d750d6e'
    assert md['context.npz']=='187b9b05959e58025ad0fe229fcb65898e440381f77fe4f4fa36ed9469054c30'
    with np.load(MROOT/'context.npz') as c:md['gap_context']=float(c['gap'])
    a=matrix()
    md['norm2']=float(np.vdot(a,a))
    md['asymmetry']=float(max(np.max(abs(a[i:i+48]-a.T[i:i+48])) for i in range(0,P,48)))
    z=a.copy();del a;log('input',md)
    w=eig(z)
    log(w[-20:],w[:10])
    md['spectral_rank_tails_mHa']={str(k):float(np.linalg.norm(w[:-k])*1000) for k in (64,128,256,290,300,400,432,500,576,650,768,900,1024,1143,1425,1512,1764,1920)}
    log(md)
    np.save('evals.npy',w[::-1]);np.save('modes.npy',z[::-1])
    md['peak_bytes']=peak();save('inputs.json',md)
