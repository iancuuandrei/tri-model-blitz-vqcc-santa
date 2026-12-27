"""Windows CPU audit. Stream official files directly into the isometric pair basis. No writes."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import sys, hashlib, math
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np
import psutil
def peak():
    print('peak process working set bytes',psutil.Process().memory_info().peak_wset,flush=True)
base=Path(r'D:\tri-model-blitz\04-google-quantum-vqcc')
off=base/'data/official/verifiers/dfthcsos'
sys.path.insert(0,str(off.parent))
from dfthcsos.scoreinfra import reference as ref
n=76
i,j=np.tril_indices(n)
mult=np.sqrt(2.-(i==j))
diag=(i==j)
def pack(x):
    return x[...,i,j]*mult
def unpack(v):
    out=np.zeros(v.shape[:-1]+(n,n))
    out[...,i,j]=out[...,j,i]=v/mult
    return out
def raw():
    fixed=ref.load_fixed_shifts()
    S=np.zeros((n,n))
    S[i,j]=S[j,i]=fixed["Hsym_lower"].astype(np.float32)
    beta=float(fixed['H1_I'])-np.trace(S)*.5
    def ix(a,b):
        hi=np.maximum(a,b)
        return hi*(hi+1)//2+np.minimum(a,b)
    idx=ix(np.arange(n)[:,None],np.arange(n))
    M=np.zeros((len(i),len(i)),dtype=np.float64,order="F")
    oei=np.zeros_like(S)
    ecore=None
    with ref.check_fcidump().open("rb") as f:
        while not f.readline().strip().endswith(b'&END'): pass
        while buf:=f.readlines(450000):
            q=np.fromstring(b' '.join(buf),sep=' ').reshape(-1,5)
            v=q[:,0]; a,b,c,d=q[:,1:].astype(np.int32).T-1
            keep=d>=0
            x=ix(a[keep],b[keep]); y=ix(c[keep],d[keep])
            M[x,y]=M[y,x]=v[keep].astype(np.float32)
            one=(b>=0)&(~keep)
            oei[a[one],b[one]]=oei[b[one],a[one]]=v[one]
            if np.any(a<0): ecore=float(v[a<0][0])
    h=oei-0.5*sum(M[k[:,None],k[None,:]] for k in idx)
    A=h-56.5*S+beta*np.eye(n)
    g0=ref.UPPER_ENERGY-ecore+113*beta
    M*=mult[:,None]; M*=mult[None,:]
    ds=pack(S)*.5
    M[:,diag]+=ds[:,None]; M[diag,:]+=ds[None,:]
    print('input',ref.FCIDUMP_SHA256,ref.FIXED_SHIFTS_SHA256)
    print('ecore beta g0 A.trace M.norm',ecore,beta,g0,np.trace(A),np.sqrt(np.einsum('ij,ij->',M,M)),flush=True)
    return M,A,g0
if __name__=='__main__':
    M,A,g0=raw()
    print('floor',math.sqrt(-g0*3.914898),'norm bound',(-g0+3.914898)/2)
    print('shifted contraction',diag@M@diag,np.linalg.eigvalsh(A+unpack(M@diag))[[0,-1]])
    print('trace(M), B trace bound',np.trace(M),(diag@M@diag-.02*n)/(np.trace(M)+.02*len(i)**.5))
    from scipy.linalg import eigvalsh
    d=eigvalsh(M,overwrite_a=True,check_finite=False,driver="evr")[::-1]
    tail=np.sqrt(np.cumsum(np.maximum(d,0)[::-1]**2)[::-1]+(np.minimum(d,0)**2).sum())
    print('PSD tail mHa',np.where(tail<=.02)[0][0],[(r,float(1e3*tail[r])) for r in (280,289,290,295,300,320,333,340,350,360,375,384,395,405,416,432,450,480)],d[-1])
    peak()
