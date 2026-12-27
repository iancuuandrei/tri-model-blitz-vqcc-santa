"""Single-thread CPU only. No imports from previous fits. Packed official data in small chunks."""
import os,sys
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np, psutil, hashlib, json, time, itertools
HERE=Path(__file__).resolve().parent
BASE=Path(r'D:\tri-model-blitz\04-google-quantum-vqcc')
OFF=BASE/'data/official/verifiers/dfthcsos'
sys.path.insert(0,str(OFF/'scoreinfra'))
import reference as official
def peak():
    m=psutil.Process().memory_info()
    return dict(peak_wset=m.peak_wset,peak_commit=m.peak_pagefile)
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def save(f,d):
    (HERE/f).write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda x:x.tolist())+'\n',encoding='utf8')
def ix(a,b):
    mx=np.maximum(a,b)
    return mx*(mx+1)//2+np.minimum(a,b)
def official_packed():
    f=official.check_fcidump()
    S0=official.load_fixed_shifts()
    assert official.FCIDUMP_SHA256=='e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd'
    assert official.FIXED_SHIFTS_SHA256=='7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87'
    i,j=np.tril_indices(76)
    s=np.empty((76,76))
    s[i,j]=s[j,i]=S0['Hsym_lower'].astype(np.float32)
    beta=float(S0['H1_I'])-np.trace(s)/2
    o=np.zeros_like(s); M=np.zeros((len(i),len(i)))
    with f.open('rb') as h:
        while not h.readline().strip().endswith(b'&END'):pass
        while lines:=h.readlines(300000):
            rec=np.fromstring(b' '.join(lines),sep=' ').reshape(-1,5)
            v=rec[:,0]; a,b,c,d=rec[:,1:].astype(np.int32).T-1
            keep=d>=0
            x,y=ix(a[keep],b[keep]),ix(c[keep],d[keep])
            M[x,y]=M[y,x]=v[keep].astype(np.float32)
            one=(~keep)&(b>=0)
            o[a[one],b[one]]=o[b[one],a[one]]=v[one]
            if (a<0).any():core=float(v[a<0][0])
    rows=ix(np.arange(76),np.arange(76)[:,None])
    A=o-.5*sum(M[t[:,None],t] for t in rows)-56.5*s+beta*np.eye(76)
    g0=official.UPPER_ENERGY-core+113*beta
    scale=np.sqrt(1.+(i!=j))
    M*=scale[:,None];M*=scale
    h=.5*scale*s[i,j]
    M[:,i==j]+=h[:,None];M[i==j]+=h
    assert abs(np.linalg.norm(M)-12.184184978001294)<1.e-10
    return M,A,g0
if __name__=='__main__':
    M,A,g0=official_packed()
    X=M[:300,:300].copy()
    assert abs(np.linalg.norm(X)-6.631208627599)<1e-10
    np.save(HERE/'m24.npy',X,allow_pickle=False)
    info=dict(fcidump=official.FCIDUMP_SHA256,shifts=official.FIXED_SHIFTS_SHA256,
              full_norm=np.linalg.norm(M),M24_norm=np.linalg.norm(X),A_trace=np.trace(A),g0=g0,
              M24_sha=sha(HERE/'m24.npy'),numpy=np.__version__,python=sys.version,**peak())
    save('input.json',info);print(info)
