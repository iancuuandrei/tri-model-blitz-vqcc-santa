# SPDX-License-Identifier: Apache-2.0
"""Bounded single-threaded CPU precursor for the two cold C+4 fits.
Correlation identity avoids constructing a D x D residual in host RAM.
"""
import ctypes as ct
assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(2<<20),ct.c_size_t(151<<20),4)
import os,time,sys,json,hashlib
from pathlib import Path
assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
import numpy as np
from common import peak,sha
assert ct.windll.kernel32.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(2<<20),ct.c_size_t(151<<20),4)
Mpath=Path.cwd().parent/'chem_v9_105_gpu_lm_shape_strike'/'M.npy'
assert sha(Mpath)==json.loads(Path('inputs.json').read_text())['packed_sha256']
M=np.load(Mpath,mmap_mode='r')
m2=sum(np.vdot(M[a:a+100],M[a:a+100]) for a in range(0,len(M),100))
r,b,c,n=9,127,49,76
I,J=np.tril_indices(n)
S=np.where(I==J,1.,np.sqrt(2.))
def pack(u):return u[:,I]*u[:,J]*S
def norm(u):return u/np.linalg.norm(u,axis=-1,keepdims=True)
def join(u,z):return np.r_[u.ravel(),z.ravel()]
def split(v):return v[:r*b*n].reshape(r,b,n),v[r*b*n:].reshape(r,b,c)
def retract(x):
    u,q=split(x)
    return join(norm(u),q)
def fg(x):
    u,q=split(x)
    w=q*q
    y=np.empty((r,c,len(M)))
    for i in range(r):y[i]=w[i].T@pack(u[i])
    Y=y.reshape(-1,len(M))
    gy=np.empty_like(Y)
    for a in range(0,len(Y),64):gy[a:a+64]=Y[a:a+64]@M
    k=Y@Y.T
    f=.25*(m2+np.vdot(k,k)-2*np.vdot(Y,gy))
    for a in range(0,len(Y),64):gy[a:a+64]=k[a:a+64]@Y-gy[a:a+64]
    gu=np.empty_like(u);gq=np.empty_like(q)
    for i,v in enumerate(gy.reshape(y.shape)):
        gq[i]=2*q[i]*(pack(u[i])@v.T)
        aux=w[i]@v
        for a in range(0,b,32):
            sl=slice(a,a+32)
            mat=np.empty((len(aux[sl]),n,n))
            mat[:,I,J]=mat[:,J,I]=aux[sl]/S
            gu[i,sl]=2*(mat@u[i,sl,:,None])[:,:,0]
    gu-=u*(gu*u).sum(-1,keepdims=True)
    return f,join(gu,gq)
def scale(x):
    u,q=split(x);w=q*q
    h=w.transpose(0,2,1)@((u@u.transpose(0,2,1))**2)@w
    au=2*(w*(w@h)).sum(-1,keepdims=True)
    aw=4*w*h.diagonal(axis1=1,axis2=2)[:,None,:]
    return 1/join(np.broadcast_to(au+.006*au.mean(),u.shape),aw+.006*aw.mean())
def one(seed,budget):
    start=time.monotonic()
    path=Path(f'restart/cpu_pos_{seed}.npz')
    src=path if path.exists() else Path(f'restart/cpu_seed_{seed}.npz')
    with np.load(src) as z:
        x=join(z['u'],np.sqrt(z['w']));j0=int(z['i']) if 'i' in z else 0
    f,g=fg(x);mem=[];alpha=1.
    print(seed,j0,2000*np.sqrt(f),peak(),flush=True)
    for i in range(j0+1,j0+1+budget):
        if not mem or i%80==0:pre=scale(x)
        d=g.copy()
        buf=[]
        for s,y,sy in reversed(mem):
            a=s@d/sy;buf.append(a);d-=a*y
        d*=pre*alpha
        for s,y,sy in mem:d+=(buf.pop()-y@d/sy)*s
        du,dq=split(d);u,q=split(x)
        du-=u*(u*du).sum(-1,keepdims=True)
        slope=g@d
        assert slope>0
        for j in range(19):
            z=retract(x-2.**(-j)*d)
            f1,g1=fg(z)
            if f1<f-.0001*2**(-j)*slope:break
        else:break
        s,y=z-x,g1-g
        sy=s@y
        if sy>0:
            mem=(mem+[(s,y,sy)])[-6:]
            alpha=np.clip(sy/(y@(pre*y)),1e-6,10.)
        else:mem=[];alpha=1.
        x,f,g=z,f1,g1
        if i%20==0 or i==j0+budget or Path('cpu_pause').exists():
            u,q=split(x)
            tmp=path.with_suffix('.tmp.npz')
            np.savez(tmp,u=u,w=q*q,i=i)
            tmp.replace(path)
            row=dict(seed=seed,i=i,fit_mHa=float(2000*np.sqrt(f)),rss_peak=peak(),seconds=time.monotonic()-start,sha256=sha(path))
            print(row,flush=True)
            with open('cpu_positive.jsonl','a') as out:out.write(json.dumps(row)+'\n')
            if Path('cpu_pause').exists():return
            assert peak()<165000000
if __name__=='__main__':
    for t in range(int(sys.argv[1])):
        for seed in [123001,123002]:
            if Path('cpu_pause').exists():raise SystemExit()
            one(seed,int(sys.argv[2]))
