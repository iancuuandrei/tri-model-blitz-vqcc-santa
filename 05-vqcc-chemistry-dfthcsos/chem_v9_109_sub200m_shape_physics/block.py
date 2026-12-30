# SPDX-License-Identifier: Apache-2.0
"""Packed-metric products, independent fixed-direction block optimizer and chemical readback."""
from runtime109 import *
import dfthc_math as dm
from math import sqrt
N=76
i,j=np.tril_indices(N)
D=len(i)
scale=np.where(i==j,1.,sqrt(2.))
eig=np.load('eigenvalues.npy')
norm2=float(eig@eig)
def full(x):
    a=np.empty((*x.shape[:-1],N,N))
    a[...,i,j]=a[...,j,i]=x/scale
    return a
def pack(x):
    return x[...,i,j]*scale
def t(a):
    return a.swapaxes(-1,-2)
def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(min=1e-18)
def atoms(x):
    return np.ascontiguousarray((x[...,i]*x[...,j])*scale)
def ymat(u,w):
    r,b,c=w.shape
    y=np.empty((r,c,D))
    for k in range(r):
        y[k]=w[k].T@atoms(u[k])
    return y.reshape(-1,D)
def measure(y):
    m=matrix()
    s=0.
    for k in range(0,D,192):
        err=y[:,k:k+192].T@y-m[k:k+192]
        s+=np.vdot(err,err)
    return 1000*sqrt(s)
def align(x,z):
    a,_,b=np.linalg.svd(t(x)@z,full_matrices=False)
    return x@(a@b)
def psd(h,c):
    if c==0: return np.empty((*h.shape[:-1],0))
    d,a=np.linalg.eigh((h+t(h))*.5)
    return (a[...,-c:]*np.sqrt(d[...,None,-c:].clip(0)))[...,::-1].copy()
class Blocks:
    def __init__(self,u):
        self.u=u
        r,b=u.shape[:2]
        self.inv=np.linalg.inv(np.linalg.cholesky((u@t(u))**2))
        self.target=np.empty((r,b,b))
        m=matrix()
        for k in range(0,r,4):
            q=(self.inv[k:k+4]@atoms(u[k:k+4])).reshape(-1,D)
            self.target[k:k+4]=(q@m).reshape(-1,b,D)@t(q.reshape(-1,b,D))
        del m,q
        self.cross=np.empty((r,r,b,b))
        for k in range(r):
            self.cross[k]=self.inv[k]@((u[k]@t(u))**2)@t(self.inv)
            self.cross[k,k]=np.eye(b)
    def x(self,w):
        return np.linalg.solve(t(self.inv),w)
    def weights(self,x):
        return t(self.inv)@x
    def error(self,x):
        z=x@t(x)
        s=norm2-2*np.vdot(z,self.target)
        for k in range(len(x)):
            q=self.cross[k]@x
            s+=np.vdot(z[k],q.transpose(1,0,2).reshape(q.shape[1],-1)@q.transpose(1,0,2).reshape(q.shape[1],-1).T)
        return 1000*sqrt(s)
    def solve(self,start,counts,ns=6):
        # Rows of Q=L^-1 P are orthonormal. Maintain all Q_i Q_j^T X_j as j changes.
        counts=np.asarray(counts)
        r,b=start.shape[:2]
        x=np.zeros((r,b,max(counts)))
        for k,c0 in enumerate(counts):
            x[k,:,:c0]=psd(start[k]@start[k].T,c0)
        z=self.cross@x[None,...]
        history=[self.error(x)]
        for sweep in range(ns):
            for k in (range(r) if sweep%2==0 else reversed(range(r))):
                a=z[k].transpose(1,0,2).reshape(b,-1)
                h=self.target[k]-a@a.T+x[k]@x[k].T
                x[k,:,:counts[k]]=psd(h,counts[k])
                z[:,k]=self.cross[:,k]@x[k]
            if sweep in (0,ns-1):
                history.append(self.error(x))
        assert np.diff(history).max()<2e-6
        return x,history
def spread_tests(block,x,c,rounds=6):
    r=len(x)
    weight=np.linalg.norm(x.reshape(r,-1),axis=1)
    order=np.argsort(-weight)
    hi=order[:5]
    lo=order[-10:]
    equal=np.full(r,c-2)
    heavy=equal.copy()
    heavy[hi]+=2
    heavy[lo]-=1
    assert heavy.sum()==equal.sum() and max(heavy)<=c
    sv=np.linalg.svd(x,compute_uv=False)
    # Retain globally largest local singular values at equal copy budget.
    s=np.zeros((r,c))
    s[:,:min(c,sv.shape[-1])]=sv[:,:c]
    choose=np.argsort(-s.ravel())[:equal.sum()]
    adaptive=np.bincount(choose//c,minlength=r)
    assert adaptive.sum()==equal.sum()
    return {name:dict(counts=counts.tolist(),history=block.solve(x,counts,rounds)[1])
            for name,counts in [('flat',equal),('heavy',heavy),('adaptive',adaptive)]}
with np.load(P/'context.npz') as f:
    h0,d0,g0=f['base'],f['d'],float(f['g0'])
def density(y,n):
    # Accelerated projected gradient on tr(h0 d) + ||Yd||^2/2 over 0 <= d <= 2 I.
    z=d0.copy()
    d=z.copy()
    a=0
    base=pack(h0)
    for it in range(n):
        l,v=np.linalg.eigh(full(z-(base+(y@z)@y)/7.6))
        new=pack((v*l.clip(0,2))@v.T)
        if (z-new)@(new-d)>0: a=0
        z=new+a/(a+3)*(new-d)
        d=new
        a+=1
    return -(y@d)
def reduce_l1(w,o,n=160):
    r,b,c=w.shape
    a=np.concatenate((w,(o+w.sum(1))[:,None,:]),axis=1)
    def val(x):
        return (np.abs(x).sum(axis=1)**2).sum(axis=1)
    energy=val(a)
    step=np.full((r,1,1),.01)
    for k in range(n):
        smooth=np.hypot(a,10**(-4-4*k/n))
        grad=t(a)@((a/smooth)*smooth.sum(1,keepdims=True))
        h=(grad-t(grad))*step
        new=a@np.linalg.solve(np.eye(c)+h,np.eye(c)-h)
        trial=val(new)
        good=trial<energy
        a[good]=new[good]
        energy[good]=trial[good]
        step*=np.where(good,1.35,.45)[:,None,None]
    return a[:,:b].copy(),a[:,b]-a[:,:b].sum(axis=1)
def chem(y,w,o):
    h=h0-full(o.ravel()@y)
    vals=np.linalg.eigvalsh(h)
    total=np.abs(vals).sum()+dm.lambda_h2(w,o)
    g=g0-2*vals.clip(max=0).sum()+.5*np.vdot(o,o)
    return dict(E_gap=float(g),Lambda=float(total),lambda_eff=sqrt(g*(2*total-g)),e_c_mHa=measure(y))
def correct(u,w,n=320):
    y=ymat(u,w)
    o=density(y,n).reshape(len(w),-1)
    gpart=g0-2*np.linalg.eigvalsh(h0-full(o.ravel()@y)).clip(max=0).sum()
    assert gpart<3.914912
    factor=sqrt(.5*np.vdot(o,o)/(3.914912-gpart))
    d=unit(o)[:,:,None]
    wc=w+(factor-1)*(w@d)@t(d)
    wc,o=reduce_l1(wc,o/factor)
    del y
    metrics=chem(ymat(u,wc),wc,o)
    metrics.update(factor=factor,iterations=n)
    return wc,o,metrics
def write_seed(name,u,w,o):
    target=ROOT/'seeds_sub200'
    target.mkdir(exist_ok=True)
    file=target/(name+'.npz')
    with np.load(V/'FeMoCo76o113e.fixed_shifts.npz') as fixed:
        np.savez(file,U=u,W=w,H2_I=o,H1_I=np.float64(fixed['H1_I']),Hsym_lower=fixed['Hsym_lower'].astype(float))
    return dict(sha256=sha(file),file=str(file.relative_to(ROOT)))
