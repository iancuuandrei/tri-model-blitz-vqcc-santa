# Modified for #129 Windows dispatch, chart or resource bounds.
# Adapted by #123 for read-only matrix and direct Windows CUDA dispatch.
# SPDX-License-Identifier: Apache-2.0
"""FP64 chemistry, orthogonal copy alignment and conditional PSD fitting."""
from common import *
def normalized(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-20)
def tr(x):return x.swapaxes(-1,-2)
def align(x,reference):
    l,_,rt=np.linalg.svd(tr(x)@reference,full_matrices=False)
    return x@(l@rt)
def tensor(u,w):
    return (tr(w)@(u[:,:,I]*u[:,:,J]*SCALE)).reshape(-1,D)
def rotate(w,o,n=160):
    # Orthogonal gradient steps with polar normalization, decreasing smoothing.
    x=np.concatenate((w,(o+w.sum(1))[:,None,:]),axis=1)
    def energy(x):return np.sum(np.abs(x).sum(axis=1)**2,axis=1)
    rate=np.full(len(x),.001)
    eye=np.eye(w.shape[-1])
    val=energy(x)
    for it in range(n):
        eps=10**(-4-4*it/n)
        q=np.sqrt(x*x+eps*eps)
        g=tr(x)@(x/q*q.sum(axis=1,keepdims=True))
        skew=rate[:,None,None]*(g-tr(g))
        z=x@np.linalg.solve(eye+skew,eye-skew)
        f=energy(z)
        take=f<val
        x[take]=z[take]
        val[take]=f[take]
        rate=np.where(take,np.minimum(.05,1.3*rate),.48*rate)
        if max(rate)<1e-14:break
    return x[:,:-1],x[:,-1]-x[:,:-1].sum(1)
class Chemistry:
    def __init__(self):
        pins=json.loads(Path('inputs.json').read_text())
        assert sha(ROOT.parent/'chem_v9_106_gpu_v9_locking_strike'/'M.npy')==pins['packed_sha256'] and sha('context.npz')==pins['context_sha256']
        with np.load('context.npz') as z:
            self.base,self.d,self.g0,self.gap=(z[k] for k in ('base','d','g0','gap'))
        self.fixed,self.s,self.beta=fixed()
        self.prev=None
        self.tilt=2*max(float(self.gap)-AIM,0)/float(self.d@self.d)**2
    def correct(self,u,w,iterations=650,spin=100):
        y=tensor(u,w)
        d=density(self.base,lambda x:(y@x)@y,self.d if self.prev is None else self.prev,n=iterations)
        self.prev=d
        o=-(y@d).reshape(len(w),-1)
        vals=np.linalg.eigvalsh(self.base-full(o.ravel()@y))
        fixedgap=self.g0-2*np.minimum(vals,0).sum()
        initial=fixedgap+.5*np.sum(o*o)
        if fixedgap<AIM:
            # Leave o @ y invariant and change only the offset-parallel mode.
            direction=normalized(o)
            factor=np.sqrt(.5*np.sum(o*o)/(AIM-fixedgap))
            w=w+(factor-1)*(w@direction[...,None])*direction[:,None,:]
            o=o/factor
        w,o=rotate(w,o,spin)
        y=tensor(u,w)
        vals=np.linalg.eigvalsh(self.base-full(o.ravel()@y))
        lam=np.abs(vals).sum()+dm.lambda_h2(w,o)
        gap=self.g0-2*np.minimum(vals,0).sum()+.5*np.sum(o*o)
        return w,o,dict(E_gap=float(gap),initial_gap=float(initial),Lambda=float(lam),lambda_eff=math.sqrt(gap*(2*lam-gap)))
def covariance(u,w,c,M,ns=5):
    """Minimize the exact two-body residual over a rank-c PSD block at a time.
    Whitening converts each subproblem into a truncated symmetric eigensolve.
    M is a CUDA FP64 target. Only projected cross products return to the host.
    """
    import torch as t
    import scipy.linalg as la
    r,b,c0=w.shape
    p=u[:,:,I]*u[:,:,J]*SCALE
    L=np.linalg.cholesky(p@tr(p))
    q=np.linalg.solve(L,p).reshape(-1,D)
    qd=t.as_tensor(q,device='cuda')
    corr=(qd@qd.T).cpu().numpy().reshape(r,b,r,b).transpose(0,2,1,3)
    target=((qd@M).view(r,b,D)@qd.view(r,b,D).mT).cpu().numpy()
    z=tr(L)@w
    ref=z if c0==c else np.stack([a[:,la.qr(a,pivoting=True,mode='economic')[2][:c]] for a in z])
    def best(s):
        d,v=np.linalg.eigh(s)
        return v[...,-c:]*np.sqrt(d[...,None,-c:].clip(0))
    x=best(z@tr(z)) if c!=c0 else z.copy()
    a=corr@x[None,...]
    for _ in range(ns):
        for j in range(r):
            y=a[j].transpose(1,0,2).reshape(b,r*c)
            x[j]=best(target[j]+x[j]@x[j].T-y@y.T)
            a[:,j]=corr[:,j]@x[j]
    return np.linalg.solve(tr(L),align(x,ref))


