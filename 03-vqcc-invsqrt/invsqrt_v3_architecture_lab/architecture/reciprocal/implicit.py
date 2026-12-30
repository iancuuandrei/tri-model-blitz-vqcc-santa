"""Inverse square root via direct reciprocal-coordinate digits.
A=c-c*c/sqrt(N). Inverse N(a)=c*c/(1-a/c)^2.
Keep the odd denominator and the phase reader, skip the entire
quadratic correction stage. No competitor code or data.
"""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[name]='1'
import numpy as np
from pathlib import Path
import math,sys,time,json
from scipy.optimize import linprog
here=Path(__file__).resolve().parent
base=here.parent/'chair/fusion36'
sys.path.insert(0,str(base))
import core
from numeric import M,main,reference
from norm_root import SMALL_N
from exception import offset
from router import observable
from idle import adjusted
from angles import fit
N=3133452
def data(x):
    k,n,q,dr=M.norm_root(x)
    for i,cval in enumerate(SMALL_N,1):
        m=x==i
        n[m]=cval
        q[m]=math.isqrt(cval)//8
        k[m]=8
    return n,q,k
def quad(n,q,f=5,mode='exact',degree=3,cell=0,binq=0,adaptive=False,inject=0,boost=0,anchor=0):
    c=8*q+4
    if mode=='ideal':
        # Fuzzy rounding only used in the control. Correct every integer
        # comparison by squaring scaled integers in 128-bit arithmetic if
        # the reference is within 1e-6 of an integer.
        z=(c*c/np.sqrt(n)-c)*32768
        D=np.ceil(z).astype(np.int64)-1
        for i in np.flatnonzero(abs(z-np.rint(z))<1e-6):
            a=int(round(z[i]));ci=int(c[i]);ni=int(n[i])
            D[i]=a-int((a+(ci<<15))**2*ni>=(ci**4<<30))
        return D
    a=np.zeros_like(n)
    r=(n-c*c)<<f
    old=np.zeros_like(n)
    for j in range(18):
        sig=1-2*(r<0).astype(np.int64)
        w=1<<(17-j)
        nex=a+sig*w
        # One integer unit on a is 2^-15.
        if mode=='direct':
            # Exact quadratic, with a telescoping table for all higher
            # terms. This reference mode charges no speculative savings.
            val=((2*c<<15)+3*nex)*nex
            rv=(val+(1<<(29-f)))>>(30-f)
            r=((n-c*c)<<f)-rv
        else:
            if j==6:ref=sig
            # dF = (2c + 6a)w + 3*sign*w^2
            if anchor and j>anchor:
                val=((2*c<<15)+6*fixed)*w
            else:val=((2*c<<15)+6*a+3*sig*w)*w
            shift=30-f
            if adaptive and 7<=j<=15:
                extra=np.where(sig==ref,(val>>(shift-2))&1,(val>>(shift-1))&1)
            else:extra=(val>>(shift-1))&1
            r-=sig*((val>>shift)+extra)
        if j==anchor:fixed=nex
        if j==0 and boost and inject:
            old=(sig>0).astype(np.int64)
            r-=old
        if degree>=3 and (not inject or j==inject):
            t=nex if not cell else (((nex+131072)>>(18-cell))*(1<<(18-cell))-131072+(1<<(17-cell)))
            if cell:t=np.clip(t,-131072+(1<<(17-cell)),131072-(1<<(17-cell)))
            den=c if not binq else ((q>>(7-binq))<<(10-binq))+(1<<(9-binq))
            # Signed rounded cubic residual. The full products here fit int64.
            mag=np.abs(t)
            v=(mag**3+(den<<(42-f)))//(den<<(43-f))
            cor=np.where(t<0,-v,v)
            r+=-cor if mode=='direct' else old-cor
            old=cor
        a=nex
    return -a-(r>=0).astype(np.int64)
def eval_bits(x,mode='exact',idle=1,fn=None,**cfg):
    n,q,k=data(x)
    D=(fn or quad)(n,q,mode=mode,**cfg)
    overflow=(D<-(1<<17))|(D>=(1<<17))
    assert np.all(np.abs(D)<(1<<18))
    D^=np.array([0,1,2],dtype=np.int64)[np.maximum(0,k-7)]
    z,_=M.div2(q,D)
    _,P=M.quotient(z)
    U=2*P
    if idle==1:y,_=adjusted(q,U,k)
    else:y,_=main(q,U+(idle//2))
    w=observable(y,k)
    assert 0<=w.min() and w.max()<(1<<36)
    return w,overflow
def apply(w,delta):
    out=np.zeros_like(w,dtype=np.int64)
    for i in range(0,33,8):
        tab=np.zeros(256,np.int64)
        for j,k in enumerate(delta[i:i+8]):
            if k:tab+=int(k)*((np.arange(256)>>j)&1)
        out+=tab[(w>>i)&255]
    return out
S=1<<28
def tune(w,e,t,margin=None,free=False):
    ids=np.unique(np.r_[np.arange(min(255,len(w))),np.argpartition(t-np.abs(e),min(1000,len(w)-1))[:1000]])
    for r in range(30):
        A=((w[ids,None]>>np.arange(33))&1).astype(float)
        if free:A=np.column_stack([A,np.ones(len(ids))])
        B=np.r_[A,-A]
        z=np.column_stack([B,np.ones(len(B))])
        b=np.r_[t[ids]-e[ids],t[ids]+e[ids]]/S
        obj=np.zeros(z.shape[1]);obj[-1]=-1
        res=linprog(obj,A_ub=z,b_ub=b,bounds=(None,None),method='highs-ds')
        assert res.success,res.message
        sol=res.x*S
        if sol[-1]<-10:
            face=np.flatnonzero(res.ineqlin.marginals < -1e-9)
            return dict(upper_ticks_sample=float(sol[-1]),lp_failed=True,witness=[int(ids[j%len(ids)]+1)for j in face])
        d=np.rint(sol[:33]).astype(np.int64)
        bias=int(round(sol[33])) if free else 0
        err=e+apply(w,d)+bias
        a=t-np.abs(err)
        bad=np.flatnonzero(a<sol[-1]-64)
        if not len(bad):
            m=int(a.min())
            return dict(margin=m,rotation_charge=33/4*(.56*math.log2(2**64*33/(math.pi*m))+5.3)if m>0 else None,
                 failures=int((a<=0).sum()),max_ratio=float((np.abs(err)/t).max()),worst_x=int(a.argmin()+1),delta=d.tolist(),bias=bias,iterations=r+1,rows=len(w))
        if r==0 and len(bad)>20000:
            ids=np.union1d(ids,bad[np.argsort(a[bad])[:2000]])
        else:ids=np.union1d(ids,bad[np.argsort(a[bad])[:200]])
    raise ValueError('LP')
def test(limit=N,seed=5,**kwargs):
    full=limit==N
    if not full:
        x=np.unique(np.r_[np.arange(1,258),np.arange(1048576,1048832),np.arange(128,256)**2*64,np.random.default_rng(seed).integers(1,N+1,size=limit)])
    else:x=np.arange(1,N+1,dtype=np.int64)
    cache=here/'ref.npz'
    if full and cache.exists():
        a=np.load(cache)
        t=a['t'];g=a['g']
    else:
        g,t=reference(x)
        if full:np.savez(cache,t=t,g=g)
    W=np.empty_like(x);T=np.empty_like(x);n=0
    for i in range(0,len(x),65536):
        sl=slice(i,i+65536)
        w,o=eval_bits(x[sl],**kwargs)
        W[sl]=w;n+=int(o.sum())
        T[sl]=((w.astype(np.uint64)<<28)+(offset(x[sl]).astype(np.uint64)<<61)-g[sl]).view(np.int64)
    est=T+apply(W,fit()['delta'])+fit()['bias']
    rep=dict(rows=len(x),extended_D=n,old_fails=int((np.abs(est)>=t).sum()),old_max=float(np.max(np.abs(est)/t)),old_worst=int(x[np.argmax(np.abs(est)/t)]),old_cases=x[np.abs(est)>=t][:30].tolist())
    tuned=tune(W,T,t)
    if 'witness' in tuned:tuned['witness']=[int(x[i-1])for i in tuned['witness']]
    rep['tuned']=tuned
    if tuned.get('lp_failed'):
        free=tune(W,T,t,free=True)
        if 'witness' in free:free['witness']=[int(x[i-1])for i in free['witness']]
        rep['relaxed']=free
    return rep
if __name__=='__main__':
    out={}
    for cfg in [dict(mode='ideal'),dict(mode='direct'),dict(mode='finite',adaptive=True),dict(mode='finite',degree=2),dict(mode='finite',adaptive=True,inject=6,cell=6,binq=3)]:
        key=str(cfg)
        rep=test(**cfg)
        out[key]=rep
        print(key,rep['old_fails'],rep['old_max'],rep['extended_D'],{k:v for k,v in rep['tuned'].items()if k not in ('delta','witness')},rep.get('relaxed',{}).get('upper_ticks_sample'),flush=True)
        (here/'screen.json').write_text(json.dumps(out,indent=2)+'\n')

