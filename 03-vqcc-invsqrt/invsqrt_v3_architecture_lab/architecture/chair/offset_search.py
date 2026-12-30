"""Calibrate global phase through complementing fine selectors and a direct T.
Only numerical words from the source oracle are used. No public artifacts."""
import os,sys,json,math,hashlib,time
from pathlib import Path
here=Path(__file__).resolve().parent
key=Path(r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13')
for env in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[env]='1'
sys.path.insert(0,str(key))
import numpy as np
from scipy.optimize import linprog
from oracle import config,words
from numeric import reference
from exception import offset
from router import observable
from angles import WITNESS
N=3133452
def collect():
    cfg=config('root')
    W,E,T=np.empty(N,np.int64),np.empty(N,np.int64),np.empty(N,np.int64)
    F=here/'numerical.npz'
    if F.exists():
        r=np.load(F)
        assert r['sha']==hashlib.sha256((key/'output/invsqrt.kmb').read_bytes()).hexdigest()
        return r['W'],r['E'],r['T']
    for i in range(0,N,65536):
        sl=slice(i,min(i+65536,N))
        x=np.arange(i+1,sl.stop+1,dtype=np.int64)
        k,q,p,u,y,r=words(x,'root')
        w=observable(y,k)
        target,tol=reference(x)
        W[sl]=w&((1<<33)-1)
        E[sl]=((w.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)-target).view(np.int64)
        T[sl]=tol
    vo=apply(W,cfg['delta'])
    assert (T-np.abs(E+vo)).min()==cfg['margin']
    np.savez(F,W=W,E=E,T=T,sha=hashlib.sha256((key/'output/invsqrt.kmb').read_bytes()).hexdigest())
    return W,E,T
def apply(w,delta):
    out=np.zeros_like(w,dtype=np.int64)
    for i in range(0,33,8):
        tab=np.zeros(256,np.int64)
        for j,k in enumerate(delta[i:i+8]):
            tab+=int(k)*((np.arange(256)>>j)&1)
        out+=tab[(w>>i)&255]
    return out
S=2**28
def run():
    w,e,t=collect()
    base=np.array(config('root')['delta'],np.int64)
    def slack(de,bias):return t-np.abs(e+apply(w,de)+int(bias))
    sc=slack(base,0)
    pool=np.unique(np.r_[np.array(WITNESS)-1,np.argpartition(sc,2000)[:2000],np.arange(255)])
    print('positive control',sc.min(),len(pool),int(sc[pool].max()),flush=True)
    records=[]
    def solve_for(mask,trial):
        nonlocal pool
        free=mask<0
        m=np.zeros(33,np.int64) if free else ((mask>>np.arange(33,dtype=np.int64))&1)
        C=0 if free or not mask else (1<<33)-mask
        ids=pool
        for ri in range(20):
            A=(((w[ids,None]>>np.arange(33))&1)-m).astype(float)
            if free:A=np.column_stack([A,np.ones(len(ids))])
            B=np.r_[A,-A]
            z=np.column_stack([B,np.ones(len(B))])
            b=np.r_[(t[ids]-e[ids])/S-C,(t[ids]+e[ids])/S+C]
            result=linprog(-np.eye(1,z.shape[1],z.shape[1]-1)[0],A_ub=z,b_ub=b,bounds=(None,None),method='highs-ds',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
            assert result.success,result.message
            sol=result.x*S
            if ri==0 and not free and sol[-1]<37825870:return dict(mask=int(mask),cap=float(sol[-1]),screen=len(ids))
            d=np.rint(sol[:33]).astype(np.int64)
            bias=int(round(sol[33])) if free else int(S*C-np.dot(d,m))
            a=slack(d,bias)
            bad=np.flatnonzero(a<sol[-1]-30)
            if not len(bad):
                marg=result.ineqlin.marginals
                active=np.flatnonzero(abs(result.slack)<1.e-7)
                xs=[(int(ids[int(h)%len(ids)]+1),1 if h<len(ids) else -1,round(float(marg[h]),10))for h in active]
                print(trial,mask,'r',ri,'max',round(sol[-1],3),'m',int(a.min()),'bias',bias,'weights',len(xs),'charged',flush=True)
                pool=np.union1d(pool,ids)
                return dict(mask=int(mask),bound=float(sol[-1]),margin=int(a.min()),bias=bias,delta=d.tolist(),witness=xs)
            new=bad[np.argsort(a[bad])[:200]]
            ids=np.union1d(ids,new)
        raise ValueError('did not converge')
    r0=solve_for(-1,'free')
    records.append(r0)
    assert r0['margin']>=sc.min()-15
    est=(sum(r0['delta'])+r0['bias'])/S-1
    print('offset cycle position',est,flush=True)
    for t0 in [0]+sorted(range(1,151),key=lambda j:abs(j-est)):
        r=solve_for((1<<33)-1-t0 if t0 else 0,t0)
        records.append(r)
    (here/'offsets.json').write_text(json.dumps(records,indent=2)+'\n')
    print('best',sorted(((r.get('margin',r.get('cap')),r['mask'])for r in records[1:]),reverse=True)[:6])
if __name__=='__main__':run()
