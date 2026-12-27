"""Longer paired cold pilot on the three most relevant cases. One CPU thread.
At the end, re-read every error against full raw M. Exact projection for distinct rays.
Any slot sharing a one-body ID has zero coefficient and no training influence."""
from polar2 import *
from geometry import span
from ties2 import beam
from piggy2 import masses
from scipy.linalg import cholesky,solve_triangular
from heapq import heappush,heappop
import gc
def huff(weights):
    pool=[]
    for j,w in enumerate(weights):heappush(pool,(w,j,[]))
    while len(pool)>1:
        a,p,x=heappop(pool);b,q,y=heappop(pool)
        if p>q:p,q,x,y=q,p,y,x
        heappush(pool,(a+b,p,[(p,q)]+x+y))
    return np.array(pool[0][2],int)
def check(U,w,ids,M,ct):
    Y=np.concatenate([a.T@rows(U[idx]) for a,idx in zip(w,ids)]).reshape(len(w),w.shape[2],-1)
    tot=np.zeros((len(U),len(i)));solo=np.zeros(len(U))
    for g in range(len(w)):
        valid=ids[g]>=0
        ix=ids[g,valid];F=w[g,valid]@Y[g]
        tot[ix]+=F;solo[ix]+=np.sum(F*F,axis=1)
    m=np.sum(tot*tot,axis=1)
    print('gain',np.quantile(m/solo,[.1,.5,.9]),'aggregate',m.sum()/solo.sum())
    del tot
    E=huff(m@(U**2))
    t=np.rint(encode(U,E)*64/np.pi).astype(int)%128
    b=beam(U,E)
    V=decode(t,E);Z=decode(b,E)
    print('topological beam',ct,'edits',np.sum(b!=t),'action',m@masses(U,E).sum(1)/m.sum(),flush=True)
    for name,X in [('cont',U),('near',V),('beam',Z)]:
        def fit():
            W=np.zeros_like(w)
            for g in range(len(ids)):
                valid=ids[g]>=0
                P=rows(X[ids[g,valid]])
                W[g,valid]=np.linalg.solve(P@P.T+1e-8*np.eye(len(P)),P@Y[g].T)
            return W
        e0=evaluate(X,w,ids,M)
        er=evaluate(X,fit(),ids,M)
        print(name,'raw/refit/out',round(e0,7),round(er,7),round(span(X,M),7),flush=True)
        peak()
def exp(M,steps):
    d,S=eigh(M,subset_by_index=(len(i)-416,len(i)-1),driver='evr',check_finite=False)
    S*=np.sqrt(d);S=S[:,::-1].copy()
    models=[(13,32,(1856,),None),(26,16,(766,3456),(4,25,24)),(26,16,(1680,2112),None),(9,45,(),None)]
    if '--frontier' in sys.argv:models=[(26,16,(902,3452),(7,25,24))]
    for r,c,ms,gate in models:
        ids=compact(r,ms,gate)
        S0=S[:,:r*c]
        for mode in ['chol','polar']:
            L=pc(M,r*c) if mode=='chol' else quart(S0)
            U,w=init(L,control_rays(L,r,c),ids)
            del L
            u0=evaluate(U,w,ids,M)
            U,w=warmup(U,w,ids,S0,steps)
            print(r,c,ms,mode,len(U),steps,'before/after',u0,evaluate(U,w,ids,M),round(perf_counter()-t0,1),flush=True)
            peak()
            if mode=='polar' and (not ms or ms[0]!=1680):check(U,w,ids,M,r)
            gc.collect()
if __name__=='__main__':
    t0=perf_counter()
    M,A,g0=raw()
    exp(M,int(sys.argv[1]) if len(sys.argv)>1 else 120)
