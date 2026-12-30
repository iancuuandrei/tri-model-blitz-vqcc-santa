# SPDX-License-Identifier: Apache-2.0
"""Integer rounding of a sparse parity polynomial inside certified cells."""
from curve_fit import *
from scipy.optimize import least_squares
def score(u,l,r):
    violation=np.maximum(np.maximum(l-u,u-r),0)
    return (violation*violation).sum(-1)
def study(n=8,mode='allowed',lim=1):
    l,r=bounds(n,mode,lim);terms=basis(n,3)
    mat=matrix(np.arange(1<<n),terms).astype(np.int32)
    y=(l+r)/2;k=mat.shape[1];center=2*mat-1
    e=(center.T@y)/len(y)
    coeff=e*2;coeff[0]=(e[0]-sum(e[1:]))
    # integer local search in the basis of Walsh parities
    order=np.argsort(-abs(coeff));pos=order[order!=0]
    best=10**9
    for cnt in [14,18,22,26,34,40,52,68,92]:
        hit=np.r_[0,pos[:cnt]]
        M=mat[:,hit].copy()
        cc=coeff[hit].copy();cc[0]=y.mean()-cc[1:].sum()/2
        g=np.rint(cc).astype(int);v=M@g
        for _ in range(45):
            # One up or down on a parity and optionally on its complement.
            shifts=np.r_[M.T,-M.T,1-M.T,M.T-1]
            ss=score(v+shifts,l,r)
            idx=ss.argmin()
            if ss[idx]>=score(v,l,r):break
            block,j=divmod(idx,len(hit))
            g[j]+=[1,-1,-1,1][block];g[0]+=[0,0,1,-1][block];v+=shifts[idx]
        assert np.array_equal(v,M@g)
        s=score(v,l,r)
        res=np.clip(v,l,r)-v
        print(n,mode,cnt,s,np.count_nonzero(g),np.unique(res,return_counts=True),flush=True)
        if s<best:
            best=s
            save('round_'+mode+'.json',dict(terms=[terms[i]for i in hit],weights=g.tolist(),correction=res.tolist()))
if __name__=='__main__':
    for mode in ('allowed','unfrozen'):study(mode=mode)
