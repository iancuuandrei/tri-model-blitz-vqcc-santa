# SPDX-License-Identifier: Apache-2.0
"""Exact finite phase fit by row generation and rational dual bounds. Single CPU only."""
from words import *
import highspy
from angles import solve as sqsolve
from angles import WITNESS
SCALE=1<<28
def weights(B,r):
    """Solve B.T y = r for a tall full row rank B. B may have redundant columns."""
    sel=[];mat={}
    for i,c in enumerate(B.T):
        # fast modular test first
        p=2147483647
        v=c.astype(I)%p
        for k,rw in mat.items():
            if v[k]:v=(v-v[k]*rw)%p
        if not v.any():continue
        k=int(np.flatnonzero(v)[0]);v=v*pow(int(v[k]),p-2,p)%p
        sel.append(i);mat[k]=v
        if len(sel)==len(B):break
    assert len(sel)==len(B),(len(sel),len(B))
    ys=sqsolve(B[:,sel].T,r[sel])
    assert all(sum(ys[i]*int(x) for i,x in enumerate(col))==int(y) for col,y in zip(B.T,r))
    return ys
def solve_lp(W,e,tol,p,exact=False,free=False):
    # W is a bit-coded selector. e is phase error before per-variable adjustment.
    # +/- B*d + margin <= tolerance -/+ e
    n=len(W)
    B=((W[:,None].view(np.uint64)>>np.arange(p,dtype=U))&1).astype(np.int32)
    if free:B=np.column_stack([B,np.ones(n,np.int32)])
    A=np.empty((2*n,B.shape[1]+1),np.int32)
    A[:n,:-1]=B;A[n:,:-1]=-B;A[:,-1]=1
    rhs=np.r_[tol-e,tol+e]
    h=highspy.Highs()
    h.setOptionValue('output_flag',False)
    h.setOptionValue('threads',1);h.setOptionValue('parallel','off')
    h.setOptionValue('solver','simplex')
    h.setOptionValue('presolve','off')
    h.setOptionValue('primal_feasibility_tolerance',1e-9)
    h.setOptionValue('dual_feasibility_tolerance',1e-9)
    C=A.shape[1]
    h.addCols(C,np.r_[np.zeros(C-1),1.0],np.full(C,-1e5),np.full(C,1e5),0,np.zeros(C+1,np.int32),np.empty(0,np.int32),np.empty(0,float))
    h.setMaximize()
    nz,ix=np.nonzero(A)
    h.addRows(2*n,np.full(2*n,-highspy.kHighsInf),rhs.astype(float)/SCALE,len(ix),np.searchsorted(nz,np.arange(2*n+1)).astype(np.int32),ix.astype(np.int32),A[nz,ix].astype(float))
    h.run()
    if h.getModelStatus()!=highspy.HighsModelStatus.kOptimal:raise ValueError(h.getModelStatus())
    s=h.getSolution()
    dy=np.array(s.row_dual);active=np.flatnonzero(dy>1e-9)
    point=np.array(s.col_value)*SCALE
    d=dict(upper=float(point[-1]),mods=np.rint(point[:-1]).astype(I),active=active%n)
    if exact:
        r=np.r_[np.zeros(C-1,np.int32),np.int32(1)]
        ys=weights(A[active],r)
        assert all(y>0 for y in ys) and sum(ys)==1
        val=sum(int(rhs[i])*y for i,y in zip(active,ys))
        assert abs(float(val)-point[-1])<10
        d.update(bound=str(val),dual=[(int(i%n),int(i<n)*2-1,str(y)) for i,y in zip(active,ys)])
        # Use the exact basic solution of a non-degenerate face, if fully specified.
        ba=h.getBasis()
        act=np.array([i for i,j in enumerate(ba.row_status) if j==highspy.HighsBasisStatus.kUpper],I)
        if len(act)==C:
            sol=sqsolve(A[act],rhs[act])
            assert sol[-1]==val
            d.update(mods=np.array([round(x) for x in sol[:-1]],I),support=[(int(i%n),int(i<n)*2-1) for i in act])
    return d

def subset_sum(x,v):
    # Byte pieces avoid constructing a 3.13M x columns matrix.
    y=np.zeros(len(x),dtype=I)
    for i in range(0,len(v),8):
        t=np.zeros(256,I)
        for j,c in enumerate(v[i:i+8]):t[(np.arange(256)>>j)&1!=0]+=int(c)
        y+=t[((x>>i)&255).astype(np.uint8)]
    return y
def worst_rows(s,k):
    if k>=len(s):return np.arange(len(s))
    return np.argpartition(s,k)[:k]
def full_fit(W,e,tol,p,starter,free=False,stop=-math.inf,steps=50):
    chosen=np.unique(np.array(starter,I))
    for it in range(steps):
        d=solve_lp(W[chosen],e[chosen],tol[chosen],p,False,free)
        if d['upper']<stop:
            return dict(rejected=True,bound_float=d['upper'],n=len(chosen))
        v=d['mods']
        s=tol-np.abs(e+subset_sum(W,v[:p])+(v[-1] if free else 0))
        if s.min()>=d['upper']-32:
            d=solve_lp(W[chosen],e[chosen],tol[chosen],p,True,free)
            v=d['mods']
            s=tol-np.abs(e+subset_sum(W,v[:p])+(v[-1] if free else 0))
            out=dict(rejected=False,min_margin=int(s.min()),min_x=int(s.argmin()+1),failures=int((s<0).sum()),inputs=len(W),
                     bound=d['bound'],mods=v.tolist(),iterations=it+1,rows=len(chosen),
                     dual=[[int(chosen[j])+1,sign,wt] for j,sign,wt in d['dual']])
            if 'support' in d:out['support']=[[int(chosen[j])+1,sign] for j,sign in d['support']]
            return out
        add=worst_rows(s,100)
        chosen=np.unique(np.r_[chosen,add])
    raise ValueError('not converged')
def base_errors(w):
    # nominal W*2^28 + octant. Known offset and all integer wrap choices frozen.
    t=refs()
    z=(w['W']<<28)+(w['oct'].astype(U)<<61)
    e=(z-t[:,0]).view(I)
    tol=t[:,1].view(I)
    return e,tol
def critical(w,e,tol,n=900):
    # choose rows on both sides, plus all small x to constrain the highest columns
    W=w['W']
    cfg=config('root');d=np.array(cfg['delta'],I)
    err=e+subset_sum(W,d)
    assert (tol-np.abs(err)).min()==58713142
    keys=list(range(255))+[x-1 for x in WITNESS]
    for ef in (err,err-(W&1).view(I)*cfg['angles'][0]+cfg['angles'][0]//2):
        for s in (-1,1):
            t=tol-s*ef
            keys+=worst_rows(t,n).tolist()
    return np.unique(keys)
def test():
    w=get()
    err,tol=base_errors(w)
    start=critical(w,err,tol,96)
    W=w['W']
    d=full_fit(W,err,tol,33,start)
    print('original',d['bound'],d['min_margin'],d['iterations'])
    assert d['min_margin']==58713142
    z=full_fit(W,err,tol,33,start,free=True)
    print('free intercept',z['bound'],z['min_margin'])
    write('phase_basis69',dict(original=d,plus_intercept=z))
if __name__=='__main__':test()
