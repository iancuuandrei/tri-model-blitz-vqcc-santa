# SPDX-License-Identifier: Apache-2.0
"""A rank-one completion at a dropped leading pair. Applies only to a declared domain."""
from inverted import *
from orientation import zeros,root,M,inv
def g3(b,c,u,v,summary,stats,depth=0):
    # Euclidean matrix on normalized pairs. One auxiliary row in the kernel
    # may be consumed. No event position is supplied as a control.
    n=len(c);N=c.shape[1];r=zeros(n,N);s=zeros(n,N)
    if not n:return r,s
    assert b[-1].all() and len(b)==n+1
    if n>=3:
        ids=np.flatnonzero((c[-1]==0)&(c[-2]==0)&(c[-3]!=0))
        if len(ids):
            sa=j.first(b[:,ids]);sc=j.first(c[:,ids])
            assert (sa>0).all() and (sa<=sc).all(),('bad val',n,sa,sc)
            assert np.all(summary[ids]==0),('two repairs',n)
            summary[ids]=n
            c=c.copy();c[:,ids]^=b[1:,ids]
            stats['repaired_'+str(n)]+=len(ids)
            assert not b[0,ids].any()
            assert np.all(j.first(c[:,ids])+1==sa)
    for d,ii in groups(j.degree(c)):
        B=b[:,ii]
        if d<0:
            assert not B[:-1].any() and not u[:,ii].any() and not v[:,ii].any()
            continue
        k=n-d;C=c[:d+1,ii];R=j.rem(B,C)
        assert k<=2,(n,k)
        # Compare with an independent Bezout equation below, not with a second
        # invocation of the same inverse. Leading quotient of B/C changes by
        # a constant under B <- B+C. The central Gram block is invariant.
        def advance(x):
            f,z=j.divide_one(x,C)
            return f[::-1],z
        def append(y,f):
            impact=j.prod(C[::-1],y)[d:] if d else zeros(0,len(B[0]))
            z=j.ag.solve(j.cut(impact,k),C[::-1],k)
            return j.ag.solve(f^j.series(B[::-1],z,k),B[::-1],k)
        f,x=advance(u[:,ii]);g,y=advance(v[:,ii])
        nxt=C.copy();nxt[:d]^=R
        active=summary[ii].copy()
        p,q=g3(nxt,R,x,y,active,stats,depth+1)
        summary[ii]=active
        r[:,ii]=np.vstack((p,append(p,f)))
        s[:,ii]=np.vstack((q,append(q,g)))
    return r,s
def solve(d,p):
    x=root[d];a=x[::2];b=x[1::2]
    w=root[p];top=M(w[-1],inv[b[-1]]);u=w[:34:2]^M(b[:-1],top);v=w[1:34:2]
    repair=zeros(d.shape[-1]);stats=Counter()
    r,s=g3(b,j.rem(a,b),u,v,repair,stats)
    xx,yy=j.apply_pair(a,b,r,s)
    eq(u,xx);eq(v,yy)
    # Independent return, not relying on the chosen section of the kernel.
    eq(tw.apply_twisted(a,b,r),u);eq(tw.apply_twisted(a,b,s),v)
    out=zeros(35,d.shape[-1]);out[:34:2]=s;out[1:34:2]=r;out[-1]=top
    k=j.dw.apply(d,out)
    orig,l=tw.backward(d,k);eq(orig,p);eq(l,out)
    return k,repair
def fresh():
    h=read25('further')['examples']
    assert len(h)==5
    ds=[];ps=[];meta=[]
    for row in h:
        x=np.array(row['roots'],np.int32)
        z=inv[x]
        y=M(np.arange(1,len(x)+1,dtype=np.int32),x)
        for _ in range(70):y=M(y,x)
        raw=zeros(70,1)
        y0=y.copy()
        for u in range(70):
            y=M(y,z)
            raw[u]=np.bitwise_xor.reduce(y)
        d,p,k,h,fg,restored=P.one(raw)
        eq(raw,restored)
        eq(M(tw.locator(z[:,None]),d[35]),d)
        ds.append(d);ps.append(p);meta.append((z,M(y0,z)))
    return np.hstack(ds),np.hstack(ps),meta
def evaluate(f,z):
    out=zeros(len(z))
    for c in f[::-1]:out=M(z,out)^c
    return out
def actual():
    d,p,meta=fresh()
    k,repair=solve(d,p)
    assert (repair>0).all()
    for i,(z,want) in enumerate(meta):
        eq(evaluate(d[:,i],z),zeros(len(z)))
        eq(evaluate(k[:,i],z),want)
    print('VERIFIED triple clocks',repair.tolist(),flush=True)
    return d,p,k,repair,meta
def main():
    d,p,k,repair,meta=actual()
    print('VERIFIED actual',d.shape[1],flush=True)
if __name__=='__main__':main()
