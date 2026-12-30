# SPDX-License-Identifier: Apache-2.0
"""A bijective recent moment chart. Word reference, not a cheap chart exchange."""
from local6 import *
sys.path.insert(0,str(HERE6/'chair'))
from recent import OFFSETS,chart
from tree_ranks import append

def dual(A,B):
    # Reverse all partial quotients at the two ends of the same chain.
    # A and B here use increasing z coefficients, including high zeros.
    a,b=A,B
    u=homogeneous(A.shape[1]);v=u[:0]
    for i in range(len(B),0,-1):
        assert len(b)==i and b[0].all()
        w=I[b[0]]
        L=mul(a[0],w)
        M=mul(a[1]^(mul(b[1],L) if i>=2 else 0),w)
        q=a[2:].copy()
        if i>=2:q^=mul(M,b[1:])
        if i>=3:q[:-1]^=mul(L,b[2:])
        y=blank(len(u)+1,A.shape[1])
        y[:-1]^=mul(L,u);y[1:]^=mul(M,u)
        if len(v):y[2:]^=v
        u,v=y,u
        a,b=b,q
    assert (a==1).all() and not len(b)
    eq(u,A)
    return v

def to_recent(A,B):
    V=dual(A,B)
    s=ag.solve(cut(V,2*len(B)),A,2*len(B))
    return chart(s,A)[0]
def from_recent(A,R):
    m=len(R);N=R.shape[1]
    deg=m-np.argmax(A[::-1]!=0,axis=0)
    out=blank(2*m,N)
    for p in np.unique(deg):
        p=int(p);l=m-p
        mask=deg==p
        a=A[:p+1,mask];v=R[:,mask]
        t=blank(2*m,v.shape[1])
        t[:l]=v[:l];t[m+l:]=v[l:]
        iv=I[a[p]];assert iv.all()
        if p:
            for j in range(2*m-1,m-1,-1):
                t[j-p]=mul(iv,np.bitwise_xor.reduce(mul(a[:p],t[j+1-p:j+1][::-1]),axis=0))
        out[:,mask]=t
    V=blank(m,N)
    for j in range(m):V[j:]^=mul(A[j],out[:m-j])
    return dual(A,V),out

def ranks(m,v):
    a,b=rows6(v,m)
    s=v['S'];r,_=chart(s,a);_,_,e=head6(s,m,a,b)
    def common(tail):
        p={}
        append(p,np.vstack((a,tail,I[a[:1]])).astype(np.uint16))
        def add(*blocks):
            h=p.copy()
            for u in blocks:append(h,u.astype(np.uint16))
            return len(h)
        rb,rr,joint=add(b),add(r),add(b,r)
        assert joint-rb==joint-rr==12*m
        return dict(B=rb,R=rr,joint=joint,delta=joint-rb)
    return dict(raw=common(s[2*m:]),projected=common(np.vstack((e,s[2*m+4:]))))

def boundary_test(m):
    # Exercise every possible degree p including 0. A has constant 1.
    # Here only the linear recurrence bijection is tested. Arbitrary
    # (A,V) need not be a valid regular trajectory.
    rng=np.random.default_rng(m);N=m+1
    a=np.zeros((N,N),np.int32)
    a[0]=1
    for p in range(1,N):
        a[1:p+1,p]=rng.integers(1,4096,size=p)
    V=rng.integers(0,4096,size=(m,N),dtype=np.int32)
    S=ag.solve(cut(V,2*m),a,2*m)
    r,deg=chart(S,a)
    eq(deg,np.arange(N))
    # One deterministic vector for each degree, supplementing real lanes.
    for p in range(N):
        l=m-p
        assert np.array_equal(r[:l,p],S[:l,p])
        assert np.array_equal(r[l:,p],S[m+l:,p])
        x=r[:,p].copy()
        y=np.zeros(2*m,dtype=np.int32);y[:l]=x[:l];y[m+l:]=x[l:]
        if p:
            for i in range(2*m-1,m-1,-1):
                y[i-p]=mul(I[a[p,p]],np.bitwise_xor.reduce(mul(a[:p,p],y[i+1-p:i+1][::-1])))
        eq(y,S[:,p])
    return N
def main():
    src=data6()
    ids=np.flatnonzero(src[:102400,70]==35)[:2048]
    assert len(ids)==2048
    block=src[ids].T.astype(np.int32)
    v=dict(S=block[:70],level=block[70],f=block[71:].reshape(35,2,-1))
    fast='--fast' in sys.argv
    stats={}
    for m in ((7,19,33) if fast else OFFSETS):
        w=ranks(m,v)
        n=0;z=0;dmax=0;counts={};hist=Hs('B','R','restored')
        for pos,x in pieces(src[102000:] if fast else src,4096):
            sel=x[70]>=m
            if not sel.any():continue
            u=x[:,sel]
            a,b=rows6(dict(level=u[70],f=u[71:].reshape(35,2,-1)),m)
            want,deg=chart(u[:70],a)
            r=to_recent(a,b);eq(r,want)
            q,s=from_recent(a,r)
            eq(s,u[:2*m]);eq(q,b)
            n+=r.shape[1];z+=pop(deg<m);dmax=max(dmax,int((m-deg).max()))
            for h,y in zip(hist.values(),(q,r,s)):h.update(canonical_bytes(y))
            for cohort,sl in COHORTS.items():
                if cohort=='all':continue
                bits=sel[slice(max(0,(sl.start or 0)-pos),max(0,(sl.stop or len(src))-pos))]
                counts[cohort]=counts.get(cohort,0)+pop(bits)
        if not fast:
            for k,val in counts.items():assert val==rec6('tape')['VERIFIED']['cohorts'][k]['hits'][str(m)]
        stats[m]=dict(units=n,rank=w,cohorts=counts,defects=z,max_defect=dmax,
            degree_models=boundary_test(m),hashes=hexes(hist),failed=0)
        print('VERIFIED',m,n,z,dmax,w['raw']['delta'],w['projected']['delta'],flush=True)
    total=sum(2*(e['rank']['raw']['delta']+e['rank']['projected']['delta']) for e in stats.values())
    done6('exchange',dict(sites=stats,readout_rank_sample=len(ids),sample_sha=sha(ids.astype('<u4')),
         extra_multiplicative_bits_if_separate=total,scope='Two exact word conversions A,B <-> A,R and raw prefix. Rank witnesses on the 2,048 first fully regular weighted paths, both sides of each E port.'),
         dict(Q=None,gate_T=None,HMR=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
