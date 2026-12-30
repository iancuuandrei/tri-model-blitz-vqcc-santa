# SPDX-License-Identifier: Apache-2.0
"""All 35 degrees from the 70 moments. Only forward and reverse word states
are used as inputs. No availability assumption for consumed S or step data.
Exact arithmetic on words. No T/width claim for the chart conversions."""
from local6 import *
from hwalk import undo_rows
CUTS6=tuple(range(7,35,2))
def mirror(A,B):
    # Reverse all partial quotients at the two ends of the same chain.
    # A and B here use increasing z coefficients, including high zeros.
    ix=np.arange(A.shape[1]);out=np.zeros_like(B)
    a,b=A,B
    u=homogeneous(A.shape[1]);v=u[:0]
    for i in range(len(B),0,-1):
        assert len(b)==i
        keep=b[0]!=0
        if not keep.all():
            bad=ix[~keep]
            for ii,D,Q,F,V in undo_rows(A[:,bad],B[:,bad],0):
                eq(F,A[:,bad[ii]])
                out[:,bad[ii]]=V
            if not keep.any():return out
            a,b,u,v=a[:,keep],b[:,keep],u[:,keep],v[:,keep];ix=ix[keep]
        w=I[b[0]]
        L=mul(a[0],w)
        M=mul(a[1]^(mul(b[1],L) if i>=2 else 0),w)
        q=a[2:].copy()
        if i>=2:q^=mul(M,b[1:])
        if i>=3:q[:-1]^=mul(L,b[2:])
        y=blank(len(u)+1,len(ix))
        y[:-1]^=mul(L,u);y[1:]^=mul(M,u)
        if len(v):y[2:]^=v
        u,v=y,u
        a,b=b,q
    assert (a==1).all() and not len(b)
    eq(u,A[:,ix])
    out[:,ix]=v
    return out


def transfer(z,lev,k,back,stats):
    # k already serviced. m may be smaller than k. E retained at length
    # n-2m, and the next four physically separate registers hold T or E_new.
    n=2*k
    for m,sel in groups(lev):
        ix=np.arange(len(lev))[sel]
        if not back:
            stats['joins']+=len(ix);stats['partial']+=int(m<k)*len(ix)
        if not m:continue
        a,b,e=ag.decode(z[:n+1,sel],m)
        assert len(e)==n-2*m
        V=mirror(a,b)
        assert len(V)==m
        rhs=blank(n,len(ix));rhs[:m]=V;rhs[2*m:]=e
        s=ag.solve(rhs,a,n)
        deg=m-np.argmax(a[::-1]!=0,axis=0)
        if not back:stats['defective']+=pop(deg<m)
        R=np.where(np.arange(m)[:,None]<m-deg,s[:m],s[n-m:])
        # Projection consumes only (A,R) and the four fresh words.
        old=z[n+1:n+5,ix]
        w=blank(4,len(ix))
        for j in range(min(m,4)):
            w[j]=np.bitwise_xor.reduce(mul(a[j+1:],R[j:][::-1]),axis=0)
        if back:
            y=ag.solve(old^w,a,4)
        else:
            y=prod(a[:4],old)[:4]^w
        z[n+1:n+5,ix]=y
        # The inverse chart sees only A, R and the unchanged e, never T.
        # Assertions against prior values below are outside the algorithm.
        restored=blank(n,len(ix))
        for p in np.unique(deg):
            p=int(p);l=m-p;hit=deg==p
            a1=a[:p+1,hit];v=R[:,hit];rhs=blank(n,v.shape[1])
            rhs[2*m:]=e[:,hit]
            t=blank(n,v.shape[1]);t[:l]=v[:l];t[n-p:]=v[l:]
            inv=I[a1[p]]
            for j in range(n-1,m-1,-1):
                u=rhs[j]
                if p:u=u^np.bitwise_xor.reduce(mul(a1[:p],t[j+1-p:j+1][::-1]),axis=0)
                t[j-p]=mul(inv,u)
            restored[:,hit]=t
        W=blank(m,len(ix))
        for j in range(m):W[j:]^=mul(a[j],restored[:m-j])
        recovered=mirror(a,W)
        eq(s,restored);eq(W,V);eq(b,recovered)
        z[:n+1,ix]=ag.encode(a,recovered,e)

def advance(z,lev,lo,b,back,stats):
    # The next h is the first nonzero among the still consumable slots.
    # After an early stop, complete zero pairs are preserved.
    window=z[:2*b+1]
    if back:
        for i in range(b,lo,-1):
            ids=np.flatnonzero(lev==i)
            if not len(ids):continue
            a,q,e=ag.decode(window[:,ids],i)
            for u,sub in groups(first(q)):
                h=u+1;assert h<=i
                cells=ids[sub]
                vals=ag.backward(a[:,sub],q[:,sub],e[:,sub],h)
                window[:,cells]=ag.encode(*vals);lev[cells]=i-h
        return
    for i in range(b):
        ids=np.flatnonzero(lev==i)
        if not len(ids):continue
        d,q,e=ag.decode(window[:,ids],i)
        for u,sub in groups(first(e[:b-i])):
            h=u+1
            if i+h>b:continue
            assert i+h>lo
            cells=ids[sub]
            vals=ag.forward(d[:,sub],q[:,sub],e[:,sub],h)
            window[:,cells]=ag.encode(*vals);lev[cells]=i+h
            stats['jump_'+str(h)]+=len(cells)

def run(src):
    hs=Hs('input','final_DQ_sha','retained_scale','gauge_normal')
    stats=collections.Counter()
    for pos,x in pieces(src,4096):
        s=x[:70].copy()
        z=np.vstack((homogeneous(s.shape[1]),s))
        lev=np.zeros(z.shape[1],np.int32)
        advance(z,lev,0,7,False,stats)
        for k in CUTS6:
            transfer(z,lev,k,False,stats)
            advance(z,lev,k,k+2,False,stats)
        final=ag.unscale(z)
        deg=degree_code(final[1:]);eq(lev,deg)
        z=ag.unscale(final,True)
        for k in CUTS6[::-1]:
            advance(z,deg,k,k+2,True,stats)
            transfer(z,deg,k,True,stats)
        advance(z,deg,0,7,True,stats)
        assert not deg.any() and (z[0]==1).all()
        eq(z[1:],s)
        for h,a in zip(hs.values(),(z[1:],final[1:],final[:1],final)):
            h.update(canonical_bytes(a))
    return dict(rows=len(src),stats=dict(stats),**hexes(hs),forward_errors=0,reverse_errors=0)
def main():
    fast='--fast' in sys.argv
    ref=rec5('raw35')['VERIFIED']['cohorts']
    out={}
    for tag in ('directed','historical','weighted'):
        src=data6()[COHORTS[tag]]
        if fast and tag=='weighted':src=src[99000:100000]
        r=run(src)
        if not fast or tag!='weighted':
            for key in ('input','final_DQ_sha','retained_scale','gauge_normal','rows'):
                assert ref[tag][key]==r[key],(tag,key)
        assert r['stats']['joins']==14*len(src)
        out[tag]=r
        print('VERIFIED',tag,r['rows'],r['stats'],flush=True)
    done6('path35',dict(cohorts=out,scope='End to end word update and inverse through all 35 degrees. No input history, supplied flags or supplied degree at inverse. Cross-checked with round 05 at the scaled and normalized endpoints.'),
         dict(Q=None,gate_T=None,HMR=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
