# SPDX-License-Identifier: Apache-2.0
"""Explicit t=3 -> two-word correction from the new rows alone. No
materialized consumed H. This is a word-level cost and identity experiment."""
from common import *
from gauge_tree import ag
from chart import vdm,powrow
def middle(x,y):
    # Return coefficients l-1,l of x*y for l=len(y), len(x)=l+1.
    # Vandermonde transpose gives l+1 pairwise products. The scalar
    # maps implement fixed F2-linear changes, not additional data products.
    ell=len(y);assert len(x)==ell+1
    r=blank(2,x.shape[1])
    for p0,row in enumerate(vdm(ell+1)):
        a=np.bitwise_xor.reduce(mul(np.asarray(row,np.int32)[:,None],x),axis=0)
        b=np.bitwise_xor.reduce(mul(np.asarray(powrow(p0,ell)[::-1],np.int32)[:,None],y),axis=0)
        v=mul(a,b);r[0]^=v;r[1]^=mul(p0,v)
    eq(r,prod(x,y)[ell-1:ell+1])
    return r
def ratio(a,b):
    inv=I[b[0]];assert inv.all()
    l=mul(a[0],inv)
    return np.stack((l,mul(a[1]^mul(l,b[1]),inv)))
def direct(a,b,n0):
    # a=d3 and b=q3=d2. d1 and d0 name earlier scaled denominators.
    # The first six entries of the second row suffice to get d1 through z^3.
    f3=ratio(a,b)
    d1=a[2:6]^mul(f3[0],b[2:6])^mul(f3[1],b[1:5])
    f2=ratio(b,d1)
    d0=b[2:4]^mul(f2[0],d1[2:4])^mul(f2[1],d1[1:3])
    if n0:assert (d0[0]==1).all()
    # Coefficient order [0,1,2], computed with three field products.
    p=mul(f3[0],f2[0]);q=mul(f3[1],f2[1])
    u=np.stack((p,p^q^mul(f3[0]^f3[1],f2[0]^f2[1]),q^1))
    # r=1/a through degree 7 via r=a*r^2. First four coefficients
    # are explicit and the last four use two shared-argument contractions.
    r0=I[a[0]];r1=mul(a[1],sq(r0))
    r2=mul(a[2],sq(r0))^mul(mul(a[1],r0),r1)
    r3=mul(a[3],sq(r0))^mul(a[1],sq(r1))
    h=sq(np.stack((r0,r1,r2,r3)))
    v=blank(4,a.shape[1])
    for p0 in (0,1):v[p0::2]=middle(np.vstack((blank(1,a.shape[1]),a[p0:8:2])),h)
    # Only for independent self-checks, no direct method reads this array.
    unit=blank(8,a.shape[1]);unit[0]=1
    eq(v,ag.solve(unit,a,8)[4:])
    return middle(v,u),d0
def transition(X,a,d,eta,back):
    # In forward order add eta before multiplying through a/d.
    if back:return ag.solve(prod(d,X)[:2],a,2)^eta
    return ag.solve(prod(a,X^eta)[:2],d,2)
def run(src):
    hits={m:collections.Counter() for m in (18,28)}
    hashes=Hs('18','28')
    for pos,s in pieces(src,4096):
        w=blank(71,s.shape[1]);lev=np.zeros(s.shape[1],np.int32)
        for ids,_,d,_,q,e in packets(s):
            w[:,ids]=ag.encode(d,q,e);lev[ids]=len(q)
        for m in range(32):
            ix=np.flatnonzero(lev==m)
            if not len(ix):continue
            d,q,e=ag.decode(w[:,ix],m)
            if m in hits:
                idx=np.arange(len(ix))
                a,b,y=d,q,e[:8]
                for _ in range(3):
                    live=y[0]!=0
                    idx=idx[live]
                    if not len(idx):break
                    a,b,y=ag.forward(a[:,live],b[:,live],y[:,live],1)
                if len(idx):
                    eta,divisor=direct(a,b,m==18)
                    eq(divisor,d[:2,idx])
                    inp=e[6:8,idx]
                    result=transition(inp,a,divisor,eta,False)
                    eq(result,y);eq(transition(y,a,divisor,eta,True),inp)
                    hits[m]['active']+=len(idx)
                    hits[m]['nonzero_offset']+=pop(eta.any(axis=0))
                    hashes[str(m)].update(canonical_bytes(np.vstack((eta,divisor,y))))
            for t,sel in groups(first(e)):
                if t>=35-m:continue
                h=t+1;J=ix[sel]
                w[:,J]=ag.encode(*ag.forward(d[:,sel],q[:,sel],e[:,sel],h));lev[J]+=h
    for m in hits:hits[m]['outside_branch']=len(src)-hits[m]['active']
    return dict(rows=len(src),stats={str(m):dict(r) for m,r in hits.items()},digests=hexes(hashes),errors=0)
def main():
    src=source();table={}
    for name,x in [('directed',extras()),('historical',src[102400:]),('weighted',small(src[:102400]))]:
        y=run(x);table[name]=y;print('VERIFIED direct projection',name,y['stats'],flush=True)
    if '--fast' in sys.argv:return
    cost={}
    for m in (18,28):
        # Elide the two terms for the known initial scalar at m=18.
        counts=dict(ratios=6,d1=8,d0=2 if m==18 else 4,numerator=3,initial_reciprocal_coefficients=6,
                    two_parities=10,final_projection=4,multiply=3,divide=1 if m==18 else 3)
        cost[str(m)]=dict(products=sum(counts.values()),parts=counts,reciprocals=3 if m==18 else 4,
                          T_per_direction_without_reciprocals=42*sum(counts.values()))
    done3('direct3',dict(scope='Both directions of a two-word residual from three consecutive unit jumps starting exactly at degree 18 or 28. Other cases counted, not tested as active. Word-level only.',
        weighted=102400,historical=14,source_hash=sha(src),cohorts=table),
        dict(cost=cost,scope='Separate data products, grant reciprocals for free and use the forward transfer tariff symmetrically. No charged circuit.',
            full_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
