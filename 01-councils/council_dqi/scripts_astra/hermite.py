# SPDX-License-Identifier: Apache-2.0
"""Isolated schedule. Check whole HMR coefficient words including external masks.
Uses the pinned arithmetic primitives as black boxes, not the Kickmix runtime.
"""
from field import *
import json,random

def npstage(c,s,y,prev=None):
    """Pinned npclose with the new optional earlier reciprocal and half-mask handoff.
    No extra quantum register for the two new payments.
    """
    z=k(conj(s),y)
    c.bill(99,24)
    N=norm(s);c.hold(12);c.bill(42)
    a=ks(z,cj6(N));c.bill(2*42,12)
    C=n6(N); c.hold(6); c.bill(15)
    W=gi(C); c.bill(19,6)
    if prev is not None:
        inv,m,restored=prev
        # Both masks have classical target. Each scaled half is bilinear.
        c.pay(inv,f(cj6(N),enc[W]),12,True)
        c.pay(m,ks(restored,N),24)
    qq=quarters(a)
    out=joinq([g(x,W) for x in qq]); c.bill(60,6)
    c.hold(-6)
    c.bill(15,6); c.hold(6)
    C2=n6(N)
    c.bill(4,6)
    c.pay(W,gi(C2),6)
    for x,p in zip(qq,quarters(out)):
        c.pay(x,g(p,C2),6)
    c.pay(C2,n6(N),6);c.hold(-6)
    c.pay(z,ks(out,N),24)
    c.pay(N,norm(s),12);c.hold(-12)
    # This term also determines the inherited phase discrepancy if s=0 and y!=0.
    return out, y^k(s,out)

def sequential(s,a,U,V):
    c=Check()
    z=k(conj(s),U); c.bill(99,24)
    n=norm(s); c.hold(12);c.bill(42)
    inv=fi(n);c.bill(64,12)
    u=ks(z,inv);c.bill(84,12)
    c.hold(-12)
    R=V^k(a,u); c.bill(99)
    v,defect=npstage(c,s,R,(inv,z,u))
    # After the second npstage there is an extra earlier mask for U.
    du=U^k(s,u)
    # At zero the old 739 path put its prior on V vs s*v+a*u.
    assert defect==V^k(s,v)^k(a,u)
    c.checked+=48
    c.bill(84) # same trace in both schedules
    assert c.finish()==(810,24)
    return u,v,du,defect,c

def baseline(s,a,U,V):
    p=k(s,V)^k(a,U)
    s2=k(s,s)
    u=ks(k(conj(s),U),fi(norm(s)))
    v=ks(k(conj(s2),p),sq(fi(norm(s))))
    assert p==k(s2,v) or (s==0 and U!=0)
    return u,v,U^k(s,u),V^k(s,v)^k(a,u)
def trace12(z,t):
    # Arbitrary field-linear functional from the two native coordinates to F.
    return f(t[0],z&4095)^f(t[1],z>>12)
def run():
    rng=random.Random(47910)
    r=lambda:rng.getrandbits(24)
    count=bad=coeff=zero=neg=0
    for j in range(24576):
        s=(0 if j%1024==0 else (j if j<4096 else r()))
        a,u,v,H=r(),r(),r(),r()&4095
        t=(r()&4095,r()&4095)
        U=kref(s,u)
        V=kref(s,v)^kref(a,u)
        # Interleaved arbitrary inverse inputs, including zero with nonzero payload.
        if j&1 or (not s and j%2048==0):U,V=r(),r()
        if s==0 and j%4096==1024:U=V=0
        m=baseline(s,a,U,V)
        x,y,d,e,c=sequential(s,a,U,V)
        assert m==(x,y,d,e)
        if s:
            assert x==kref(U,kipow(s))
            assert y==kref(V^kref(a,x),kipow(s))
            assert d==e==0
            if j%2==0:
                assert x==u and y==v
                h=H^trace12(kref(a,v),t)
                assert h^trace12(k(a,y),t)==H
                c.pay(u,x,24);c.pay(v,y,24)
                # Fused cell zero sees products instead of bare forward inputs.
                c.pay(kref(a,u),k(a,x),24);c.pay(kref(a,v),k(a,y),24)
        else:
            zero+=1
            if U or V:bad+=1
        coeff+=c.checked;neg+=c.neg
        count+=1
    assert neg and bad
    return dict(cases=count,zero_sources=zero,zero_sources_with_nonzero_payload=bad,
        hmr_coefficient_checks=coeff,omitted_inv_mask_bit_disagreements=neg,
        differential_errors=0,helper_peak=24,old_plus_trace=823,new_plus_trace=810,
        delta_static=8*13,scope='word-level bridge, inherited primitive contracts. At singular inputs compare only U,V defects. Old additional W defect aU may differ when s=0,U!=0, outside the forward image.')
if __name__=='__main__':print(json.dumps(run(),indent=2))

