# SPDX-License-Identifier: Apache-2.0
"""Two normalized extractor returns. Measurements are checked one coefficient at a time."""
from field import *
import json, random

def test(a,heads,Y,R):
    assert a in (1,2)
    z=4096+2*a
    q0=ka(0)^ka(2*a)
    q1=ka(2)^ka(2*a)
    def val(h):return (h&4095)^ks(z,h>>12)
    def radical(h,b):return root(h&4095)^ks(z^root(ka(2*b)),root(h>>12))
    p,A,B=map(val,heads)
    g0,g1=radical(heads[0],0),radical(heads[2],1)
    s=root(heads[1]>>12)
    # Independent reference, unscaled Wronskian recurrence.
    n,d,e=Y,1,R
    ref_steps=[(p,g0,q0,True)]
    if a==2:ref_steps.extend([(A,s,q1,False),(B,g1,q1,True)])
    for h,t,q,b in ref_steps:
        e^=kref(t,n)
        n,d=ks(d^kref(h,n),fi(q)),n
        if b:e=ks(e,fi(q))
    if not n:return None
    G=ki(n)
    href=kref(d,G);eref=kref(e,G)
    # New forward. Three plain pivot queries (one at node 1), no derivative.
    v=ks(1^k(p,Y),fi(q0))
    D0,N=Y,v
    if a==2:
        D0=ks(Y^k(A,v),fi(q1))
        N=ks(v^k(B,D0),fi(q1))
    w=ki(N)
    C,Z=k(w,D0),k(w,R)
    assert w==G and C==href and N==n and D0==d
    c=Check()
    E=Z
    if a==2:
        # w has been measured, so V and X fit in w plus the usual 24 scratch.
        V=q1^k(B,C)
        E^=ks(k(g1,C),q0)
        X=ks(C,q1)^k(A,V)
        E^=ks(V,f(s,q0))
        c.pay(w,ks(V,q0)^k(p,X),24,True)
        c.pay(X,ks(C,q1)^k(A,V),24)
        c.pay(V,q1^k(B,C),24)
    else:
        X=C
        c.pay(w,q0^k(p,X),24,True)
    E^=k(g0,X)
    scale=f(q0,q1) if a==2 else q0
    E=ks(E,fi(scale))
    assert E==eref and X==k(w,Y)
    # Unchanged second-head transform, including the zero-to-zero convention.
    off=root(C>>12)
    b2=ki(E^off);b2=k(b2,b2)
    b2r=b2
    for _ in range(23):b2r=k(b2r,b2r)
    Et=ki(b2r)^off
    assert Et==E
    # Return: use the former carry register G and one 24-bit scratch V.
    Zr=ks(Et,scale)
    if a==2:
        Vr=q1^k(B,C)
        Zr^=ks(k(g1,C),q0)
        Xr=ks(C,q1)^k(A,Vr)      # update C in place, no second C
        Zr^=ks(Vr,f(s,q0))
        Gr=ks(Vr,q0)^k(p,Xr)
        c.pay(Vr,ks(Gr^k(p,Xr),fi(q0)),24,True)
    else:
        Xr=C
        Gr=q0^k(p,Xr)
    Zr^=k(g0,Xr)
    assert (Gr,Xr,Zr)==(G,X,Z)
    Nr=ki(Gr)
    c.pay(N,Nr,24)
    yr,rr=k(Nr,Xr),k(Nr,Zr)
    assert (yr,rr)==(Y,R)
    c.pay(R,rr,24)
    # Same 218-T stream at source Nr, now on the scaled X,Z instead of C,e/n.
    c.pay(Gr,ki(Nr),24)
    c.pay(Xr,k(yr,ki(Nr)),24)
    c.pay(Zr,k(rr,ki(Nr)),24)
    # Measure Nr. Reclaim its 24 wires, use both available words as needed.
    if a==2:
        t=ks(1^k(p,yr),fi(q0))
        d2=ks(yr^k(A,t),fi(q1))
        c.pay(D0,d2,24)
        c.pay(Nr,ks(t^k(B,d2),fi(q1)),24,True)
        c.pay(d2,ks(yr^k(A,t),fi(q1)),24)
        c.pay(t,ks(1^k(p,yr),fi(q0)),24)
    else:
        c.pay(D0,yr,24)
        c.pay(Nr,ks(1^k(p,yr),fi(q0)),24,True)
    return c
def run():
    rng=random.Random(4792)
    r=lambda:rng.getrandbits(24)
    results={}
    for a in (1,2):
        excluded=neg=coeff=0
        for j in range(8192):
            heads=[r(),r(),r()]
            Y,R=r(),r()
            if j<24:heads[j%3]=0
            if j in (30,31,32):Y,R=(0,0) if j==30 else ((0,R) if j==31 else (Y,0))
            c=test(a,heads,Y,R)
            if c is None:excluded+=1;continue
            coeff+=c.checked;neg+=c.neg
        assert neg
        # Construct a zero pivot for both lengths without relying on an accidental hit.
        assert test(a,[1,0,0],1,0) is None
        # Exact pre-lowering subledger. 186-T joint B adds both terms to distinct banks.
        # A mixed term remains 99+84. Counts omit unchanged reciprocal, scale and stream.
        if a==1:
            old=(186,99+186)
            new=(99+99,186)
        else:
            old=(186+183+186+198,396+186+183+186)
            new=(3*99+186+183+99,186+183+186+2*99)
        results[a]=dict(cases=8192-excluded,excluded_random=excluded,
            forced_zero_excluded=1,errors=0,coefficients=coeff,
            missing_payment_disagreements=neg,forward_return_before=old,forward_return_after=new,
            saved_raw=sum(old)-sum(new),peak=888)
    return results
if __name__=='__main__':print(json.dumps(run(),indent=2))

