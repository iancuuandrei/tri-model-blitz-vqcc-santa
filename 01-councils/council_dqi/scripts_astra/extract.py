# SPDX-License-Identifier: Apache-2.0
"""A displacement of B1 by M(0) in the four-sample correction.
Conventions follow hoist5.py and confluent_ext.py from the supplied source.
"""
import json, random
from zipfile import ZipFile
from field import *

def placement():
    with ZipFile(BASE/'evidence.zip') as z:
        return json.loads(z.read('release/stack/placement.json'))['order']
order=placement()
kap=[ka(2*i)for i in order]
def q(i,t):return kap[i]^sq(t)^t
def ev(v,t):return (v&4095)^f(v>>12,t)
def rad(v,i,t):return root(v&4095)^f(t^root(kap[i]),root(v>>12))
def weight(a,t):
    y=1;d=kap[1]^kap[a]
    for u in range(4):
        if u!=t:
            y=k(y,4096^(2*order[a])^u)
            d=f(d,t^u)
    return ks(y,fi(d))
W={a:[weight(a,t) for t in range(4)]for a in range(3,17)}
for a,z in W.items():
    # The source reuses V1,V2 as an invertible linear 24-bit operand view.
    invcols([ks(v,1<<i) for v in z[1:3] for i in range(12)])
def substitute(p,A,B,C,Y,E,lo,hi):
    s=root(C>>12)
    c=Check(48)
    b0,b1=khalf(B)
    inf=root(b1)^f(b1,s)
    c.hold(12);c.bill(42)
    # B1 <- sqrt(kappa1)*sqrt(B1) + sqrt(B0) + s B0
    M0=f(root(kap[1]),root(b1))^root(b0)^f(s,b0)
    c.bill(42)
    def mt(t):return M0^f(t,inf)
    def make_t(t):
        return f(ev(A,t),mt(t))^f(root(A>>12)^s,q(1,t))
    H=[0]*4
    linear=lambda t:f(rad(p,0,t),q(1,t))^f(q(0,t),mt(t))
    def share(t,T):
        for a,w in W.items():E[a]^=ks(w[t],T)
    for t in (1,2,3,0):
        # t=3,0 transform A1 reversibly into T(t), by the archived inplace_t.
        if t in (1,2):c.hold(12)
        T=make_t(t);c.bill(42);share(t,T)
        if t:c.hold(12)
        H[t]=linear(t)^f(T,ev(p,t));c.bill(42)
        if t in (1,2):
            c.pay(T,f(q(1,t),s^root(A>>12))^f(mt(t),ev(A,t)),12)
            c.hold(-12)
        if t in (3,0):
            r=ev(A,t)
            h=sq(f(T^f(r,mt(t)),fi(q(1,t)))^s)
            assert A==(r^f(h,t))|(h<<12)
            if t==3:c.bill(42)
    # T now lives in A1, H(0) in p1, H(1..3) plus M(infty) in 4 scratch words.
    hi^=f(1470,T^f(H[0],lo));c.bill(42)
    for a,w in W.items():
        h=total(ks(wt,hv) for wt,hv in zip(w,H))
        E[a]^=k(h,Y[a]);c.bill(99)
    p1=sq(f(H[0]^f(q(1,0),root(p&4095))^f(q(0,0),M0)^f(T,p&4095),
             fi(f(kap[1],root(kap[0])))))
    assert p1==p>>12
    c.bill(42)
    # H(1..3) measured after subtracting known linear terms. Pay using T0,T1,T2.
    Hm=[H[t]^linear(t) for t in (1,2,3)]
    c.hold(-36)
    c.bill(42) # restore A1
    t3=T
    for t in (1,2):
        c.bill(42,12)
        tt=make_t(t);t3^=tt
        c.pay(Hm[t-1],f(tt,ev(p,t)),12)
        c.pay(tt,make_t(t),12)
    c.pay(Hm[2],f(t3,ev(p,3)),12)
    b1r=sq(f(M0^root(b0)^f(s,b0),fi(root(kap[1]))))
    c.bill(42)
    assert b1r==b1
    c.pay(inf,root(b1r)^f(s,b1r),12,True)
    c.hold(-12)
    assert c.finish()==(2100,48)
    return E,hi,c
def direct(p,A,B,C,y,z,k0,k1):
    """Plain B0,A1,B1,A2. Return the correction before the B0 and B1 scalings."""
    n,d,e=y,1,0
    for h,i,b in ((p,0,1),(A,1,0),(B,1,1),(C,2,0)):
        v=(h&4095)^ks(z,h>>12)
        m=(root(h&4095)^ks(z^root(kap[i]),root(h>>12))) if b else root(h>>12)
        e^=k(m,n)
        if i==2:break
        scale=fi(k0 if not i else k1)
        n,d=ks(d^k(v,n),scale),n
        if b:e=ks(e,scale)
    return ks(e,f(k0,k1))
def run():
    rng=random.Random(13790);r=lambda:rng.getrandbits(24)
    checks=bad=0;trials=1024
    for j in range(trials):
        h=[r()for _ in range(4)]
        if j<96:h[j//24]=0 if j%2 else 1<<(j%24)
        Y={a:r() for a in W}
        E={a:r() for a in W}
        lo,hi=khalf(r())
        out,zz,c=substitute(*h,Y,E.copy(),lo,hi)
        for a in W:
            assert out[a]==E[a]^direct(*h,Y[a],4096^(2*order[a]),kap[0]^kap[a],kap[1]^kap[a])
        assert zz==hi^f(f(1470,kap[1]),direct(*h,lo,0,kap[0],kap[1]))
        back,bhi,_=substitute(*h,Y,out,lo,zz)
        assert back==E and bhi==hi
        checks+=c.checked*2;bad+=c.neg*2
    assert bad
    return dict(blocks=trials,full_node_checks=14*trials,terminal_checks=trials,errors=0,
        helper_words=4,full_peak=888,hmr_coefficients=checks,missing_slope_coefficient_errors=bad,
        before=2184,after=2100,raw_saving=168,conservative_saving=163,
        note='Subtract all five prior cache credits unless the new local lowering retains them.')
if __name__=='__main__':print(json.dumps(run(),indent=2))

