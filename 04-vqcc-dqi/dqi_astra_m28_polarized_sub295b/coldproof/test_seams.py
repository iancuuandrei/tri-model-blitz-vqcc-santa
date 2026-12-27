# SPDX-License-Identifier: Apache-2.0
"""Independent field identities for both fusions and the F8 handoff."""
from polar24 import gf as F
import random,json
M=F.mul
K=F.emul
def sq(x):return M(x,x)
def root(x):return F.EXP[(F.LOG[x]*2048)%4095] if x else 0
def kappa(i):return 2048^sq(2*i)^(2*i)
def hoist(rng,trials):
    # Reordering the double nodes does not change the suffix product or sum.
    ks=[kappa(0)]+[kappa(i) for i in range(1,17) for _ in range(2)]
    pi=[1]*34;sg=[0]*34
    for i in reversed(range(33)):
        pi[i]=M(pi[i+1],F.inv(ks[i]));sg[i]=sg[i+1]^F.inv(ks[i])
    k0,k1=ks[:2];c=F.div(root(pi[3]),M(k0,sq(k1)))
    assert c==1470
    for trial in range(trials):
        x,y,p0,p1,a0,a1,b0,b1,lam=[rng.randrange(4096) for _ in range(9)]
        if trial<9:lam=trial
        e=M(lam,y);d=lam;n=M(lam,x)
        for k,(lo,hi) in enumerate(((p0,p1),(a0,a1),(b0,b1))):
            m=root(M(pi[k],hi^M(sg[k],lo)))
            e^=M(m,n)
            n,d=F.div(d^M(lo,n),ks[k]),n
        z=root(b0)^M(root(k1),root(b1))
        t=M(z,a0)^M(k1,root(a1))
        v=M(k1,M(root(k0),root(p1)))^M(k1,root(p0))^M(k0,z)^M(t,p0)
        rhs=M(lam,y^M(c,t^M(v,x)))
        assert e==rhs,(trial,e,rhs)
    return dict(c=c,trials=trials,errors=0)
def cell(rng,trials):
    # The native extension is x^2+x+2048. Pick independent coordinate offsets
    # to exercise both the change of chart and the high-coefficient trace.
    for i in range(trials):
        a,b,u,v,t0,t1,theta=[rng.randrange(1<<24) for _ in range(7)]
        if b==0:b=1
        q,shift,lo,hi=[rng.randrange(4096) for _ in range(4)]
        h=theta^q
        r=K(a,F.einv(b));x=u^K(theta,v)
        z=K(a,h)^b
        raw_v=K(z,v)^K(a,x)
        raw_u=K(z,x)
        expect=(raw_u^K(theta,raw_v),raw_v)
        bx=K(b,u)^K(theta,K(b,v));by=K(b,v)
        ay,ax=K(r,by),K(r,bx)
        V=by^K(h,ay)^ax
        U=bx^K(h,ax)^K(theta,V)
        assert expect==(U,V)
        assert (ay,ax)==(K(a,v),K(a,x))
        # Verify the exact HMR phase pairing in the native chart.
        sign=lambda p,q: ((p&t0).bit_count()^(q&t1).bit_count())&1
        assert sign(ay,ax)==sign(K(a,v),K(a,x))
        assert M(lo,(ay&4095)^M(shift,ay>>12))^M(hi,ay>>12)==M(lo,ay&4095)^M(hi^M(lo,shift),ay>>12)
    return dict(trials=trials,errors=0)
def control():
    cases=0
    for s in (0,1):
        for c0 in (0,1):
            for d,e in [(0,0),(0,1),(1,0),(1,1)]:
                if c0!=int((d|e)==0):continue
                for a,p in [(0,0),(0,1),(1,0),(1,1)]:
                    if s and (a or (not p)!=bool(c0)):continue
                    q0,q1=e,d
                    if s:q1^=p;a,q1=q1,a;p,q0=q0,p
                    assert int((q0|q1)==0)==c0
                    cases+=1
    return dict(admitted_patterns=cases,errors=0)
if __name__=='__main__':
    r=random.Random(6102600)
    print(json.dumps(dict(prefix=hoist(r,65536),first_cell=cell(r,65536),flags=control()),indent=2))

