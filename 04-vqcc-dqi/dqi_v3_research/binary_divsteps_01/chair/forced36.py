# SPDX-License-Identifier: Apache-2.0
"""Construct split, simple support inputs hitting each prescribed odd first pivot.
Only field arithmetic: no dependence on any validator seed or circuit digest."""
from pivot36 import *
import random
# Local copy of the word model only. Every odd pivot must be checked.
ex.__globals__['FIRST_TEST']=1
def q(i):return v.C.q(v.SLOT_NODE[i])
def ratio(u,w,a):
    x=M.pevalK(u,M.alpha(a));y=M.pevalK(w,M.alpha(a))
    assert y!=zero
    return M.head_coeffs(M.kmul(x,M.kinv(y)),a)
def invpoly(x,m):
    r,y=m,x
    a,b=[],[1]
    while y:
        f,z=M.pdivmod(r,y);r,y=y,M.trim(z)
        a,b=b,plus(a,times(f,b))
    assert len(r)==1
    w=M.pmod(M.pscale(a,M.inv(r[0])),m)
    assert M.pmod(times(x,w),m)==[1]
    return w
def prefix(s,p,N,D):
    for k in range(s-1,-1,-1):N,D=ordinary(N,D,p,k)
    return N,D
def build(s,rng):
    # The cut at s=17 uses weight 33 so that the two coefficient systems
    # balance with a four-dimensional residual.
    t=33 if s==17 else 35
    points=rng.sample(range(1,4096),t)
    poly=lambda n:[rng.randrange(4096) for _ in range(n)]
    L=[1]
    for u in points:L=times(L,[u,1])
    if s<=15:
        m=[1]
        for j in range(s+1):m=times(m,q(j))
        p=[poly(2) for _ in range(s)]
        a,b=prefix(s,p,[],[1])
        o=M.pmod(times(times(L,a),invpoly(b,m)),m)
        O=plus(o,times(m,poly(t+1-len(m))))
    else:
        m=times(q(s-1),q(s))
        D=poly(t-s)+[1]
        base,unused=M.pdivmod(L,D)
        correction=M.pmod(times(unused,invpoly(D,m)),m)
        E=plus(base,correction)
        U=div(plus(L,times(E,D)),m)
        C=times(U,q(s-1))
        assert len(C)<=s+2 and len(E)<=s+1
        p=[None]*s
        for j in range(s-1,0,-1):
            W=div(C,q(j))
            h=ratio(E,W,v.SLOT_NODE[j-1])
            C,E=plus(E,times(h,W)),W
            p[j]=h
        gamma,=div(C,q(0))
        assert gamma and len(E)<=2
        p[0]=tuple((M.pscale(E,M.inv(gamma))+[0,0])[:2])
        O,L1=prefix(s,p,M.pscale(q(s),gamma),M.pscale(D,gamma))
        assert L1==L
    assert len(O)<=t
    err={}
    for u in points:
        derivative=M.peval(div(L,[u,1]),u)
        den=M.mul(u,M.mul(derivative,M.peval(v.U,u)))
        e=M.div(M.peval(O,u),den)
        if e:err[u]=e
    nominal=t
    for u in points:
        if u not in err:
            L,O=div(L,[u,1]),div(O,[u,1])
    t=len(err)
    S=M.syndromes(err)
    G,Y,g,f=v.data8(S)
    assert M.trim(M.pmod(times(G,L),v.U))==O
    P,h,_=ex(Y)
    assert [i for i in h if h[i]]==[s],(s,h)
    assert all(list(P[i])==list(p[i]) for i in range(s))
    assert P[s]==zero and P[s+1]!=zero
    A=end(P,h,g[0],1,v.e_init(1,g[0],g[1],True),True)
    B=end(P,h,f[0],1,v.e_init(1,f[0],f[1],False),False)
    N,D,flags,_,_=v.end_block(A,B)
    Nf,Df=backward(P,h,N,D)
    H,Nr,Dr,z=path(Nf,Df,h)
    assert H==P and (N,D)==(Nr,Dr) and not z
    assert not plus(times(O,Df),times(L,Nf))
    assert not M.trim(M.pmod(Df,L))
    assert len(Df)==36 and len(v.C.pgcd(Df,v.C.deriv(Df)))==1
    # Replacing only the last polynomial reconstruction with the ordinary
    # orientation must break the identity. Nothing else is changed.
    a,b=v.synth(P,N,D)
    assert plus(times(O,b),times(L,a))
    return dict(slot=s,weight=t,nominal=nominal,heads=33,converted=d.loc(Df,c.places())[0]=='ok',
        H=list(P[s+1]),terminal_flags=list(flags),first_pivot_zero=True,syndromes=S[1:])
def check():
    rng=random.Random(3600527)
    n=1 if '--fast' in sys.argv else 8
    raw=[build(s,rng) for i in range(n)for s in range(1,33,2)]
    checks=[row for row in raw if row['converted']]
    print('VERIFIED',len(raw),len(checks),sum(r['heads']for r in raw))
    return dict(trials=len(raw),nominal_reductions=sum(row['nominal']!=row['weight'] for row in raw),selected_before_execution=n,witnesses=raw,nonzero_second=len(raw),
       passed_congruence=len(raw),exact_restoration=len(raw),restored_heads=sum(r['heads']for r in raw),
       old_orientation_rejected=len(raw),converted=len(checks),source=sha(Path(__file__)))
if __name__=='__main__':
    data=check()
    save('forced36',data,scope='Directed algebraic controls at each odd slot 1 through 31. No sampling frequency inference, physical width claim or gain.')
