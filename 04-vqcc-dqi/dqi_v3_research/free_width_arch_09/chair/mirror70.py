# SPDX-License-Identifier: Apache-2.0
"""A palindromic correlation chart derived for the fixed 70 moments.
Word reference and exceptions. Formation of the reflection sequence is
charged separately from a single reversible pair update.
"""
from unified import *
from path35 import advance
from functools import cache
def plus1(v,k):
    return np.bitwise_xor.reduce(v,axis=k)
def correlations(s):
    # r_0=1; r_{i+1}=1+L(U_i), U0=1,U1=X,U_{i+2}=X U_{i+1}+U_i.
    x,y=0,1
    r=np.ones((71,s.shape[1]),np.int32)
    for i in range(70):
        for j in range(i+1):
            if y>>j&1:r[i+1]^=s[j]
        x,y=y,(y<<1)^x
    return r
def restore_moments(r):
    s=r[1:].copy()^1
    x,y=0,1
    for i in range(70):
        for j in range(i):
            if y>>j&1:s[i]^=s[j]
        x,y=y,(y<<1)^x
    return s
@cache
def laurent(t,m):
    # columns of z^m (z+1/z)^i on exponents 0..2m.
    return tuple(m-t+2*i for i in range(t+1) if i&t==i)
def convert(a,b):
    # For a degree m pair in X, including arbitrary reciprocal scale.
    m=len(b);assert a[0].all()
    z=blank(m+1,a.shape[1])
    if m:
        z[:m]=mul(b,a[0])
        z^=mul(a,b[0])
    assert not z[0].any()
    v=z[1:]
    u=mul(a,I[a[0]])
    u[:m]^=v
    p=blank(2*m+1,a.shape[1])
    for j in range(m+1):
        for i in laurent(j,m):
            p[i]^=u[j]
            if j<m:p[i+1]^=v[j]
    return p,u,v
def split(p,m):
    # z^-m p=U(X)+z V(X). From the outside high degree inward.
    x=p.copy();u=blank(m+1,p.shape[1]);v=blank(m,p.shape[1])
    for i in reversed(range(m+1)):
        u[i]=x[m-i]
        for j in laurent(i,m):x[j]^=u[i]
        if i:
            v[i-1]=x[m+i]
            for j in laurent(i-1,m):x[j+1]^=v[i-1]
    assert not x.any()
    return u,v
def reflect(p,t):
    v=np.vstack((p,np.zeros_like(p[:1])))
    return v^mul(t,v^v[::-1])
def reverse(p):
    old0=p[0]^p[-1]
    assert old0.all()
    t=mul(p[-1],I[old0])
    v=p^mul(t,p^p[::-1])
    assert not v[-1].any()
    return v[:-1],t
def coeffs(p):
    n=len(p)-1;out=blank(n,p.shape[1])
    for j in range(n-1,-1,-1):
        p,out[j]=reverse(p)
    assert (p==1).all()
    return out
def actual(s):
    n=s.shape[1];t=blank(70,n)
    r=correlations(s);eq(restore_moments(r),s)
    success=np.zeros(n,np.int32);ids=np.arange(n)
    p=homogeneous(n)
    frames=blank(71,n)
    for i in range(70):
        if not len(ids):break
        assert p[0].all() and (plus1(p,0)==1).all()
        eq(plus1(mul(p,r[:i+1,ids]),0),I[p[0]])
        e=plus1(mul(p,r[i+1:0:-1,ids]),0)
        a=mul(e,p[0])
        good=a!=1
        skip=ids[~good]
        frames[:i+1,skip]=p[:,~good]
        ids=ids[good]
        u=mul(a[good],I[a[good]^1])
        t[i,ids]=u
        p=reflect(p[:,good],u);success[ids]=i+1
    frames[:len(p),ids]=p
    return success,frames,t
def route(s,stats):
    length,P,tt=actual(s)
    n=s.shape[1]
    z=np.vstack((homogeneous(n),s));mvec=np.zeros(n,np.int32)
    advance(z,mvec,0,35,False,collections.Counter())
    assert (length<=2*mvec).all()
    hist=collections.Counter()
    a2=blank(36,n);b2=blank(35,n)
    for m,sel in groups(mvec):
        ix=np.arange(n)[sel]
        a,b,e=ag.decode(z[:,sel],m)
        assert not e.any()
        A,B=a[::-1],b[::-1]
        assert A[0].all()
        p,u,v=convert(A,B)
        U,V=split(p,m)
        eq(u,U);eq(v,V)
        U[:m]^=V
        eq(U,mul(A,I[A[0]]))
        assert (U[0]==1).all()
        a2[:m+1,sel]=U
        if m:
            # Weighted reciprocal identity in the locator ring, also at low degree.
            K=psi(A,B)
            Xv=sh(V,1)
            eq(rem(prod(lift(U[1::2]),Xv),U),rem(prod(lift(A[1::2]),B),A))
            eq(K,inv(U,rem(prod(lift(U[1::2]),Xv),U)))
            b2[:m,sel]=K
        full=length[sel]==2*m
        eq(P[:2*m+1,ix[full]],p[:,full])
        eq(coeffs(p[:,full]),tt[:2*m,ix[full]])
        if (~full).any():
            hist.update(int(y) for y in length[ix[~full]])
    full=length==2*mvec
    stats['rows']+=n;stats['full']+=pop(full)
    stats['stopped_before_support']+=pop(~full)
    stats['full_weight35']+=pop(full&(mvec==35))
    stats['support_35']+=pop(mvec==35)
    stats['all_terminal_conversions']+=n
    return np.vstack((a2,b2)),hist
def main():
    check7();fast='--fast' in sys.argv
    out={}
    for name in ('historical','directed','weighted'):
        src=data6()[COHORTS[name]]
        if fast:src=src[-104:]
        stats=collections.Counter();h=hashlib.sha256();hist=collections.Counter()
        for pos,s in pieces(src,4096):
            frames,fail=route(s[:70],stats)
            hist.update(fail);h.update(canonical_bytes(frames))
        print('VERIFIED',name,stats,flush=True)
        out[name]=dict(stats=dict(stats),first_unavailable=dict(sorted(hist.items())),normalized_terminal=h.hexdigest())
    # The affine normalization p(1)=1 removes one virtual coordinate.
    # This is only the paired scalar part of rows, not their full price.
    products=sum((n+1)//2 for n in range(1,71))
    assert products==1260
    finish9('mirror70',dict(cohorts=out,mixed_pairs=products,scope='Reference with known autocorrelation. Only the degree-2w terminal interpretation covers all inputs.'),
      dict(selected_pair_coefficients_if_42T=products*42*2,
        missing=['reversible extraction of reflection coefficients','true stops vs internal singularities','terminal conversion and complete gate costs'],
        HMR=None,Q=None,full_T=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
