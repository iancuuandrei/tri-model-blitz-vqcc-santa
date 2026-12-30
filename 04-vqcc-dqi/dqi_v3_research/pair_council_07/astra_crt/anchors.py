# SPDX-License-Identifier: Apache-2.0
"""Thirty-five monic quadratics. All data-dependent operations here are an
algebraic reference, not a gate schedule. None is used as a known output oracle.
"""
from localfield import *
from collections import Counter

ZERO=(0,0)
ONE=(1,0)
INF=None
Q=CLOSE+[b for b in range(2048,4096) if b not in CLOSE and trace(b)==1][:31]
assert len(set(Q))==35 and all(trace(b)==1 for b in Q)
def allmods(bs):
    p=[1]
    for b in bs:p=product(p,qs(b))
    return p
P=allmods(Q)
assert len(P)==71 and allmods(Q[:4])==M

def px(a,z):
    return (a[0]^z[0],a[1]^z[1])
def sm(c,a):
    return INF if a is INF else (mul(c,a[0]),mul(c,a[1]))
def pinv(a,b):
    if a is INF:return ZERO
    if a==ZERO:return INF
    x,y=a
    return sm(inv(mul(x,x^y)^mul(b,mul(y,y))),(x^y,y))
def pp(a,z,b):
    u,v=a;x,y=z
    return mul(u,x)^mul(b,mul(v,y)),mul(u,y)^mul(v,x^y)
def ratio(a,z,b):
    if z==ZERO:
        assert a!=ZERO
        return INF
    return pp(a,pinv(z,b),b)
def rem(f,b):
    u=v=0
    for x in reversed(f):u,v=mul(b,v)^x,u^v
    return u,v
def lossless(s):
    # Polynomial part of P(X) sum S_i X^(-i-1). Reversible linear map.
    return [sumxor(mul(P[i+j+1],s[j]) for j in range(70-i)) for i in range(70)]
def sumxor(xs):
    a=0
    for x in xs:a^=x
    return a
def linear_in(s):
    head=lossless(s)
    return [rem(head,b) for b in Q]
def linear_out(e):
    def crt_block(bs,values):
        out=[]
        for i,b in enumerate(bs):
            f=allmods(bs[:i]+bs[i+1:])
            w=ratio(values[i],rem(f,b),b)
            out=add(out,product(f,list(w)))
        return out
    head=crt_block(Q,e)
    head+=[0]*(70-len(head))
    return expand(head[::-1],P[::-1],70)

def degrees(t,r):
    # Indices are 0 for numerator, 1 for denominator.
    return 34-2*(t-r),35-2*r
def orientation(t,r):
    return int(2*r<=t)
def transition(t,r,pole):
    i=orientation(t,r)
    j=i^int(pole)
    new=r+j
    swap=i!=orientation(t+1,new)
    assert swap==((not pole) and abs(degrees(t,r)[0]-degrees(t,r)[1])==1)
    return new,swap,j
def act(y,h,s,b,swap,reverse):
    # y and h are coefficient pairs in the X basis for their own quadratics.
    if reverse and swap:y=pinv(y,b)
    if h is INF:y=sm(inv(s) if reverse else s,y)
    elif y is not INF:
        y=px(sm(s,y),h) if reverse else sm(inv(s),px(y,h))
    return pinv(y,b) if swap and not reverse else y
def pivots(e):
    # The first long polynomial is D, so invert input N_P/D at every point.
    h=[pinv(y,b) for y,b in zip(e,Q,strict=True)]
    r=0
    flags=[]
    for i,b in enumerate(Q):
        r,swap,bit=transition(i,r,h[i] is INF)
        flags.append(bit)
        for j in range(i+1,35):
            h[j]=act(h[j],h[i],b^Q[j],Q[j],swap,False)
    return h,flags,r
def restore(h,flags):
    out=h[:]
    r=sum(flags)
    for i in reversed(range(35)):
        rr=r-flags[i]
        post,swap,bit=transition(i,rr,h[i] is INF)
        assert bit==flags[i] and post==r
        for j in range(i+1,35):
            out[j]=act(out[j],h[i],Q[i]^Q[j],Q[j],swap,True)
        r=rr
    assert r==0
    return [pinv(y,b) for y,b in zip(out,Q,strict=True)]
def word(x):
    return list(x) if x is not INF else []
def encode_rows(nd):
    # Independent extraction of pivots from the pair. For a finite h, the two
    # overwritten coefficients are exactly (L mod q)/(S mod q).
    a=[f[:] for f in nd];r=0;h=[];bits=[]
    for t,b in enumerate(Q):
        l=orientation(t,r)
        j=1-l
        z=ratio(rem(a[l],b),rem(a[j],b),b)
        h.append(z)
        rr,flip,i=transition(t,r,z is INF)
        bits.append(i)
        if z is not INF:a[l]=add(a[l],product(word(z),a[j]))
        a[i],rest=divide(a[i],qs(b))
        assert not rest
        r=rr
        ds=degrees(t+1,r)
        assert all(len(u)-1<=g or not u for u,g in zip(a,ds))
        assert any(len(u)-1==g and g>=0 for u,g in zip(a,ds))
    k=ds.index(max(ds))
    assert a[k] and not any(a[k][:-1]) and not a[1-k]
    return h,bits,r,a[k][-1]
def history(h):
    r=0
    bits=[]
    for i,z in enumerate(h):
        r,_,j=transition(i,r,z is INF)
        bits.append(j)
    return bits
def decode_rows(h):
    # Recover all degree information solely from the pivot symbols.
    bits=history(h)
    r=sum(bits)
    ds=degrees(35,r)
    k=ds.index(max(ds))
    p=max(ds)
    lead=[0,0];lead[k]=1
    for i in reversed(range(35)):
        r-=bits[i]
        u,v=degrees(i,r)
        if h[i] is not INF and abs(u-v)==1:
            l=orientation(i,r)
            lead[l]^=mul(lead[1-l],h[i][1])
    assert lead[1] and r==0
    c=inv(lead[1])
    rows=[[],[]]
    rows[k]=[0]*p+[c]
    r=sum(bits)
    for i in reversed(range(35)):
        j=bits[i];r-=j
        assert rows[0] or rows[1]
        rows[j]=product(qs(Q[i]),rows[j])
        if h[i] is not INF:rows[j]=add(rows[j],product(word(h[i]),rows[1-j]))
    assert r==0 and len(rows[1])==36 and rows[1][-1]==1
    return rows,p,c

def direct(xg,poly):
    # Partial-fraction reference solely for output comparison.
    d=[0]*(35-len(xg))+[1];n=[]
    for x,g in xg:
        n=add(product([x,1],n),scale(d,mul(g,val(poly,x))))
        d=product([x,1],d)
    return [n,d]
def operator(n,d,w,back):
    # Standard generalization of unit.py as a word operation, h even <=34.
    u=allmods(w);h=len(u)-1
    R=35-h
    def split_high(a):return a[:R],a[R:]
    def residue(t,z):
        out=[]
        for i,b in enumerate(w):
            f=allmods(w[:i]+w[i+1:])
            a=rem(t,b)
            e=ratio(a,rem(d,b),b) if z else pp(a,rem(d,b),b)
            out=add(out,product(f,list(ratio(e,rem(f,b),b))))
        return out
    def middle(lo,q):
        # floor(q D/U) mod X^R, via the Laurent expansion at infinity.
        return add(lo,divide(product(q,d),u)[0][:R])
    if not back:
        l,t=split_high(n+[0]*(35-len(n)))
        # q=floor(N U / D). The numerator U is public and the reciprocal
        # denominator must use the full Laurent series D/U when h>R+1.
        quotient=expand(product(t[::-1],u[::-1]),d[::-1],h)[::-1]
        l=middle(l,quotient)
        return add(product(u,l),residue(quotient,False))
    l,t=divide(n,u)
    q=residue(t,True)
    lo=middle(l,q)
    q+=[0]*(h-len(q))
    hi=expand(product(q[::-1],d[::-1]),u[::-1],h)[::-1]
    return trim(lo+[0]*(R-len(lo))+hi)
def removal(np,d):
    f=np[:]
    for b in (Q[4:19],Q[19:]):f=operator(f,d,b,True)
    rev=f[:]
    for b in (Q[19:],Q[4:19]):rev=operator(rev,d,b,False)
    assert rev==np
    return f
def test(xg):
    sy=moments(xg)
    t,e=split(sy)
    raw,a=packet(t)
    ph,pa,pb=padet(t)
    assert raw==ph and a==pa and a+pb==63
    assert unpack_h(raw)==t
    marking,m=route(raw)
    assert m==a and route(marking,m,True)==(raw,0)
    y=linear_in(sy)
    h,flags,r=pivots(y)
    assert history(h)==flags and r==sum(flags)
    assert linear_out(restore(h,flags))==sy
    ans,p,c=decode_rows(h)
    assert p==35-len(xg)
    assert ans==direct(xg,P)
    assert encode_rows(ans)==(h,flags,r,c)
    assert [rem(ans[1],b)!=ZERO for b in Q]==[True]*35
    assert all(yy==ratio(rem(ans[0],b),rem(ans[1],b),b) for yy,b in zip(y,Q))
    assert removal(*ans)==direct(xg,M)[0]
    return dict(k=len(xg),degree=a,markers=marking,p=history(h),poles=[i for i,x in enumerate(h) if x is INF],raw=raw,weights=h)

