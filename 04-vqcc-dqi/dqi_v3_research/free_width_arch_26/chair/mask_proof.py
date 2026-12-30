# SPDX-License-Identifier: Apache-2.0
"""Independent coefficient test for L(X) and the two public high reductions.
The scalar implementation uses long multiplication and polynomial division.
"""
from functools import cache

def mul(a,b):
    v=0
    while b:
        if b&1:v^=a
        a<<=1
        if a&4096:a^=0x1053
        b>>=1
    return v
def product(x,y):
    p=[0]*(len(x)+len(y)-1)
    for i,a in enumerate(x):
        for k,b in enumerate(y):p[i+k]^=mul(a,b)
    return p
def evaluate(f,x):
    r=0
    for a in f[::-1]:r=mul(r,x)^a
    return r
def add(y,z,t):
    for k,a in enumerate(z):y[k]^=mul(a,t)
def remainder(f,v):
    a=f[:]
    while len(a)>=len(v):
        u=a[-1]
        for j,c in enumerate(v):a[len(a)-len(v)+j]^=mul(u,c)
        assert not a.pop()
    return a+[0]*(len(v)-1-len(a))
@cache
def prove():
    two=legs=corrections=0
    for n in range(6,18):
        m=n-1
        v=[1]
        for x in range(m):v=product(v,[x,1])
        assert all(evaluate(v,x)==0 for x in range(m))
        high=[remainder([0]*i+[1],v) for i in (m,m+1)]
        for r,(j,e) in enumerate(((0,0),(1,0),(1,1))):
            L=[1^j,j^e,e];assert L==[int(i==r) for i in range(3)]
            for beta,alpha in ((1,0),(0,1)):
                u,w=(alpha,beta) if j^e else (beta,alpha)
                coeff=[u^(j*u),w^(e*w),j*u,e*w]
                assert coeff==product([beta,alpha],L)
                for x in range(m):
                    v2=1^mul(x,x)
                    assert u^mul(x,w)^mul(v2,j*u)^mul(mul(x,v2),e*w)==evaluate(coeff,x)
                    two+=1
                for d in range(min(m,m-r+1)):
                    z=[0]*d+[1]
                    f=product(z,coeff)+[0]*(m+2)
                    assert not any(f[m+2:])
                    rem=remainder(f,v)
                    add(rem,high[0],f[m])
                    add(rem,high[1],f[m+1])
                    assert rem==f[:m]
                    corrections+=int(f[m]!=0)+int(f[m+1]!=0)
                    legs+=1
    models={str(k):sum(4*(72 if n>=k else 24*(n-2)) for n in range(3,18)) for k in range(3,19)}
    assert [int(k) for k,v in models.items() if v==min(models.values())]==[5,6]
    assert models['18']-models['6']==7488
    return dict(controlled_evaluations=two,tail_basis=legs,nonzero_high_reductions=corrections,
                restricted_cut_costs_both_directions=models,failed=0)
if __name__=='__main__':print('VERIFIED',prove(),flush=True)
