# SPDX-License-Identifier: Apache-2.0
"""A one-sided inverse Bezout implementation using a short Hankel sequence.
This is a finite-field prototype, not a quoted quantum timing or gate score.
"""
import json,random
from collections import Counter
from pathlib import Path
from functools import reduce
from operator import xor
X=lambda it:reduce(xor,it,0)
exp=[1]
for i in range(4094):
    x=exp[-1]<<1
    exp.append(x^(0x1053 if x>=4096 else 0))
assert len(set(exp))==4095
lg={x:i for i,x in enumerate(exp)}
exp*=2
def m(x,y):return exp[lg[x]+lg[y]] if x and y else 0
def inv(x):
    assert x
    return exp[4095-lg[x]]
def pad(p,n):return (p+[0]*n)[:n]
def trim(v):
    while v and not v[-1]:v.pop()
    return v
def add(a,b):
    n=max(len(a),len(b));return trim([x^y for x,y in zip(pad(a,n),pad(b,n))])
def prod(a,b):
    p=[0]*(len(a)+len(b))
    for j,x in enumerate(a):
        for k,y in enumerate(b):p[j+k]^=m(x,y)
    return trim(p)
def div(a,b,bill=None):
    a=a[:];q=[0]*max(0,len(a)-len(b)+1);mlead=inv(b[-1])
    if bill is not None:bill['leading_inversions']+=1
    while len(a)>=len(b):
        k=len(a)-len(b)
        w=m(a[-1],mlead);q[k]=w
        if bill is not None:
            bill['quotient_coefficients']+=1
            bill['remainder_products']+=len(b)-1
        for j in range(len(b)-1):a[j+k]^=m(w,b[j])
        a.pop();trim(a)
    return trim(q),a
def moments(a,b):
    bill=Counter();r,s=a,trim(b[:]);u,v=[],[1];n=len(a)-1
    while len(s)>1:
        q,t=div(r,s,bill)
        if v!=[1]:bill['cofactor_products']+=len(q)*len(v)
        r,s=s,t
        u,v=v,add(u,prod(q,v))
    if not s:raise ZeroDivisionError
    f=inv(s[0]);bill['leading_inversions']+=1
    v=[m(f,x) for x in v];bill['cofactor_normalization']+=len(v)
    assert div(prod(v,b),a)[1]==[1]
    # h_i = [x^(-i-1)] (v/a) with v=b^-1 mod a.
    den=inv(a[-1]);bill['leading_inversions']+=1
    h=[];vs=pad(v,n)[::-1]
    for i in range(2*n-1):
        p=vs[i] if i<n else 0
        for j in range(1,min(n,i)+1):
            p^=m(a[n-j],h[i-j]);bill['moment_feedback']+=1
        h.append(m(p,den));bill['moment_scale']+=1
    return h,bill
def vander(n):
    rows=[[1 if i==0 else (exp[(lg[j]*i)%4095] if j else 0) for j in range(n)] for i in range(n)]
    x=[r+[int(i==j) for j in range(n)] for i,r in enumerate(rows)]
    for i in range(n):
        k=next(k for k in range(i,n) if x[k][i])
        x[i],x[k]=x[k],x[i]
        t=inv(x[i][i]);x[i]=[m(t,c) for c in x[i]]
        for k in range(n):
            if k!=i:x[k]=[p^m(x[k][i],q) for p,q in zip(x[k],x[i])]
    return rows,[r[n:] for r in x]
def dot(x,y):return X(m(a,b) for a,b in zip(x,y))
def mv(A,y):return [dot(r,y) for r in A]
def bz(a,b):
    n=len(a)-1;B=[[0]*n for _ in range(n)];b=pad(b,n+1)
    for i in range(1,n+1):
        for j in range(i):
            c=m(a[i],b[j])^m(a[j],b[i])
            for t in range(i-j):B[i-1-t][j+t]^=c
    return B
def main():
    rng=random.Random(38403)
    n=17;N=2*n-1
    V,W=vander(N);H=V[:n];HT=list(zip(*H))
    cases=0;bad=0;tasks=0;regular=0
    bills=Counter()
    for _ in range(1024):
        a=[rng.randrange(4096) for i in range(n)]+[rng.randrange(1,4096)]
        b=[rng.randrange(4096) for i in range(n)]
        try:h,c=moments(a,b)
        except ZeroDivisionError:bad+=1;continue
        d=mv(W,h);assert mv(V,d)==h
        B=bz(a,b)
        if cases<32:
            # Verify all 289 entries of the matrix identity.
            for j in range(n):assert mv(B,h[j:j+n])==[int(i==j) for i in range(n)]
        for k in range(2):
            y=[rng.randrange(4096) for _ in range(n)]
            z=mv(H,[m(u,t) for u,t in zip(d,mv(HT,y))])
            assert mv(B,z)==y
            tasks+=1
        c['hankel_products']=2*N
        bills[tuple(sorted(c.items()))]+=1;cases+=1
    typical,count=bills.most_common(1)[0];t=dict(typical)
    noinv=sum(v for k,v in t.items() if k!='leading_inversions')
    result=dict(n=n,verified_systems=cases,excluded_singular=bad,right_hand_sides=tasks,
        full_matrix_checks=min(32,cases),hankel_moments=N,typical_count=count,
        typical_field_ops=t,schoolbook_scalar_products=noinv,
        only_products_at_42=noinv*42,simultaneous_ordinary_output_qubits=865+12*n,
        scope='Direct EEA + Laurent recurrence + Vandermonde contractions. No cleanup, division charge, border or final Hermite cells included. Not a lower bound for other circuits.')
    print(result)
    Path('receipts/hankel.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()


