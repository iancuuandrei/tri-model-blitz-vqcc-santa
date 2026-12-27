# SPDX-License-Identifier: Apache-2.0
"""Two- and four-level block factoring and cost tests for build 63.
Counts here apply only to the explicit low/high matrix construction.
"""
from diagnose63 import M,v,src
from chart63 import places
import json,random,collections
add=lambda a,b:M.trim(M.padd(a,b))
mul=lambda a,b:M.trim(M.pmul(a,b))
def div(a,b):
    q,r=M.pdivmod(a,b)
    assert not r
    return q
def rat(a,b,m):
    def mod(a):
        return (M.pmod(a,m)+[0,0])[:2]
    u,v=mod(a);x,y=mod(b)
    if not (x or y):raise ZeroDivisionError
    D=M.mul(x,x^y)^M.mul(m[0],M.mul(y,y))
    return [M.div(M.mul(u,x^y)^M.mul(m[0],M.mul(v,y)),D),M.div(M.mul(u,y)^M.mul(v,x),D)]
def down(a,b,m):
    r=rat(a,b,m);c=div(add(a,mul(r,b)),m)
    q=rat(b,c,m);e=div(add(b,mul(q,c)),m)
    return r,q,c,e
def point(c,b,r,m,L):
    # chart tail samples at fixed public points in the ground field
    return all(M.peval(c,t)==M.div(M.peval(b[0],t)^M.mul(M.peval(b[1],t),M.peval(r,t)),M.peval(m,t)) for t in range(L))
def panel(a,b,mods):
    H=[1]
    for m in mods:H=mul(H,mul(m,m))
    ah,u=M.pdivmod(a,H)
    bh,w=M.pdivmod(b,H)
    cp,ep=a,b
    A,B,C,D=[1],[],[],[1]
    for m in mods:
        r,q,c,e=down(cp,ep,m)
        assert point(c,(cp,ep),r,m,len(c))
        assert point(e,(ep,c),q,m,len(e))
        assert cp==add(mul(c,m),mul(r,ep))
        assert ep==add(mul(e,m),mul(q,c))
        cp,ep=c,e
        # The exact rational chart depends only on the residue coordinates.
        rr,qq,u,w=down(u,w,m)
        assert (r,q)==(rr,qq)
        T00,T01,T10,T11=add(m,mul(r,q)),mul(m,r),q,m
        A,B,C,D=(add(mul(A,T00),mul(B,T10)),add(mul(A,T01),mul(B,T11)),
                 add(mul(C,T00),mul(D,T10)),add(mul(C,T01),mul(D,T11)))
    assert add(mul(A,D),mul(B,C))==H
    assert a==add(mul(A,cp),mul(B,ep))
    assert b==add(mul(C,cp),mul(D,ep))
    assert cp==add(u,add(mul(D,ah),mul(B,bh)))
    assert ep==add(w,add(mul(C,ah),mul(A,bh)))
    return len(ah),len(bh)
def main():
    rng=random.Random(631889)
    rows=[]
    for i,d in enumerate(places()):
        n=17-2*i;t=n-2;k=(n-3)//2
        cross=2*(99+min(k*99,(2*k+1)*42)) if k else 0
        triple=min(126*t,95*t+240)
        scalar=2*(n-1)*42+(42*t if n!=3 else 0)
        if n==3:triple-=42
        rows.append(dict(i=i,degree=n,delta=d,first=42*(n-1),multiple=triple,upper_e=42*t if n!=3 else 0,
                         cross=cross,one_direction=scalar+triple+cross,scalar=scalar+(triple if t<9 else 0),polar=triple if t>=9 else 0))
    assert [2*sum(x[j] for x in rows) for j in ('scalar','polar','cross')]==[21504-168,11040,13200]
    panels=[]
    for k in (2,4):
        for i in range(8-k+1):
            n=17-2*i
            if n<4*k:continue
            ct=fail=0
            mods=[[d,1,1]for d in places()[i:i+k]]
            for _ in range(96):
                a=[rng.randrange(4096) for _ in range(n)]+[rng.randrange(1,4096)]
                b=[rng.randrange(4096) for _ in range(n-1)]+[rng.randrange(1,4096)]
                try:la,lb=panel(a,b,mods)
                except ZeroDivisionError: fail+=1; continue
                assert la==n+1-4*k and lb==n-4*k
                ct+=1
            base=sum(2*(n-2*j)-3 for j in range(k))
            # The quotient at each pivot reduces the required residue length by 2.
            low=sum((4*j-2)+(4*j-4) for j in range(1,k+1))
            dense=4*(n-2*k)+2
            # Explicit construction starts from independent linear r*q polynomials.
            first=3*k
            panels.append(dict(start=i,k=k,n=n,tests=ct,singular=fail,ordinary=base,low=low,dense=dense,first_rq=first,
                 subtotal=low+dense+first,over_by_T=(low+dense+first-base)*42,
                 extra_transfer_words=4*(n-2*k)+2))
    print(rows);print(panels)
    assert all(x['over_by_T']>0 for x in panels)
    report=dict(levels=rows,panels=panels,assumptions="One-way locator products at 42 per scalar, excluding matrix assembly after individual r*q products, no payload polarization credit in the baseline, no cleanup. Dense outside moduli at full output length. Not a lower bound.")
    (src/'receipts/panels63.json').write_text(json.dumps(report,indent=2))
if __name__=="__main__":main()
