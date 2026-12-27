# SPDX-License-Identifier: Apache-2.0
"""A narrow Chien zero test. All checks are public polynomial identities."""
from functools import cache
from collections import Counter
import json

def mul(a,b):
    v=0
    while b:
        if b&1:v^=a
        a<<=1
        if a&4096:a^=0x1053
        b>>=1
    return v

def cube_trace(a):
    x=mul(a,mul(a,a))
    y=0
    for _ in range(12):
        y^=x
        x=mul(x,x)
    assert y in (0,1)
    return y

def bits(x):
    while x:
        low=x&-x
        yield low.bit_length()-1
        x^=low

def parity(w):return w.bit_count()&1

@cache
def chart():
    # Symplectic elimination writes Tr(x^3) as five products and a linear form.
    scalars=[cube_trace(1<<j) for j in range(12)]
    rows=[sum((cube_trace((1<<j)^(1<<k))^scalars[j]^scalars[k])<<k for k in range(12))
          for j in range(12)]
    forms=[]
    while any(rows):
        i=next(i for i,v in enumerate(rows) if v)
        j=next(bits(rows[i]))
        a,b=rows[i],rows[j]
        forms.extend((a,b))
        rows=[r^(b if a>>k&1 else 0)^(a if b>>k&1 else 0) for k,r in enumerate(rows)]
    assert len(forms)==10
    basis={}
    for v in [*forms,*[1<<i for i in range(12)]]:
        y=v
        while y:
            j=y.bit_length()-1
            if j not in basis:
                basis[j]=(y,len(basis))
                if len(basis)>10: forms.append(v)
                break
            y^=basis[j][0]
    assert len(forms)==len(basis)==12
    corrections=[None]*4096
    for x in range(4096):
        w=sum(parity(f&x)<<i for i,f in enumerate(forms))
        assert corrections[w] is None
        # The actual translated inputs at the control wires are one XOR the chart bits.
        s=parity(((~w)&((~w)>>1))&0x155)
        corrections[w]=s^cube_trace(x)^1
    lin=sum(corrections[1<<i]<<i for i in range(12))
    assert all(corrections[w]==parity(w&lin) for w in range(4096))
    return tuple(forms),lin

@cache
def column(x):
    v=1
    y=1
    for i in range(1,106):
        y=mul(y,x)
        v|=y<<(12*i)
    return v

def minimal_relations(points):
    # Replacing older pivots gives the shortest suffix supporting each new dependence.
    piv={}
    for x,point in enumerate(points):
        r,c=column(point),1<<x
        while r:
            j=r.bit_length()-1
            if j not in piv:
                piv[j]=(r,c)
                break
            u,v=piv[j]
            if (v&-v)<(c&-c):
                piv[j]=(r,c)
                r,c,u,v=u,v,r,c
            r^=u
            c^=v
        else:
            assert c.bit_length()==x+1
            yield c

def affine_basis():
    # Nest GF(4) in GF(64), extend greedily in the polynomial basis.
    span={0}
    basis=[]
    def extend(x):
        nonlocal span
        if x not in span:
            basis.append(x)
            span |= {z^x for z in span}
    for size in (4,64):
        t=1
        for i in range(4095):
            if i%(4095//(size-1))==0:extend(t)
            t=mul(t,2)
        assert len(span)==size
    for i in range(12):extend(1<<i)
    assert len(basis)==12 and len(span)==4096
    return tuple(basis)
BASIS=affine_basis()
def points(basis):
    seq=[0]
    for v in basis: seq.extend([v^x for x in seq])
    return tuple(seq)
FULL=points(BASIS)
SCAN=FULL[70:]
@cache
def plan(order=SCAN,lanes=14,overlap=False):
    # Process in increasing right endpoint order. Allocate an accumulator whenever
    # a previous interval in that lane has finished. The allocated parity is
    # transformed into the final pair product and erased locally at the endpoint.
    stop=len(order)
    end=[-1]*lanes
    emits=[0]*stop
    close=[-1]*stop
    checks=[]
    for c in minimal_relations(order):
        low=next(bits(c)); high=c.bit_length()-1
        slot=max((i for i in range(lanes) if end[i]<low or (overlap and end[i]==low)),key=end.__getitem__,default=-1)
        if slot<0:continue
        end[slot]=high
        assert close[high]<0
        close[high]=slot
        verify=0
        for x in bits(c):
            verify^=column(order[x])
            if x!=high: emits[x]|=1<<slot
        assert not verify and parity(c)==0
        checks.append((low,high,slot,c.bit_count()))
    return tuple(emits),tuple(close),tuple(checks)

def simulate():
    import random
    forms,corr=chart()
    emits,close,checks=plan()
    rng=random.Random(31035)
    tests=0
    for poly in [[0]*36,[1]+[0]*35,[0]*35+[1],*[ [rng.randrange(4096) for i in range(36)] for _ in range(5)]]:
        acc=0
        for x,point in enumerate(SCAN):
            y=0
            for z in reversed(poly):y=mul(point,y)^z
            w=sum(parity(v&y)<<j for j,v in enumerate(forms))
            neg=w^4095
            p=(neg&(neg>>1))&0x155
            if close[x]>=0:
                bit=1<<close[x]
                got=bool(acc&bit)^parity(w&corr)^parity(p&85)
                assert int(got)==(p>>8)&1
                acc&=~bit
            s=parity(w&corr)^parity(p)
            if s:acc^=emits[x]
            assert ((p==0x155) and (neg>>10==3))==(y==0)
            tests+=1
        assert not acc
    return dict(rows=forms,linear=corr,checks=len(checks),intervals=checks,ladder=10,accumulators=14,
                cells=4026,T_static=11*4026-len(checks),chart_tested=4096,cell_tests=tests)

if __name__=='__main__':
    data=simulate()
    print({k:v for k,v in data.items() if k!='intervals'})
    with open('receipts/trace_plan.json','w') as f:json.dump(data,f,indent=2)
