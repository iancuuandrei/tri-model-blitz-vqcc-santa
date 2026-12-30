# SPDX-License-Identifier: Apache-2.0
"""Combine the linear, bipolar square and cubic terms in one accumulator."""
from env35 import *
import algebra, sumlogic as S, synth
from parity_patch import evaluate_curve,blocks
from itertools import combinations
from collections import Counter
import random

@lru_cache(None)
def data():
    return read(ROOT/'disjoint.json')
def schedule():
    # 1+positive-negative is in [0,2] since the covers are disjoint.
    # This first term lives in the two guard bits of L.
    a=Counter({0:16382})
    for i,j in combinations(range(1,15),2):
        if i+j>16:continue
        w=1<<(16-i-j)
        m=(1<<(14-i))|(1<<(14-j))
        if i==1:
            a[0]-=w;a[m]+=w
        else:a[m]-=w
    for term,w in zip(data()['terms'],data()['weights']):
        a[sum(1<<(i+6)for i in term)]+=w
    return a
def slopes(a):
    rows=[[]for i in range(10)]
    for m,s in a.items():
        if m==0:continue
        for j in range(10):
            if s&1:
                neg=int(s%4==3)
                rows[j].append((m,neg))
                s+=2*neg
            s//=2
    return rows
@lru_cache(None)
def pack_rows():
    a=schedule()
    cols=slopes(a)
    k=max((len(cols[0])+1)//2,max(map(len,cols[1:9])))+1
    rng=random.Random(384)
    for it in range(1024):
        rows=[[] for i in range(k)]
        constant=a[0]
        for j in range(9):
            ts=list(cols[j]);d=k*(1+int(j==0))-len(ts)
            assert d>0
            pairs=(d-1)//2
            for i in range(pairs):
                m=rng.randrange(1,1<<23)
                ts.extend([(m,1),(m,0)])
            constant-=sum(b for m,b in ts)
            ts.append((0,constant&1))
            if d%2==0:ts.append((0,0))
            constant//=2
            rng.shuffle(ts)
            active=list(range(k))*(1+int(j==0))
            rng.shuffle(active)
            for m,b in sorted(ts,key=lambda p:bool(p[0])):
                possible=[i for i in active if (sum(t[0]==0 for t in rows[i])<2 if not m else
                         S.rank([q for q,w in rows[i]]+[m])>sum(q!=0 for q,w in rows[i]))]
                if not possible:break
                spot=min(possible,key=lambda i:sum(not x for x,y in rows[i])) if not m else possible[0]
                active.remove(spot)
                rows[spot].append((m,b))
            if active:break
        else:
            top=(S.xors(m for m,b in cols[9]),(constant+sum(b for m,b in cols[9]))&1)
            print('nonzero by weight',list(map(len,cols)),'rows',k,'tries',it+1,flush=True)
            return rows,top
    raise RuntimeError('rank')
def run_rows(c,T,aux,y):
    x=T+aux
    rows,top=pack_rows()
    for row in rows:
        wr,undo=S.basis(c,x,[(m,b) for m,b in row if m])
        seq=iter(wr)
        src=[next(seq) if m else c.alloc()[0] for m,b in row]
        fixed=[(q,b) for q,(m,b) in zip(src,row) if not m]
        for q,b in fixed:
            if b:c.x(q)
        S.ripple(c,src[1:],y[:-1],src[0],y[-1])
        for q,b in reversed(fixed):
            if b:c.x(q)
            c.free_([q])
        undo()
    S.contribute(c,x,y[-1],top)
def init(c,T,aux,y):
    for q,groups in zip([y[1],y[0]],data()['patch']):
        for group in groups:
            assert len(group)==S.rank([a for a,_ in group])
            ins,undo=S.basis(c,T[-8:],group)
            synth.mcx(c,ins,q,aux);undo()
    c.x(y[0]);c.cx(y[1],y[0])
@lru_cache(None)
def numeric():
    t,g,lo,hi,D=blocks('unfrozen')
    C=evaluate_curve(data())[(t>>6)&255]
    total=16383-D+C
    v=total>>2
    assert np.all((v>=lo)&(v<=hi))
    return v
def delta2(t):return numeric()[(t+8192)&16383]
def transform2(p):return 2*(p+delta2(p>>6))+((p>>6)&1)
@lru_cache(None)
def guards():
    x=np.arange(16384,dtype=np.int64)
    subs=[np.ones(16384,dtype=np.int64)]+[(x>>j)&1 for j in range(14)]
    r=sum(k*np.bitwise_xor.reduce([subs[j+1]for j in S.terms(m)]or[subs[0]],0) for m,k in schedule().items())
    return [algebra.interpolate((r>>j)&1,14)for j in range(2)]
def low(c,p,aux):
    L,T=p[:6],p[6:]
    c.tag('SPARSE')
    y=c.alloc(2)
    init(c,T,aux,y)
    carry=c.alloc(2)
    c.tag('WEIGHTED')
    run_rows(c,T,aux,y+L+carry)
    c.tag('GUARDS')
    start=len(c.ops)
    b0,b1=[c.hmr(q) for q in y]
    def reverse():
        init(c,T,aux,y)
        lin,quad=guards()
        algebra.emit_poly(c,T+[y[0]],y[1],[m|(1<<14)for m in lin]+list(quad),aux)
        algebra.emit_poly(c,T,y[0],lin,aux)
        c.z(y[0],b0);c.z(y[1],b1)
    c.install(start,reverse)
    c.free_(y)
    return L,carry
def run():
    import limb,window,short_end
    limb.delta=window.delta=delta2
    limb.transform=window.transform=transform2
    mid=window.make(low,limb.lift)
    print(price(mid[0]),flush=True)
    window.validate(mid,0)
    return mid
if __name__=='__main__':run()
