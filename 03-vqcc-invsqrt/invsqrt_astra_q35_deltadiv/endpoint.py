# SPDX-License-Identifier: Apache-2.0
"""Folded prefix encoding on the three most significant divisor wires, plus a cyclic END."""
from mainstage import *
from collections import deque
from functools import lru_cache

@lru_cache(None)
def constraints(m,h=2):
    d,l,r=bins(m)
    patterns=[{} for _ in range(1<<(m-3+h))]
    for q in range(1<<m):
        # The quotient's retained high bits are invariant under the low tapered rows.
        a=max(8<<h,((int(l[q])+(1<<27))<<m)//(int(d[q])<<(22-h)))
        b=min((16<<h)-1,((int(r[q])+(1<<27))<<m)//(int(d[q])<<(22-h)))
        for j in range(a,b+1):
            addr=(q% (1<<(m-3)))+((j% (1<<h))<<(m-3))
            src=q>>(m-3)
            dst=(j>>h)-8
            f=patterns[addr]
            if (src in f and f[src]!=dst) or (src not in f and dst in f.values()):return None
            f[src]=dst
    return patterns

@lru_cache(None)
def gateset():
    # Operations indexed by target and a product of the other bits (positive/negative).
    out=[]
    for i in range(3):
        others=[j for j in range(3) if j!=i]
        for mask in range(4):
            con=sum(1<<others[j] for j in range(2) if mask>>j&1)
            for pat in range(8):
                if pat&~con:continue
                out.append((i,con,pat,tuple(x^((1<<i) if x&con==pat else 0) for x in range(8))))
    return out

@lru_cache(None)
def solve_partial(spec):
    ops=gateset()
    start=tuple(i for i,j in spec)
    goal=tuple(j for i,j in spec)
    q=deque([start])
    prev={start:None}
    while q:
        state=q.popleft()
        if state==goal:break
        for j,(_,_,_,trans) in enumerate(ops):
            new=tuple(trans[x] for x in state)
            if new not in prev:
                prev[new]=(j,state)
                q.append(new)
    path=[]
    while goal!=start:
        i,goal=prev[goal]
        path.append(i)
    return path[::-1]

@lru_cache(None)
def programs(m):
    for h in range(1,6):
        records=constraints(m,h)
        if records is not None:break
    else:raise ValueError(m)
    return h,[solve_partial(tuple(sorted(r.items()))) for r in records]

def encode(c,v,Y):
    h,rows=programs(len(v))
    address=v[:-3]+Y[-h:]
    high=v[-3:]
    w=c.alloc(1)[0]
    dirty=Y[:-h]
    for addr,seq in enumerate(rows):
        if not seq:continue
        zeros=[q for i,q in enumerate(address) if not(addr>>i&1)]
        neg(c,zeros)
        mcx(c,address,w,dirty)
        neg(c,zeros)
        for k in seq:
            i,mask,pat,_=gateset()[k]
            z=[q for j,q in enumerate(high) if mask>>j&1 and not (pat>>j&1)]
            neg(c,z)
            mcx(c,[w]+[q for j,q in enumerate(high) if mask>>j&1],high[i],dirty)
            neg(c,z)
        neg(c,zeros)
        mcx(c,address,w,dirty)
        neg(c,zeros)
    c.free_([w])
    return Y+high

def cyclic(c,word,F):
    # Shift the 25 variable quotient bits by k modulo 25.
    for i,w in enumerate(F):
        v=0
        for _ in range(len(word)-1):
            v=(v+(1<<i))%len(word)
            c.cswap(w,word[0],word[v])

def endpoint(c,v,Y,F,units):
    c.tag('END')
    i=len(c.ops)
    word=encode(c,v,Y)
    cyclic(c,word,F)
    pref=c.ops[i:]
    t=c.alloc(1)[0]
    for j,w in enumerate(word):
        if j>=10:
            c.zp(w,units[j])
            continue
        # The circular router sends the low and high phases to the same wire.
        # Extract the high copy under k>j and inject the leading 1 at k=j.
        a=len(c.ops)
        toggle(c,t,F,[int(k>j) if k<=10 else 1 for k in range(16)],[w])
        high=c.ops[a:]
        c.cx(t,w)
        if units[j]:c.zp(w,units[j])
        c.cx(t,w)
        b=len(c.ops)
        toggle(c,t,F,[int(k==j) for k in range(16)])
        one=c.ops[b:]
        c.zp(t,units[j+25])
        c.ops.extend(c.mirror(one))
        c.ops.extend(c.mirror(high))
    toggle(c,t,F,[int(k==10) for k in range(16)])
    c.zp(t,units[35])
    toggle(c,t,F,[int(k==10) for k in range(16)])
    c.free_([t])
    c.ops.extend(c.mirror(pref))

def test_end(m):
    import model
    c=circuit(m)
    v=list(range(m))
    Y=list(range(m,22))+c.alloc(m)
    c.alloc(2)
    F=c.alloc(4)
    h,rows=programs(m)
    print(m,h,'prefix gate count',sum(map(len,rows)))
    endpoint(c,v,Y,F,[1<<(i+28) for i in range(36)])
    print('peak',c.peak,'cost',c.toffolis(),len(c.ops))
    x=np.r_[np.arange(1,1101),np.random.default_rng(m).integers(1,3133453,12100)]
    k,n,d,a=model.domain(x,m)
    u=np.minimum((1<<(26-m))-1,np.rint((1<<27)*((d<<(9-m))/np.sqrt(n)-1)).astype(np.int64))
    y,r=div((1<<27)+u,d,m,25-m,m)
    sim=K.Sim(len(x),c.peak,seed=m)
    sim.set_word(v,d>>1)
    sim.set_word(F,k)
    sim.set_word(Y,y)
    initial=sim.q.copy()
    sim.run(c.ops)
    assert np.array_equal(initial,sim.q) and not sim.sign.any()
    obs=sim.ang>>28
    want=(y<<k)&((1<<36)-1)
    bad=np.flatnonzero(obs!=want)
    print('bad',len(bad))
    assert not len(bad),list(zip(x[bad[:6]],obs[bad[:6]],want[bad[:6]]))
if __name__=='__main__':test_end(6);test_end(5)
