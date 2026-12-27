# SPDX-License-Identifier: Apache-2.0
"""Derive the additional saved sign over all admissible high numerator bins."""
from itertools import combinations
from functools import lru_cache
import numpy as np
from logic import plain,factors
from core import ONE
from prefix import compact,solve

def care():
    v=np.repeat(np.arange(128,dtype=np.int64),256)
    u=np.tile(np.arange(-128,128,dtype=np.int64)*4096,128)
    d=257+2*v
    use=(u<=(1<<27)//(d-1)+16)&(u+4095>=-(1<<27)//(d+1)-16)
    v,d,u=v[use],d[use],u[use]
    # w21 and w20 are successive quotient bits.
    acc=(1<<27)+u
    for t in range(18,11,-1):
        above=(acc>=0).astype(np.int64)
        acc-=(2*above-1)*(d<<t)
    return [v>>i&1 for i in range(7)]+[(acc>=0).astype(np.int64)],above

def parities(ws):
    r=[0]
    for v in ws:r+= [t^v for t in r]
    return r
def bitids(n):
    return [i for i in range(n.bit_length()) if n>>i&1]
def chart(controls,y):
    sets=compact(controls,y)
    if sets is None:return
    xs,z,one=sets
    taps=[()]+[(i,) for i in range(len(xs))]+list(combinations(range(len(xs)),2))
    basis=[one]+xs+[i&j for i,j in combinations(xs,2)]
    def test(b,t):
        out=solve(b,z)
        if out is not None:
            terms=[t[i] for i in bitids(out)]
            return len(factors(terms)[1]),terms
    r=test(basis,taps)
    if r:return r[0],None,r[1]
    pool=parities(xs)
    best=(99,None,None)
    for i in range(1,len(pool)):
        for j in range(i+1,len(pool)):
            if (i^j)<j:continue
            u=pool[i]&pool[j]
            n=len(xs)
            r=test(basis+[u&x for x in xs],taps+[(k,n) for k in range(n)])
            if r and r[0]+1<best[0]:
                best=(r[0]+1,(bitids(i),bitids(j)),r[1])
                if best[0]==3:return best
    if best[0]<99:return best
@lru_cache(None)
def tables():
    xs,y=care()
    codes=sum(x<<i for i,x in enumerate(xs))
    _,take=np.unique(codes,return_index=True)
    assert np.unique(codes*2+y).size==len(take)
    y=y[take];xs=[x[take] for x in xs]
    out=[]
    for sel in combinations(range(8),3):
        data=[i for i in range(8) if i not in sel]
        groups=sum(xs[u]<<j for j,u in enumerate(sel))
        rows=[]
        for k in range(8):
            idx=groups==k
            r=chart([xs[j][idx] for j in data],y[idx])
            if not r:break
            rows.append(r)
        if len(rows)==8:
            out.append((sum(row[0] for row in rows),sel,data,rows))
    return min(out)
def restore21(c,wires,target):
    # Three auxiliaries plus the output. Stream one selector at a time.
    _,sel,data,rows=tables()
    a,b,d=[wires[i] for i in sel]
    seq=[wires[i] for i in data]
    from logic import evaluate
    for k,(_,hidden,terms) in enumerate(rows):
        if not terms:continue
        # form the cofactor, then use a clean line as a two-way selector
        f=c.alloc()[0]
        if hidden:
            tmp=c.alloc()[0]
            evaluate(c,seq,*hidden,lambda a,b:c.and_compute(a,b,tmp))
        w=seq+([tmp] if hidden else [])
        plain(c,f,w,terms)
        if hidden:
            # Drop the hidden product. Its phase can be repaid after the
            # conditional output, when both selectors have been uncomputed.
            evaluate(c,seq,*hidden,lambda a,b:c.and_erase(a,b,tmp))
        inv=[u for j,u in enumerate((a,b,d)) if not (k>>j&1)]
        c.flip(inv)
        t=c.and_compute(a,b)
        g=c.and_compute(t,d)
        c.ccx(g,f,target)
        c.and_erase(t,d,g)
        c.and_erase(a,b,t)
        c.flip(inv)
        m=c.hmr(f);c.free_([f])
        if hidden:
            c.reclaim([tmp])
            evaluate(c,seq,*hidden,lambda a,b:c.cand_compute(a,b,tmp,m))
        plain(c,None,w,terms,m)
        if hidden:
            evaluate(c,seq,*hidden,lambda a,b:c.cand_erase(a,b,tmp,m))
            c.free_([tmp])
if __name__=='__main__':
    print(tables(),flush=True)
