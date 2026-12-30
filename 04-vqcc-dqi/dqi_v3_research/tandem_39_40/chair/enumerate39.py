# SPDX-License-Identifier: Apache-2.0
from r39base import *
from itertools import combinations
def kcore(L,lo,hi,s,r):
    n=len(L);v=np.nonzero(hi)[0]
    while len(v):
        a=L[v];ok=a[:,None]+a[None,:]+L[v[:,None]^v[None,:]]<=s-n
        np.fill_diagonal(ok,True)
        keep=(ok@hi[v]>=r)
        if np.all(keep):return v,ok
        if np.any(lo[v[~keep]]):break
        v=v[keep]
    return np.empty(0,dtype=np.int64),None
def enum(cards,lo,hi,ok,r,p):
    # Smallest labels first; pair exclusions apply even to a padded solution.
    vs=[int(x) for x in cards];must=[i for i in range(len(vs))if lo[vs[i]]]
    if any(not ok[i,j]for i in must for j in must):return
    can=[i for i,v in enumerate(vs)if hi[v] and all(ok[i,j]for j in must)]
    def f(j,left,q):
        if left==0:
            if not q:yield tuple(buf)
            return
        if j==len(can)or left>cap[j]:return
        t=can[j];v=vs[t]
        yield from f(j+1,left,q)
        if all(ok[t,i] for i in active):
            active.append(t)
            mx=min(int(hi[v]-lo[v]),left)
            for l in range(1,mx+1):
                buf.append(v)
                yield from f(j+1,left-l,q^(v if l%2 else 0))
            for _ in range(mx):buf.pop()
            active.pop()
    cap=[0]*(len(can)+1);buf=[];active=[]
    for j in reversed(range(len(can))):
        v=vs[can[j]];cap[j]=cap[j+1]+int(hi[v]-lo[v])
        for h in range(lo[v]):
            buf.append(v);p^=v
    yield from f(0,r-len(buf),p)
def check(i):
    c=cases[i];t=peel(c['terms']);r=len(t)-1
    rr=np.array(ranks(t,0),dtype=np.int32);n=len(rr)
    table=np.array([v.bit_count()&1 for v in range(n)],dtype=np.uint8)[np.arange(n)[:,None]&np.arange(n)[None,:]]
    survivors=[];st=Counter()
    for p,s,L,lo,hi in candidates(rr,r):
        st['initial']+=1
        cards,ok=kcore(L,lo,hi,s,r)
        if len(cards)==0:continue
        st['graph']+=1
        assert len(cards)<40,(i,p,len(cards))
        for a in enum(cards,lo,hi,ok,r,p):
            st['multiplicity']+=1
            w=table[list(a)].sum(axis=0,dtype=np.int32)
            if np.any(w<rr):continue
            st['weight']+=1
            survivors.append(a)
    print(i,st,survivors[:1],flush=True)
    return dict(count=st,profiles=survivors)
if __name__=='__main__':
    save(res/'profiles_full.json',[check(i)for i in range(10)])
