# SPDX-License-Identifier: Apache-2.0
from enumerate39 import *
from functools import reduce
from itertools import combinations
def solve(i):
    c=cases[i];t=peel(c['terms']);r=len(t)-1
    rr=np.array(ranks(t,0),dtype=np.int32);n=len(rr)
    table=np.array([v.bit_count()&1 for v in range(n)],dtype=np.uint8)[np.arange(n)[:,None]&np.arange(n)[None,:]]
    survivors=[];st=Counter()
    for p,s,L,lo,hi in candidates(rr,r):
        st['initial']+=1
        cards,ok=kcore(L,lo,hi,s,r)
        if len(cards)==0:continue
        st['graph']+=1
        assert np.all(hi[cards]==1) and len(cards)<=24
        assert all(not lo[u]or u in cards for u in range(n))
        req=np.nonzero(lo)[0].tolist()
        opt=[int(x)for x in cards if not lo[x]]
        # XOR parity constraint by meet in the middle on fixed number of optional columns.
        half=len(opt)//2;right=collections.defaultdict(list)
        for mask in range(1<<half):
            a=tuple(opt[j]for j in range(half) if mask>>j&1)
            right[len(a),reduce(int.__xor__,a,0)].append(a)
        for mask in range(1<<(len(opt)-half)):
            a=tuple(req+[opt[j+half]for j in range(len(opt)-half) if mask>>j&1])
            for b in right.get((r-len(a),p^reduce(int.__xor__,a,0)),()):
                m=tuple(sorted(a+b));st['xor']+=1
                w=table[list(m)].sum(axis=0,dtype=np.int32)
                if np.any(w<rr):continue
                st['weight']+=1;survivors.append(m)
    print(i,st,len(survivors),flush=True)
    return dict(count=st,profiles=survivors)
if __name__=='__main__':
    save(res/'profiles9.json',{str(i):solve(i)for i in range(10)if i!=2})
