# SPDX-License-Identifier: Apache-2.0
"""Search monotone chain placements with deferred measured carry repairs.

Each base carry is computed once. Any earlier resident carry can leave
when the bank fills. After the top product, allow all departure orders.
When an anchor leaves, the remaining debts above it are settled from
highest to lowest. A longer active replay settles every lower pending
debt that it visits. Only the cost of the longest active replay is paid.
"""
from functools import lru_cache
import sys,json
from pathlib import Path
from fractions import Fraction
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'/'vendor'))
from invsqrt_fc_narrow import _peb,plan

def bits(x):
    while x:
        v=x&-x
        yield v.bit_length()
        x-=v

def search(n,C):
    def charge(live,owed,a):
        # The next higher live checkpoint ends the interval.
        bounds=(live>>a)
        width=(bounds&-bounds).bit_length()-1 if bounds else n-a
        mask=((1<<width)-1)<<a
        own=owed&mask
        total=Fraction(0)
        for i,k in enumerate(reversed(list(bits(own)))):
            q=_peb(k-1-a,C-live.bit_count())
            if q is None:return float('inf'),0
            total+=Fraction(q[0],2**(i+1))
        return total,owed^own
    @lru_cache(None)
    def best(k,live,owed):
        if not live and k==n:
            return charge(0,owed,0)[0],()
        options=[]
        if k<n and live.bit_count()<C:
            cost,desc=best(k+1,live|(1<<k),owed)
            options.append((cost,('+'+str(k+1),)+desc))
        for a in bits(live):
            if a==k and k<n: continue
            free,rest=charge(live,owed,a)
            if free==float('inf'):continue
            now=live^(1<<(a-1))
            measure=a>1 and not (live>>(a-2)&1)
            if measure:rest|=1<<(a-1)
            cost,desc=best(k,now,rest)
            options.append((free+cost,(('?' if measure else '-')+str(a),)+desc))
        return min(options,default=(float('inf'),()))
    x,path=best(0,0,0)
    return float(n+1+x),path,best.cache_info().currsize

if __name__=='__main__':
    data=[]
    for n,C in [(4,2),(5,2),(6,2),(7,2),(4,3),(5,3),(6,3),(7,3),(8,3),(9,3),(7,4),(8,4),(9,4),(7,5),(8,5),(7,6),(7,7)]:
        cost,path,count=search(n,C)
        print(n,C,cost,path,count,flush=True)
        data.append(dict(nodes=n,bank=C,cost=cost if cost<float("inf") else None,states=count,moves=path if cost<float("inf") else []))
    (root/'logs'/'pebble.json').write_text(json.dumps(data,indent=2)+'\n')

