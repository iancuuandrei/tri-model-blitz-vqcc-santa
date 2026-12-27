# SPDX-License-Identifier: Apache-2.0
"""Single-pass adaptive carry schedules generated from the available bank size."""
from functools import lru_cache

@lru_cache(None)
def search(L,C):
    from invsqrt_fc_narrow import _peb
    def flush(held, debts, i):
        # The next higher surviving checkpoint stops the segment.
        last=min((k for k in held if k>i),default=L+1)
        paying=sorted((k for k in debts if i<k<last),reverse=True)
        extra=0
        for num,k in enumerate(paying):
            r=k-i-1
            if len(held)+r<=C: cost=r
            else:
                replay=_peb(r,C-len(held))
                if replay is None:return
                cost=replay[0]
            extra+=cost*2.**(-num-1)
        return extra,debts.difference(paying)
    @lru_cache(None)
    def step(v, held, debts):
        if v==L+1 and not held:
            info=flush(held,debts,0)
            return (info[0],()) if info else (float("inf"),())
        if v==L:
            a,b=step(v+1,held,debts)
            return a,(("top",),)+b
        choices=[]
        if v<L and len(held)<C and (not v or v in held):
            a,b=step(v+1,held|{v+1},debts)
            choices.append((a,(("place",v+1),)+b))
        for i in sorted(held,reverse=True):
            if i==v:continue
            f=flush(held,debts,i)
            if f is None:continue
            cost,d=f
            ghost=i!=1 and i-1 not in held
            a,b=step(v,held-{i},d|{i} if ghost else d)
            choices.append((a+cost,(("ghost" if ghost else "remove",i),)+b))
        return min(choices,key=lambda p:p[0],default=(float("inf"),()))
    price,moves=step(0,frozenset(),frozenset())
    step.cache_clear()
    return None if price==float('inf') else moves

