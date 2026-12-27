# SPDX-License-Identifier: Apache-2.0
"""Derive schedules from the carry dependency chain. No offline schedule cache."""
from functools import lru_cache

@lru_cache(None)
def sweep(L,C):
    if C<2 or L>12:return None
    import invsqrt_fc_narrow as nw
    best=float('inf')
    chosen=None
    def remove(live,w):
        return ('remove' if w-1 in live or w==1 else 'ghost',w)
    def recur(i,live,moves):
        nonlocal best,chosen
        if i>L:
            seq=moves+[('top',)]+[remove(live,w) for w in live[::-1]]
            cost=nw.run_moves(L,C,seq)
            if cost is not None and cost<best:
                chosen=seq;best=cost
            return
        if len(live)<C:
            recur(i+1,live+[i],moves+[('place',i)])
        # Dropping a free predecessor early permits a block checkpoint.
        for j,w in enumerate(live[:-1]):
            mv=remove(live,w)
            if len(live)==C or mv[0]=='remove':
                recur(i,live[:j]+live[j+1:],moves+[mv])
    recur(1,[],[])
    return chosen

