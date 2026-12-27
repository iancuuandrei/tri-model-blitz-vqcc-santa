# SPDX-License-Identifier: Apache-2.0
"""Exact order minimization for the repeated basis changes in the extractor.
The score is an upper bound on the number of linear XORs in the node views.
Only static tables are used. The first three factors fix the carry identity.
"""
from functools import cache
def optimize(options,field):
    _u,_w,v0,masks=options
    def bits(v):
        import numpy as np
        return int.from_bytes(np.packbits(v,bitorder="little").tobytes(),"little")
    seed=bits(v0)
    ok={i:bits(v) for i,v in masks.items()}
    cost=[sum(int(field.mul(2*i,1<<k)).bit_count()for k in range(12)) for i in range(17)]
    @cache
    def go(t):
        # The edge cost counts both sides of each half step, in both directions.
        pos=len(t)+2
        if not t:return (0,())
        best=None
        for a in t:
            tail=tuple(j for j in t if j!=a)
            if pos>=7:
                z=seed&ok[a^2]
                for j in tail:
                    z &= ok[a^j]
                    if not z:break
                if not z:continue
            nxt=go(tail)
            if nxt is not None:
                proposal=nxt[0]+4*(2*pos-1)*cost[a],nxt[1]+(a,)
                if best is None or proposal<best:best=proposal
        return best
    value,order=go(tuple(range(3,17)))
    reference=(0,1,2,3,4,5,7,8,9,10,11,14,15,12,13,16,6)
    before=sum(4*(2*i-1)*cost[a] for i,a in enumerate(reference) if i>=3)
    print('Node-view XOR objective',before,value,'states',go.cache_info().currsize,flush=True)
    return (0,1,2)+order
