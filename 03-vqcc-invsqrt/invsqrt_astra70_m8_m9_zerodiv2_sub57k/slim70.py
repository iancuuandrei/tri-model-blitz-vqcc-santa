# SPDX-License-Identifier: Apache-2.0
"""Single-clean-wire diagnostic endpoint. Extra root digit reconstructed by the high quotient."""
from core import *
from rare import cols
import logic,prefix
from functools import lru_cache
from collections import defaultdict,Counter
@lru_cache(None)
def expression(m):
    states=[]
    for d in range(1+(2<<m),4<<m,2):
        l=max(1<<25,(1<<(27+m))//(d+1)-10)
        h=min((1<<26)-1,(1<<(27+m))//(d-1)+10)
        states.extend((d,y) for y in range(l>>16,(h>>16)+1))
    d,y=np.transpose(states)
    v=cols(d>>1,m)[::-1]
    inputs=v[:5]+[v[6]]+cols(y,6)
    anf=prefix.anf(inputs,v[5],4)
    assert anf is not None
    return anf

def replace_digit(c,v,reg,target,bit):
    inputs=v[::-1][:5]+[v[-7]]+reg[18:24]
    c.flip(reg[18:24])
    expr=expression(len(v))
    terms={t for t in expr if len(t)>2}
    logic.plain(c,target,inputs,[t for t in expr if len(t)<=2])
    dirty=reg[0]
    while terms:
        from itertools import combinations
        counts=Counter(p for t in sorted(terms) for p in combinations(t,2))
        a,b=max(sorted(counts),key=counts.get)
        use={t for t in terms if a in t and b in t};terms-=use
        lin,pairs=logic.factors([tuple(j for j in t if j not in (a,b)) for t in use])
        temp=c.and_compute(inputs[a],inputs[b])
        if lin:
            pivot=inputs[lin[0]]
            for j in lin[1:]:c.cx(inputs[j],pivot)
            c.ccx(temp,pivot,target)
            for j in lin[1:]:c.cx(inputs[j],pivot)
        def triple(x,y):
            for _ in range(2):
                c.ccx(x,y,dirty);c.ccx(temp,dirty,target)
        for A,B in pairs:logic.evaluate(c,inputs,A,B,triple)
        c.and_erase(inputs[a],inputs[b],temp)
    c.flip(reg[18:24])
    c.z(target,bit)


