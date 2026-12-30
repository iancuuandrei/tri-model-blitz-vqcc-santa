# SPDX-License-Identifier: Apache-2.0
"""Optimize the early node-view basis and the public native-place shifts. No circuit or sampler input."""
from functools import cache
def modmul(x,y):
    z=0
    while y:
        if y&1:z^=x
        x=(x<<1) ^ (0x1053 if x>=2048 else 0)
        y>>=1
    return z
def power(x,n):
    t=1
    while n:
        if n&1:t=modmul(t,x)
        x=modmul(x,x); n>>=1
    return t
def weight(x):
    return sum(modmul(x,1<<i).bit_count() for i in range(12))
def kap(j):return 2048^(2*j)^modmul(2*j,2*j)
def places():
    # Keep one and the same public multiplier. Assign the cheapest native basis
    # changes to the deepest levels, which are frequent cross operands.
    roots={}
    for x in range(4096):roots.setdefault(x^modmul(x,x)^2048,x)
    return tuple(sorted(range(2048,2056), key=lambda d:(-weight(roots[d]),d)))
def schedule(options):
    import numpy as np
    _,_,base,masks=options
    bits=lambda v:int.from_bytes(np.packbits(v,bitorder="little").tobytes(),"little")
    seed=bits(base)
    masks={j:bits(v) for j,v in masks.items()}
    cost=[weight(2*i)for i in range(17)]
    # For every older node the two query directions use inverse public scalings.
    # Include the 12-bit linear matrices at both low and high halves.
    scales=[weight(kap(i)^kap(0))+weight(power(kap(i)^kap(0),4094))for i in range(32)]
    def step(t,a):
        return 4*(2*len(t)+3)*cost[a]+2*scales[a]+sum(6*scales[a^j] for j in (1,2,*t) if j!=a)
    @cache
    def go(t):
        if not t:return (0,0,())
        best=None
        for a in t:
            tail=tuple(j for j in t if j!=a)
            z=0
            if len(t)>=5:
                z=seed&masks[a^2]
                for j in tail:
                    z &= masks[a^j]
                    if not z:break
                if not z:continue
            nxt=go(tail)
            if nxt is not None:
                proposal=nxt[0]-z.bit_count(),nxt[1]+step(t,a),nxt[2]+(a,)
                if best is None or proposal<best:best=proposal
        return best
    charts,v,o=go(tuple(range(3,17)))
    return (0,1,2)+o
if __name__=="__main__":
    import types,sys
    from diagnose63 import M
    sys.modules['kickmix']=types.SimpleNamespace(GF2Field=lambda w:types.SimpleNamespace(mul=M.mul,invert=M.inv,pow=lambda x,n:M.EXP[(M.LOG[x]*n)%4095],primitive_element=2))
    from extract_factor_order import _options
    print(places(),schedule(_options()))
