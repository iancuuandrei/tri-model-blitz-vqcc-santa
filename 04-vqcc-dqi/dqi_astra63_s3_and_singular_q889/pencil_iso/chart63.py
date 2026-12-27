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
@cache
def places():
    # Keep extraction and converter quadratics disjoint. The native root of
    # z^2+z+d is theta+t, with t the smaller even representative.
    # Minimize native shifts together with quadratic constant and inverse costs.
    best=sorted((2*weight(2*j)+weight(kap(j))+weight(power(kap(j),4094)),kap(j))for j in range(17,2048))[:8]
    return tuple(d for w,d in reversed(best))
@cache
def projected_cost(u,w):
    # The rank-one image of 1 in the base coordinates is (u+1,w).
    return weight(u^1)+weight(w)
def choose(u,w,idx):
    return min(idx,key=lambda j:(projected_cost(int(u[j]),int(w[j])),int(j)))
def schedule(options):
    import numpy as np
    u,w,base,masks=options
    weights=[projected_cost(int(a),int(b)) for a,b in zip(u,w)]
    order=sorted(range(len(weights)),key=weights.__getitem__)
    perm=np.array(order,dtype=int)
    def projection_cost(z):return weights[order[(z&-z).bit_length()-1]] if z else 0
    bits=lambda v:int.from_bytes(np.packbits(v[perm],bitorder="little").tobytes(),"little")
    seed=bits(base)
    masks={j:bits(v) for j,v in masks.items()}
    cost=[weight(2*i)for i in range(17)]
    # For every older node the two query directions use inverse public scalings.
    # Include the 12-bit linear matrices at both low and high halves.
    scales=[weight(kap(i)^kap(0))+weight(power(kap(i)^kap(0),4094))for i in range(32)]
    def step(t,a):
        return 4*(2*len(t)+3)*cost[a]+2*scales[a]+sum(6*scales[a^j] for j in (1,2,*t) if j!=a)
    # Reordering a prefix can leave the same interpolation minor.
    # Diversify the unordered prefixes relative to the five earlier builds.
    # Only public node lists are inputs. Slots 0..2 and the full set are fixed.
    variants=[[0,1,2,15,13,11,14,7,12,10,9,5,3,8,16,4,6],[0,1,2,13,9,8,4,10,15,14,7,12,11,5,3,16,6],[0,1,2,11,12,10,4,8,9,15,13,5,7,16,14,3,6],[0,1,2,14,15,11,7,10,13,9,8,5,16,4,3,12,6],[0,1,2,7,15,11,9,13,14,8,12,5,3,4,16,10,6]]
    history={tuple(sorted(seq[3:j]))for seq in variants for j in range(4,17)}
    @cache
    def go(t):
        if not t:return (0,0,0,())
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
                proposal=(nxt[0]+int(t in history),nxt[1]+step(t,a)+12*projection_cost(z),nxt[2]-z.bit_count(),nxt[3]+(a,))
                if best is None or proposal<best:best=proposal
        return best
    collisions,price,charts,o=go(tuple(range(3,17)))
    return (0,1,2)+o
if __name__=="__main__":
    import types,sys
    from diagnose63 import M
    sys.modules['kickmix']=types.SimpleNamespace(GF2Field=lambda w:types.SimpleNamespace(mul=M.mul,invert=M.inv,pow=lambda x,n:M.EXP[(M.LOG[x]*n)%4095],primitive_element=2))
    from extract_factor_order import _options
    print(places(),schedule(_options()))
