# SPDX-License-Identifier: Apache-2.0
"""4-bit function algebra and high hyperplane. Exact HMR sign tower."""
from walsh import *
from window import fmt
from itertools import combinations
def lift(h):
    return sum(65535<<(16*(i+1)) for i in bits(h))&ALL
def low(v):
    return (v<<1)*sum(1<<(16*j) for j in range(77))&ALL

def generate(T,pool,V,path,seed):
    addr={j:pack(np.arange(1219)>>j&1) for j in range(11)}
    q=addr.copy();S={};add(S,ALL,1<<128)
    for i,x in addr.items():add(S,x,1<<i)
    init=['plan 1','sel 11','words 5 7','scratch 79']
    gates=[]
    def create(a,b):
        u=solve(S,a);v=solve(S,b);t=46+len(gates)
        assert u is not None and v is not None and t<127
        assert add(S,a&b,1<<t) is None
        init.append(fmt(u,v,t));gates.append((t,u,v));q[t]=a&b
    # The complete GF(2) algebra on four low bits. Multiplying two
    # low factors never costs another CCX in the quotient.
    for d in range(2,5):
        for J in combinations(range(4),d):create(addr[J[0]],reduce(int.__and__,[addr[j] for j in J[1:]]))
    H=[high(addr[i]) for i in range(4,11)]
    D=span(H);rng=Random(seed)
    while len(H)<75:
        # Prefer single existing wires. If a desired product violates
        # parity, cancel its sign against one other right operand.
        found=False
        for i in range(len(H)):
            x=H[i];p=None
            for y in H:
                if x==y:continue
                if (x&y&V).bit_count()&1:
                    if p is None:p=y;continue
                    y^=p
                if add(D,x&y,0) is None:
                    create(lift(x),lift(y));H.append(x&y);found=True;break
            if found:break
        if not found:raise ValueError('high parity algebra stalled')
    assert len(S)==91 and len(gates)==79 and all(not (v&V).bit_count()%2 for v in H)
    res=T.copy();outs=[]
    for y,z,h,g,f in pool:
        a=low(y)^lift(g);b=low(z)^lift(h)
        u=solve(S,a);v=solve(S,b);assert u and v and f
        idx=list(bits(f<<11));t=idx[0]
        outs.append(fmt(u,v,t,(f<<11)^(1<<t)))
        for i in bits(f):res[i]^=a&b
    for j,x in enumerate(res):
        r=solve(S,x)
        assert r is not None,(j,hex(x),len(pool))
        if r:outs.append(f'l {j+11}'+(' ~' if r>>128 else '')+' = '+' '.join(str(i) for i in bits(r&((1<<128)-1))))
    # The construction is triangular. Expand each measured product
    # into the degree <=2 sign polynomial of remaining live wires.
    cleanup=[];charges=0
    for t,u,v in reversed(gates):
        target=q.pop(t);coeff=set()
        for i in bits(u):
            for j in bits(v):
                term=tuple(sorted(set([i,j])-{128}))
                coeff.symmetric_difference_update([term])
        def val(key):return reduce(int.__and__,[q[i] for i in key],ALL)
        assert target==reduce(xor,map(val,coeff),0)
        cleanup.append(f'm {t} = '+' '.join('.'.join(map(str,z)) or '~' for z in sorted(coeff)))
        charges+=len(coeff)
    assert q==addr
    path.write_text('\n'.join(init+outs+cleanup)+'\n')
    return dict(ccx=len(gates)+len(pool),sign_monomials=charges,sign_tower=len(cleanup))
