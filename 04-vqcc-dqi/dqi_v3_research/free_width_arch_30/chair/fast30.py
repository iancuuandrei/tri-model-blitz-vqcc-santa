# SPDX-License-Identifier: Apache-2.0
"""R30. Fast equivalent executor for disjoint blocks of the exact source circuit.
The shadow ledger counts the original pivot CX before and after each CCX
or each CZ_IF. The pivot conjugations cancel on their controls. No replacement
at the word level, and the original allocator and HMR verifier are used.
"""
from functools import lru_cache
@lru_cache(maxsize=16384)
def taps(x):
    return tuple(i for i in range(x.bit_length()) if x>>i&1)
def gather(reg,v):
    seen={}
    def value(x):
        if x not in seen:
            w=0
            for i in taps(x):w^=v[reg[i]]
            seen[x]=w
        return seen[x]
    return value
def check(s,*rr):
    z=[q for r in rr for q in r]
    return len(set(z))==len(z) and s.spare.isdisjoint(z)
def apply(s,l,r,z,terms):
    if not check(s,l,r,z):
        return type(s).emit_bipartite(s,l,r,z,terms)
    u=gather(l,s.v);v=gather(r,s.v)
    cx=t=0
    for a,b,c in terms:
        if not (a and b and c):continue
        d=u(a)&v(b)
        for k in taps(c):s.v[z[k]]^=d
        t+=1;cx+=a.bit_count()+b.bit_count()+c.bit_count()-3
    s.ops['CCX']+=t;s.ops['CX']+=cx*2
def pay(s,l,r,mids,terms):
    if not check(s,l,r):
        return type(s).pay_bipartite_hmr(s,l,r,mids,terms)
    u=gather(l,s.v);v=gather(r,s.v)
    cx=t=0
    for a,b,c in terms:
        if not c:continue
        assert a and b
        d=u(a)&v(b)
        for k in taps(c):
            m=mids[k];assert m in s.hmr_paid
            s.hmr_paid[m]^=d
        t+=c.bit_count();cx+=(a.bit_count()+b.bit_count()-2)*c.bit_count()
    s.ops['CZ_IF']+=t;s.ops['CX']+=cx*2
def enter(s):
    assert 'emit_bipartite' not in vars(s) and 'pay_bipartite_hmr' not in vars(s)
    s.emit_bipartite=lambda *a:apply(s,*a)
    s.pay_bipartite_hmr=lambda *a:pay(s,*a)
def leave(s):
    del s.emit_bipartite,s.pay_bipartite_hmr
