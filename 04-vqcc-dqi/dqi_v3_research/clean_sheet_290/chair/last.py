# SPDX-License-Identifier: Apache-2.0
"""Exact final-pair exchange (g,g*x) <-> (x,g), including the empty support.
Three 12-bit temporary words and a single parity wire. Swaps of roles are static relabelings.
"""
from collections import Counter
from functools import lru_cache

def exchange(g,value,terms,mul,reverse=False):
    live=840
    peak=840
    ops=Counter()
    def indices(mask):return [b for b in range(12) if (mask>>b)&1]
    @lru_cache(maxsize=None)
    def twist(mask,f):
        # Linear form applied to a Frobenius image of a register.
        coeff=[]
        for i in range(12):
            b=1<<i
            for _ in range(f):b=mul(b,b)
            if (mask&b).bit_count()%2:coeff.append(i)
        assert coeff
        return coeff
    def gateword(a,i,b,j,old=None):
        nonlocal live,peak
        if old is None:
            out=[0]*12
            live+=12
        else:
            assert old is not a and old is not b
            out=old[:]
        peak=max(peak,live+1)
        # One clean wire for the first parity also permits a and b to alias.
        for bit in (range(12) if old is not None else (None,)):
            if bit is not None:
                coefficient=out[bit]
                ops["HMR"]+=1
                out[bit]=0
            for form,dest in terms:
                if bit is not None and not (dest>>bit)&1:continue
                lhs=twist(form,i);rhs=twist(form,j)
                scratch=0
                for l in lhs:scratch^=a[l]
                for r in rhs[1:]:b[rhs[0]]^=b[r]
                if bit is not None:
                    coefficient^=scratch&b[rhs[0]]
                    ops["CZ_IF_HMR"]+=1
                else:
                    d=indices(dest)
                    for k in d[1:]:out[k]^=out[d[0]]
                    out[d[0]]^=scratch&b[rhs[0]]
                    for k in d[1:]:out[k]^=out[d[0]]
                    ops["CCX"]+=1
                    ops["CX"]+=2*(len(d)-1)
                for r in reversed(rhs[1:]):b[rhs[0]]^=b[r]
                for l in reversed(lhs):scratch^=a[l]
                ops["CX"]+=2*(len(lhs)+len(rhs)-1)
                assert scratch==0
            if bit is not None:assert coefficient==0
        if old is not None:
            assert not any(out)
            live-=12
        else:return out
    def init():
        u2=gateword(g,0,g,1)
        u3=gateword(g,0,u2,1)
        return u2,u3
    def release(u2,u3):
        gateword(g,0,u2,1,u3)
        gateword(g,0,g,1,u2)
    u2,u3=init()
    u5=gateword(u2,0,u3,2)
    release(u2,u3)
    del u2,u3
    u10=gateword(u5,0,u5,5)
    u11=gateword(g,0,u10,1)
    gateword(u5,0,u5,5,u10)
    del u10
    if reverse:
        out=gateword(g,0,value,0)
        gateword(u11,1,out,0,value)
    else:
        out=gateword(u11,1,value,0)
        gateword(g,0,out,0,value)
    u10=gateword(u5,0,u5,5)
    gateword(g,0,u10,1,u11)
    gateword(u5,0,u5,5,u10)
    del u10,u11
    u2,u3=init()
    gateword(u2,0,u3,2,u5)
    release(u2,u3)
    assert live==840 and peak==877 and ops['CCX']==378 and ops['HMR']==108
    return out,dict(peak_Q=peak,ops=dict(ops))
