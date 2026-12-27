# SPDX-License-Identifier: Apache-2.0
"""Algebraic lower bounds for one fused pair of complete odd non-restoring division rows."""
import json
from pathlib import Path
import numpy as np
from core import Tape, ONE, row
ROOT = Path(__file__).resolve().parent

def fused(a,s,d):
    mid = (a + (2*s-1)*2*d) & 2047
    t = mid>>10
    return (t<<10) | ((mid + (2*t-1)*d)&1023)

def inverse(b,s,d):
    t = b>>10
    mid = (t<<10) | ((b-(2*t-1)*d)&1023)
    return (mid-(2*s-1)*2*d)&2047

def rank(items):
    piv = {}
    for w in items:
        w = int(w)
        while w:
            p = w.bit_length()
            if p not in piv:
                piv[p]=w
                break
            w ^= piv[p]
    return len(piv)

def bound(outputs):
    # Simultaneous Boolean Mobius transform. A row is the 11-bit coefficient
    # vector of one input monomial across all output polynomials.
    c = outputs.astype(np.uint16).copy()
    n = len(c).bit_length()-1
    assert (1<<n)==len(c)
    for i in range(n):
        tmp = c.reshape(-1,2,1<<i)
        tmp[:,1] ^= tmp[:,0]
    deg = np.bitwise_count(np.arange(len(c),dtype=np.uint32))
    ranks = {k: rank(np.unique(c[deg>=k])) for k in range(2,n+1)}
    best = max((k-2+r,k,r) for k,r in ranks.items() if r)
    return dict(bound=best[0],degree=best[1],rank=best[2],ranks=ranks,
                degrees=[int(deg[(c>>j)&1!=0].max()) for j in range(11)])

def analyze():
    u = np.arange(1<<19,dtype=np.int64)
    a,s,d = u&2047,(u>>11)&1,257+(u>>12)*2
    b = fused(a,s,d)
    assert np.array_equal(inverse(b,s,d),a)
    out = dict(all_forward=bound(b),all_reverse=bound(inverse(a,s,d)))
    u = np.arange(1<<18,dtype=np.int64)
    s,d = (u>>10)&1,257+(u>>11)*2
    a = (u&1023)-(s<<10)
    assert np.all(np.abs(a)<4*d)
    b = fused(a,s,d)
    out["invariant_forward"]=bound(b)
    t = (u>>9)&1
    r = (u&511)-256
    assert np.all(np.abs(r)<d)
    b = (t<<10) | (r&1023)
    a = inverse(b,s,d)
    assert np.array_equal(fused(a,s,d),b)
    out["invariant_reverse"]=bound(a)
    out["two_rows"]=[]
    for bank in (3,4,5,6,7):
        c=Tape(22+bank)
        c.tag("BMx2")
        src=[ONE]+list(range(12,19))+[ONE]
        row(c,11,src,list(range(1,11)))
        row(c,10,src,list(range(10)))
        out["two_rows"].append(dict(Q_kernel=19+bank, bank=bank, forward=c.toffolis_exp(),
                                    reverse=c.toffolis_exp(c.rev(c.ops))))
    (ROOT/"analysis/radix4.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out,flush=True)

if __name__=="__main__":
    analyze()
