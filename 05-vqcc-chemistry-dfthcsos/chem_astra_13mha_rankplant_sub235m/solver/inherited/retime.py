# SPDX-License-Identifier: Apache-2.0
"""Search the 3|8 tail against the already built first window. Choose a prefix
of later controls with low rank modulo that window. Choose terminal anchors
inside its actual quadratic subspace, without protecting fixed qubit indices."""
from steer import *

def right_kernel(W,terms,seed,trials,n):
    # Optimize the rank mod W by sampling subsets of 32 pairs in the
    # codimension-67 quotient. All powers are ordinary GF(2) vectors.
    H=[h for _,_,x,y,_ in terms for h in (x,y)]
    S=span(W);r=0;rows=[]
    for h in H:
        v=solve(S,h)
        if v is None:
            v=1<<(len(W)+r);add(S,h,v);r+=1
        rows.append(v>>len(W))
    # Work in the quotient of 8 fixed columns to fit native u64.
    B=span(rows[:8]);buf=[]
    for x in rows[8:]:
        v=solve(B,x)
        if v is None:
            v=1<<len(B);add(B,x,v)
        buf.append(v>>8)
    assert max(buf).bit_length()<=64
    dual=(c_uint64*len(buf))(*buf)
    out=(c_int*(len(buf)//2))();hist=(c_int*65)()
    price=lib.order38(len(buf)//2,dual,n-4,trials,seed,out,hist)
    return terms[:4]+[terms[i+4] for i in out],dict(quotient=r,prefix_pairs=n,rank=price+8,trials=trials,seed=seed,hist={j:y for j,y in enumerate(hist) if y})
