# SPDX-License-Identifier: Apache-2.0
"""Independent linear algebra for the g_i=x_i e_i boundary, x=2^(label-1)."""
import numpy as np
from functools import lru_cache
def multiply(a,b):
    v=0
    for _ in range(12):
        if b&1:v^=a
        a=(a<<1)^(0x1053 if a>>11 else 0)
        b>>=1
    return v
x=[1]
for _ in range(4094):x.append(multiply(x[-1],2))
assert len(set(x))==4095 and multiply(x[-1],2)==1
pows=np.asarray([0]+x,dtype=np.uint16)
lg=np.zeros(4096,dtype=np.int32)
lg[pows[1:]]=np.arange(4095)
def elementary(j):
    # Rows of L_{x^-1}^T in the power basis, as bit masks.
    a=x[(1-j)%4095]
    assert multiply(a,x[j-1])==1
    rows=[multiply(a,1<<i) for i in range(12)]
    ops=[]
    def add(src,dst):
        rows[dst]^=rows[src]
        ops.append(12*src+dst)
    for i in range(12):
        if not (rows[i]>>i)&1:
            add(next(k for k in range(i+1,12) if (rows[k]>>i)&1),i)
        for k in range(12):
            if k!=i and (rows[k]>>i)&1:add(i,k)
    assert rows==[1<<i for i in range(12)]
    # Inverse of row reduction implements the intended matrix.
    return bytes(reversed(ops))
@lru_cache(maxsize=1)
def schedules():
    return [b""]+[elementary(j) for j in range(1,4096)]
def masks(table,ops,reverse=False):
    for j,prog in enumerate(schedules()):
        for code in (reversed(prog) if reverse else prog):
            src,dst=divmod(code,12)
            table[dst][j]^=table[src][j]
        ops["BIT_INVERT_IF"]+=len(prog)
def boundary(j,e,keep_s0=True):
    # Reference g and S0 (computed separately). This is test data, not a decoder.
    g=np.where(j==0,0,pows[1+(j.astype(np.int32)-1+lg[e])%4095]).astype(np.uint16)
    a=pows[j].copy()
    b=e.copy()
    v=np.zeros_like(a)
    for _ in range(12):
        v^=a*(b&1)
        b>>=1
        a=(a<<1)^((a>>11)*np.uint16(0x1053))
    assert np.array_equal(v,g)
    s0=np.bitwise_xor.reduce(v,axis=1)
    if keep_s0:g[:,-1]=s0
    return g
def toggle(g,ops):
    # Exactly 34*12 CX. No scratch. S0 XOR other entries gives the last g.
    for i in range(34):
        g[:,-1]^=g[:,i]
        ops["CX"]+=12

