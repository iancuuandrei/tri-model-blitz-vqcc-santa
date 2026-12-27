# SPDX-License-Identifier: Apache-2.0
"""Exact quadratic phase interpolation with five retained lookup products."""
from functools import lru_cache
import numpy as np
from pprm import ones,zeta

def mixgen(seed):
    while True:
        seed^=(seed<<13)&0xffffffff
        seed^=seed>>17
        seed^=(seed<<5)&0xffffffff
        yield seed

@lru_cache(maxsize=1)
def quadratic_basis():
    # The masks describe known address-dependent functions, never dirty words.
    # A CNOT shear on the existing basis preserves the span of all degree <= 2
    # products. Each extra clean AND extends it. Validate the full span below.
    rng=mixgen(54547)
    a=np.arange(1024)
    val=[((a>>j)&1).astype(np.uint8) for j in range(10)]
    for j in range(5):val.append(val[j]&val[9])
    schedule=[]
    for _ in range(33):
        n=len(val)
        i=next(rng)%n
        j=next(rng)%(n-1)
        if j>=i:j+=1
        for k in range(n):
            if k in (i,j):continue
            for t in (i,j):
                if next(rng)&1:
                    val[t]^=val[k]
                    schedule.append((k,t))
        schedule.append((i,j,n))
        val.append(val[i]&val[j])
    # Bit-parallel Gauss-Jordan elimination. A * coeff = function on all
    # low addresses. The right inverse maps truth-table rows to phase terms.
    wires=[()];features=[np.ones(1024,dtype=np.uint8)]
    for i,x in enumerate(val):
        wires.append((i,));features.append(x)
        for j in range(i):
            wires.append((i,j));features.append(x&val[j])
    data=np.packbits(np.asarray(features).T,axis=1,bitorder='little')
    mat=[int.from_bytes(row.tobytes(),'little') for row in data]
    inv=[1<<i for i in range(1024)]
    piv=[]
    for col in range(len(wires)):
        bit=1<<col
        r=len(piv)
        pivot=next((k for k in range(r,1024) if mat[k]&bit),None)
        if pivot is None:continue
        mat[pivot],mat[r]=mat[r],mat[pivot]
        inv[pivot],inv[r]=inv[r],inv[pivot]
        for k in range(1024):
            if k!=r and mat[k]&bit:
                mat[k]^=mat[r]
                inv[k]^=inv[r]
        piv.append(wires[col])
        if len(piv)==1024:break
    assert len(piv)==1024,'Quadratic phase interpolation lost rank'
    return schedule,piv,[tuple(ones(t)) for t in inv]

def repair(circ,h,retained):
    schedule,piv,inv=quadratic_basis()
    refs=list(range(10))+retained+list(range(circ.temp,circ.temp+33))
    assert len(set(refs))==48
    for op in schedule:
        addr=[refs[k] for k in op]
        if len(addr)==2:circ.add('CX',*addr)
        else:circ.put(*addr)
    truth=zeta(h)
    for term,indices in zip(piv,inv):
        v=0
        for i in indices:v^=truth[i]
        wires=[refs[k] for k in term]
        for j in ones(v):circ.add(('NEG','Z','CZ')[len(wires)],*wires,read=1+j)
    for op in reversed(schedule):
        addr=[refs[k] for k in op]
        if len(addr)==2:circ.add('CX',*addr)
        else:circ.erase(*addr)
    for j,t in enumerate(retained):
        circ.erase(j,9,t)
