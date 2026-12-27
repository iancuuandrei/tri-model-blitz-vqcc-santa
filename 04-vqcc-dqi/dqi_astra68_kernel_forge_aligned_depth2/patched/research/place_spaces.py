# SPDX-License-Identifier: Apache-2.0
"""Check direct-sum conditions for unrestricted within-place mixed gates."""
from ranklab import *
from itertools import product
def basis_of(values):
    tab={}
    for v in values:
        while v:
            k=v.bit_length()
            if k not in tab:tab[k]=v;break
            v^=tab[k]
    return list(tab.values())
def outer(a,b):
    return sum(b<<(j*128)for j in bits(a))
def m_rank(m):
    return rank([(m>>(i*128))&((1<<128)-1)for i in range((m.bit_length()+127)//128)])
def full_place(ts):
    A=basis_of([z for a,b,c,d,w in ts for z in (a,c)])
    B=basis_of([z for a,b,c,d,w in ts for z in (b,d)])
    assert len(A)==len(B)==4
    M=[outer(a,d)^outer(c,b)for a,b,c,d,w in ts]
    weights=[w for a,b,c,d,w in ts]
    assert rank(weights)==4
    mask=basis_of([sum((v>>j&1)<<i for i,v in enumerate(weights)) for j in range(max(weights).bit_length())])
    assert len(mask)==4
    contract=[linear(M,linear(mask,z)) for z in range(1,16)]
    assert {m_rank(v)for v in contract}=={4}
    return [outer(a,b) for a,b in product(A,B)],contract
def inspect(ts):
    assert len(ts)%5==0
    data=[full_place(ts[i:i+5]) for i in range(0,len(ts),5)]
    full=[m for A,_ in data for m in A]
    whole=rank(full)
    counts=[]
    # Distinct output frames are allowed. A direct sum means every local
    # input matrix is fixed by the resulting joint binary tensor.
    if len(full)==whole:counts=[16]*len(data)
    else:
        for i in range(len(data)):
            counts.append(whole-rank(full[:i*16]+full[i*16+16:]))
    return dict(blocks=len(data),all_dimensions=len(full),span=whole,
                direct=whole==len(full),unique_dimensions=counts,
                fixed_place_minimum=len(ts) if whole==len(full) else None)
if __name__=='__main__':
    loc=ROOT/'results'
    ws=json.loads((loc/'witnesses.json').read_text())
    reps={}
    for key in ('12','24','wronskian','convolution2','hankel2','convolution3','hankel3'):
        reps[key]=inspect(ws[key]);print(key,reps[key],flush=True)
    (loc/'places.json').write_text(json.dumps(reps,indent=2)+'\n')
