# SPDX-License-Identifier: Apache-2.0
"""Independently check the full field-valued tensors of every completed orbit pair."""
from pathlib import Path
import json
from gen_inputs import GF2Field
from collections import Counter
ROOT=Path(__file__).resolve().parent
F=GF2Field(12)
def frob(x,k):
    for _ in range(k%12): x=F.mul(x,x)
    return x
def trace(x):
    z=x
    for _ in range(11):z=F.mul(z,z)^x
    assert z in (0,1)
    return z
def coord_table(cols):
    # Enumerate actual field values by XOR, without using the lift solver.
    t=[0]
    for v in cols:t.extend([x^v for x in t])
    return {v:i for i,v in enumerate(t)}
def test(key,swap,expected):
    data=json.loads((ROOT/'search'/(key+'.json')).read_text())
    d=data['basis'];inv=coord_table(d)
    assert len(inv)==4096 and all(frob(t,6)==t for t in d[:6])
    rot=[[inv[frob(t,-j)] for t in d] for j in range(12)]
    outcomes=[]
    assert not data['witnesses']
    for seed in data['seeds']:
        for c in seed['completions']:
            mu=seed['mu']
            assert len(coord_table([frob(mu,i) for i in range(12)]))==4096
            assert len(coord_table(c['A']))==len(coord_table(c['B']))==4
            deficits=[];binary=0
            for i,x in enumerate(d):
                for j,y in enumerate(d):
                    got=0
                    for shift,p in enumerate(rot):
                        a,b=p[i],p[j]
                        if swap and shift%2:a,b=b,a
                        for q,w in zip((c['A'],c['B']),seed['weights']):
                            if sum((row&b).bit_count() for k,row in enumerate(q) if a>>k&1)%2:
                                got^=frob(w,shift)
                    miss=got^F.mul(x,y)
                    if miss:
                        assert i>=6 and j>=6
                        deficits.append((i,j,miss))
                        binary|=trace(F.mul(mu,miss))<<(8*(i-6)+j-6)
            assert binary==c['residual'] and binary and deficits
            outcomes.append(dict(weights=seed['weights'],wrong_basis_pairs=len(deficits),first=deficits[0],slice_residual=binary))
    assert len(outcomes)==expected==data['counts']['complete_pairs']
    return outcomes
if __name__=='__main__':
    out={name:test(name,s,n) for name,s,n in [('lift64',False,2),('lift64_swap',True,9),('lift64_singular',True,12)]}
    print('full-rank-24 near misses', {key:dict(Counter(x['wrong_basis_pairs'] for x in v)) for key,v in out.items()})
    (ROOT/'search/lift-check.json').write_text(json.dumps(out,indent=2))
