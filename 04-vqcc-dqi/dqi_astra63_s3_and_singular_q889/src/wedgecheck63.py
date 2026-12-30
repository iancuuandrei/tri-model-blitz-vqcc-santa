# SPDX-License-Identifier: Apache-2.0
"""Certify a one-direction obstruction for the G inverse-polarization correction."""
from rank63 import *
from explore63 import table
from collections import Counter
if __name__=="__main__":
    ts=table((0,1,2,3,None))['g_cancel']
    assert (src/'tmp/g63.in').read_text()==''.join(f'{a} {b} {w}\n'for a,b,w in ts)
    orig=basis([outer(a,b)^outer(b,a)for a,b,w in ts])
    assert len(orig)==20
    weights=[w for a,b,w in ts]
    vals=[[0]+weights[4*i:4*i+4] for i in range(5)]
    assert all(len(basis(x))==4 for x in vals)
    labels=Counter(a^b for w in vals for a,b in combinations(w,2))
    assert len(labels)==50 and 0 not in labels
    counts=Counter();seen=set()
    for line in (src/'tmp/wedge63.out').read_text().splitlines():
        if line.startswith("core"):
            arms=list(map(int,line.split()[1:]))
            assert sorted(arms)==[15<<(4*k) for k in range(5)]
        if not line.startswith('extension '): continue
        v=list(map(int,line.split()[1:]));ids=v[::2];masks=v[1::2]
        k=len(ids);counts[k]+=1
        if k<=3:assert 2**(k-1)-1<=k
        else:
            assert k==10
            assert any(all((m&~u)==0 for m in masks)for u in arms)
        if k>=3:
            mats=[outer(t>>12,t&4095)^outer(t&4095,t>>12)for t in ids]
            for z,m in zip(mats,masks):assert reduce(orig,z^mats[0])==(0,m)
    sizes={int(l.split()[1]):int(l.split()[3])for l in (src/'tmp/wedge63.log').read_text().splitlines()if l.startswith("size ")}
    assert 25+sum(k*n for k,n in sizes.items())==4095*4094//6
    assert {k:n for k,n in sizes.items()if k>1}==counts
    result=dict(binary_planes=4095*4094//6,base_dimension=20,distinct_within_group_differences=len(labels),contained=25,other_groups=sizes,
         fixed_G_correction_minimum_any_one_extra_direction=20,paid_points=2*(15+13+11+9))
    print(result)
    (src/'receipts/wedge63.json').write_text(json.dumps(result,indent=2))
