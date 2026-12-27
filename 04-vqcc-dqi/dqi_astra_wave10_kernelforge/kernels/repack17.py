# SPDX-License-Identifier: Apache-2.0
"""Test reversible live cuts of the eight selected output classes."""
from pathlib import Path
import layout17 as s
import itertools,sys
from collections import Counter
assign={}
for row in Path('receipts/old17-choices.txt').read_text().splitlines():
    k,t,a,b,z=map(int,row.split())
    assert s.lin(s.S,a)&s.lin(s.S,b)==z
    assign.setdefault((k,t),[]).append((a,b,z))
assert len(assign)==8
def variants():
    for g in itertools.product(*assign.values()):
        w=[s.rowrep(o,s.S+[a[-1] for a in g]) for o in s.Z]
        assert all(not q for _,q in w)
        s.GATES=[(a,b,sum((u>>(15+j)&1)<<i for i,(u,_) in enumerate(w))) for j,(a,b,_) in enumerate(g)]
        s.G=[(s.lin(s.S,a),s.lin(s.S,b)) for a,b,_ in g]
        s.P=[z for _,_,z in g]
        yield s.GATES
if __name__=='__main__':
    for k in (504,7):
        found=0
        for g in variants():
            q=s.solve(k,16)
            if q:
                print(k,q,g,flush=True)
                found+=1
        print(k,'solutions',found,flush=True)