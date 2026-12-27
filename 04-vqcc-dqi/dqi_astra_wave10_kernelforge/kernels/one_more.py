# SPDX-License-Identifier: Apache-2.0
"""Certificates for one additional 24-variable alternating direction.
The exceptional symmetric cosets get a second check in native CaDiCaL.
"""
from pathlib import Path
from itertools import combinations
from collections import Counter,defaultdict
from span import root,outer,basis,rank,allrankone,span
from seeds import dual,power
from pysat.solvers import Cadical195
from pysat.card import CardEnc,EncType
import json
def sat_check(rows,vars,budget):
    # For each removed gate, require that label times unknown vector = weight.
    # An unselected gate imposes no constraint.
    with Cadical195() as tool:
        top=12*vars
        take=[]
        for label,w in rows:
            top+=1;guard=top;take.append(guard)
            for k in range(12):
                ids=[12*j+1+k for j in range(vars) if label>>j&1]
                a=ids[0]
                for b in ids[1:]:
                    top+=1;c=top
                    for clause in ([a,b,-c],[-a,-b,-c],[-a,b,c],[a,-b,c]):
                        tool.add_clause(clause)
                    a=c
                tool.add_clause([-guard,a if w>>k&1 else -a])
        for clause in CardEnc.atleast(take,bound=budget,top_id=top,encoding=EncType.seqcounter).clauses:
            tool.add_clause(clause)
        assert tool.solve()==False
def check(name):
    t=[tuple(map(int,l.split())) for l in (root/'kernels/seeds'/(name+'.dat')).read_text().splitlines()]
    if name.startswith('a2_'):
        i=int(name[-2:])
        if i:
            inv=power(11*i+5,4094)
            t=[(a,dual(dual(b,inv),5*i+2),w) for a,b,w in t]
    assert all(a==b for a,b,w in t)
    assert len(set(w for a,b,w in t))==42
    D,H=basis(outer(a,b) for a,b,w in t)
    assert len(D)==42 and not H
    piv=sorted(D,reverse=True)
    found=defaultdict(list)
    for i in range(1,4096):
        x=outer(i,i);c=0
        for k in piv:
            if x>>k&1:x^=D[k][0];c^=D[k][1]
        found[x].append(c)
    gates=len(found.pop(0))
    if gates==49:
        n,L=allrankone(t)
        B,h=basis(outer(a,b) for a,b in L)
        assert len(h)==7 and sum(z.bit_count() for z in h)==49
        tab={(a,b):c for a,b,c in t}
        sp=[{tab.get(e,0) for i,e in enumerate(L) if z>>i&1} for z in h]
        assert all(rank(group)==3 and len(group)==7 for group in sp)
        assert len(set.union(*(set(span(g)) for g in sp)))==50 # 7*7+1, counting the common zero once
        assert max(map(len,found.values()))==1
    else:assert gates==42
    total=cases=0
    for v in found.values():
        if len(v)<4:continue
        for k in range(4,len(v)+1):
            for g in combinations(v,k):
                labels=[(sum(((x^g[0])>>j&1)<<i for i,x in enumerate(g[1:])),w) for j,(a,b,w) in enumerate(t)]
                rows=[(d,w)for d,w in labels if d]
                if len(rows)<k+1:continue
                for choice in combinations(rows,k+1):
                    assert rank(d for d,w in choice)<rank((d<<12)^w for d,w in choice)
                    total+=1
                sat_check(rows,k-1,k+1);cases+=1
    return dict(name=name,internal=gates,cosets=dict(Counter(map(len,found.values()))),rank_tests=total,unsat=cases)
if __name__=='__main__':
    records=[]
    for p in sorted((root/'kernels/seeds').glob('*.dat')):
        if p.stem.startswith(('wr','kara')):continue
        t=check(p.stem)
        records.append(t);print(t,flush=True)
    print('seeds',len(records),'rank tests',sum(v['rank_tests'] for v in records),'UNSAT',sum(v['unsat'] for v in records))
    (root/'receipts/extended.json').write_text(json.dumps(records,indent=2)+'\n')