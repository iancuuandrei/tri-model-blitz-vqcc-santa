# SPDX-License-Identifier: Apache-2.0
"""Exact pinned interval coloring of a KMX schedule using native CaDiCaL.
A qubit can be recycled only at an unconditional HMR. Unread zero
ancillas are implicit. No knowledge of non-Clifford data values is used.
"""
import json,re,sys,hashlib
from pathlib import Path
from pysat.solvers import Cadical195
from pysat.card import CardEnc,EncType
from pysat.formula import IDPool

Q=re.compile(r'\bq(\d+)\b')
def split(text,early):
    rows=text.splitlines()
    vars0={int(Q.search(s)[1]) for s in rows if s.startswith('APPEND_TO_REGISTER')}
    assert vars0==set(range(22))
    begin={w:0 for w in vars0}
    last={w:0 for w in vars0}
    seen=set()
    spans=[]
    depth=0
    outer=0
    counts=[0,0]
    for j,s in enumerate(rows,1):
        if s.startswith('PUSH_CONDITION'):
            assert not depth
            depth=1;outer=j
        if s.startswith('POP_CONDITION'):
            assert depth;depth=0
        wires=[int(w) for w in Q.findall(s)]
        if s.startswith('HMR') and depth==0 and ' if ' not in s:
            w,=wires
            counts[0]+=1
            if w not in begin:continue # X measurement of a fresh zero
            hi=2*last[w]+1 if early else 2*j
            if hi<2*j-1:counts[1]+=1
            lo=begin.pop(w)
            spans.append((lo,hi,w,w if lo==0 else None))
            last.pop(w)
        else:
            for w in wires:
                if w not in begin:begin[w]=2*(outer if depth else j)
                # The only nested operations emitted inside a condition
                # are phase repairs. Keep the entire region atomic.
                last[w]=j if not depth else outer+2
    assert not depth
    for w,lo in begin.items():
        spans.append((lo,2*len(rows)+2,w,w if w in vars0 else None))
    return sorted(spans),counts

def overlap(spans):
    active=[]
    edges=[]
    witness=[]
    for i,(l,h,w,p) in enumerate(spans):
        active=[j for j in active if spans[j][1]>=l]
        edges.extend((j,i) for j in active)
        active.append(i)
        if len(active)>len(witness):witness=active[:]
    return edges,witness

def feasible(spans,edges,width):
    # Fixed endpoint labels are propagated before generating edge clauses.
    dom=[set(range(width)) if p is None else {p} for l,h,w,p in spans]
    for i,j in edges:
        if spans[i][3] is not None:dom[j].discard(spans[i][3])
        if spans[j][3] is not None:dom[i].discard(spans[j][3])
    if not all(dom):return None
    ids=IDPool()
    with Cadical195() as solver:
        for i,d in enumerate(dom):
            pool=[ids.id((i,v)) for v in sorted(d)]
            solver.add_clause(pool)
            if len(pool)>1:
                solver.append_formula(CardEnc.atmost(pool,bound=1,vpool=ids,encoding=EncType.seqcounter).clauses)
        for i,j in edges:
            for v in sorted(dom[i]&dom[j]):
                solver.add_clause([-ids.id((i,v)),-ids.id((j,v))])
        if not solver.solve():return None
        marked=set(solver.get_model())
        colors=[next(v for v in d if ids.id((i,v)) in marked) for i,d in enumerate(dom)]
    assert all(colors[i]!=colors[j] for i,j in edges)
    assert all(p is None or p==colors[i] for i,(_,_,_,p) in enumerate(spans))
    return colors

def audit(folder):
    f=folder/'invsqrt.kmx'
    raw=f.read_bytes()
    text=raw.decode('ascii')
    cap=max(map(int,Q.findall(text)))+1
    spans,stats=split(text,True)
    _,fixed=overlap(split(text,False)[0])
    edges,wit=overlap(spans)
    for width in range(len(wit),cap+1):
        coloring=feasible(spans,edges,width)
        if coloring is not None:break
    else:raise AssertionError('no coloring at generated cap')
    out=dict(sha256=hashlib.sha256(raw).hexdigest(),allocated=cap,hmrs=stats[0],movable=stats[1],
             fixed_peak=len(fixed),earliest_peak=len(wit),minimum_pinned_width=width,
             overlap_edges=len(edges),intervals=len(spans),witness=wit,assignment=coloring,
             model='Fixed non-HMR order. Unconditional HMRs may follow the last use immediately. Input and output x locations pinned. CaDiCaL 1.9.5.')
    print(folder,{k:v for k,v in out.items() if k not in ('assignment','witness','model')},flush=True)
    (folder/'liveness.json').write_text(json.dumps(out)+'\n')

if __name__=='__main__':
    base=Path(__file__).resolve().parent
    for name in sys.argv[1:]:
        f=(base/name).resolve()
        assert f.is_relative_to(base)
        audit(f)
