# SPDX-License-Identifier: Apache-2.0
"""Transposed Frobenius products give a reversible evaluation tree on the dirty coefficient words."""
import hashlib,json,sys
from functools import lru_cache
from three_factor import BASE,OLD
from trees4 import price,cost
from boolean import mul,trace,frob,bits
from fused import prepared
from tree import maps,parity
def load():
    rows=json.loads((BASE/"receipts"/"trees4.json").read_text())["PROJECTED"]["per_level"]
    trees={z['m']:tuple((i,tuple(b)) for i,b in z['plan']) for z in rows}
    for m,t in trees.items():
        assert sorted(k+(1<<b) for k,E in t for b in E)==list(range(1,m))
    return trees
TREES=load()
def gram(x):return sum(trace(mul(x,1<<i))<<i for i in range(12))
def make_gram():
    columns=[gram(1<<j) for j in range(12)]
    a=[0]
    for v in columns:a+=[u^v for u in a]
    off={v:i for i,v in enumerate(a)}
    assert len(off)==4096 and off[0]==0
    return a,off
G,Ginv=make_gram()
def bitmask(B):return sum(1<<j for j in B)
def direct(matrix,S):
    w=S.copy()
    cx=0
    for A,B,D in matrix:
        assert A and B and D
        seq=[(j,A[0]) for j in A[1:]]+[(j,B[0]) for j in B[1:]]+[(D[0],j) for j in D[1:]]
        for x,y in seq:w[y]^=w[x]
        w[D[0]]^=w[A[0]]&w[B[0]]
        for x,y in reversed(seq):w[y]^=w[x]
        cx+=2*len(seq)
    return w,cx
@lru_cache(maxsize=None)
def packet(E):
    assert sorted(set(E))==list(E)
    fr,_=prepared(tuple((b,1) for b in E))
    size=24+12*len(E)
    # Address order: destination (12), x (12), independent children (12 bits each).
    trans=[]
    for f,g,dst in fr:
        q=bitmask(dst)
        w=[24+12*i+j for i in range(len(E)) for j in bits(G[(q>>(12*i))&4095])]
        trans.append((w,[12+j for j in g],bits(Ginv[bitmask(f)])))
    assert len(trans)==cost[bitmask(E)]
    # Execute every individual CX and CCX on all pairs of basis vectors AND dirty random inputs.
    n=144*len(E)
    S=[int.from_bytes(hashlib.shake_256(bytes([j,bitmask(E)])).digest(512),"little")<<n for j in range(size)]
    for i in range(len(E)):
        for j in range(12):
            for k in range(12):
                z=1<<(144*i+12*j+k)
                S[12+j]|=z;S[24+12*i+k]|=z
    W,cx=direct(trans,S)
    assert W[12:]==S[12:]
    for k in range(12):
        v=W[k]^S[k]
        for i,b in enumerate(E):
            for x,y in maps(b)[1][k]:v^=S[12+x]&S[24+12*i+y]
        assert not v
    return trans,cx
def lower(c,matrix,wires):
    assert len(wires)==len(set(wires)) and not c.spare.intersection(wires)
    for A,B,D in matrix:
        seq=[(wires[j],wires[A[0]]) for j in A[1:]]+[(wires[j],wires[B[0]]) for j in B[1:]]+[(wires[D[0]],wires[j]) for j in D[1:]]
        for x,y in seq:c.cx(x,y)
        c.ccx(wires[A[0]],wires[B[0]],wires[D[0]])
        for x,y in reversed(seq):c.cx(x,y)
def transfer(c,r,x,g,divide):
    m=len(r)
    c.add(x,r[-1])
    tree=TREES[m]
    for reverse in [False,True]:
        for parent,E in (tree if reverse else reversed(tree)):
            # Apply an XOR to the parent from all of its children in one product group.
            vec=r[parent]+x+sum([r[parent+(1<<b)] for b in E],[])
            lower(c,packet(E)[0],vec)
        if not reverse:c.scale(r[0],[g],divide=divide)
    c.add(x,r[-1])
def main():
    types=sorted(set(e for t in TREES.values() for _,e in t))
    rows=[]
    for E in types:
        M,cx=packet(E)
        rows.append(dict(exponents=E,CCX=len(M),CX=cx,basis_lanes=144*len(E),dirty_lanes=4096,
            digest=hashlib.sha256(json.dumps(M,separators=(',',':')).encode()).hexdigest()))
    orig=sum(8*42*(m-1)+468 for m in TREES)
    now=sum(8*price(t)+468 for t in TREES.values())
    assert orig==99348 and now==85332
    result=dict(VERIFIED=dict(scope="all binary tensors and gate schedules of transposed units, no whole circuit charge",
        patterns=rows,trace_gram_columns=[G[1<<i] for i in range(12)],independent_input_pairs=sum(r["basis_lanes"] for r in rows),
        total_dirty_checks=4096*len(rows),errors=0),PROJECTED=dict(old=orig,new=now,delta=now-orig))
    print("VERIFIED",len(rows),result["VERIFIED"]["independent_input_pairs"],result["PROJECTED"])
    (BASE/"receipts"/"transpose.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":main()
