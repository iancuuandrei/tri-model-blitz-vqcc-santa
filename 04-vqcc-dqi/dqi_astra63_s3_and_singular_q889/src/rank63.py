# SPDX-License-Identifier: Apache-2.0
from itertools import combinations
import json,sys,collections
from pathlib import Path
src=Path(__file__).resolve().parent
p=src/'stack/fixed_input/runs/20261119T020200Z-return-payments'
def xor(seq):
    v=0
    for z in seq:v^=z
    return v
def outer(a,b):
    return sum(b<<(12*j) for j in range(12) if a>>j&1)
def basis(seq):
    b={}
    for i,x in enumerate(seq):
        w=1<<i
        while x:
            k=x.bit_length()-1
            if k not in b:b[k]=x,w;break
            v,c=b[k];x^=v;w^=c
    return b
def reduce(b,x):
    w=0
    while x:
        k=x.bit_length()-1
        if k not in b:break
        v,c=b[k];x^=v;w^=c
    return x,w
def residual(b,x):
    for k in sorted(b,reverse=True):
        if x>>k&1:x^=b[k][0]
    return x
def finish(fs):
    b=basis([outer(a,c) for a,c in fs])
    col=[[residual(b,1<<(12*i+j)) for j in range(12)]for i in range(12)]
    v=[0]*12;prev=0;found={}
    for st in range(1,4096):
        a=st^(st>>1);ix=(a^prev).bit_length()-1;v=[x^y for x,y in zip(v,col[ix])];prev=a
        q={};ker=[0]
        for j,x in enumerate(v):
            x,c=reduce(q,x);c^=1<<j
            if x:q[x.bit_length()-1]=x,c
            else:ker+=[z^c for z in ker]
        for k in ker[1:]:
            q,w=reduce(b,outer(a,k));assert q==0;found[(a,k)]=w
    return found
def terms():return json.loads((p/"minorcircuit_22187.json").read_text())["terms"]
if __name__=="__main__":
    ts=terms();fs=[(a,b)for a,b,w in ts];pairs=finish(fs)
    print("basis",len(fs),"rank1 directions",len(pairs),collections.Counter(x.bit_count() for x in pairs.values()))
    print("same left/right/out",[(len(set(v)),collections.Counter(collections.Counter(v).values())) for v in zip(*ts)])
    print([(a,b,hex(x))for (a,b),x in pairs.items() if x.bit_count()>1])
    d=json.loads((p/"minor_constraints_22181.json").read_text())
    print(d['args'],d['existing_terms'])
    T=[(a,w) for a,w in zip(d['constraint_rows'],d['rhs'])]
    print("constraint rows",collections.Counter((w==0,a==0) for a,w in T))
    print("rank of dependencies",len(basis([a | (w<<14) for a,w in T])))
    print("witness rank",len(basis([outer(a,b) for a,b in fs])))
    print("components",[(i,a,w)for i,(a,w)in enumerate(T)if a][:8])
