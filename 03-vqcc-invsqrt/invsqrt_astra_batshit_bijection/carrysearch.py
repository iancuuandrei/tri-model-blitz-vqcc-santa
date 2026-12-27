# SPDX-License-Identifier: Apache-2.0
"""Search a compact nonlinear feature basis for lifting the missing H1 carry bit."""
from itertools import combinations
from functools import reduce as foldxor
from operator import xor
from random import Random
import json
from h1 import tables
from logic import factors,plain,evaluate
from core import ROOT
from prefix import solve

def train():
    rows=tables()[0]
    sub=[(i,int(e)&1) for i,e in enumerate(rows) if e!=-99]
    y=sum(v<<k for k,(i,v) in enumerate(sub))
    mask=(1<<len(sub))-1
    inp=[sum(((i>>j)&1)<<k for k,(i,v) in enumerate(sub)) for j in range(7)]
    rng=Random(1701)
    def parity(ids,data):
        return foldxor(xor,(data[i] for i in ids),0)
    def fit(net):
        feat=inp.copy()
        for a,b in net:
            feat.append(parity(a,feat)&parity(b,feat))
        terms=[()]+[(i,) for i in range(len(feat))]+list(combinations(range(len(feat)),2))
        seq=[mask]+feat+[feat[i]&feat[j] for i,j in terms[len(feat)+1:]]
        z=solve(seq,y)
        if z is None:
            return
        assert parity([j for j in range(len(seq)) if z>>j&1],seq)==y
        use=[g for j,g in enumerate(terms) if z>>j&1]
        return use
    def quality(net):
        fs=fit(net)
        if fs is None:
            return 500
        return len(net)+len(factors(fs)[1])
    def test(net):
        while True:
            success=False
            for i in reversed(range(len(net))):
                t=7+i
                if any(t in a or t in b for a,b in net[i+1:]):
                    continue
                def rm(seq):
                    return [w-int(w>t) for w in seq]
                new=[(rm(a),rm(b)) for k,(a,b) in enumerate(net) if k!=i]
                if quality(new)<500:
                    success=True
                    net=new
                    break
            if not success:
                return net
    def pick(n):
        while True:
            a,b=[sorted(rng.sample(range(n),rng.randint(1,min(n-1,4)))) for _ in range(2)]
            if a!=b:
                return a,b
    best=500
    bestnet=None
    for _ in range(1200):
        if bestnet and rng.random()<.84:
            net=bestnet.copy()
            j=rng.randrange(len(net))
            net[j]=pick(7+j)
        else:
            net=[pick(7+j) for j in range(10)]
        if quality(net)>=500:
            continue
        net=test(net)
        k=quality(net)
        if (len(net),k)<(best,bestscore if bestnet else 500):
            best,bestscore,bestnet=len(net),k,net
            print('products',k,'scratch',len(net),flush=True)
            out=dict(net=net,terms=fit(net),products=k,scratch=len(net),care=len(sub))
            (ROOT/'analysis/carrynet.json').write_text(json.dumps(out,indent=2)+"\n")
    print(best,flush=True)

def apply(c,ins,t):
    f=ROOT/'analysis/carrynet.json'
    if not f.exists():
        return False
    data=json.loads(f.read_text())
    if data["scratch"]>len(c.free):
        return False
    wires=ins.copy()
    at=len(c.ops)
    for a,b in data["net"]:
        carry=c.alloc()[0]
        evaluate(c,wires,a,b,lambda x,y:c.and_compute(x,y,carry))
        wires.append(carry)
    undo=c.mirror(c.ops[at:])
    plain(c,t,wires,data["terms"])
    c.ops.extend(undo)
    c.free_(wires[len(ins):])
    return True

if __name__=="__main__":
    train()
