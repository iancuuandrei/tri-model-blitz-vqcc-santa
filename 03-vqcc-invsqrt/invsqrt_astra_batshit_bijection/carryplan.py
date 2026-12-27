# SPDX-License-Identifier: Apache-2.0
"""Bounded reversible scheduling of the carry predictor using BFS on live columns."""
from core import ROOT
from logic import plain,evaluate,factors
from random import Random
import json
from functools import lru_cache
from collections import deque

def plan(budget):
    src=json.loads((ROOT/'analysis/carrynet.json').read_text())
    net=src["net"]
    terms=src["terms"]
    n=len(net)
    rs=lambda a:sum(1<<(i-7) for i in set(a) if i>=7)
    deps=[rs(a+b) for a,b in net]
    needs=set(rs(t) for t in terms)
    @lru_cache(None)
    def neighbors(s):
        return [s^(1<<i) for i in range(n) if deps[i]&~s==0 and
                 (s&(1<<i) or s.bit_count()<budget)]
    @lru_cache(None)
    def paths(s,need):
        paths={s:[s]}
        q=deque([s])
        while q:
            z=q.popleft()
            if need==0 and z==0 or need and (z&need)==need:
                return paths[z][1:]
            for t in neighbors(z):
                if t not in paths:
                    paths[t]=paths[z]+[t]
                    q.append(t)
        return None

    best=28
    rng=Random(27)
    bestobj=None
    for _ in range(500):
        pending=needs-{0}
        seq=[0]
        while pending:
            z=seq[-1]
            cand=[]
            for e in sorted(pending):
                add=paths(z,e)
                if add is None:continue
                got={x for x in pending if any(not x&~a for a in add)}
                gain=len(got)/(len(add)+rng.random()*4)
                cand.append((gain,add,got))
            if not cand:return None
            _,p,g=max(cand)
            seq+=p
            pending-=g
        seq+=paths(seq[-1],0)
        if len(seq)//2+6>=best:continue
        buckets=[[] for a in seq]
        todo=terms[:]
        while todo:
            scores=[sum(1 for t in todo if rs(t)&~s==0) for s in seq]
            idx=max(range(len(seq)),key=lambda i:scores[i]+rng.random()*3 if scores[i] else -1)
            buckets[idx]=[t for t in todo if rs(t)&~seq[idx]==0]
            todo=[t for t in todo if rs(t)&~seq[idx]]
        cost=len(seq)//2+sum(len(factors(b)[1]) for b in buckets)
        if cost<best:
            best=cost
            bestobj=dict(states=seq,buckets=buckets,cost=best,budget=budget)
    return bestobj

def emit(c,ins,t):
    opt=json.loads((ROOT/'analysis/pebbles.json').read_text()).get(str(len(c.free)))
    if not opt:return False
    node=json.loads((ROOT/'analysis/carrynet.json').read_text())["net"]
    pool=ins+[None]*len(node)
    prev=0
    start=len(c.ops)
    for state,terms in zip(opt["states"],opt["buckets"]):
        if prev!=state:
            j=(prev^state).bit_length()-1
            a,b=node[j]
            if state&(1<<j):
                pool[7+j]=c.alloc()[0]
                evaluate(c,pool,a,b,lambda x,y:c.and_compute(x,y,pool[7+j]))
            else:
                evaluate(c,pool,a,b,lambda x,y:c.and_erase(x,y,pool[7+j]))
                pool[7+j]=None
        plain(c,t,pool,terms)
        prev=state
    assert prev==0 and opt["cost"]==c.toffolis_exp(c.ops[start:])
    return True

if __name__=="__main__":
    result={i:plan(i) for i in range(4,9)}
    print({k:v and v['cost'] for k,v in result.items()},flush=True)
    (ROOT/"analysis/pebbles.json").write_text(json.dumps(result,indent=2)+"\n")
