# SPDX-License-Identifier: Apache-2.0
"""Independent reachable-set enumeration, no import from Santa Lab."""
import sys
from pathlib import Path

import budget
import json,itertools,hashlib,time
from collections import defaultdict
from budget import PROJECT, check_rss
S=(2,5,11);T=(41,86,167);L=10000
def outputs(v):
    found={}
    for i,a in enumerate(v):
        for b in v[:i+1]:
            h,l=max(a,b),min(a,b)
            for op,c in (('+',a+b),('-',h-l),('*',a*b),('/',h//l if h%l==0 else 0)):
                if 1<=c<=L and c not in v:found.setdefault(c,(op,h,l))
    return found
def replay(plan):
    r=list(S);out=[]
    for op,a,b,v in plan:
        x=r.index(a);y=r.index(b)
        assert v==({'+':a+b,'-':a-b,'*':a*b,'/':a//b}[op])
        assert op!='/' or a%b==0
        assert 1<=v<=L and v not in r and len(r)<48
        out.append([op,x,y,len(r)]);r.append(v)
    assert set(T)<=set(r)
    return out
def individual():
    opt={t:[] for t in T};states={S};counts=[1]
    for depth in range(1,4):
        new={tuple(sorted(s+(z,))) for s in states for z in outputs(s)}
        counts.append(len(new))
        for t in T:
            if not opt[t]:opt[t]=sorted([sorted(set(s)-set(S)) for s in new if t in s])
        states=new
    union=min(len(set().union(*a)) for a in itertools.product(*opt.values()))
    return dict(levels=counts,minimum_sets=opt,minimum_union=union)
def saturate(values):
    w=tuple(sorted(values));moves=[]
    while True:
        ops=outputs(w)
        t=next((v for v in T if v in ops),None)
        if t is None:return w,moves,ops
        w=tuple(sorted(w+(t,)));moves.append(ops[t]+(t,))
def exact():
    # Ignore all duplicate productions and storage erasures. For this
    # small task every reachable value can stay live. Each target costs
    # exactly one production. As soon as one is feasible, saturate it.
    # Enumerate sets by number of non-target productions.
    states={S:[]};levels=[]
    for depth in range(5):
        levels.append(dict(auxiliaries=depth,distinct=len(states),
            hit_histogram=[sum(sum(t in s for t in T)==k for s in states) for k in range(4)]))
        print(levels[-1],flush=True)
        for s,path in states.items():
            if all(t in s for t in T):
                return dict(minimum=depth+3,levels=levels,plan=path,ops=replay(path))
        if depth==4:break
        nxt={}
        for s,path in states.items():
            for z,expr in outputs(s).items():
                assert z not in T
                w,extra,_=saturate(s+(z,))
                if w not in nxt:nxt[w]=path+[expr+(z,)]+extra
        states=nxt
        check_rss()
    # With four auxiliaries excluded, derive the first non-dominated
    # fifth one. Test the final target closure without storing a fifth layer.
    for s,path in states.items():
        for z,expr in outputs(s).items():
            w,extra,_=saturate(s+(z,))
            if all(t in w for t in T):
                p=path+[expr+(z,)]+extra
                return dict(minimum=8,levels=levels,plan=p,ops=replay(p))
    raise RuntimeError('No plan of length 8')
def terminal_only():
    # Robustness control. If no target is ever read, target writes can
    # all be moved to the end. Count helpers separately up to the 8-step
    # upper bound provided by the lab. One definition per value suffices.
    states={S:[]};levels=[]
    for depth in range(5):
        nxt={};levels.append(len(states))
        for s,path in states.items():
            traces=outputs(s)
            if set(T)<=traces.keys():
                p=path+[traces[t]+(t,) for t in T]
                return dict(minimum=depth+3,levels=levels,plan=p,ops=replay(p))
            if depth==4:continue
            for z,expr in traces.items():
                if z not in T:nxt.setdefault(tuple(sorted(s+(z,))),path+[expr+(z,)])
        states=nxt;check_rss()
    return dict(lower_bound=8,levels=levels)
if __name__=='__main__':
    t=time.perf_counter();a=individual();print(a)
    x=exact();print(x)
    z=terminal_only();print(z)
    a.update(global_optimum=x,terminal_targets_only=z,peak_bytes=check_rss(),seconds=time.perf_counter()-t)
    Path(__file__).with_name('toy_certificate.json').write_text(json.dumps(a,indent=2)+'\n')
