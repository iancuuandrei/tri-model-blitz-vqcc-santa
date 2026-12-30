"""A small, exhaustive counterexample to keeping only stand-alone optima.
This is a synthetic regression test, not a Kaggle result. Python 3.10+.
"""
from collections import defaultdict
from itertools import combinations, combinations_with_replacement, product
import json
from cone_audit import check,partition

S=frozenset((2,5,11))
T=(41,86,167)
LIMIT=10_000

def results(available):
    for a,b in combinations_with_replacement(sorted(available),2):
        for z,op in ((a+b,'+'),(b-a,'-'),(a*b,'*'),(b//a if b%a==0 else 0,'/')):
            if 0<z<=LIMIT and z not in available: yield z,(op,b,a)

def shortest_sets():
    # Until depth 3, at most six live values. Duplicating a value or discarding
    # one cannot help. Enumerate sets, merging alternative schedules safely.
    states={S}
    depth=dict.fromkeys(S,0)
    options=defaultdict(set)
    for k in range(1,4):
        nxt=set()
        for v in states:
            for z,_ in results(v):
                w=v|{z}
                nxt.add(w)
                if z in T and depth.setdefault(z,k)==k: options[z].add(w-S)
        states=nxt
    return depth,options

def join():
    # Solve t=b*h+r with b,r from an unchanged input bank. Keep the
    # intersection across goals first. Find a cheap derivation of h second.
    requests=defaultdict(dict)
    for t,b,r in product(T,sorted(S),sorted(S)):
        if t>r and (t-r)%b==0:
            h=(t-r)//b
            if h not in S: requests[h][t]=(b,r)
    proposals={}
    for x,first in results(S):
        for h,second in results(S|{x}):
            if len(requests.get(h,()))!=len(T): continue
            path=[first,second]
            for t in T:
                b,r=requests[h][t]
                path.extend([('*',b,h),('+',b*h,r)])
            proposals.setdefault(h,path)
    return proposals

def emit(path):
    regs={v:i for i,v in enumerate(sorted(S))}
    out=[]
    for op,a,b in path:
        z=next(z for z,triple in results(set(regs)) if triple==(op,max(a,b),min(a,b)))
        if op in ('-','/') and a<b: raise ValueError('reversed operands')
        d=len(regs)
        out.append([op,regs[a],regs[b],d])
        regs[z]=d
    return out

def tiny(starts,targets,limit=LIMIT):
    return {'starting_values':json.dumps(starts),'targets':json.dumps(targets),'value_limit':limit,'registers':48}

def unit_tests():
    # Repeated read and destination aliasing. A target that disappears survives as a hit.
    p=[['+',0,0,0],['*',0,0,1],['-',1,0,0]]
    pins=check(tiny([2],[2,4,12]),p)
    assert pins=={0,2}
    assert [r[3] for r in partition(p)[0]]==[1,2]
    assert [r[3] for r in partition(p,pins)[0]]==[1,2]
    chain=p[:2]
    assert [r[3] for r in partition(chain)[0]]==[2]
    assert [r[3] for r in partition(chain,{0})[0]]==[1,1]
    assert [r[3] for r in partition(chain,edge_fan=True)[0]]==[1,1]
    for bad in [['/',1,0,2],['-',0,0,2],['+',2,1,1],['*',1,1,1],['+',1,1,48]]:
        try: check(tiny([2,5],[],10),[bad])
        except ValueError: pass
        else: raise AssertionError('bad arithmetic accepted')
    try: check(tiny([2],[7]),[])
    except ValueError: pass
    else: raise AssertionError('missing target accepted')

def main():
    if not __debug__: raise RuntimeError("Run without -O so the checks are active")
    unit_tests()
    d,opts=shortest_sets()
    assert [d[t] for t in T]==[3,3,3]
    assert [len(opts[t]) for t in T]==[5,1,1]
    assert all(not a&b for x,y in combinations(T,2) for a,b in product(opts[x],opts[y]))
    least_union=min(len(frozenset.union(*sets)) for sets in product(*(opts[t] for t in T)))
    path=join()[15]
    prog=emit(path)
    assert len(check(tiny(sorted(S),T),prog))==3
    assert least_union==9 and len(prog)==8
    print('PASS. Stand-alone minimum costs:',[d[t] for t in T])
    print('Distinct shortest value sets:',[len(opts[t]) for t in T])
    print('Minimum union of stand-alone optima:',least_union)
    print('A joint plan (no claim of global optimality):',len(prog),path)
    print('Validated toy register program:',json.dumps(prog,separators=(',',':')))

if __name__=='__main__': main()
