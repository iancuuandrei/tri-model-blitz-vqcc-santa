"""Count literal, same-operand opportunities for two simple rewrites.
Structure only. No target knowledge, no reachability or schedule guarantee.
"""
from collections import Counter,defaultdict
from itertools import combinations
from cone_audit import read,partition
import json,sys

def control(prog):
    groups,fan=partition(prog)
    pa=[]
    live={}
    mul=set()
    for i,(op,a,b,d) in enumerate(prog):
        pa.append((live.get(a,-1-a),live.get(b,-1-b)))
        if op=='*': mul.add(i)
        live[d]=i
    c=Counter()
    for i,(a,b) in enumerate(pa):
        if prog[i][0] in ('+','-') and a!=b and a in mul and b in mul and set(pa[a])&set(pa[b]):
            c['shared_factor']+=1
            if fan[a]==fan[b]==1: c['both_single_consumer']+=1
    # Flatten only contiguous multiplications in which a child has one consumer.
    # Preserve multiplicity in squares. Reject repeated local nodes for this control.
    owner={}
    for z in mul:
        for u in pa[z]:
            if u in mul and fan[u]==1: owner[u]=z
    groups_by_pair=defaultdict(set)
    direct=defaultdict(set)
    for z in mul: direct[tuple(sorted(pa[z]))].add(z)
    for z in mul-owner.keys():
        todo=[z]
        leaves=[]
        inside=set()
        repeated=False
        while todo:
            x=todo.pop()
            if x in inside:
                repeated=True
                break
            inside.add(x)
            for u in pa[x]:
                if owner.get(u)==x: todo.append(u)
                else: leaves.append(u)
        if repeated:
            c['excluded_internal_repetitions']+=1
            continue
        if len(inside)<2: continue
        c['groups']+=1
        found=False
        for key in set(combinations(sorted(leaves),2)):
            if direct[key]-inside: found=True
            if not direct[key]: groups_by_pair[key].add(z)
        c['groups_matching_existing_pair']+=int(found)
    candidates=[v for v in groups_by_pair.values() if len(v)>1]
    c['novel_pairs_found_in_multiple_groups']+=len(candidates)
    c['groups_linked_by_novel_pair']+=len(set().union(*candidates))
    return c

if __name__=='__main__':
    rows=read(sys.argv[1])
    with open(sys.argv[2],encoding='utf-8-sig') as f: fam=json.load(f)
    c=Counter()
    for uid,r in rows.items():
        if fam[uid] in ('independent','mixed'):
            c.update(control(json.loads(r['program'])))
    print(dict(c))
