# SPDX-License-Identifier: Apache-2.0
"""Count implications per indexed parent, discarding duplicate index sets."""
from pathlib import Path
from itertools import combinations
from math import comb
from collections import Counter,defaultdict
import hashlib,json
root=Path(__file__).resolve().parents[1]
r=root.parent/'dimension_38'/'results'
def read(p):return json.loads(p.read_bytes())['VERIFIED']
w=read(r/'wider.json');f=read(r/'wider_final.json')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(r/'wider.tsv')==w['tsv'] and sha(r/'open18.jsonl')==f['open_sha']
open_=[json.loads(l)for l in (r/'open18.jsonl').read_text().splitlines()]
q=read(root/'results/rank39.json')
assert len(q)==len(open_)==10
for i,a in enumerate(open_):
    t=q[str(i)]
    assert t['parent']==a['parent'] and t['rank']==t['k']==a['k']
extra={(a['parent'],a['mask']) for a in open_}
byparent=defaultdict(list)
trials=Counter()
for row in (r/'wider.tsv').read_text().splitlines()[1:]:
    p,k,j,m,d=map(int,row.split()[:5])
    assert m.bit_count()==k and 14<k<=18 and m.bit_length()<=42
    byparent[p].append(m);trials[k]+=1
assert len(byparent)==68 and set(trials.values())=={408}
assert extra<={(i,m)for i,l in byparent.items()for m in l}
def subs(m,k):
    for omit in combinations([1<<j for j in range(42)if m>>j&1],m.bit_count()-k):yield m-sum(omit)
stats={}
for k in range(14,19):
    old=new=0
    for p,l in byparent.items():
        seen=set()
        for fresh in (False,True):
            for m in set(l):
                if ((p,m)in extra)==fresh and m.bit_count()>=k:seen.update(subs(m,k))
            if fresh:new+=len(seen)
            else:old+=len(seen)
    stats[k]=dict(previous=old,now=new,added=new-old,universe=len(byparent)*comb(42,k))
assert stats[14]['previous']==f['distinct_14']
print(stats)
dest=root/'results/coverage39.json'
data=dict(VERIFIED=dict(trials=trials,distinct=len({(i,m) for i,l in byparent.items() for m in l}),parents=len(byparent),implications=stats),scope='Distinct pairs (indexed parent, subset of indices). Implication by replacing a subset and preserving its other terms.')
if dest.exists():assert json.loads(dest.read_bytes())==json.loads(json.dumps(data))
else:dest.write_text(json.dumps(data,indent=2)+'\n')
