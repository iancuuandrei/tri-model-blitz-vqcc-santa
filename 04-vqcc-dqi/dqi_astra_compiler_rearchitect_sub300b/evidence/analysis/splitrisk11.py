# SPDX-License-Identifier: Apache-2.0
"""Paired polynomial sanity experiment, not an engine or verifier draw.
Use archive padding, random distinct physical roots and the current omitted points.
"""
from pathlib import Path
import sys,random,json,math
from collections import Counter
from trace_plan import FULL
here=Path(__file__).resolve().parent
runs=here/'stack/fixed_input/runs'
sys.path.insert(0,str(next(runs.glob('*outer-splice'))))
from held_split_pivots import frame,RealPair,M,mul,add,scale
from quadratic import deflate,places
m=[RealPair(FULL[16+2*i]) for i in range(8)]
assert all(FULL[17+2*i]==v.x^1 for i,v in enumerate(m))
pairs=tuple(FULL[16:32])
rows=[s.split()for s in next(runs.glob('*direct-bezout/physical_locators.dat')).read_text().splitlines()]
wts=[float(r[1]) for r in rows]
rng=random.Random(652139907)
def model(N):
    counts=Counter()
    for _ in range(N):
        row=rng.choices(rows,weights=wts)[0]
        roots=rng.sample(range(1,4096),int(row[0]))
        d=list(map(int,row[2:]))
        for x in roots:d=mul(d,[x,1])
        a=[M.sqrt(v)for v in d[1::2]];bb=[M.sqrt(v)for v in d[::2]]
        assert a[-1]!=0
        b=add(bb,scale(a,M.div(bb[-1],a[-1])))
        ar,br=a,b
        for i,p in enumerate(m):
            step,reason=frame(ar,br,p)
            if reason:
                counts['split_first_failure_'+str(i)+'_'+reason[0]]+=1
                counts['split_pivot_failure']+=1
                break
            ar,br=step
        else:
            if not br or not br[0]:counts['split_leaf_failure']+=1
            else:counts['split_valid']+=1
        ar,br=a,b
        for i,p in enumerate(places[:8]):
            step,reason=deflate(ar,br,p)
            if reason:
                counts['irreducible_pivot_failure']+=1
                break
            ar,br=step[2:]
        else:
            if not br or not br[0]:counts['irreducible_leaf_failure']+=1
            else:counts['irreducible_valid']+=1
        hits=len(set(roots).intersection(pairs))
        counts['split_locator_hits_'+str(hits)]+=1
    return dict(seed=652139907,trials=N,points=pairs,counts=counts,inputs='Random locations, archived padding and weights, no native decoding.')
if __name__=='__main__':
    d=model(32768)
    print(json.dumps(d,indent=2))
    Path('../receipts/splitrisk11.json').write_text(json.dumps(d,indent=2))
