# SPDX-License-Identifier: Apache-2.0
"""All 2^16 subwords, including simultaneous support, on the two near misses."""
from limited import *
from collections import Counter
import re
def run(file):
    s=next(line for line in (PROJECT/'receipts'/file).read_text().splitlines() if line.startswith('final '))
    edges,rem=s.split(' steps ')[1].split(' masks ')
    w=[divmod(int(e,16),16) for e in edges.split()]
    masks=[0]+[int(e,16) for e in rem.split(' faults ')[0].split()]
    assert len(w)==16
    opts=[tuple(range(11))]
    for a,b in w:
        cur=[]
        for perm in opts:
            v=list(perm);v[a],v[b]=v[b],v[a]
            cur.append(tuple(v))
        opts+=cur
    n=[];bad=[]
    for k in range(10):
        target=tuple(range(11-k))
        good=sum(v[k:]==target for v in opts)
        n.append(good)
        if not good:
            def data(x):return sum(((x>>(2*i))&1)<<(2*j) for j,i in enumerate(opts[masks[k]]))
            def valid(x):return data(x)==x<<(2*k)
            samples=[(1<<(20-2*k))|u for u in [0]+[1<<(2*i) for i in range(10-k)]]
            t=next(x for x in samples if not valid(x))
            direct=[i for i in range(11-k) if not any(v[i+k]==i for v in opts)]
            bad.append(dict(k=k,individually_unreachable=direct,logged_mask=hex(masks[k]),x=t,
                actual_even=data(t),expected_even=t<<(2*k)))
    assert bad
    return dict(log=file,sha256=digest(PROJECT/'receipts'/file),edges=edges,successful_masks=n,counterexamples=bad)
if __name__=='__main__':
    out=[run(f) for f in ('shift_11_16_127108.log','median11_16a.log')]
    print(out)
    save('witness.json',dict(near_misses=out))
