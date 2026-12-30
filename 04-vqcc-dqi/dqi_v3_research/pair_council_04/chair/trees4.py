# SPDX-License-Identifier: Apache-2.0
"""Shared product groups, forward powers and their transposed evaluation."""
from three_factor import BASE,OLD,TWO
from functools import lru_cache
from plan_fusion import neon
import json
cost=neon["BURST_COST"]
@lru_cache(maxsize=None)
def groups(m):
    if m==1:return ()
    bundles={i:[] for i in range(1,m)}
    for parent in range(m-1):
        for mask in range(1,1<<(m-parent-1).bit_length()):
            if cost[mask]>=42*mask.bit_count():continue
            children=[parent+(1<<j) for j in range(6) if mask>>j&1]
            if children[-1]>=m:continue
            cover=sum(1<<j for j in children)
            bundles[children[0]].append((cover,42*len(children)-cost[mask],parent,mask))
    @lru_cache(maxsize=100000)
    def opt(left):
        if not left:return 0
        j=(left&-left).bit_length()-1
        best=opt(left^(1<<j))
        for cover,gain,k,mask in bundles[j]:
            if (left&cover)==cover:best=max(best,gain+opt(left^cover))
        return best
    left=(1<<m)-2
    total=opt(left)
    assignments={}
    while left:
        j=(left&-left).bit_length()-1
        for cover,gain,k,mask in bundles[j]:
            if (left&cover)==cover and opt(left)==gain+opt(left^cover):
                assignments[k]=assignments.get(k,0)|mask
                left^=cover
                break
        else:
            power=j.bit_length()-1
            k=j-(1<<power)
            assignments[k]=assignments.get(k,0)|(1<<power)
            left^=1<<j
    info=opt.cache_info()
    opt.cache_clear()
    assert sum(cost[v] for v in assignments.values())==42*(m-1)-total
    tree=tuple(sorted((k,tuple(i for i in range(6) if v>>i&1)) for k,v in assignments.items()))
    assert sorted(k+(1<<b) for k,E in tree for b in E)==list(range(1,m))
    return tree
def price(t):return sum(cost[sum(1<<b for b in E)] for k,E in t)
def depth(t):
    G=dict(t)
    def d(k):
        return 0 if k not in G else 1+max(d(k+(1<<j)) for j in G[k])
    return max(0,d(0)-1)
def main():
    out=[];gain=0
    for m in range(33,0,-2):
        t=groups(m);z=price(t);g=42*(m-1)-z;gain+=g
        print(m,z,g,depth(t),t if m==33 else "",flush=True)
        out.append(dict(m=m,T_one_pass=z,plain=42*(m-1),plan=t,depth_minus_one=depth(t)))
    print("PROJECTED evaluation gain across 17",8*gain,flush=True)
    (BASE/"receipts"/"trees4.json").write_text(json.dumps({"PROJECTED":{"per_level":out,"evaluation_gain":8*gain}},indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":main()
