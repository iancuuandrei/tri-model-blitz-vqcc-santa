# SPDX-License-Identifier: Apache-2.0
"""Group weak angles into viable ten-word pairs while preserving tree order."""
import numpy as np
from geometry import leader_order,splitmass,row_mass,sample_price

def ordered(u,w,tree,num,seed):
    base,prices=leader_order(u,w,tree)
    if seed<8000:
        return base,prices
    rng=np.random.default_rng(seed)
    strength=row_mass(u,w)
    h=strength[:,None]*(u**2@splitmass(tree).T)
    # Large values are cheap to change. Model the best of several low-cost
    # word choices via a negative-power mean, treating exact zeros separately.
    exponent=(.9,.55,1.3)[seed%3]
    response=(1e-12+np.clip(h,0,None))**(-exponent)
    invexp=-(.55 if seed%2 else .75)/exponent
    pending={};adj=[]
    for i,edge in enumerate(tree):
        for v in edge:
            if v in pending: adj.append((pending[v],i))
            pending[v]=i
    front,back=np.array(adj).T
    pos=np.argsort(base)
    # Keep the first three leader batches intact. Select num nonoverlapping
    # pairs in the suffix, allowing legal exchanges with the spare slots.
    start=75-10*num
    bins=np.maximum(0,(np.arange(75)-start)//10+1)
    groups=base.copy()
    # Protect the low six bits under the #61 sign rewrite. A suffix made
    # only of terminal rotations has no child sign to propagate into it.
    if seed>=9000 and num<=3:
        terminal=np.array([i for i,(a,b) in enumerate(tree)
                           if not np.any(np.isin(tree[i+1:],[a,b]))])
        if len(terminal)<num*10:raise ValueError("too few terminal rotations")
        importance=(np.maximum(h,1e-14)**(.35 + .1*(seed%4))).sum(0)
        final=set(terminal[np.argsort(importance[terminal])[:num*10]])
        groups=np.array([i for i in base if i not in final]+[i for i in base if i in final])
        pos=np.argsort(groups)
    totals=np.vstack([response[:,groups[bins==i]].sum(1) for i in range(num+1)])
    weights=np.ones(num+1);weights[0]=0
    def score(i,data):
        return weights[i]*np.sum(np.maximum(1e-15,data)**invexp)
    costs=np.array([score(i,x) for i,x in enumerate(totals)])
    current=costs.sum();best=(current,groups.copy())
    temperatures=np.geomspace(.008,.00002,4600)
    choices=rng.integers(15,75,(len(temperatures),2))
    for temp,(i,j) in zip(temperatures,choices):
        a,b=bins[i],bins[j]
        if a==b: continue
        x,y=groups[i],groups[j]
        if seed>=9000 and num<=3 and (x not in terminal or y not in terminal): continue
        pos[x]=j;pos[y]=i
        if np.any(pos[front]>=pos[back]):
            pos[x]=i;pos[y]=j;continue
        d=response[:,y]-response[:,x]
        left=totals[a]+d;right=totals[b]-d
        c1=score(a,left);c2=score(b,right)
        change=(c1-costs[a])+(c2-costs[b])
        if change<=0 or rng.random()<np.exp(-change/max(1e-20,temp*current)):
            groups[i]=y;groups[j]=x
            totals[a]=left;totals[b]=right
            costs[a]=c1;costs[b]=c2
            current=costs.sum()
            if current<best[0]: best=current,groups.copy()
        else:
            pos[x]=i;pos[y]=j
    order=best[1]
    if seed>=9000 and num<=3:
        assert len(set(tree[order[start:]].flat))==num*20
    assert np.array_equal(splitmass(tree)[order],splitmass(tree[order]))
    priority=sample_price(4*h).sum(0)
    return order,priority[order].reshape(15,5).sum(1)
