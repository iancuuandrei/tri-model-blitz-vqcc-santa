# Modified 2026 V7-APEX. Protect all five formal gauge lanes.
# SPDX-License-Identifier: Apache-2.0
"""Place cheap, complementary rotors within each shared-syndrome chain."""
from geometry import leader_order, splitmass, row_mass
import numpy as np
def order_tree(u,w,tree,chains,seed,steps=5500):
    from orientation import sign_certificate
    protected=sign_certificate(tree).all()
    base=np.arange(75) if protected else leader_order(u,w,tree)[0]
    h=row_mass(u,w)[:,None]*(u**2@splitmass(tree).T)
    adj=[];last={}
    for i,edge in enumerate(tree):
        for v in edge:
            if v in last:adj.append((last[v],i))
            last[v]=i
    front,back=np.array(adj).T
    # A cheap full-rank lane can satisfy a complete tag. For a chain with
    # one free anchor the stiffest batch can keep all its current words.
    rng=np.random.default_rng(seed)
    exponent=(.52,.83,1.08)[seed%3]
    resp=(1.e-14+np.maximum(0.,h))**(-exponent)
    weight=(.62,.76,.9)[(seed//3)%3]
    anchor=(.98,.93,1.)[(seed//9)%3]
    def objective(totals):
        costs=np.maximum(1.e-20,totals)**(-1/exponent)
        price=np.zeros(len(u))
        for ch in chains:
            a=costs[ch['start']:ch['stop']]
            price+=a.sum(0)-anchor*a.max(0)
        return np.sum(np.maximum(1.e-22,price)**weight)
    groups=base.copy()
    pos=np.argsort(groups)
    totals=resp[:,groups].reshape(len(u),15,5).sum(2).T.copy()
    current=init=objective(totals)
    best=current,groups.copy()
    for temp,(i,j) in zip(np.geomspace(.008,.000006,steps),rng.integers(1,75,(steps,2))):
        if protected: j=5*(j//5)+i%5
        a,b=i//5,j//5
        if a==b:continue
        x,y=groups[i],groups[j]
        pos[x],pos[y]=j,i
        if np.any(pos[front]>=pos[back]):
            pos[x],pos[y]=i,j;continue
        t1,t2=totals[a].copy(),totals[b].copy()
        delta=resp[:,y]-resp[:,x]
        totals[a]+=delta;totals[b]-=delta
        value=objective(totals)
        if value<current or rng.random()<np.exp((current-value)/max(1.e-30,temp*current)):
            groups[i],groups[j]=y,x
            current=value
            if value<best[0]:best=value,groups.copy()
        else:
            totals[a],totals[b]=t1,t2
            pos[x],pos[y]=i,j
    order=best[1]
    assert not protected or sign_certificate(tree[order]).all()
    assert np.array_equal(splitmass(tree)[order],splitmass(tree[order]))
    return order,dict(initial=init,final=best[0],steps=steps,exponent=exponent,weight=weight,anchor=anchor)

