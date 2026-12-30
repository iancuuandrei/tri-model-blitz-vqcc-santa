# Colab V8 adaptation, Apache-2.0
# Astra 96: keep the jointly matched terminal leaves fixed during prefix search.
# Modified 2026 V7-APEX. Protect all five formal gauge lanes.
# SPDX-License-Identifier: Apache-2.0
"""Place cheap, complementary rotors within each shared-syndrome chain."""
from geometry import leader_order, splitmass, row_mass
import numpy as np
def order_tree(u,w,tree,chains,seed,steps=5500,fixed=0):
    from orientation import sign_certificate
    protected=sign_certificate(tree).all()
    base=np.arange(75) if protected else leader_order(u,w,tree)[0]
    if fixed:base=np.arange(75)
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
    for temp,(i,j) in zip(np.geomspace(.008,.000006,steps),rng.integers(1,75-fixed,(steps,2))):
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

def terminal_pairs(u,w,tree,one,H):
    """Select ten independent leaf rotations for one simultaneous pair of batches.
    Give each output lane a soft endpoint. Keep the first 20 physical words in place.
    """
    from grouped import prices1
    from physics import splitmass
    from geometry import row_mass
    hi=row_mass(u,w)[:,None]*(u**2@splitmass(tree).T)
    h=np.vstack((prices1(one,H,tree)[1]*.45,hi))
    used=set();leaves=[]
    for i in range(74,19,-1):
        p,c=map(int,tree[i])
        if not (p in used or c in used):leaves.append(i)
        used.update((p,c))
    assert len(leaves)>=10
    pairs=[]
    for i,a in enumerate(leaves):
        for b in leaves[:i]:
            stiffness=np.minimum(h[:,a],h[:,b])
            # Seven independent features including the intercept. Discount the
            # seven stiffest positions, with the six coarse output bits shared.
            t=np.pad(stiffness,(0,-len(h)%16)).reshape(-1,16)
            soft=np.sort(t,axis=1)[:,:9]
            loss=float(soft.sum()+.012*stiffness.sum())
            pairs.append((loss,int(a),int(b)))
    chosen=[];busy=set()
    for loss,a,b in sorted(pairs):
        if a in busy or b in busy:continue
        chosen.append((loss,a,b));busy.update((a,b))
        if len(chosen)==5:break
    order=np.array([i for i in range(75) if i not in busy]+[p[1] for p in chosen]+[p[2] for p in chosen])
    assert np.array_equal(order[:20],np.arange(20))
    assert np.array_equal(splitmass(tree)[order],splitmass(tree[order]))
    return order,dict(pairs=chosen,terminal_count=len(leaves))
