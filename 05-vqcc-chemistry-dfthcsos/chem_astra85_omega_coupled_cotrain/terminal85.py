# SPDX-License-Identifier: Apache-2.0
"""Optional L6 rescue on a symmetry-equivalent ordering of terminal edges.
Report separately from the fixed-tree contest. The tree topology is unchanged.
"""
from trust85 import *
from itertools import combinations


def terminal_chart(x):
    H=weighted(x,.12)
    leaves=[i for i in range(75) if not np.isin(x.e[i],x.e[i+1:]).any()]
    assert len(leaves)>=10
    # In each lane protect the seven most expensive grid observations. Price
    # the nine lower-order statistics, using a per-rho scale for robustness.
    pairs=[]
    for i,j in combinations(leaves,2):
        cheap=np.minimum(H[:,i],H[:,j])
        a=np.sort(cheap[N:].reshape(11,127),1)
        loss=np.sum(a[:,:76])+.12*np.sum(np.sort(cheap[:N])[:45])
        pairs.append((loss,i,j))
    edge=[]
    for value,i,j in sorted(pairs):
        if not any(i in t or j in t for t in edge):
            edge.append((i,j))
        if len(edge)==5:break
    end=[i for i,j in edge]+[j for i,j in edge]
    cols=[i for i in range(75) if i not in end]+end
    original=x.u.copy()
    x.e=x.e[cols]
    x.q=om.replant(x.q[:,cols],x.e,GA)
    x.u=decode(x.q,x.e)
    x.H=x.H[:,cols]
    dist=np.max(abs(x.u-original*np.sign((x.u*original).sum(1))[:,None]))
    assert dist<1.e-13
    print('terminal',len(leaves),edge,dist,flush=True)
    return dict(column_order=cols,terminal_pairs=edge,max_component_delta=dist,leaf_count=len(leaves))


def run():
    x=load(42);extra=terminal_chart(x)
    q,w,o,meta=proj85(x,42,1,30,6,6,steps=4,seed=905,learn=False)
    meta.update(mode='T',**extra)
    name='T_42_1_30_6'
    tighten(x,q,w,o,meta,name,rounds=18,refresh=False,its=105,frac=.015)
    readback(['tables/'+name+'.npz','tables/'+meta['order']+'.npz'])
if __name__=='__main__':run()
