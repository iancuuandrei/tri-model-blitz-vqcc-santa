# SPDX-License-Identifier: Apache-2.0
"""FeMoCo signed priority-tree co-design. Supply the actual packed FCIDUMP target."""
import argparse,sys,time,json
from pathlib import Path
import numpy as np
from chem import N,step,tree,decode,exact,pack,problem,square,factors
from train import amplitude, T
sys.path.insert(0,str(Path(__file__).resolve().parent/'upstream'))
import angles as A, round_gpu as RG, fit_gpu as F, plant_levels as PL
from schedules import schedule
def sensitivity(v,w,t,e):
    x=w.transpose(0,2,1)@pack(v)
    return 4*np.sum((w@x)**2,axis=-1).reshape(-1,1)*amplitude(t,e)**2
def priority(v,w):
    base=tree()
    vf=v.reshape(-1,N)
    t=A.encode_signed(vf,base)
    s=sensitivity(v,w,t,base)
    # Each edge consumes the current state of its parent, then updates both
    # endpoints. The prior writer of the parent is its only prerequisite.
    last={0:-1};pred=[]
    for i,(a,b) in enumerate(base):
        assert a in last and b not in last
        pred.append(last[a])
        last[a]=last[b]=i
    order=[];done={-1}
    totals=s.sum(0)
    while len(order)<len(base):
        i=max((i for i in range(len(base)) if pred[i] in done and i not in done),key=lambda i:(totals[i],-i))
        order.append(i);done.add(i)
    e=base[order]
    assert np.max(abs(decode(t[:,order],e)-decode(t,base)))<1e-14
    assert np.max(abs(pack(vf)-pack(decode(t[:,order],e))))<1e-12
    return e,t[:,order],s[:,order],np.array(order)

def levels_for(kind):
    if kind=='heavy':
        # 120 independent masks. On the first two levels every batch with five
        # constraints uses the single slots. The other masks link the slots.
        totals=[0,0,0,2,4,5,10,10,10,12,12,13,14,14,14]
    elif kind=='light': totals=[0,0,0,0,0,2,3,4,0,4,4,5,0,5,5]
    elif kind=='none': totals=[0]*15
    else: raise ValueError(kind)
    levels=[]
    for j in range(3):
        ks={}
        for k,r in enumerate(totals):
            d=min(5,max(0,r-5*j))
            if d==5:ks[k]=[1,2,4,8,16]
            elif d:ks[k]=[3,12,24,5][:d]
        if ks:levels.append((j,ks))
    return levels
def codes_for(v,w,t,e,s,levels,budget):
    # First-body sensitivity estimate using the least-squares offset projection.
    x=factors(v,w)
    h=problem()['h']
    from chem import i,j,scale
    offset=np.linalg.solve(x@x.T+1e-4*np.eye(len(x)),x@(h[i,j]*scale))
    d,q=np.linalg.eigh(h-square(offset@x))
    t1=A.encode_signed(q.T,e)
    s1=4*d[:,None]**2*amplitude(t1,e)**2
    th=np.vstack((t1,t)); ss=np.vstack((s1*.05,s))
    a,b,costs,dmg=PL.choose(th,ss,levels,5,4,7,iters=budget)
    return a,b,costs,dmg
def check_codes(table,codes):
    assert np.all((table>>6)==((table>>5)&1))
    d=table.reshape(-1,15,5).copy()
    d[:,1:]^=d[:,:-1]
    addr=np.arange(len(d))
    for (j,k,mask),(g,h) in codes.items():
        lhs=np.bitwise_xor.reduce((d[:,k,np.flatnonzero([(mask>>l)&1 for l in range(5)])]>>j)&1,axis=1)
        assert np.array_equal(lhs,g[addr%16]^h[addr//16]),(j,k,mask)

if __name__=='__main__':
    import runpy
    runpy.run_path(str(Path(__file__).with_name('stable.py')),run_name='__main__')

