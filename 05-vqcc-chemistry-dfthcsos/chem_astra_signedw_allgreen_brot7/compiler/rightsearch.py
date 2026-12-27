# SPDX-License-Identifier: Apache-2.0
"""Optimize the first right-side block subject to all fixed lifted constraints."""
from synth import *
from archive import dump
def refine(t,seed):
    rng=Random(seed);V=t.parity(rng)
    idx=sorted(range(t.b),key=lambda j:len(t.holes[j])+rng.random())
    P=[];edits=[];groups=[]
    for a in range(0,t.b,6):
        sl=idx[a:a+6];hit=None;stats=[]
        if a<12:
            for z in range(8):
                sub=idx[a:12];rng.shuffle(sub);idx[a:12]=sub;sl=idx[a:a+6]
                hit=block(t,sl,V,P,rng,0)
                if hit:break
        elif a==12:
            hit=native_fit(t,sl,V,P,rng,36,1,0,40,stats)
            if not hit:hit=native_fit(t,sl,V,P,rng,36,0,5,40,stats)
            if not hit:hit=alternate(t,sl,V,P,rng)
        else:
            for aa,e in [(1,5),(1,4),(2,0)]:
                hit=native_fit(t,sl,V,P,rng,34,aa,e,225,stats)
                if hit:break
            print('tail',seed,stats,flush=True)
        if not hit:return
        combine(P,t,hit,edits,groups)
    return dict(k=t.k,projection=V,seed=seed,groups=groups,terms=P,edits=edits)
def run(source,folder,runs):
    z=dict(np.load(source));w=z['angle_words'];dead=deadmask(w,z['tree_edges'])
    t=Dataset(w,12,dead)
    for i in range(runs):
        rec=refine(t,125338+i)
        if rec:
            root=Path(folder);root.mkdir(exist_ok=True)
            edit(w,dead,rec)
            info=encode(w,rec,root/'angle_k_12.plan',save=False)
            print('refined',i,info,flush=True);dump(root/'changed.json',info)
            np.savez(root/'factor.npz',**z)
            return
    print('no 225 fit',runs,flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]))