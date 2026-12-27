# SPDX-License-Identifier: Apache-2.0
"""Fit each link to the current numerical table. No imported solution data."""
from synth import *
from bisect_rank import find
from archive import dump
import pool,material
material.cache=pool.cache

def solve_step(z,k,folder,tests,prev=False,stop=0):
    w=z['angle_words'];dead=deadmask(w,z['tree_edges'])
    available=dead.copy()
    if prev:available[:,5*k:5*k+5]|=dead[:,5*k-5:5*k]
    t=Dataset(w,k,available);best=None
    for fn,seed in tests:
        r={'new':find,'old':trial,'tri':optimize_trial}[fn](t,seed)
        if r is None:continue
        val=79+len(r['terms'])
        if best is None or val<best[0]:
            best=val,fn,r
            print('record',k,val,fn,seed,[g['products']for g in r['groups']],flush=True)
        if val<=stop:break
    if not best:raise ValueError(('no solution',k))
    val,fn,rec=best
    for a,f in rec['edits']:
        for i in bits(f):
            j=5*k+i//7
            if not dead[a,j]:
                assert prev and dead[a,j-5]
                j-=5
            w[a,j]^=1<<(i%7)
    assert np.array_equal(deadmask(w,z['tree_edges']),dead)
    info=encode(w,rec,folder/f'angle_k_{k}.plan',save=False)
    assert info['ccx']==val
    info.update(method=fn,seed=rec['seed'],edits=len(rec['edits']),groups=rec['groups'],
                net=pool.factored(rec['projection'],rec['seed'])[2],
                max_fan=max(f.bit_count()for *_,f in rec['terms']),wide_fans=sum(f.bit_count()>6 for *_,f in rec['terms']))
    dump(folder/f'step{k}.json',info)
    return info
def scan(k,n=20):
    choices=[('old',414235+1000*k+i)for i in range(min(n,4))]
    choices+=[('tri',77143+200*k+i)for i in range(min(n,4))]
    choices+=[('new',460100+1000*k+i)for i in range(n)]
    return choices
def explore(path,ks,src='guarded.npz'):
    folder=Path(path);folder.mkdir(exist_ok=True)
    z,_=symmetry(src) if src=='guarded.npz' else (dict(np.load(src)),None)
    stop={2:225,3:220,4:226,6:226,8:223,9:220,10:221,12:224,13:220,14:220}
    for k in ks:
        sel=scan(k,15)
        if k==2:sel=[('new',462101)]
        if k==8:sel=[('old',422235)]
        if k==9:sel=[('old',423235)]
        if k==10:sel=[('new',470101)]+sel
        res=solve_step(z,k,folder,sel,k-1 not in CODED and k!=12,stop[k])
        print('accepted',k,res['ccx'],res['seed'],res['net'],flush=True)
        np.savez(folder/'factor.npz',**z)
if __name__=='__main__':explore(sys.argv[1],list(map(int,sys.argv[3:])),sys.argv[2])
