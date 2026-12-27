# SPDX-License-Identifier: Apache-2.0
"""Search from a numerical table only. Re-score every lift with its actual cache."""
from sieve import *
from archive import dump
def fit(w,k,dead,prev,rounds=2):
    H=dead.copy()
    if not prev:H[:,5*k:5*k+5]|=dead[:,5*k-5:5*k]
    t=Dataset(w,k,H);check(t)
    best=None;tries=[]
    threshold=145 if t.b==24 else 141
    for algo,fn,s0,n in [('sieve',trial,414235,rounds),('quotient',optimize_trial,77143,4)]:
        for i in range(n):
            seed=s0+(1000 if algo=='sieve' else 200)*k+i
            r=fn(t,seed)
            if r is None:continue
            val=len(r['terms'])
            tries.append([algo,seed,val])
            if best is None or val<best[0]:best=(val,algo,r)
            if val<=threshold:break
            if algo=='quotient' and val<=(147 if t.b==24 else 142):break
        if best and best[0]<=threshold:break
    if not best:raise ValueError(('no fit',k))
    _,name,rec=best
    for a,f in rec['edits']:
        for i in bits(f):
            j=5*k+i//7
            if not dead[a,j]:
                assert not prev and dead[a,j-5]
                j-=5
            w[a,j]^=1<<(i%7)
    rec.update(algo=name,trials=tries,rank=t.b)
    return rec
def work(source,name,rounds=2):
    dest=Path(name);dest.mkdir(exist_ok=True,parents=True)
    z,meta=symmetry(source,'unchanged',0);w=z['angle_words'];orig=w.copy()
    initial=decode_words(z);dead=deadmask(w,z['tree_edges'])
    summary=[]
    for k in CODED:
        rec=fit(w,k,dead,k-1 in CODED,rounds)
        path=dest/f'angle_k_{k}.plan'
        info=encode(w,rec,path,save=False)
        assert info['ccx']==len(rec['terms'])+79
        info.update(seed=rec['seed'],edits=len(rec['edits']),groups=rec['groups'],trials=rec['trials'],
                    method=rec['algo'],history=rec.get('history',[]),mixed_rank=rec['rank'])
        print('fit',k,info['ccx'],info['method'],[x['products'] for x in rec['groups']],info['trials'],flush=True)
        summary.append(info);dump(dest/'progress.json',summary)
    assert np.array_equal(deadmask(w,z['tree_edges']),dead)
    assert not np.any((orig!=w)&~dead)
    delta=float(np.max(abs(initial-decode_words(z))));assert delta<1e-14
    meta.update(max_dead_deviation=delta,dead_cells=int(dead.sum()),changed_dead=int((w!=orig).sum()),
                out_of_support=int(((w!=orig)&~dead).sum()),coded=sum(x['ccx'] for x in summary),rows=summary)
    np.savez(dest/'factor.npz',**z)
    dump(dest/'analysis.json',meta)
    print('TOTAL',name,meta['coded'],meta['changed_dead'],flush=True)
if __name__=='__main__':work(sys.argv[1],sys.argv[2],int(sys.argv[3]))