# SPDX-License-Identifier: Apache-2.0
"""Lock the first eleven deltas, splice the joint 3+8 lift, and
recompute every dependent output through the end of the chain."""
from synth import *
from archive import dump
import shutil
def final_pair(z,k,folder,rounds=12):
    w=z['angle_words'];dead=deadmask(w,z['tree_edges'])
    t=Dataset(w,k,dead);best=None
    for i in range(rounds):
        rec=trial(t,414235+1000*k+i)
        if rec is None:continue
        score=len(rec['terms'])
        if best is None or score<best[0]:best=score,rec
        if score<=142:break
    if not best:raise ValueError(('no fit',k))
    _,rec=best
    edit(w,dead,rec)
    info=encode(w,rec,folder/f'angle_k_{k}.plan',save=False)
    info.update(groups=rec['groups'],seed=rec['seed'],edits=len(rec['edits']))
    print('tail',k,info['ccx'],info['seed'],flush=True)
    return info
def join(initial,regular,small,bridge,right,dest):
    initial,regular,small,bridge,right,dest=map(Path,[initial,regular,small,bridge,right,dest])
    dest.mkdir(exist_ok=True,parents=True)
    data=dict(np.load(right/'factor.npz'));w=data['angle_words']
    base=dict(np.load(initial/'factor.npz'));orig=base['angle_words']
    pinned=np.load(bridge/'factor.npz')['angle_words']
    assert np.array_equal(w[:,:55],orig[:,:55])
    assert np.array_equal(w[:,:60],pinned[:,:60])
    stats=[]
    for k in (13,14):stats.append(final_pair(data,k,dest))
    for k in range(13):
        if k==11:p=small/'coupled.plan'
        elif k==12:p=right/'angle_k_12.plan'
        else:p=(initial if k in CODED else regular)/f'angle_k_{k}.plan'
        shutil.copyfile(p,dest/f'angle_k_{k}.plan')
    dead=deadmask(orig,data['tree_edges'])
    assert np.array_equal(deadmask(w,data['tree_edges']),dead) and not np.any((orig!=w)&~dead)
    assert np.max(abs(decode_words(data)-decode_words(base)))<1e-14
    np.savez(dest/'factor.npz',**data)
    counts=[sum(x.startswith('s ')for x in (dest/f'angle_k_{k}.plan').read_text().splitlines())for k in range(15)]
    dump(dest/'joined.json',dict(tail=stats,ccx=counts,total=sum(counts),changed=int((orig!=w).sum())))
    print('joined',counts,sum(counts),flush=True)
if __name__=='__main__':join(*sys.argv[1:])