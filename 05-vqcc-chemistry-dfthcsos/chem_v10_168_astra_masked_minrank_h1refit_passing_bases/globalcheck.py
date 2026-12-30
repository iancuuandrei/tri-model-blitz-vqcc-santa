# SPDX-License-Identifier: Apache-2.0
from islands import *
from global3slice_47_166 import compile_gentle_47_global_166
n='12_111_35'
if not Path('A_12_111_35_14k6f0.npz').exists():run(n,[(14,14,6)],0)
name='A_12_111_35_14k6f0'
q=load(name)['angle_words'];x,y=pair(q,14)
for seed in (166,168,321):
 out=compile_gentle_47_global_166(x,y,peel_count=0,seed=seed)
 print(seed,bool(out),flush=True)
 if out:break
if out:raw,meta,mode=out
else:raw,meta,mode=comp.compile_priority66_153(x,y,mode='auto',n_gl11_p66=32,n_axes_b555=10000,n_gl11_hb=1,seed=182,use_batched_cczif=True)
r=verify_single_kmb(raw,x,y,mode=mode,salt='168-global')
assert r['verified'] and r['mutations_rejected']>=11 and r['z_pow']==0 and r['qubits']<=128
Path(name+'_14.kmb').write_bytes(raw)
dump(name+'_14.loader.json',dict(route=name,batch=14,fb=0,receipt=r,engine=meta['engine']))
print(meta['engine'],r['expected_one_way'])


