# SPDX-License-Identifier: Apache-2.0
import guard143 as g, sys, json, zipfile,time
from pathlib import Path
import numpy as np
import roll148 as l
sys.path.insert(0,"src")
from kmb77 import decode_kmb
from verify143 import verify_single_kmb
orig=l._steer_192
def prefix():
 controls=[]
 q=[1<<i for i in range(129)]
 for name,*op in decode_kmb(zipfile.ZipFile(sys.argv[1]).read('angle_k_0.kmb'))[2]:
    if name=='HMR':break
    if name=='X':q[op[0]]^=q[128]
    if name=='CX':q[op[1]]^=q[op[0]]
    if name=='CCX' and op[2]>=50:
        a,b,t=op
        assert t==50+len(controls)
        controls.append((q[a],q[b]))
 assert len(controls)==78
 return controls
controls=prefix()
def steer(H,live,goals,rng,*args,**kw):
 if H==184 and len(live)<87:
    a,b=controls[len(live)-9]
    return a,b,l.dot(a,live)&l.dot(b,live),0
 return orig(H,live,goals,rng,*args,**kw)
l._steer_192=steer
y=np.load('src/inputs/lower.npz')['angle_words'][:,:5].copy()
x=np.zeros_like(y)
pref=l.solve_l7_pairs_best
import functools
cache={}
def once(*a,**kw):
 if not cache: cache[0]=pref(*a,**kw)
 return cache[0]
l.solve_l7_pairs_best=once
ext=l.solve_post_prefix_extension
def once_ext(*a,**kw):
 if 1 not in cache:cache[1]=ext(*a,**kw)
 return cache[1]
l.solve_post_prefix_extension=once_ext
for n in map(int,sys.argv[2:]):
 t=time.monotonic()
 try:
    raw,m,mode=l.compile_cache89_143(x,y,mode="strict",seed=1210,max_gap_lock=26,stream_budget=100000,max_ccz=0,n_keep_anc=n,cut=19,debug=True)
    print(m,flush=True)
    if m['ccx']<281:
        v=verify_single_kmb(raw,x,y,mode=mode,salt='148-b0',repeats=16)
        assert v['verified'] and v['mutations_rejected']>0 and v['qubits']<=128 and not any(v[j] for j in ('z_pow','word_errors','phase_errors','selection_errors','scratch_errors'))
        assert g.sha256_bytes(raw)==v['sha256']
        g.safe_dump_json(f'B0_{n}.json',dict(meta=m,n=n,verify=v))
        Path(f'B0_{n}.kmb').write_bytes(raw)
        if m['ccx']<=279: break
 except Exception:
    import traceback
    traceback.print_exc()
 print('elapsed',time.monotonic()-t)
