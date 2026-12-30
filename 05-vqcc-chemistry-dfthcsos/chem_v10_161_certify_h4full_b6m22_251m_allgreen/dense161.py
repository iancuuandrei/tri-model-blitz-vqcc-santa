# SPDX-License-Identifier: Apache-2.0
# Rerun a specific #159 cache89 backend on the exact candidate when the deep race has stalls.
from run161 import *
import v10_hybrid_compile_v159 as h
import time
print(limit.check())
words,_,_=h.load_candidate_input(source)
k,sd=map(int,sys.argv[2:4])
x,y=pair(words,k)
t=time.monotonic()
raw,m,mode=h.compile_cache89_153(x,y,mode="planted" if k else "strict",seed=sd,
    prefix_budget=200000000,stream_budget=150000,max_gap_lock=26,max_ccz=0,
    n_keep_anc=None if k else 4,cut=None if k else 19,debug=True,use_rolling_b0=True)
print(m)
r=h.verify_single_kmb(raw,x,y,mode=mode,salt=f'161-dense-{sd}',repeats=16)
assert r['verified'] and r['mutations_rejected']>=11 and r['qubits']<=128 and r['z_pow']==0
assert r['shots_per_addr_per_dir']==64 and not any(r[key+'_errors'] for key in ['word','phase','selection','scratch'])
out=Path('build')/f'pose{sd}'
out.mkdir(exist_ok=True)
(out/f'angle_k_{k}.kmb').write_bytes(raw)
g.safe_dump_json(out/f'b{k}.json',dict(k=k,deep=False,seed=sd,mode=mode,meta=m,verify=r,elapsed_s=time.monotonic()-t,limits=limit.check(),sha256=g.sha256_bytes(raw)))
