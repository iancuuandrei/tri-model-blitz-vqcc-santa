# SPDX-License-Identifier: Apache-2.0
"""Isolated diagnostic prices of the rejected GPU P7 table. No release packaging."""
from probe import compare,verify_single_kmb,safe_dump_json,sha256_bytes,peak_rss_bytes
from cache89_143 import compile_cache89_143
import numpy as np
from pathlib import Path
out=Path('probe')
q=np.load('checks/P7_m16_35.npz')['angle_words'].reshape(-1,15,5)
for k in (8,0,1,2,3,4,5,6,7,10,11,12,13,14):
    a,b=q[:,k-1] if k else np.zeros_like(q[:,0]),q[:,k]
    name=('leader' if k<=8 else 'actual')+f'_P7_m16_35_b{k}'
    if (out/(name+'.json')).exists():continue
    if k>8:
        compare(a,b,name)
        continue
    raw,meta,mode=compile_cache89_143(a,b,mode='auto' if k else 'strict',seed=143,max_ccz=0,prefix_budget=16_000_000,stream_budget=300_000)
    v=verify_single_kmb(raw,a,b,mode=mode,salt='157-'+name,repeats=16)
    (out/(name+'.kmb')).write_bytes(raw)
    np.savez(out/(name+'.npz'),prev=a,nxt=b)
    summary=dict(name=name,ccx=v['expected_one_way'],qubits=v['qubits'],n_high=meta.get('n_planted_high'),sha=sha256_bytes(raw),rss=peak_rss_bytes())
    print(summary,flush=True)
    safe_dump_json(out/(name+'.json'),dict(summary=summary,verified=v,mode=mode))
