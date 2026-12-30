# SPDX-License-Identifier: Apache-2.0
"""Fresh #143 KMBs for the complete dense 15/95/29 pass."""
from probe import verify_single_kmb,safe_dump_json,sha256_bytes,peak_rss_bytes
from cache89_143 import compile_cache89_143
import numpy as np,sys
from pathlib import Path
out=Path('probe')
q=np.load('checks/dense15.npz')['angle_words'].reshape(-1,15,5)
for k in map(int,sys.argv[1:]):
    a,b=q[:,k-1] if k else np.zeros_like(q[:,0]),q[:,k]
    name=f'dense15_b{k}'
    if (out/(name+'.json')).exists():continue
    for seed,pre,stream in ((143,9000000,190000),(145,24000000,500000),(157,36000000,2000000)):
        try:
            raw,meta,mode=compile_cache89_143(a,b,mode='auto' if k else 'strict',seed=seed,max_ccz=0,prefix_budget=pre,stream_budget=stream)
            break
        except (ValueError,RuntimeError,AssertionError) as ex:print('Retry',name,repr(ex),flush=True)
    else:raise RuntimeError('No schedule for '+name)
    v=verify_single_kmb(raw,a,b,mode=mode,salt='157-'+name,repeats=16)
    (out/(name+'.kmb')).write_bytes(raw)
    np.savez(out/(name+'.npz'),prev=a,nxt=b)
    summary=dict(name=name,ccx=v['expected_one_way'],qubits=v['qubits'],n_high=meta.get('n_planted_high'),sha=sha256_bytes(raw),rss=peak_rss_bytes())
    print(summary,flush=True)
    safe_dump_json(out/(name+'.json'),dict(summary=summary,verified=v,mode=mode,seed=seed,prefix=pre,stream=stream))
