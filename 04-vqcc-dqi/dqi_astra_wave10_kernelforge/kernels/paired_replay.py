# SPDX-License-Identifier: Apache-2.0
"""Diagnostic only. Replay a specific sampled batch via kickmix-engine."""
import os,sys,hashlib,gc,json
from pathlib import Path
import numpy as np
from kickmix_engine.dqi import DQITask,words_to_bools
root=Path(__file__).resolve().parents[1]
cases=[('68977f90f6d76af7b98a4fb36eb5b58ac7c0dfd96c3811cb39a48ffc9bfb53aa','wave10-kf-A',270),('6767594c5f6c44d6bcaf1e9d56d3317d4189c4a8e2cc6101ca15bf7c098bf005','wave10-kf-C',234),('a4e66a40593f28358b72355bb88f637a55c1f1be30f55889a0bdf96d56f3601a','',371),('720aec25a811a6647160dfca9c36377cd8cfdf79e057a5ffc85ef77c6b75ccf3','wave10-kf-B',280)]
cases.extend([("5c920ae3b62dc631e2981895960d2acf3ee579e50377dee050ede68a5733ae33","wave10-kf-B",i) for i in [4,249]])
cases.extend([("c5e3d34797b6ed2f71ceb88cf1942567388492e0f3b3941eb101f912d96117c2","wave10-kf-"+k,i) for k,i in [('C',187),('D',306)]])
digest,salt,index=cases[int(sys.argv[1])]
def compare(path):
    d=DQITask(path).prepare()
    seed=d.v._initial_seed(digest,salt)
    batches=d.tasks(seed=seed)
    t=batches[index]
    exact=d.engine_sample([t],threads=1,values=True)
    s=exact['syndromes'][0].astype('<u2').tobytes()
    e=exact['mbuc'][0].astype('<u2').tobytes()
    output=dict(sha256=d.circuit_hash,syndromes=hashlib.sha256(s).hexdigest(),
        mbuc=hashlib.sha256(e).hexdigest(),sampler_mismatch=d.self_check(batches,[index],threads=1),runs=[])
    for i in range(index,index+3):
        k=(t[0],t[1],batches[i][2])
        r=d.run_stacked([k],exact['qin'],exact['bin'],threads=1,dump=True)
        v=words_to_bools(r['val_err']).reshape(-1)
        p=words_to_bools(r['phase']).reshape(-1)^words_to_bools(exact['phase']).reshape(-1)
        diff=r['dump_q'][0].copy()
        diff[np.asarray(d.syn_ids)]^=exact['qin'][0]
        bad=words_to_bools(diff)
        flips={int(j):np.flatnonzero(bad[:,j]).tolist() for j in np.flatnonzero(v)}
        output['runs'].append(dict(hmr_stream=i,wrong_bits=flips,value=np.flatnonzero(v).tolist(),phase=np.flatnonzero(p&~v).tolist()))
    print(json.dumps(output),flush=True)
for path in sys.argv[2:]:
    compare(Path(path));gc.collect()