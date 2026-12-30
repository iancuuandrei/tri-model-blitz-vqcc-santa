# SPDX-License-Identifier: Apache-2.0
"""Independent stress replay of the four R36 exceptional batches. No generation."""
import os,hashlib,json
from pathlib import Path
import numpy as np
from kickmix_engine.dqi import DQITask,words_to_bools
root=Path(__file__).resolve().parents[1]
src=root/'candidate'
assert Path.cwd().resolve()==src and os.environ['CUDA_VISIBLE_DEVICES']==''
assert len(os.sched_getaffinity(0))==2
def read(p):return json.loads(p.read_bytes())
lab=root.parent/'binary_divsteps_01'
notes=read(lab/'receipts/chart.json')['VERIFIED']['proof']['regressions']
z=read(lab/'cmain/receipts/e1dee6e5f47112a9/engine-1.json')
bad,=z['failed_batches']
j,=bad['value']
notes.append(dict(origin=z['circuit_sha256'],salt=z['salt'],batch=bad['index'],lane=j))
out=src/'receipts/stress36.json'
assert not out.exists() and len(notes)==4
d=DQITask(src/'dqi.kmb').prepare()
assert d.circuit_hash==read(src/'dqi.resources.json')['sha256']
results=[]
for rec in notes:
    tasks=d.tasks(seed=d.v._initial_seed(rec['origin'],rec['salt']))
    i,j=rec['batch'],rec['lane']
    sample=d.engine_sample([tasks[i]],threads=1,values=True)
    syn=sample['syndromes'][0,j].astype('<u2').tobytes()
    digest=hashlib.sha256(syn).hexdigest()
    if 'control_sha256' in rec:assert digest==rec['control_sha256']
    mismatch=d.self_check(tasks,[i],threads=1)
    assert not mismatch
    v=d.run_stacked([tasks[i]],sample['qin'],sample['bin'],threads=1,dump=True)
    badv=words_to_bools(v['val_err']).reshape(-1)
    badp=words_to_bools(v['phase']).reshape(-1)^words_to_bools(sample['phase']).reshape(-1)
    assert len(badv)==len(badp)==256
    def ix(a):return list(map(int,np.flatnonzero(a)))
    results.append(dict(origin=rec['origin'],salt=rec['salt'],batch=i,lane=j,syndrome_sha256=digest,
                        value=ix(badv),phase_if_value_correct=ix(badp&~badv),raw_phase=ix(badp)))
    print('STRESS36',results[-1],flush=True)
memo=dict(target=d.circuit_hash,shots=256*len(results),batches=results,
    failed=sum(len(x['value'])+len(x['phase_if_value_correct']) for x in results))
out.write_text(json.dumps(memo,indent=2)+'\n')
