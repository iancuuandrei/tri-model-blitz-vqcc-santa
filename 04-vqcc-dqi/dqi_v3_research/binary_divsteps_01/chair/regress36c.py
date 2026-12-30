# SPDX-License-Identifier: Apache-2.0
"""Replay the three newly observed batches on the second circuit only.
Independent from circuit generation, the validation CLI and its official samples."""
from pathlib import Path
import numpy as np
import hashlib,sys,os,json
from kickmix_engine.dqi import DQITask,words_to_bools
here=Path(__file__).resolve().parents[1]
src=here/'cmain'
assert Path.cwd().resolve()==src and os.environ['CUDA_VISIBLE_DEVICES']==''
assert len(os.sched_getaffinity(0))==2
notes=json.loads((here/'receipts/chart.json').read_text())['VERIFIED']['proof']['regressions']
t=DQITask(src/'dqi.kmb').prepare()
out=src/'receipts/regressions36.json'
assert not out.exists() and len(notes)==3
results=[]
for r in notes:
    seed=t.v._initial_seed(r['origin'],r['salt'])
    tasks=t.tasks(seed=seed)
    i,j=r['batch'],r['lane'];frame=tasks[i]
    sim=t.engine_sample([frame],threads=1,values=True)
    syn=sim['syndromes'][0,j].astype('<u2').tobytes()
    assert hashlib.sha256(syn).hexdigest()==r['control_sha256']
    mismatch=t.self_check(tasks,[i],threads=1)
    assert not mismatch
    value=t.run_stacked([frame],sim['qin'],sim['bin'],threads=1,dump=True)
    v=words_to_bools(value['val_err']).reshape(-1)
    h=words_to_bools(value['phase']).reshape(-1)^words_to_bools(sim['phase']).reshape(-1)
    mask=list(map(int,np.flatnonzero(v)))
    phase=list(map(int,np.flatnonzero(h&~v)))
    results.append(dict(salt=r['salt'],batch=i,lane=j,previous=r['failing'],value=mask,
                    phase=phase,target_valid=(j not in mask+phase)))
    print('VERIFIED regression',results[-1],flush=True)
memo=dict(new_digest=t.circuit_hash,old_digest=notes[0]['origin'],batches=results,trials=256*len(results),
          failed=sum(len(x['value'])+len(x['phase']) for x in results))
out.write_text(json.dumps(memo,indent=2)+'\n')
