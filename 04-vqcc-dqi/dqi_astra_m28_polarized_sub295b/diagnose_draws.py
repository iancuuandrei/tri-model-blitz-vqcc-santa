# SPDX-License-Identifier: Apache-2.0
"""Native support diagnostic. Replay only the flagged batches on two locally generated circuits.
This never calls verify(), changes a salt, substitutes a shot, or reports a new price.
"""
from pathlib import Path
import sys,os,hashlib,gc,json
import numpy as np
import kickmix as km
from dqi import verify_submission_dqi as official
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'focus'))
from validate import SALTS
def read(p):return json.loads(p.read_text())
def member(where):
    meta=read(where/'stack/lowering.json')
    p=where/meta['selected']
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==meta['sha256']
    return p,meta['sha256']
n=256
spec=official.ProblemSpecDQI.benchmark_instance()
tables=official.FieldTables(km.GF2Field(spec.degree))
probs=official.optimal_dqi_weights(spec.m,spec.max_errors,spec.degree,spec.r)**2
records=[]
final=here/'focus'
sha=member(final)[1]
for i,salt in enumerate(SALTS):
    report=final/f'receipts/full/engine-{i}.json'
    if not report.exists():continue
    data=read(report)
    assert data['circuit_sha256']==sha and data['salt']==salt
    if not (data['value_errors']+data['phase_errors']):continue
    seed=official._initial_seed(sha,salt)
    seeds=np.random.SeedSequence(seed,pool_size=8).generate_state(3200,dtype=np.uint64).reshape(-1,2,4)
    for failure in read(final/f'receipts/full/failures-{i}.json'):
        batch=failure['batch']
        a,z=[int.from_bytes(word,'little') for word in seeds[batch]]
        w=np.random.default_rng(a).choice(len(probs),size=n,p=probs)
        synd,masks,phases=official.sample_shots(spec,tables,np.random.default_rng(a),n,probs)
        records.append((i,batch,synd,masks,phases,w,z,failure))
out={'inputs_from':sha,'batch_count':len(records),'circuits':{}}
for label,where in [('combined',final),('terminal_control',here)]:
    path,digest=member(where)
    c=km.Circuit.from_file(str(path),format='kmb')
    q,b,h=official.validate_registers(c,spec)
    checks=[]
    for draw,batch,synd,masks,phases,weights,sim_seed,reported in records:
        sim=km.Simulator(batch_size=n,seed=sim_seed,counting_operations=True)
        sim.use_same_registers_as(c)
        pre=official.to_bits(synd,12)
        sim.write_across_shots(km.array(q),pre)
        sim.write_across_shots(km.array(b),official.to_bits(masks,12))
        sim.do(c)
        reg=np.sum(sim.read_across_shots(km.array(q))^pre,axis=0)
        anc=np.sum(sim.read_across_shots(h),axis=0)
        phase=sim.read_phase_flipped_across_shots()^phases
        bad=(reg+anc)>0
        detail=[dict(lane=int(k),weight=int(weights[k]),wrong_syndrome_bits=int(reg[k]),wrong_scratch_bits=int(anc[k]),phase_only=bool(phase[k] and not bad[k])) for k in np.flatnonzero(bad|phase)]
        if label=='combined':
            assert np.flatnonzero(bad).tolist()==reported['value']
            assert np.flatnonzero(phase & ~bad).tolist()==reported['phase']
        checks.append(dict(draw=draw,batch=batch,detail=detail))
        print(label,checks[-1],flush=True)
        del sim
    out['circuits'][label]={'digest':digest,'checks':checks}
    del c;gc.collect()
(here/'receipts/failure-recheck.json').write_text(json.dumps(out,indent=2))

