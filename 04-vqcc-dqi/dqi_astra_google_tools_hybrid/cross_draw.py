# SPDX-License-Identifier: Apache-2.0
"""Replay the second member's default failures on each circuit with kickmix-engine.

This diagnostic is intentionally separate from verifier receipts. A shared
seed cannot be used to charge a different artifact under the competition rules.
"""
import gc, json, statistics, time
from pathlib import Path
from kickmix_engine.dqi import DQITask
from validate import ROOT, VER, KM, sha, save
from dqi import verify_submission_dqi as official

def main():
    assert sha(VER)=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
    assert sha(KM)=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
    receipts=ROOT/'receipts'
    ref=json.loads((receipts/'early/official-0.json').read_text())
    seed=official._initial_seed(ref['circuit_sha256'],'')
    errors={}
    charges={}
    hashes={}
    for name in ['early','hybrid']:
        t=time.monotonic()
        path=ROOT/(ROOT/name/'post_0_8.done').read_text().strip()
        task=DQITask(path,verifier_path=str(VER))
        result=task.verify(seed=seed,threads=1,self_check=2)
        hashes[name]=result['circuit_sha256']
        assert hashes[name]==json.loads((receipts/name/'official-0.json').read_text())['circuit_sha256']
        if name=='early':
            for key in ['verified_shots','value_errors','phase_errors','toffoli_count','score','circuit_sha256']:
                assert result[key]==ref[key]
        assert result['verified_shots']==102400 and len(task.per_batch)==400
        errors[name]={key:[256*int(b['index'])+int(i) for b in task.per_batch for i in b[field]]
                      for key,field in [('value','val_shots'),('phase','phase_shots')]}
        charges[name]=[int(b['toffoli']) for b in task.per_batch]
        assert sum(charges[name])/102400==result['toffoli_count']
        print(name,hashes[name],errors[name],round(time.monotonic()-t,1),flush=True)
        del task
        gc.collect()
    delta=[(x-y)/256 for x,y in zip(charges['early'],charges['hybrid'])]
    data=dict(tier='Diagnostic Rust replay only. The hybrid seed is overridden, so this is not an official score or a new random draw for early.',
        anchor='early default salt',hashes=hashes,shots=102400,batches=400,errors_zero_based=errors,
        same_failure_locations=errors['hybrid']==errors['early'],
        early_minus_hybrid_T=dict(minimum_batch_mean=min(delta),maximum_batch_mean=max(delta),mean=statistics.mean(delta)),
        charges_by_batch=charges)
    save(receipts/'cross-draw.json',data)
    print('same failure locations',data['same_failure_locations'],data['early_minus_hybrid_T'],flush=True)
if __name__=='__main__':main()
