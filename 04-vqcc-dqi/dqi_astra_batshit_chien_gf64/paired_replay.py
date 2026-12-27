# SPDX-License-Identifier: Apache-2.0
"""Diagnostic only. Compare the same official seeds on both circuits. No artifact selection."""
from pathlib import Path
import sys,json,hashlib,gc,time
import numpy as np
from validate import ROOT,VER,SALTS,KM,sha
from kickmix_engine.dqi import DQITask
from dqi import verify_submission_dqi as official
from kickmix_engine import __version__

def run():
    assert sha(VER)=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
    assert sha(KM)=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
    assert Path(official.__file__).resolve()==VER.resolve()
    reports=[json.loads((ROOT/'receipts/verify'/f'official-{i}.json').read_text()) for i in range(3)]
    digest=reports[0]['circuit_sha256']
    assert all(r['circuit_sha256']==digest for r in reports)
    # Every error-bearing draw is replayed. Keep one control if all three are clean.
    indices=[i for i,r in enumerate(reports) if r['value_errors']+r['phase_errors']] or [0]
    data=dict(engine=__version__,matching='same candidate seed, same input distribution and simulator random stream starts',
              trial_indices=indices,draws={})
    base=ROOT.parent/'dqi_neon_elliptic_sub300b/v1_certified_310.896b/dqi_wave3_v1_q889.kmb'
    for label,path,expected in [('candidate',ROOT/'dqi.kmb',digest),('prior',base,'2ce1b507b6514e9b48a4c727b4fc7963f193e63e089a3f1e10592933016699ba')]:
        assert sha(path)==expected
        task=DQITask(path,verifier_path=str(VER))
        for i in indices:
            seed=official._initial_seed(digest,SALTS[i])
            r=task.verify(seed=seed,threads=2,self_check=2)
            assert r['circuit_sha256']==expected and r['verified_shots']==102400
            if label=='candidate':
                for key in ('value_errors','phase_errors','toffoli_count','score','circuit_sha256'):
                    assert r[key]==reports[i][key],key
            errors=[dict(batch=int(a['index']),value=[int(x) for x in a['val_shots']],phase=[int(x) for x in a['phase_shots']])
                    for a in task.per_batch if len(a['val_shots']) or len(a['phase_shots'])]
            assert sum(len(a['value']) for a in errors)==r['value_errors']
            assert sum(len(a['phase']) for a in errors)==r['phase_errors']
            item={k:r[k] for k in ['circuit_sha256','verified_shots','value_errors','phase_errors','toffoli_count','score']}
            item.update(failures=errors)
            d=data['draws'].setdefault(i,dict(salt=SALTS[i]))
            d[label]=item
            if label=='prior':
                d['identical_failed_lanes']=d['candidate']['failures']==errors
                d['charged_saving']=r['toffoli_count']-d['candidate']['toffoli_count']
            print(label,i,item,flush=True)
            (ROOT/'receipts/paired.json').write_text(json.dumps(data,indent=2,default=lambda u:u.item()))
        del task
        gc.collect()
if __name__=="__main__":run()
