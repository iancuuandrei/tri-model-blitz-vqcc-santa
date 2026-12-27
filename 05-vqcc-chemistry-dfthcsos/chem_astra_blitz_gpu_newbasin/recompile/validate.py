# SPDX-License-Identifier: Apache-2.0
"""One fresh official verify call. No overrides to seed or number of shots."""
import sys,time,json,hashlib,resource
from pathlib import Path
from dfthcsos import verify as official
from dfthcsos.scoreinfra.circuits import initial_seed
import numpy as np
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def validate(path,name):
    folder=Path(path)
    salt='' if name=='default' else name
    start=time.monotonic()
    proof=json.loads(Path(path+'.proof.json').read_text())
    assert sha(folder/'submission.npz')==proof['submission_npz_sha256']
    for row in proof['loaders']:
        assert row['sha256']==sha(folder/('angle_k_%d.kmb'%row['k']))
    before=sha(official.__file__)
    assert before==json.loads(Path('official-inputs.json').read_text())['verifiers/dfthcsos/verify.py']
    out=official.verify(folder,salt=salt)
    assert out['status']=='PASS'
    assert out['resources']['angles_toffoli_per_pass']==proof['ccx_per_pass']
    assert out['verified_shots']==64*proof['loaders'][0]['addresses']
    assert out['num_circuits']==15 and out['batch_size']==5 and out['resources']['angles_qubits']<=128
    assert out['score']==out['lambda_eff']*out['toffoli_count']*out['num_qubits']
    assert max(out['metrics']['error_1'],out['metrics']['error_2'])<=.01995
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert rss<=3*1024**2
    pathout=Path(path+'.'+name+'.json')
    pathout.write_text(json.dumps(out,indent=2)+'\n')
    info=dict(salt=salt,derived_seed=int(initial_seed(out['submission_sha256'],salt)),peak_rss_KiB=rss,
              verify_sha256=before,elapsed_seconds=time.monotonic()-start,receipt_sha256=sha(pathout))
    Path(path+'.'+name+'.run.json').write_text(json.dumps(info,indent=2)+'\n')
    print(name,out['status'],out['score'],out['verified_shots'],out['metrics'],rss,flush=True)
if __name__=='__main__':validate(*sys.argv[1:])
