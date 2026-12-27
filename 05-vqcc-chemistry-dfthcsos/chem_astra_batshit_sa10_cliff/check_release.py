# SPDX-License-Identifier: Apache-2.0
"""Check all archived KMB members, the selected table, and the proof/receipt links."""
import hashlib,sys,json,zipfile
from pathlib import Path
import numpy as np
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())
def check(folder,source,strict=True):
    path=Path(folder)
    receipt=load(folder+'.receipt.json')
    proof=load(folder+'.proof.json')
    independent=load(folder+'.independent.json')
    gate=load(Path(source).with_suffix('.screen.json'))
    assert gate['pass_requested_gate'] and sha(source)==gate['sha256']
    with np.load(source) as a,np.load(path/'submission.npz') as b:
        assert set(a.files)==set(b.files) and all(np.array_equal(a[k],b[k]) for k in a.files)
    assert proof['max_qubits']<=128 and proof['mutations_rejected']>=240
    assert len(proof['loaders'])==len(independent)==(74+proof['words'])//proof['words']
    assert len(set(receipt['salts']))==3 and len(receipt['cpus'])<=2 and receipt['peak_rss_KiB']<=3145728
    for a,b in zip(proof['loaders'],independent):
        assert a['ccx']==b['ccx'] and b['full_xor'] and b['clean']
        assert a['word_controls']==a['z_pow']==b['word_controls']==b['rotation_count']==0
    assert sha(folder+'.zip')==receipt['sha256']
    with zipfile.ZipFile(folder+'.zip') as z:
        assert z.testzip() is None
        assert sorted(z.namelist())==sorted('dfthcsos/'+p for p in receipt['hashes'])
        for p,v in receipt['hashes'].items():
            assert v==sha(path/p)==hashlib.sha256(z.read('dfthcsos/'+p)).hexdigest()
    for salt,nshots in zip(receipt['salts'],receipt.get('shots_per_salt',[64]*3)):
        a=load(folder+'.'+salt+'.json')
        assert a['score']==receipt['score'] and a['submission_sha256']==receipt['submission_sha256']
        assert a['verified_shots']==nshots*gate['A'] and a['status']=='PASS'
        assert a['resources']['angles_toffoli_per_pass']==proof['ccx_per_pass']
        assert a['lambda_eff']*a['toffoli_count']*a['num_qubits']==receipt['score']
        for k in ('error_1','error_2','E_gap','lambda_eff','Lambda'):assert abs(a['metrics'][k]-gate['metrics'][k])<1e-8
    if strict and receipt['total_shots']<234048:
        extra=load(folder+'.supplement.json')
        assert extra['combined_shots']>=234048 and extra['report']['score']==receipt['score']
        assert extra['salt'] not in receipt['salts']
    print('checked',folder,receipt['score'],receipt['sha256'])
if __name__=='__main__':check(*sys.argv[1:])



