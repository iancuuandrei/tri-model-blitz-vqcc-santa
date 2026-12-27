# SPDX-License-Identifier: Apache-2.0
"""Validate a generated family and compare with the archived evidence when present."""
import json,sys,zipfile,hashlib
from pathlib import Path
import numpy as np
def sha(data):return hashlib.sha256(data).hexdigest()
def load(path):return json.loads(Path(path).read_text())
def check(root):
    p=Path(root); receipt=load(root+'.receipt.json')
    proof=load(root+'.proof.json')
    p2=load(root+'.independent.json')
    assert len(p2)==len(proof['loaders'])==15
    a=Path(root+'.zip')
    assert sha(a.read_bytes())==receipt['sha256']
    assert 0<receipt['address_space_limit']<=3*2**30
    assert receipt['peak_rss_KiB']<3*2**20
    assert len(receipt['cpus'])<=2 and len(set(receipt['salts']))==3
    assert receipt['official_sha256']=='0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'
    assert receipt['total_shots']==234048
    with zipfile.ZipFile(a) as z:
        assert len(z.infolist())==16 and z.testzip() is None
        assert {k.filename for k in z.infolist()}=={'dfthcsos/'+name for name in receipt['hashes']}
        for name,h in receipt['hashes'].items():
            assert h==sha((p/name).read_bytes())==sha(z.read('dfthcsos/'+name))
    z=np.load(p/'submission.npz')
    r,b,c=z['W'].shape
    assert z['U'].shape==(r,b,76) and z['angle_words'].shape==(1219,75) and 76+r*b==1219
    for i,(l,m) in enumerate(zip(proof['loaders'],p2,strict=True)):
        assert l['sha256']==receipt['hashes']['angle_k_%d.kmb'%i]
        assert l['ccx']==m['ccx'] and l['measurements']==m['independent_measurements']
        assert l['word_controls']==l['z_pow']==0 and l['qubits']<=128
        assert l['clean_workspace'] and l['phase_coefficients_zero'] and m['full_xor']
        assert l['k']==m['k']==i
    res=[]
    for salt in receipt['salts']:
        ans=load(root+'.'+salt+'.json')
        assert ans['status']=='PASS' and ans['verified_shots']==78016
        assert ans['submission_sha256']==receipt['submission_sha256']
        assert ans['score']==receipt['score']==ans['lambda_eff']*ans['toffoli_count']*ans['num_qubits']
        assert ans['resources']['angles_qubits']==proof['max_qubits']
        assert ans['resources']['angles_toffoli_per_pass']==sum(l['ccx'] for l in p2)==proof['ccx_per_pass']
        assert ans['num_circuits']==15 and ans['batch_size']==5
        a=ans['metrics']
        assert max(a['error_1'],a['error_2'])<=.020 and a['gap_in_domain'] and 3.914898<a['E_gap']<2*a['Lambda'] and a['Lambda']>49
        res.append(ans)
    assert all(v==res[0] for v in res)
    summary=dict(official=res[0],salts=receipt['salts'],total_shots=receipt['total_shots'],
                 peak_rss_KiB=receipt['peak_rss_KiB'],shape=[r,b,c],archive_sha256=receipt['sha256'],
                 ccx_per_pass=proof['ccx_per_pass'],full_xor_count=len(p2),word_controls=0,z_pow=0,
                 HMR=sum(l['independent_measurements'] for l in p2))
    if Path('evidence/scratch.receipt.json').is_file():
        source=load('evidence/scratch.receipt.json')
        summary['matching_archived_members']=sum(h==source['hashes'][n] for n,h in receipt['hashes'].items())
        summary['matching_canonical_digest']=receipt['submission_sha256']==source['submission_sha256']
    print(json.dumps(summary,indent=2))
    Path(root+'.checked.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary
if __name__=='__main__':
    assert __debug__
    for f in sys.argv[1:]:check(f)
