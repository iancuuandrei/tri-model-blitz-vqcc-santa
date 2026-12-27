# SPDX-License-Identifier: Apache-2.0
"""Independent file-level readback of receipts, the canonical digest and the official salts."""
from pathlib import Path
import json,sys,zipfile,hashlib
import numpy as np
from recode import ranks
from chem import step,decode,N
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def get(f):return json.loads(Path(f).read_text(encoding='utf-8'))
def readback(folder):
    f=Path(folder)
    receipt=get(folder+'.receipt.json')
    proof=get(folder+'.proof.json')
    assert len(proof['loaders'])==15
    assert {p.name:sha(p) for p in f.iterdir() if p.is_file()}==receipt['sha256']
    h=hashlib.sha256()
    for k,item in enumerate(proof['loaders']):
        p=f/f'angle_k_{k}.kmb'
        assert item['k']==k and item['sha256']==sha(p)
        assert item['qubits']<=128 and item['word_controls']==item['z_pow']==0
        assert item['arbitrary_target_bits']==35 and item['selection_space']==2048
        assert item['phase_coefficients_zero'] and item['clean_workspace']
        h.update(p.read_bytes())
    with zipfile.ZipFile(f/'submission.npz') as z:
        for key in ('U','W','H2_I','H1_I','Hsym_lower','tree_edges'):
            h.update(z.read(key+'.npy'))
    digest=h.hexdigest()
    assert digest==receipt['canonical_sha256']
    with np.load(f/'submission.npz') as z:
        shape=z['W'].shape; words=z['angle_words']
        assert np.all((words>>6)==((words>>5)&1)) and np.all((words>=0)&(words<128))
        assert np.max(abs(decode(step*words[N:],z['tree_edges']).reshape(z['U'].shape)-z['U']))<1e-13
    rr=[]
    for salt in receipt.get('salts',[r['salt'] for r in receipt.get('results',[])]):
        row=get(folder+'.'+(salt or 'default')+'.json')
        seed=hashlib.sha256((digest+salt).encode()).hexdigest() if salt else digest
        if row['status']=='PASS':
            assert row['submission_sha256']==digest
            assert row['score']==row['lambda_eff']*row['toffoli_count']*row['num_qubits']
            assert row['verified_shots']==len(words)*64
            assert row['resources']['angles_toffoli_per_pass']==proof['ccx_per_pass']
            assert row['resources']['angles_qubits']==proof['max_qubits']
        else:
            assert row['score'] is None and int(seed,16)==row['seed']
        rr.append(dict(salt=salt,seed_hex=seed,status=row['status'],score=row['score'],error=row.get('error')))
    assert len(rr)==3 and len({r['seed_hex'] for r in rr})==3 and len({r['status'] for r in rr})==1
    assert len({r['score'] for r in rr})==1
    if 'zip_sha256' in receipt:
        assert receipt['zip_sha256']==sha(folder+'.zip')
        with zipfile.ZipFile(folder+'.zip') as z:
            assert z.testzip() is None and len(z.namelist())==16
            assert all(hashlib.sha256(z.read('dfthcsos/'+p)).hexdigest()==v for p,v in receipt['sha256'].items())
    return dict(shape=list(shape),signed=True,ranks=ranks(words),canonical_sha256=digest,files=receipt['sha256'],
       zip_sha256=receipt.get('zip_sha256'),ccx_per_pass=proof['ccx_per_pass'],max_qubits=proof['max_qubits'],
       measurements=sum(r['measurements'] for r in proof['loaders']),salts=rr)
def audit(labels):
    base=Path(__file__).resolve().parents[2]
    ver=base/'data/official/verifiers/dfthcsos'
    verifier=sha(ver/'verify.py')
    fcidump=sha(ver/'FeMoCo76o113e.fcidump')
    assert verifier=='0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'
    assert fcidump=='e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd'
    report={'official_verifier':verifier,'fcidump':fcidump,'families':{}}
    for name in labels:
        a=readback(name)
        report['families'][name]=a
        print(name,a['shape'],a['canonical_sha256'],a['ccx_per_pass'],a['max_qubits'],[(x['status'],x['score']) for x in a['salts']])
    Path('audit.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':audit(sys.argv[1:] or ['control','signed_control','h69'])
