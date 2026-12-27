# SPDX-License-Identifier: Apache-2.0
"""Collect only reproducible evidence, assert every stated admission gate."""
from pathlib import Path
import json,sys,hashlib,zipfile,math,io
import numpy as np
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def get(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def audit(folder='final'):
    p=get(folder+'.proof.json');a=get(folder+'.avx.json');r=get(folder+'.receipt.json')
    z=get('exhaustive-negative.json')[0];h=get('official-inputs.json')
    b=get(folder+'.proof_inputs/binding.json')
    assert len(b)==len(z['results'])==len(p['loaders'])==15
    assert a['ccx_per_pass']==p['ccx_per_pass']==z['ccx'] and a['forward']==a['reverse']==15
    assert a['restored'] and a['all_phase_coefficients_zero'] and a['independent_input_bits']==35 and a['avx512']
    assert z['mutations_rejected']==240 and z['hmr']==a['hmr_per_pass']
    assert h['verifiers/dfthcsos/verify.py']==r['official_verifier_sha256']=='0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'
    assert r['total_shots']==234048 and sha(folder+'.zip')==r['zip_sha256']
    with zipfile.ZipFile(folder+'.zip') as x:
        assert len(x.namelist())==16 and x.testzip() is None
        for f,d in r['sha256'].items():assert hashlib.sha256(x.read('dfthcsos/'+f)).hexdigest()==sha(Path(folder)/f)==d
    data=[get(folder+'.'+s+'.json')for s in ('default','fe76-source-xor-a','fe76-source-xor-b')]
    for d in data:
        assert d['status']=='PASS' and d['verified_shots']==78016
        assert d['submission_sha256']==r['canonical_sha256'] and d['score']==data[0]['score']
        assert d['resources']['angles_toffoli_per_pass']==p['ccx_per_pass']
    costs=[x['ccx'] for x in p['loaders']]
    for k,x in enumerate(p['loaders']):
        assert x['k']==k and x['valid_addresses']==1219 and x['arbitrary_target_bits']==35
        assert x['word_controls']==x['z_pow']==0 and x['clean_workspace'] and x['phase_coefficients_zero']
        assert x['qubits']<=128 and x['sha256']==b[k]['kmb']==r['sha256'][f'angle_k_{k}.kmb']
        assert sha(f'{folder}.proof_inputs/{k}.txt')==b[k]['text']
        assert sha(f'{folder}.proof_inputs/{k}.bin')==b[k]['words']
        assert z['results'][k]['negative_rejections']==16 and z['results'][k]['ccx']==x['ccx']
    f=data[0];unit=f['lambda_eff']*f['num_qubits']
    fixed=f['toffoli_count']-2*sum(costs)
    c38=sum(costs[k] for k in (0,1,5,7,11))
    out=dict(archive=folder+'.zip',sha256=r['zip_sha256'],score=f['score'],salts=3,shots=r['total_shots'],
        ccx_per_pass=sum(costs),ccx38=c38,ccx47=sum(costs)-c38,per_loader=costs,
        static_ops=sum(row['ops'] for row in p['loaders']),qubits=max(row['qubits'] for row in p['loaders']),
        hmr=a['hmr_per_pass'],proofs=15,negative_rejections=z['mutations_rejected'],native=a,
        error_1_mha=f['metrics']['error_1']*1000,error_2_mha=f['metrics']['error_2']*1000,
        edited_words=get('provenance.json')['edited'],input_seed='public numeric factorization, upstream generator unknown',
        cap_ccx={str(limit):math.floor((limit/unit-fixed)/2)for limit in [248500000,249000000]})
    for key in ['replay-final/rebuild.json','pointproof.proof.json','fresh.json','rawproof.avx.json','provenance.json']:
        if Path(key).is_file():
            val=get(key);out[key]=val if 'loaders' not in val else {k:val[k]for k in ('ccx_per_pass','max_qubits')}
    Path('RESULTS.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if '.' not in k},indent=2))
if __name__=='__main__':audit()
