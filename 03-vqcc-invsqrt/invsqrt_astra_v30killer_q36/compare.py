# SPDX-License-Identifier: Apache-2.0
"""Verify the isolated release, stage accounting and hashes. No uploads."""
import hashlib,sys,json,zipfile
from pathlib import Path
w=Path(__file__).resolve().parent
def read(p):return json.loads((w/p).read_text())
def sha(p):return hashlib.sha256((w/p).read_bytes()).hexdigest()
s=read('output/build.json');p=read('output/measurement_proof.json')
r=read('output/roundtrip.json');v=read('output/vqk.json')
assert v['status']=='PASS' and v['failed_shots']==0 and v['verified_shots']==3133452 and v['num_qubits']==36
assert r['kmb_sha256']==v['circuit_sha256']==sha('output/invsqrt.kmb')==s['kmb_sha256']
assert r['kmx_sha256']==sha('output/invsqrt.kmx')==p['kmx_sha256']==s['kmx_sha256']
assert p['domain']==3133452 and p['residual_sign_coefficients']==p['differing_data_branches']==p['dirty_outputs']==p['rotation_mismatches']==0
assert p['min_slack']==v['min_margin_units']
assert not r['official_verifier_run'] and v['score']>=62965.17
assert v['t_count']==4 and v['rotation_count']==33
ledger=[('NORM',95.5,83.78125,['NORM']),('ROOT',70,70,['ROOT']),('CENTRE',18,18,['CENTRE']),('DIV1',342.5,332.5,['DIV1','DIV1_LOW']),
    ('DIV2',257.5,241,['DIV2','DIV2_LOW']),('H1',213,120,['FIVE','LIFT','RECOVER']),('MAIN',448,397.375,['BM_HEAD','BM','BM_TAIL']),
    ('END + scale',232,126,['END','FOLD_K'])]
def total(keys,d):return sum(s['directional'][key+'.'+d] for key in keys)
stages={}
for label,old,ref,keys in ledger:
    a,b=total(keys,'forward'),total(keys,'reverse')
    stages[label]=dict(baseline=old,forward=a,reverse=b,total=a+b,frontier=ref,change=a+b-old,excess=a+b-ref)
assert sum(t['total'] for t in stages.values())==s['estimate']==float(p['expected_products'])
(w/'stage_ledger.json').write_text(json.dumps(stages,indent=2))
with zipfile.ZipFile(w/'source.zip') as archive:
    assert archive.testzip() is None
    names=archive.namelist()
    assert not any(n.lower().endswith(('.kmx','.kmb','.json','.npz','.dll','.pkl','.npy')) for n in names)
    assert 'LICENSE' in names and 'NOTICE' in names and 'Apache License' in archive.read('LICENSE').decode()
    for name in names:
        assert archive.read(name)==(w/'rebuild'/name).read_bytes()
    for line in archive.read('MANIFEST.sha256').decode().splitlines():
        h,name=line.split('  ',1)
        assert h==hashlib.sha256(archive.read(name)).hexdigest()
assert sha('source.zip')==(w/'source.zip.sha256').read_text().split()[0]
matches={}
for f in ['output/parent.kmx','output/invsqrt.kmx','output/invsqrt.kmb','output/build.json','analysis/fit.json','analysis/networks.json','analysis/orders.json']:
    a,b=sha(f),sha('rebuild/'+f)
    assert a==b,(f,a,b)
    matches[f]=a
p2=read('rebuild/output/measurement_proof.json')
for k in p:
    if k!='seconds':assert p2[k]==p[k],k
result=dict(status='BYTE_IDENTICAL',archive=sha('source.zip'),members=len(names),source_members_verified=True,
            external_tables=0,identical=matches,proof_repeated=True,official_runs=0,official_gate='not met',vqk_score=v['score'])
(w/'rebuild_receipt.json').write_text(json.dumps(result,indent=2))
files=['source.zip','output/invsqrt.kmb','output/invsqrt.kmx','output/build.json','output/vqk.json','output/measurement_proof.json',
       'output/roundtrip.json','stage_ledger.json','rebuild_receipt.json','LICENSE','NOTICE','analysis/networks.json','analysis/orders.json','analysis/fit.json']
(w/'SHA256SUMS').write_text(''.join(f'{sha(f)}  {f}\n' for f in files),encoding='ascii',newline='\n')
print(json.dumps(result,indent=2))

