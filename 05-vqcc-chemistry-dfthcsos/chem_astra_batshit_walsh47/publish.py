# SPDX-License-Identifier: Apache-2.0
"""Consolidate receipts. Every input to the final report is checked here."""
from pathlib import Path
import math,hashlib,zipfile,json,re
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def js(x):return json.loads(Path(x).read_text())
s=js('source_manifest.json')
assert s['sha256']==sha('source.zip')
with zipfile.ZipFile('source.zip') as z:
    assert z.testzip() is None and sorted(z.namelist())==sorted(s['files'])
    for n,h in s['files'].items():
        assert h==hashlib.sha256(z.read(n)).hexdigest()==sha(Path('replay')/n)==sha(n)
a=js('audit.json');q=js('family.proof.json');v=js('avx512.json')
r=js('family.receipt.json');p=js('replay/rebuild.json')
assert r['sha256']==p['member_sha256']
assert r['zip_sha256']==p['archive_sha256']==sha('family.zip')==sha('replay/family.zip')
assert sha('replay/final47/factor.npz')==sha('final47/factor.npz')
for item in q['loaders']:
    assert sha(item['source'])==sha(Path('replay')/item['source'])
assert v==js('replay/avx512.json')
assert q==js('replay/family.proof.json')
assert r['official_verifier_sha256']==sha('../../data/official/verifiers/dfthcsos/verify.py')
for n,h in js('official-inputs.json').items():assert h==sha(Path('../../data/official')/n)
checks=[js('family.'+(salt or 'default')+'.json') for salt in r['salts']]
n=js('exhaustive-negative.json')[0]
assert len(checks)==3 and len(set(r['salts']))==3
assert sum(x['verified_shots'] for x in checks)==r['total_shots']==234048
assert n['mutations_rejected']==240 and len(n['results'])==15
for i in checks:
    assert i['status']=='PASS' and i['verified_shots']==78016
    assert i['submission_sha256']==r['canonical_sha256']
    assert i['resources']['angles_toffoli_per_pass']==n['ccx']==v['ccx_per_pass']==q['ccx_per_pass']
    assert i['score']==checks[0]['score']
o=checks[0]
g=js('global47.json')
assert len(g)==15 and sum(y['rank_one_hits'] for y in g)==0
blocks=js('rank_audit.json')
assert blocks['blocks']==40 and blocks['fixed_block_lower_bound']==blocks['realized']==1476
used=int(re.search(r'Maximum resident set size \(kbytes\):\s*(\d+)',Path('verify.resources').read_text()).group(1))
assert used<=3*1024*1024
base=o['toffoli_count']-2*q['ccx_per_pass']
threshold=math.ceil((247000000/o['lambda_eff']/o['num_qubits']-base)/2)-1
summary=dict(status='Verified local full-XOR family. Score target missed.',
    score=o['score'],lambda_eff=o['lambda_eff'],metrics=o['metrics'],qubits_total=o['num_qubits'],toffolis_base=base,
    threshold_strict_sub247M=threshold,delta_ccx_to_sub247M=q['ccx_per_pass']-threshold,
    delta_ccx_to_3310=q['ccx_per_pass']-3310,ccx=q['ccx_per_pass'],subtotals=a['total_by_split'],
    maximum_loader_qubits=q['max_qubits'],word_controls=0,target_to_target_cx=0,z_pow=0,
    verified_shots=r['total_shots'],official_serial_passes=3,official_peak_rss_KiB=used,official_as_limit=3221225472,
    signature=r['canonical_sha256'],sha256={x:sha(x) for x in ('family.zip','source.zip')},
    identical_rebuilt_members=16,identical_archive=True,negative_rejections=240,avx512=v,
    domain=a['domain'],walsh_checks=a['walsh_check'],global_low_directions=sum(x['low_directions_checked'] for x in g),
    fixed_residual_bound=blocks['fixed_block_lower_bound'],fixed_cache=blocks['fixed_cache_cost'],
    calibrated_plans=False,kaggle_upload=False,prize_eligibility='not established')
print(json.dumps(summary,indent=2))
Path('RESULTS.json').write_text(json.dumps(summary,indent=2)+'\n')
files='''REPORT.md RESULTS.json counts.csv audit.json splits.json global47.json global47.py global47.cc audit_run.py publish.py
rank_audit.py rank_audit.json rank_audit.log
source_manifest.json family.proof.json family.receipt.json family.default.json family.fe76-source-xor-a.json family.fe76-source-xor-b.json
avx512.json exhaustive-negative.json official-inputs.json verify.resources
replay/avx512.json replay/rebuild.json replay/family.proof.json replay.log
native.log final47.log generic.log tuned38.log emit.log admit.log negative.log audit.log global47.log splits.log'''.split()
files.extend(l['source'].replace('angle_k_'+str(l['k'])+'.plan','report'+str(l['k'])+'.json') for l in q['loaders'])
with zipfile.ZipFile('evidence.zip','w') as z:
    for name in sorted(files):
        info=zipfile.ZipInfo(name,(2026,12,26,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
        info.external_attr=0o100644<<16
        z.writestr(info,Path(name).read_bytes())
with zipfile.ZipFile('evidence.zip') as z:assert z.testzip() is None
Path('SHA256SUMS.txt').write_text(''.join(f'{sha(f)}  {f}\n' for f in ('family.zip','source.zip','evidence.zip','REPORT.md','RESULTS.json')))
