# SPDX-License-Identifier: Apache-2.0
"""Restore the duplicate family receipt from the complete native manifest. Resume unfinished checks only."""
import guard143 as g
g.setup_apache_paths()
import json,shutil,subprocess,sys,zipfile
from pathlib import Path
P=g.WORK_DIR
name='floor100_3_610155'
rec=P/'receipts'; folder=P/'compiled'/name; dst=rec/(name+'.compiled.json')
manifest=json.loads((folder/'compile_manifest.json').read_text())
raw=json.loads((rec/(name+'.raw.json')).read_text())
fam=manifest['family_verify']; rows=manifest['records']
assert raw['sha256']==g.sha256_file(folder/'submission.npz')==g.sha256_file(P.parent/'exports'/'floor100_3.npz') and raw['chemistry_pass']
assert fam['verified'] and fam['n_loaders']==len(rows)==len(fam['records'])==15 and fam['shots_per_addr_per_dir']==64 and fam['max_qubits']<=128
assert not any(fam[j] for j in ('z_pow','word_errors','phase_errors','selection_errors','scratch_errors'))
assert fam['expected_one_way_pass']==sum(r['chosen']['expected_one_way'] for r in rows)
for k,r in enumerate(rows):
 assert r==json.loads((folder/f'loader_{k}.json').read_text())
 assert r['k']==k and r['src']==raw['sha256'] and g.sha256_file(folder/r['kmb'])==fam['records'][k]['sha256']==r['verify']['sha256']
 assert (r['chosen']['stalls'] or 0)==(r['chosen']['evictions'] or 0)==0
payload=dict(name=name,raw_sha=raw['sha256'],family=fam,peak_rss=manifest['peak_rss'])
if dst.is_file() and not any(dst.read_bytes()):
 original=dst.read_bytes()
 g.safe_dump_json(dst,payload)
 print('Restored duplicate from compile_manifest.json, original byte count:',len(original),flush=True)
assert json.loads(dst.read_text())==payload
for stem,script in [('native','faults144.py'),('official','official144.py')]:
 path=rec/(name+'.'+stem+'.json')
 if not path.exists():
  print('Starting',script,flush=True)
  subprocess.run([sys.executable,'-B','-u',script,name],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
 result=json.loads(path.read_text())
 assert result['submission_sha256']==fam['submission_or_family_sha256'] and result['status']=='PASS'
 if stem=='native':assert result['native_faults_rejected']==30
assert result['score']<255563837.89
best=json.loads((rec/'best.json').read_text())
assert best['name']==name and g.sha256_file(P/'best.zip')==best['sha256']
for src,dest in [(P/'best.zip',P.parent/'best.zip'),(path,P.parent/'official.json')]:
 tmp=dest.with_suffix('.updating')
 shutil.copyfile(src,tmp)
 assert g.sha256_file(src)==g.sha256_file(tmp)
 tmp.replace(dest)
print('COMPLETE',result['score'],best['sha256'],g.peak_rss_bytes(),flush=True)
