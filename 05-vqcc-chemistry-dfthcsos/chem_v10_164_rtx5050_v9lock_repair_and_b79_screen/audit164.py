# SPDX-License-Identifier: Apache-2.0
"""Check exact raw receipt, compiled directory, archive and portable source identity."""
from working_set import limit_rss,peak_rss
limit_rss(202)
import ast,base64,hashlib,io,json,zipfile,sys
from pathlib import Path as P
import numpy as np
from common import sha,save
from gentle164 import validate
def read(p):return json.loads(P(p).read_text(encoding='utf-8-sig'))
tag='budget_9_127_48_p1_before'
folder=P('compiled')/tag
mf=read(folder/'compile_manifest.json')
ov=mf['official_verify']
raw=read(P('receipts')/(tag+'.raw.json'))
assert ov['status']=='PASS' and raw['chemistry_pass']
assert sha(folder/'submission.npz')==raw['sha256']
h=hashlib.sha256()
for i in range(15):h.update((folder/f'angle_k_{i}.kmb').read_bytes())
with zipfile.ZipFile(folder/'submission.npz') as arrays:
    for key in ('U','W','H2_I','H1_I','Hsym_lower','tree_edges'):
        h.update(arrays.read(key+'.npy'))
assert h.hexdigest()==ov['submission_sha256']
assert sha(folder/'candidate.zip')==mf['emitted_zip_sha256']
assert raw['sha256']==sha(mf['input'])
for k,x in raw['metrics'].items():assert abs(x-ov['metrics'][k])<1e-10
assert ov['resources']['angles_toffoli_per_pass']==mf['total_expected_one_way']
assert abs(ov['num_qubits']*ov['lambda_eff']*ov['toffoli_count']-ov['score'])<1e-6
with np.load(mf['input'],allow_pickle=False) as z, np.load(folder/'submission.npz',allow_pickle=False) as f:
    for k in z.files:assert np.array_equal(f[k],z[k])
    assert np.array_equal(np.load(folder/'tree_edges.npy'),z['tree_edges'])
with zipfile.ZipFile(folder/'candidate.zip') as archive:
    entries=['submission.npz','tree_edges.npy']+[f'angle_k_{i}.kmb' for i in range(15)]
    assert sorted(archive.namelist())==sorted(entries)
    for name in entries:assert archive.read(name)==(folder/name).read_bytes()
for m in [mf,read('family23/compile_manifest.json'),read('family24/compile_manifest.json')]:
    verify=m['family_verify']
    assert verify['shots_per_addr_per_dir']==64 and verify['word_errors']==verify['phase_errors']==verify['z_pow']==0
    assert len(m['records'])==15
    for part in m['records']:
        v=part['verify']
        assert v['shots_per_addr_per_dir']==64 and v['verified'] and v['qubits']<=128 and v['mutations_rejected']>=11
ranks={}
for p in P('exports').glob('*_m2[34]_*.npz'):
    m=int(p.name.split('_m')[1][:2])
    with np.load(p,allow_pickle=False) as z:ranks[p.stem]=validate(z['angle_words'],m)
queue=next(P().glob('job_04df*.py'))
tree=ast.parse(queue.read_text(encoding='utf-8'))
values={a.targets[0].id:a.value.value for a in tree.body if isinstance(a,ast.Assign) and isinstance(a.targets[0],ast.Name) and isinstance(a.value,ast.Constant)}
bundle=base64.b64decode(values['BUNDLE'])
assert hashlib.sha256(bundle).hexdigest()==values['HASH']
smoke=read(next(P('smoke').glob('*/smoke.json')))
assert smoke['bundle']==values['HASH'] and smoke['lock_sha256']==sha(P('v9_lock_repaired.py'))
with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
    for member in archive.namelist():
        assert archive.read(member)==P(member).read_bytes(),member
    count=len(archive.namelist())
assert peak_rss()<=240000000
data=dict(official=ov['status'],score=ov['score'],zip_sha256=mf['emitted_zip_sha256'],matched_entries=len(entries),submission_sha256=ov['submission_sha256'],raw_sha256=raw['sha256'],co_training_ranks=ranks,
    embedded_files=count,queue_sha256=sha(queue),lock_sha256=sha('v9_lock_repaired.py'),rss_peak=peak_rss())
save('receipts/audit.json',data)
print(data)


