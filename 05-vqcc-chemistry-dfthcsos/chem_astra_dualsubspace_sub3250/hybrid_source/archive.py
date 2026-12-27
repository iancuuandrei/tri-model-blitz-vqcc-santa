# SPDX-License-Identifier: Apache-2.0
"""Bind verifier receipts, serialized circuits, proofs and deterministic archive."""
from pathlib import Path
import json,sys,hashlib,zipfile,shutil,re
import numpy as np
def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def dump(path,z):
    Path(path).write_bytes((json.dumps(z,indent=2)+'\n').encode())
def write_zip(path,files):
    with zipfile.ZipFile(path,'w') as z:
        for name,f in files:
            info=zipfile.ZipInfo(name,(2026,12,26,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16
            z.writestr(info,Path(f).read_bytes())
    with zipfile.ZipFile(path) as z:
        assert len(z.infolist())==len(files) and z.testzip()==None
        for n,f in files:assert z.read(n)==Path(f).read_bytes()
def package(name,official=False):
    base=Path(name)
    proof=json.loads(Path(name+'.proof.json').read_text())
    files=[base/f'angle_k_{i}.kmb' for i in range(15)]+[base/'submission.npz']
    manifest={f.name:sha(f) for f in files}
    assert sorted(files)==sorted(base.iterdir())
    assert all(r['sha256']==manifest[f'angle_k_{i}.kmb'] for i,r in enumerate(proof['loaders']))
    archive=Path(name+'.zip')
    write_zip(archive,[('dfthcsos/'+f.name,f)for f in files])
    receipt=dict(sha256=manifest,zip_sha256=sha(archive),name=name,ccx_pass=proof['ccx_per_pass'],
                 max_qubits=proof['max_qubits'],per_k=[r['ccx'] for r in proof['loaders']],
                 hmr=sum(r['measurements'] for r in proof['loaders']))
    if official:
        folder=Path('receipts')/name
        for src in ('before','after'):
            listed={line[66:]:line[:64] for line in (folder/(src+'.sha256')).read_text().splitlines()}
            assert listed==manifest
        salts=[]
        for path in sorted(folder.glob('ds47-*.json')):
            j=json.loads(path.read_text())
            assert path.read_bytes()==path.with_suffix('.stdout').read_bytes()
            assert j['status']=='PASS' and j['verified_shots']==78016
            assert j['num_circuits']==15 and j['brot']==7 and j['batch_size']==5
            assert j['resources']['angles_qubits']==proof['max_qubits']<=128
            assert j['resources']['angles_toffoli_per_pass']==proof['ccx_per_pass']
            assert j['metrics']['error_1']<.02 and j['metrics']['error_2']<.02
            assert j['score']==j['lambda_eff']*j['toffoli_count']*j['num_qubits']
            text=path.with_suffix('.resources').read_text()
            rss=int(re.search(r'Maximum resident set size \(kbytes\):\s*(\d+)',text)[1])
            assert rss<1258292 and 'Exit status: 0' in text
            salts.append(dict(salt=path.stem,score=j['score'],hash=j['submission_sha256'],shots=j['verified_shots'],
                              peak_KiB=rss,receipt_sha256=sha(path)))
        assert {x['salt'] for x in salts}=={'ds47-a-a33f7692','ds47-b-10c57c45','ds47-c-e702483b'}
        assert len(salts)==3 and len(set(t['salt'] for t in salts))==3
        assert len(set((s['hash'],s['score']) for s in salts))==1
        receipt.update(salts=salts,score=j['score'],metrics=j['metrics'],lambda_eff=j['lambda_eff'],
                       total_shots=sum(s['shots'] for s in salts),official_verifier_sha256=next(l[:64] for l in Path('official.sha256').read_text().splitlines() if l.endswith('/verify.py')))
    dump(name+'.receipt.json',receipt)
    print(name,receipt['ccx_pass'],receipt['zip_sha256'],flush=True)
    return receipt
if __name__=='__main__':package(sys.argv[1],'official' in sys.argv)
