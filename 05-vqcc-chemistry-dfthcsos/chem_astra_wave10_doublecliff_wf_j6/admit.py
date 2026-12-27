# SPDX-License-Identifier: Apache-2.0
"""Admit a single verified directory. Never index a failed control as a submission."""
from compile import archive,hashfile
from pathlib import Path
import json,shutil,zipfile,sys
def read(p):return json.loads(Path(p).read_text())
def manifest(p):
    rows=[hashfile(f)+'  '+f.relative_to(p).as_posix() for f in sorted(p.rglob('*')) if f.is_file() and f.name!='SHA256SUMS.txt']
    (p/'SHA256SUMS.txt').write_text('\n'.join(rows)+'\n',newline='\n')
def admit(tag,src,base):
    bag=Path(base);bag.mkdir(exist_ok=True)
    job=Path(tag);logs=Path('receipts')/tag
    proof=read(tag+'.proof.json')
    assert len(proof['loaders'])==13 and proof['negative_rejections']>=240
    assert proof['submission_npz_sha256']==hashfile(job/'submission.npz')
    records=[]
    assert (logs/'before.sha256').read_bytes()==(logs/'after.sha256').read_bytes()
    assert (logs/'official-before.log').read_bytes()==(logs/'official-after.log').read_bytes()
    for salt in ['','wave10-chem-A','wave10-chem-B']:
        fn=salt or 'default'
        rec=read(logs/(fn+'.json'));run=read(logs/(fn+'.run.json'))
        assert rec['status']=='PASS' and run['salt']==salt
        assert run['verify_sha256']=='0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'
        assert hashfile(logs/(fn+'.json'))==run['receipt_sha256']
        assert 0<run['peak_rss_KiB']<=4194304
        assert rec['resources']['angles_toffoli_per_pass']==proof['ccx_per_pass']
        assert rec['batch_size']==6 and rec['num_circuits']==13
        assert rec['verified_shots']==64*proof['loaders'][0]['addresses']
        assert max(rec['metrics']['error_1'],rec['metrics']['error_2'])<.020
        records.append(dict(record=rec,run=run))
    assert len({x['run']['derived_seed'] for x in records})==3
    assert len({x['record']['score'] for x in records})==1
    assert len({x['record']['submission_sha256'] for x in records})==1
    for i,r in enumerate(proof['loaders']):
        assert r['k']==i and r['sha256']==hashfile(job/f'angle_k_{i}.kmb')
        assert r['phase_coefficients_zero'] and r['selection_restored'] and r['workspace_clean']
        assert r['qubits']<=128 and r['word_controls']==r['z_pow']==0
        assert r['arbitrary_word_bits']==6*rec['brot']
    with zipfile.ZipFile(tag+'.zip') as z:
        assert len(z.namelist())==14
        assert all(z.read(f.name)==f.read_bytes() for f in job.iterdir())
    with zipfile.ZipFile(src) as z:
        assert not any(n.lower().endswith(('.npz','.npy','.exe','.dll','.kmb','spaces.json')) for n in z.namelist())
        assert {'NOTICE','LICENSE','rebuild.py'}<=set(z.namelist())
    for f,new in [(Path(tag+'.zip'),'best.zip'),(Path(src),'source.zip'),(Path(tag+'.proof.json'),'proof.json'),(Path(tag+'.compile.json'),'compile.json')]:
        shutil.copyfile(f,bag/new)
    shutil.copytree(logs,bag/'receipts',dirs_exist_ok=True)
    report=dict(score=rec['score'],salts=3,shots=sum(x['record']['verified_shots'] for x in records),
                max_rss_kib=max(x['run']['peak_rss_KiB'] for x in records),metrics=rec['metrics'],
                ccx=proof['ccx_per_pass'],width=proof['width'],proofs=len(proof['loaders']),mutations=proof['negative_rejections'],
                sha256=hashfile(bag/'best.zip'),source_sha256=hashfile(bag/'source.zip'))
    (bag/'certificate.json').write_text(json.dumps(report,indent=2))
    manifest(bag)
    print(report)
if __name__=='__main__':admit(*sys.argv[1:])
