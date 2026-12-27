# SPDX-License-Identifier: Apache-2.0
"""Seal the paired releases only after source, proof, and official hashes all agree."""
from sources import *
import shutil
def j(path):return json.loads(Path(path).read_text())
def sha(path):return digest(Path(path).read_bytes())
def finalize(tag):
    a=tag=='A';source=Path('src'+tag);clean=Path('clean'+tag)
    out=Path('release_guarded'if a else 'release_allgreen_b8')
    data='guarded'if a else 'green'
    verifier=source/'receipts/best'
    ev={}
    def add(where,path):
        ev[where]=Path(path).read_bytes()
    for p in ['generation.json','best.proof.json','negatives.json','census.json','gauges.json','fixed.json','proof.log','certify.log','official.sha256']:
        add(p,source/p)
    for p in ['census.py','fixed_tests.py','gauges.py']:add('audit/'+p,p)
    for p in ['clean.log','memory-rebuild.json','expected.json',data+'.trace.json','best.proof.json','negatives.json','generation.json']:add('cold/'+p,clean/p)
    if a:
        for p in (source/'plans').glob('*.json'):add('decomposition/'+p.name,p)
        add('audit/selector.py','selector.py');add('selector.json',source/'selector.json')
        add('decomposition/raw-costs.json',source/'raw-costs.json')
    else:
        add('audit/cover_audit.py','cover_audit.py');add('cover_audit.json',source/'cover_audit.json')
        add('ablation/six-banks.proof.json','srcB/best.proof.json')
        add('ablation/six-banks.generation.json','srcB/generation.json')
    for p in verifier.iterdir():add('receipts/'+p.name,p)
    expected=j(clean/'expected.json')
    assert sha(out/'best.zip')==sha(clean/'best.zip')==sha(source/'best.zip')==expected['zip']
    assert j(clean/'best.proof.json')==j(source/'best.proof.json')
    assert j(clean/'generation.json')==j(source/'generation.json')
    mem=j(clean/'memory-rebuild.json');assert mem['exit']==0 and mem['peak_job_commit']<=2**31
    assert b'COLD BUILD REPRODUCED ALL MEMBERS AND ARCHIVE' in (clean/'clean.log').read_bytes()
    with zipfile.ZipFile(out/'source.zip') as ar:
        assert ar.testzip()==None
        assert all((clean/n).read_bytes()==ar.read(n)for n in ar.namelist())
        assert not any(n.endswith(('.kmb','.plan','.dll','.exe','.so')) or 'spaces.json'in n for n in ar.namelist())
        assert [n for n in ar.namelist()if n.endswith('.npz')]==[data+'.npz']
    r=j(source/'best.proof.json')
    fx=j(source/'fixed.json');assert fx['attempted']==fx['rejected']==r['negative_rejections']>=240
    assert len({(t['k'],t['mutation'],t['index'],str(t['operation']))for t in fx['mutations']})==fx['rejected']
    assert all(t['forward']+t['reverse']>0 for t in fx['mutations'])
    assert r['zip_sha256']==expected['zip']
    assert r['ccx_per_pass']==(3386 if a else 4097)
    assert r['max_width']<=128
    assert all(t['phase_coefficients_zero'] and t['selection_restored'] and t['scratch_zero'] and not t['z_pow'] for t in r['loaders'])
    for t in r['loaders']:assert t['sha256']==expected['members'][f"angle_k_{t['k']}.kmb"]
    assert 'verified best' in (source/'certify.log').read_text(encoding='utf-8-sig')
    assert (verifier/'official-before.log').read_bytes()==(verifier/'official-after.log').read_bytes()
    assert (verifier/'before.sha256').read_bytes()==(verifier/'after.sha256').read_bytes()
    assert dict((name,h)for h,name in (x.split()for x in (verifier/'after.sha256').read_text().splitlines()))==expected['members']
    shots=0;seeds=set();outcomes=[];rss=[]
    for salt in ['','wave11-sg-A','wave11-sg-B']:
        k=salt or 'default';run=j(verifier/(k+'.run.json'));receipt=verifier/(k+'.json');res=j(receipt)
        assert run['salt']==salt and run['receipt_sha256']==sha(receipt)
        assert run['threads']==2 and len(run['cores'])==2 and run['peak_rss_KiB']<=4194304
        assert run['verify_sha256']=='0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'
        seeds.add(run['derived_seed']);shots+=res['verified_shots'];rss.append(run['peak_rss_KiB'])
        assert res['status']=='PASS' and res['resources']['angles_toffoli_per_pass']==r['ccx_per_pass']
        assert res['resources']['angles_qubits']==r['max_width']
        assert res['metrics']['E_gap']>3.914898 and max(res['metrics']['error_1'],res['metrics']['error_2'])<.0199999
        outcomes.append((res['score'],res['submission_sha256']))
    assert len(seeds)==3 and len(set(outcomes))==1 and shots==(234048 if a else 237504)
    info=dict(pass_count=3,verified_shots=shots,ccx=r['ccx_per_pass'],score=res['score'],metrics=res['metrics'],
       official_digest=res['submission_sha256'],rss_KiB=rss,clean_commit_bytes=mem['peak_job_commit'],matched_members=len(expected['members']),
       source_zip_sha256=sha(out/'source.zip'),best_zip_sha256=sha(out/'best.zip'),width=r['max_width'],phase_checks=r['phase_checks'],
       transitions=r['transitions'],fixed_rejections=fx['rejected'],input_sha256=expected['input'])
    ev['summary.json']=json.dumps(info,indent=2).encode()
    ev['SHA256SUMS.txt']=''.join(digest(x)+'  '+p+'\n'for p,x in sorted(ev.items())).encode()
    write(out/'evidence.zip',ev)
    with zipfile.ZipFile(out/'evidence.zip')as f:assert f.testzip()==None
    shutil.copytree(verifier,out/'receipts',dirs_exist_ok=True)
    (out/'summary.json').write_bytes(ev['summary.json'])
    print(tag,info)
    return info
def manifest(path,files):
    (path/'SHA256SUMS.txt').write_text(''.join(sha(p)+'  '+p.relative_to(path).as_posix()+'\n'for p in sorted(files)))
if __name__=='__main__':
    A=finalize('A');B=finalize('C')
    method=Path('method.template').read_text()
    for tag,rec in [('A',A),('B',B)]:
        for key,x in rec.items():method=method.replace('%'+tag+'_'+key+'%',str(x))
    Path('METHOD.md').write_text(method)
    files=[Path('METHOD.md')]
    for out in map(Path,['release_guarded','release_allgreen_b8']):
        paths=[p for p in out.rglob('*')if p.is_file()and p.name!='SHA256SUMS.txt']
        manifest(out,paths);files+=paths+[out/'SHA256SUMS.txt']
    manifest(Path('.'),files)
    for row in Path('SHA256SUMS.txt').read_text().splitlines():
        h,p=row.split('  ');assert sha(p)==h
    print('All checksums re-read',len(files))
