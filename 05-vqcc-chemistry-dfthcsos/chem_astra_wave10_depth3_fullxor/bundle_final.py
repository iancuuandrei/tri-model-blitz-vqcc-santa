# SPDX-License-Identifier: Apache-2.0
"""Generate the evidence archives from fresh local runs. Check all bindings."""
from package import *
from collections import Counter
import io
def j(p):return json.loads(Path(p).read_text())
def blob(value):return (json.dumps(value,indent=2)+'\n').encode()
def manifest(sets,path):
    lines=[]
    for p in sets:
        lines.append(sha(p)+'  '+p.relative_to(path.parent).as_posix())
    path.write_bytes(('\n'.join(lines)+'\n').encode())
    for line in path.read_text().splitlines():
        h,f=line.split('  ')
        assert sha(path.parent/f)==h
def collect(d):
    p=Path('nonlinear8'if d=='A'else 'nonlinear')
    dst=dist[d];clean=Path('identical_'+d)
    prior=Path(d)
    m={}
    def add(f,name=None):
        f=Path(f);key=name or f.name
        assert key not in m
        m[key]=f.read_bytes()
    dat=j(p/'readback.json');proof=j(p/'release.proof.json')
    costs=dat['totals'];N=13 if d=='A' else 15
    assert len(proof['loaders'])==N
    cc=costs['ccx'];assert cc==proof['ccx_per_pass']==(4485 if d=='A'else 3445)
    assert sha(p/'release.zip')==sha(dst/'best.zip')==dat['zip_sha256']
    assert all(t['sha256']==q['sha256'] and t['ccx']==q['ccx'] and t['qubits']==q['qubits']<=128 and t['hmr']==q.get('hmr',q.get('measurements')) for t,q in zip(dat['loaders'],proof['loaders']))
    assert all(not x['z_pow'] and not x['word_controls'] and x['phase_coefficients_zero'] for x in proof['loaders'])
    nmut=proof['negative_rejections'] if d=='A' else j(p/'release.negative.json')['mutations_rejected']
    assert nmut>=240
    inv=j(clean/'compare.json')
    assert inv['matched']==N+1 and inv['source']==sha(dst/'source.zip') and inv['archive']==inv['rebuilt']==sha(dst/'best.zip')
    mem=j(clean/'memory-rebuild.json');assert mem['exit']==0 and mem['peak_job_commit']<=2**31
    assert (clean/'readback.json').read_bytes()==(p/'readback.json').read_bytes()
    for f in ('compare.json','memory-rebuild.json','rebuild.log','readback.json'):
        add(clean/f,'clean/'+f)
    for f in ('release.proof.json','dimensions.json','dims.log','readback.json','official.sha256','official.log','certify.sh'):add(p/f)
    v=p/'receipts'/'release'
    for f in v.iterdir():add(f,'receipts/'+f.name)
    for a,b in [('before.sha256','after.sha256'),('official-before.log','official-after.log')]:
        assert (v/a).read_bytes()==(v/b).read_bytes()
    listed={name:h for h,name in (r.split('  ')for r in (v/'before.sha256').read_text().splitlines())}
    assert listed=={Path(n).name:h for n,h in inv['members'].items()}
    assert len(listed)==N+1
    receipts=[];scores=set();sub=set()
    for salt in ('','tensor-2026-x','tensor-2026-y'):
        tag=salt or 'default';a=j(v/(tag+'.json'));u=j(v/(tag+'.run.json'))
        assert a['verified_shots']==64*(1237 if d=='A'else 1219) and a['status']=='PASS'
        assert a['resources']['angles_toffoli_per_pass']==cc and a['resources']['angles_qubits']==128
        assert a['num_ops']==dat['totals']['operations'] and a['score']<(340382000 if d=='A'else 252764000)
        assert u['salt']==salt and u['receipt_sha256']==sha(v/(tag+'.json'))
        assert u['verify_sha256']=='0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'
        assert u['cores']==[0,1] and u['threads']==2 and u['peak_rss_KiB']<2**22
        receipts.append(dict(salt=salt,score=a['score'],shots=a['verified_shots'],rss=u['peak_rss_KiB'],seed=u['derived_seed']))
        scores.add(a['score']);sub.add(a['submission_sha256'])
    assert len(scores)==len(sub)==1 and len({t['seed']for t in receipts})==3
    if d=='A':
        assert sha(p/'input.npz')==listed['submission.npz']
        for f in ('release.compile.json','split344.json','split344.log','split344.py'):add(p/f)
        for f in ('release.compile.json','release.proof.json','official.log','prior.readback.json','trial.compile.json','trial.proof.json','test3.log'):
            add(prior/f,'comparison/'+f)
        for f in ('build.py','wave.py','algebra.py','compile.py'):add(prior/f,'comparison/unsheared/'+f)
        for f in ('search.log','alt/search.log','early/search.log','scout.py'):add(Path('twist')/f,'scout/'+f)
        assert sum(t['ccx']for t in j(p/'split344.json'))==5538 and all(x['extra_seed']==0 for x in j(p/'split344.json'))
        assert all(t['base_cost']==19 and t['initial']==83 and t['high']==215 and t['terminal_cost']==6 and t['pool_misses']==126 and t['pairs']==126 for t in j(p/'release.compile.json')['loaders'])
    else:
        for f in ('release.negative.json','generation.json','release.audit.json','release.receipt.json'):add(p/f)
        assert j(clean/'fixed.audit.json')['edits_after_gauge']==0
        assert j(clean/'fixed.negative.json')['mutations_rejected']==240 and j(clean/'fixed.proof.json')['ccx_per_pass']==3495
        for f in ('fixed_words.py','fixed.log','fixed.audit.json','fixed.proof.json','fixed.receipt.json','fixed.negative.json','fixed.search.json','memory-fixed_words.json'):
            add(clean/f,'comparison/'+f)
        for f in ('sparse7.search.json','sparse11/pin.json','w0/log0.txt','w1/log0.txt','w5/log0.txt'):
            add(p/'network'/f,'network/'+f)
        for f in ('reference.receipt.json','reference.proof.json','release.receipt.json','release.proof.json','prior.readback.json','official.log','own0.search.json','own1.search.json','own5.search.json','both5.search.json','sparse11.search.json','ridge.log','block.log','probe.log','alt7.log','alt10.log'):
            add(prior/f,'comparison/'+f)
        for f in ('support38.py','narrow.py','finish.py','release.py'):add(prior/f,'comparison/unsheared/'+f)
    raw={'A':'64d8531b609450ea6e8b29f83d1ab34db7f3777827614357141fedccd7c59bec',
         'B':'aac2070bd30288ac54a3cf58b810ee65688bd2719b4e0ac326f73382622968c8'}
    with zipfile.ZipFile(dst/'source.zip')as s:
        assert hashlib.sha256(s.read(inputfile[d])).hexdigest()==raw[d]
        assert s.testzip() is None and not any(n.endswith(('.kmb','.plan','.dll','.exe','.so','spaces.json'))for n in s.namelist())
        assert all('SPDX-License-Identifier: Apache-2.0' in s.read(n)[:200].decode(errors='replace')for n in s.namelist()if n.endswith(('.inc','.cc','.py','.sh')))
        assert {'NOTICE','LICENSE','README.md'}<=set(s.namelist())
    out=dict(target=d,source=inv['source'],best=inv['archive'],submission_sha256=next(iter(sub)),input_sha256=raw[d],
          verified_score=next(iter(scores)),qubits=a['num_qubits'],angle_width=128,negative_rejections=nmut,all_salts=receipts,
          verified_shots=sum(r['shots']for r in receipts),symbolic=costs,metrics=a['metrics'],peak_commit=mem['peak_job_commit'])
    m['result.json']=blob(out)
    m['README.md']=("""# Evidence\n\nresult.json gives the final result and identifiers. receipts/ contains the complete official outputs and manifests. clean/ contains an independent source rebuild and archive comparison. The readback and dimension checks run from the corresponding source.zip. comparison/ records earlier or unsuccessful trials. Its unsheared/ scripts are the changed source files for the comparison, against the matching current compiler. Scout logs are bounded search traces and may end before all trials. Only the receipts directory and the release proof describe the delivered archive.\n""").encode()
    m['SHA256SUMS.txt']=''.join(hashlib.sha256(v).hexdigest()+'  '+n+'\n' for n,v in sorted(m.items())).encode()
    pack(dst/'evidence.zip',m)
    print(d,out['verified_score'],out['best'],out['verified_shots'],out['peak_commit'],flush=True)
    return out
def finish():
    results=[collect(d) for d in 'AB']
    fm=Path('METHOD.template').read_text()
    table=['| Target | Salt | Verified shots | Peak RSS in KiB | Score |','|---|---|---:|---:|---:|']
    digest=[]
    for r in results:
        d=r['target'];fm=fm.replace('@'+d+'SCORE@',str(r['verified_score']))
        for t in r['all_salts']:table.append(f"| {d} | {t['salt'] or 'Empty string'} | {t['shots']:,} | {t['rss']:,} | {t['score']} |")
        digest.append(f"### {d} identity\n\n- Numerical input SHA-256 {r['input_sha256']}\n- Source SHA-256 {r['source']}\n- Submission ZIP SHA-256 {r['best']}\n- Verifier submission digest {r['submission_sha256']}\n- Clean build peak job commit {r['peak_commit']:,} bytes\n- One-body error {r['metrics']['error_1']} Ha\n- Two-body error {r['metrics']['error_2']} Ha")
    fm=fm.replace('@RECEIPTS@','\n'.join(table)).replace('@HASHES@','\n\n'.join(digest))
    assert '@' not in fm
    Path('METHOD.md').write_bytes(fm.encode())
    files=[Path('METHOD.md')]
    for dst in dist.values():
        shutil.copyfile('METHOD.md',dst/'METHOD.md')
        group=[dst/f for f in ['METHOD.md','best.zip','source.zip','evidence.zip']]
        manifest(group,dst/'SHA256SUMS.txt')
        files.extend(group+[dst/'SHA256SUMS.txt'])
    manifest(files,Path('SHA256SUMS.txt'))
if __name__=='__main__':finish()
