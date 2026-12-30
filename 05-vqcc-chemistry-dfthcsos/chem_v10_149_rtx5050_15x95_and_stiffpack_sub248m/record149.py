# SPDX-License-Identifier: Apache-2.0
"""Consolidate independent evidence, accept only complete verifier receipts."""
import os,hashlib,sys,json,math,zipfile,subprocess,re,datetime
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
assert Path.cwd()==root
R=Path('receipts')
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def save(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def compare():
    parent=next(root.parent.glob('chem_v10_148_*'))
    ref=read(parent/'verify_logs/summary.json')
    baseline=255449772.34824422
    target=243730000
    orig=parent/'release/best.zip'
    assert sha(orig)==ref['best_zip_sha256']=='a8f13645d39f68d8d6ed7f0a90e0c00762c923272acabcabf00d90827cef0166'
    cli=read('compiled/H1fit/cli/compile_manifest.json')
    assert sha('v10_mega_compile_v143.py')==sha(next(root.parent.glob('chem_v10_143_*'))/'v10_mega_compile_v143.py')
    assert cli['family_verify']['verified'] and len(cli['records'])==15
    meta=read(R/'best.json')
    name=meta['name']
    assert sha('best.zip')==meta['sha256']
    with zipfile.ZipFile(orig) as z,zipfile.ZipFile('best.zip') as out:
        assert out.testzip() is None and len(out.namelist())==19
        diff=[f for f in out.namelist() if out.read(f)!=z.read(f)]
        assert set(diff)=={'submission.npz','NOTICE'}
    with np.load(Path('compiled',name,'submission.npz')) as x,np.load('exports/anchor.npz') as y:
        changed=[f for f in x if not np.array_equal(x[f],y[f])]
        assert set(changed)=={'W','H2_I'}
        assert hashlib.sha256(x['angle_words'].tobytes()).hexdigest()==cli['words_sha256']
    accepted=[]
    for f in sorted(R.glob('*.official.json')):
        o=read(f);tag=o['name'];c=read(R/(tag+'.compiled.json'));n=read(R/(tag+'.native.json'));a=read(R/(tag+'.raw.json'))
        assert a['chemistry_pass'] and a['sha256']==c['raw_sha']==sha(Path('compiled',tag,'submission.npz'))
        b=c['family']
        assert o['status']=='PASS' and o['verified_shots']==94272 and o['metrics']==a['metrics']
        assert o['submission_sha256']==n['submission_sha256']==b['submission_or_family_sha256']
        assert n['native_faults_rejected']==len(n['faults'])==30
        assert b['verified'] and b['max_qubits']<=128 and b['n_loaders']==len(c['loaders'])==15
        for line in [b]+[r['verify'] for r in c['loaders']]:
            assert line['verified'] and line['shots_per_addr_per_dir']==64
            assert not any(line[k] for k in ['word_errors','phase_errors','scratch_errors','selection_errors','z_pow'])
        for line in c['loaders']:
            key='angle_k_'+str(line['k'])+'.kmb'
            assert line['verify']['sha256']==n['loader_sha256'][key]==meta['members'][key]
        mutations=[v['verify']['mutations_rejected'] for v in c['loaders']]
        assert min(mutations)>=11
        accepted.append(dict(status='VERIFIED',name=tag,score=o['score'],e1_mHa=1000*o['metrics']['error_1'],e2_mHa=1000*o['metrics']['error_2'],lambda_eff=o['lambda_eff'],qubits=o['num_qubits'],toffolis=o['toffoli_count'],fixed=o['resources']['heuristic_toffoli'],ccx_pass=o['resources']['angles_toffoli_per_pass'],width=b['max_qubits'],faults=30,mutations=mutations,shots=o['verified_shots'],family_hash=o['submission_sha256'],table=a['sha256'],receipts=[str(R/(tag+'.'+s+'.json')) for s in ('raw','compiled','native','official')]))
    win=min(accepted,key=lambda v:v['score'])
    assert win['name']==name and win['score']==meta['score']<baseline
    archive=R/('archive_'+name+'.json')
    if archive.exists():assert read(archive)['sha256']==meta['sha256']
    return dict(certified_baseline=dict(status='CERTIFIED',source='Prior #148 three-salt evidence, supplied archive hash checked locally',score=baseline,sha256=sha(orig)),public_target=dict(status='PROJECTED',score=target,source='Supplied target, no leaderboard retrieval'),winner=win,official=accepted,release=meta,archive_replay=str(archive) if archive.exists() else None,improvement=baseline-win['score'],gap_to_public=win['score']-target,gap_to_250M=win['score']-250000000,changed_members=diff,changed_arrays=changed,compiler=dict(status='VERIFIED',source='v10_mega_compile_v143.py',sha256=sha('v10_mega_compile_v143.py'),words=cli['words_sha256'],cli_cost=cli['total_expected_one_way'],cli_seconds=cli['elapsed_s'],retained_cost=win['ccx_pass'],per_loader_cost=[v['expected_one_way'] for v in read(R/(name+'.compiled.json'))['family']['records']]))
def replay():
    raw=[]
    pins=read('official_pins.json')
    for f,h in pins.items():assert sha(root.parent.parent/'data/official/verifiers/dfthcsos'/f)==h
    for p in sorted(R.glob('*.raw.json')):
        rec=read(p)
        assert rec['sha256']==sha(rec['path']),p
        assert rec['input_sha256']['FCIDUMP']==pins['FeMoCo76o113e.fcidump']
        assert rec['reference_reparsed'] and rec['checker'].endswith('evaluate_dfthc_angle_words')
        v=rec['metrics']
        ok=bool(v['gap_in_domain'] and v['E_gap']>3.914898 and v['Lambda']>49 and max(v['error_1'],v['error_2'])<=.02)
        assert ok==rec['chemistry_pass']
        raw.append(dict(status='VERIFIED',name=rec['name'],path=rec['path'],receipt=p.as_posix(),shape=rec['shape'],sha256=rec['sha256'],e1_mHa=v['error_1']*1000,e2_mHa=v['error_2']*1000,chemistry_pass=ok,**v))
    byname={v['name']:v for v in raw}
    trees={}
    for s in ['35','37']:
        a=byname['source'+s];b=byname['comm'+s]
        x=read(R/('11_127_'+s+'.trees.json'))
        assert x['exact_vector_delta']==0 and all(a[k]==b[k] for k in ('error_1','error_2','E_gap','Lambda','lambda_eff','gap_in_domain'))
        trees[s]=dict(status='VERIFIED',commuting_max_delta_mHa=0.,full_continuous_delta=x['full_continuous_delta'],weight_sorted=all(a>=b for a,b in zip(x['ordered_mass'],x['ordered_mass'][1:])))
    cont=[read(p) for p in sorted(R.glob('continuous_*.json')) if sha(read(p)['file'])==read(p)['sha256']]
    return dict(official_pins=pins,raw=raw,continuous=cont,trees=trees)
def runtime():
    logs=[json.loads(line) for line in Path('forge/runs/events.jsonl').read_text().splitlines() if line]
    gpu=[l for l in logs if l['kind']=='device']
    release=[l for l in logs if l['kind']=='release']
    samples=[(r.split(',')[0],int(r.split(',')[1])) for r in Path('logs/device.csv').read_text().splitlines() if r]
    ram=[v['rss_peak'] for v in logs]
    for f in Path('logs').glob('*.txt'):
        ram.extend(int(t) for t in re.findall(r'peak (\d{7,10})',f.read_text(errors='replace')))
    for p in R.glob('*.json'):
        if p.stat().st_size>10000000:continue
        d=read(p)
        if isinstance(d,dict):
            for k in ('peak','peak_rss','peak_rss_bytes','peak_host_bytes'):
                if type(d.get(k))==int:ram.append(d[k])
    peak=max(ram)
    assert peak<=1200000000
    reserved=max(l.get('max_reserved',0) for l in logs)
    assert reserved<=int(2.5*2**30)
    masked=read('device_final.json') if Path('device_final.json').exists() else None
    return dict(status='VERIFIED',peak_worker_RSS_bytes=peak,torch_max_reserved_bytes=reserved,torch_max_allocated_bytes=max(l.get('max_allocated',0) for l in logs),device_peak_including_unrelated_MiB=max(v for _,v in samples),device_samples=len(samples),device_final=masked,gpu_logins=gpu,releases=release,tf32=False,allocator_limit_bytes=1550<<20,lm_active_seconds=max([l['elapsed'] for l in logs if l['kind']=='snapshot'] or [0]),lock_stages=[l for l in logs if l['kind']=='lock'],host=[l for l in logs if l['kind']=='hostlock' or l['kind']=='hostfit'])
if __name__=='__main__':
    data={**compare(),**replay(),'runtime':runtime()}
    save('results.json',data)
    print(data['winner']['name'],data['winner']['score'],data['improvement'],data['gap_to_public'],len(data['raw']),data['runtime']['peak_worker_RSS_bytes'])


