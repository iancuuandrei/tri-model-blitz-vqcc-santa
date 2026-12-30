# SPDX-License-Identifier: Apache-2.0
"""Cross-check the Windows evidence, ZIPs, immutable WSL snapshots and serial receipts."""
import csv,hashlib,io,json,re,sys,zipfile
from decimal import Decimal
from pathlib import Path
from datetime import datetime
root=Path(__file__).resolve().parent
logs=root/'verify_logs'
release=root/'release'
source=root/'source.zip'
def h(data):return hashlib.sha256(data).hexdigest()
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def log(n):return read(logs/(n+'.json'))
def save(n,x):
    data=(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    file=logs/(n+'.json')
    if file.exists(): assert file.read_bytes()==data, ("receipt changed",n)
    else:file.write_bytes(data)
def preflight():
    a,b,c=map(log,('independent_zip_audit','build','clean_rebuild'))
    p=log('provenance')
    s=log('selection')
    tables=read(root/'src/schedules.json')
    assert s['selected']=='B' and c['input_from_archive'] and c['isolated_python']
    assert c['status']==a['status']=='PASS' and a['stdlib_only'] and c['source_zip_self_reproduced']
    assert c['release_members']==c['byte_identical_members']==18 and c['zip_byte_identical']
    assert c['temporary_directory_removed'] and len(c['members'])==18
    assert sha(source)==c['source_zip_sha256']
    assert sha(release/'best.zip')==c['reference_zip_sha256']==c['rebuilt_zip_sha256']==a['zip_sha256']==b['best_zip_sha256']
    assert sha(release/'submission.npz')==a['submission_npz_sha256']
    assert a['submission_sha256']==b['submission_sha256']==c['build']['submission_sha256']
    assert a['post_sign_sha256']==p['B']['post_sign_sha256']==b['post_sign_sha256']
    assert a['source_table_sha256']==c['input_sha256']==sha(root/'inputs/B.npz')
    assert a['max_orbital_difference']<1e-13
    assert sha(release/'LICENSE')==p['license']==sha(root/'src/LICENSE')=='cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30'
    assert sha(release/'NOTICE')==sha(root/'src/NOTICE')
    with zipfile.ZipFile(source) as z:
        assert z.testzip() is None and sorted(z.namelist())==c['source_members']
        for n in z.namelist():
            assert z.read(n)==((root if n.startswith('inputs/') else root/'src')/n).read_bytes()
    with zipfile.ZipFile(release/'best.zip') as z:
        assert z.testzip() is None and len(z.namelist())==18
        assert set(z.namelist())=={f'angle_k_{i}.kmb' for i in range(15)}|{'LICENSE','NOTICE','submission.npz'}
        assert set(z.namelist())|{'best.zip'}=={f.name for f in release.iterdir()}
        for name in z.namelist():
            assert z.read(name)==(release/name).read_bytes()
            assert h(z.read(name))==c['members'][name]['rebuild']==c['members'][name]['reference']==b['member_sha256'][name]==a['member_sha256'][name]
        with zipfile.ZipFile(io.BytesIO(z.read('submission.npz'))) as npz:
            for field in ('W','H2_I','tree_edges','H1_I','Hsym_lower'):
                with zipfile.ZipFile(root/'inputs/B.npz') as upstream:
                    assert npz.read(field+'.npy')==upstream.read(field+'.npy')
    assert a['forward']==a['reverse']==22095 and a['transitions_verified_exact']==44190
    assert a['mutations_total']==a['mutations_rejected']==315 and a['extra_tail_faults_rejected']==30
    assert a['total_ccx']==3817 and a['total_z_pow']==0 and a['max_wire_bit_id']<699050 and a['max_qubits']<=128
    assert all(a[k]==0 for k in ('selection_errors','word_errors','scratch_leaks','phase_residuals'))
    for i,row in enumerate(a['per_loader']):
        assert i==row['k'] and row['ccx']==tables['B'][i]['ccx']
        assert row['sha256']==tables['B'][i]['sha256']==sha(release/f'angle_k_{i}.kmb')
        assert len(row['details'])==row['mutations_rejected']==21 and all(m['detected'] for m in row['details'])
        assert row['forward']==row['reverse']==1473 and row['tail_faults_rejected']==2
    stages=log('native_search')+b['native_stages']+c['build']['native_stages']
    scale=log("scaling_A")
    resources=[scale['resource'],c['driver']]+[st['job'] for st in stages]
    for bld in (b,c['build']):
        resources.extend([bld['cpu'],bld['driver']])
        resources.extend(r['resources'] for r in bld['loaders'])
    search={}
    for tag in ('A','B'):
        v=s['candidates'][tag]
        assert v['input_sha256']==sha(root/'inputs'/(tag+'.npz')) and v['circuits']==tables[tag]
        assert v['prior_chemistry']==p[tag]['chemistry'] and v['post_sign_sha256']==p[tag]['post_sign_sha256']
        assert sum(u['ccx'] for u in tables[tag])==v['ccx']
        assert v['modeled_score']==v['prior_chemistry']['lambda_eff']*(6439+2*v['ccx'])*405
        good=[[] for _ in range(15)];failed=[]
        for kind in ('followers','leaders','cache'):
            for line in (logs/f'{kind}_{tag}.jsonl').read_text('utf8').splitlines():
                entry=json.loads(line);resources.append(entry['resource'])
                k=entry['k'];assert tag==entry['tag']
                for item in entry.get('rows',[entry]):
                    if 'failed' in item:failed.append([kind,k]);continue
                    proof=item['proof']
                    assert proof['nq']<=128 and proof['z_pow']==0 and proof['max_id']<699050
                    assert proof['sha256']==item['sha256'] and proof['ccx']==item['ccx']
                    good[k].append((proof['ccx'],proof['ops'],proof['sha256']))
        assert [len(r) for r in good]==v['successful_trials'] and min(map(len,good))>=2
        for k,r in enumerate(good):
            chosen=tables[tag][k]
            assert min(r)[:2]==(chosen['ccx'],chosen['ops']) and (chosen['ccx'],chosen['ops'],chosen['sha256']) in r
        search[tag]=dict(ccx=v['ccx'],modeled_score=v['modeled_score'],by_loader=[u["ccx"] for u in tables[tag]],
                         post_sign_sha256=v['post_sign_sha256'],proven_trials=sum(map(len,good)),failed_schedule_trials=failed,
                         prior_score=p[tag]['prior_modeled_score'],prior_ccx=p[tag]['raw_ccx'],loaders_searched=15)
    assert search['A']['ccx']==3835 and search['B']['ccx']==3817
    projected=scale['best']['lambda_eff']*(6439+2*search['A']['ccx'])*405
    assert not scale['accepted'] and scale['angle_words_unchanged'] and projected>search['B']['modeled_score']
    assert all(r['compute_workers']==1 and r['cuda_visible_devices']=='-1' and len(r['affinity'])<=2 for r in resources)
    assert all(r['affinity']==resources[0]['affinity'] for r in resources)
    peak=max(st['peak_rss_bytes']['tree_sampled'] for st in stages)
    observed=max([a['peak_rss_bytes']]+[r['peak_rss_bytes'] for r in resources])
    commit=max(r['job_peak_commit_bytes'] for r in resources)
    assert max(peak,observed,commit)<=450000000
    windows=dict(max_sampled_compiler_tree_rss_bytes=peak,peak_worker_rss_bytes=observed,peak_job_commit_bytes=commit,
             max_recorded_os_threads_including_system=max(r['os_threads_including_loader'] for r in resources),
             windows_affinity=resources[0]['affinity'],compute_workers_per_process=1,concurrent_search_worker_limit=2,
             recorded_pids=sorted(set(r['pid'] for r in resources)|{st['pid'] for st in stages}|{a['pid']}))
    return dict(status='PASS',search=search,scaled_A_modeled_score=projected,windows=windows,source_sha256=sha(source),
                release_sha256=a['zip_sha256'],source_files=len(c['source_members']),release_files=c['release_members'])
def certify(pre):
    p=log('provenance');a=log('independent_zip_audit')
    for prefix in ('','verifier_'):
        assert (logs/(prefix+'before.sha256')).read_bytes()==(logs/(prefix+'after.sha256')).read_bytes()
    verifier=p['Google']['verify.py']
    assert verifier=='0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'
    assert (logs/'verifier_after.sha256').read_text().split()[0]==verifier
    snap=(logs/'before.sha256').read_text().splitlines()
    assert len(snap)==28
    expected={**p['Google'],**a['member_sha256'],'best.zip':pre['release_sha256']}
    assert len(expected)==len(snap)
    for line in snap:
        digest,name=line.split('  ',1)
        assert expected.pop(name.split('/dfthcsos/')[-1])==digest
        if not name.startswith('/'):assert sha(release/name)==digest
    assert not expected
    settings=(logs/'affinity.txt').read_text()
    assert re.search(r'Cpus_allowed_list:\s*0-1\b',settings)
    for flag in ('wrapper_threads=2','virtual_memory_kib=3145728','CUDA_VISIBLE_DEVICES=-1',
                 'OPENBLAS_NUM_THREADS=1','NUMEXPR_NUM_THREADS=1','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1'):
        assert flag in settings.splitlines()
    with (logs/'serial.tsv').open() as f:series=list(csv.DictReader(f,delimiter='\t'))
    assert [(s['tag'],s['salt']) for s in series]==[('default',''),('allgreen89-A','allgreen89-A'),('allgreen89-B','allgreen89-B')]
    result=log('verify_default');ref=Decimal(str(p['reference_score']))
    prev=''
    for row in series:
        tag,salt=row['tag'],row['salt']
        assert prev<=row['started_utc']<row['finished_utc'] and int(row['exit_code'])==0
        prev=row['finished_utc']
        out=logs/f'verify_{tag}.json';timing=logs/f'verify_{tag}.time.txt'
        t=timing.read_text()
        assert 'taskset -c 0,1 ' in t and (' --salt '+salt+'"') in t and 'Exit status: 0' in t
        rss=int(re.search(r'Maximum resident set size \(kbytes\): (\d+)',t)[1])
        wall=re.search(r'Elapsed \(wall clock\) time .*?\): ([0-9:.]+)',t)[1]
        seconds=Decimal(0)
        for part in wall.split(':'):seconds=seconds*60+Decimal(part)
        assert rss==int(row['rss_kib'])<=3145728 and seconds>0
        d=read(out)
        assert d==result and d['status']=='PASS' and d['verified_shots']==94272
        assert d['submission_sha256']==a['submission_sha256'] and d['num_ops']==a['total_gates']
        assert (d['num_qubits'],d['toffoli_count'],d['brot'],d['batch_size'],d['num_circuits'])==(405,14073,7,5,15)
        r=d['resources']
        assert r['angles_within_cap'] and r['angles_qubits']==a['max_qubits']
        assert r['angles_toffoli_per_pass']==a['total_ccx'] and r['heuristic_toffoli']==6439
        met=d['metrics']
        assert max(met['error_1'],met['error_2'])<=.01995 and met['Lambda']>49
        assert met['E_gap']>3.914898 and met['gap_in_domain'] and met['lambda_eff']==d['lambda_eff']
        assert d['score']==met['lambda_eff']*14073*405
        row.update(json_sha256=sha(out),timing_sha256=sha(timing),score=d['score'],verified_shots=d['verified_shots'],
                   status=d['status'],rss_kib=rss,wall_time=wall,wall_seconds=str(seconds),exit_code=0,
                   initial_seed_hex=h((d['submission_sha256']+salt).encode()) if salt else d['submission_sha256'])
    assert len(set(r['initial_seed_hex'] for r in series))==3 and len(set(r['json_sha256'] for r in series))==1
    score=Decimal(str(result['score']));goal=Decimal('267500000')
    assert score<=goal and score<ref
    return dict(status='PASS',official_passes=3,serial=True,verified_shots_total=sum(t['verified_shots'] for t in series),
       score=result['score'],reference_86=float(ref),delta_vs_86_exact_decimal=str(score-ref),saved_vs_86=str(ref-score),
       target=str(goal),below_target=str(goal-score),target_met=score<=goal,ccx_per_pass=a['total_ccx'],selected_candidate='B',
       rounds=series,peak_wsl_rss_kib=max(t['rss_kib'] for t in series),wsl_virtual_limit_kib=3145728,wsl_cpus=[0,1],
       windows=pre['windows'],candidates=pre['search'],sha256=dict(source=sha(source),best=a['zip_sha256'],verifier=verifier,
       submission=a['submission_sha256'],submission_npz=a['submission_npz_sha256'],table=a['source_table_sha256'],
       post_sign_words=a['post_sign_sha256'],license=p['license'],before=sha(logs/'before.sha256'),after=sha(logs/'after.sha256')),
       unchanged_snapshot_entries=len(snap),verifier_and_release_unchanged=True,official_resources=result['resources'],
       official_metrics=result['metrics'],release_members_identical=18,zip_byte_identical=True,
       symbolic_transitions=a['transitions_verified_exact'],scratch_leaks=0,phase_residuals=0,selection_errors=0,word_errors=0,
       raw_audit_mutations_rejected=a['mutations_rejected'],additional_tail_faults_rejected=a['extra_tail_faults_rejected'],
       max_wire_bit_id=a['max_wire_bit_id'],total_z_pow=a['total_z_pow'],gpu_used=False,uploads=0)
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run with assertions enabled')
    pre=preflight();save('preflight',pre)
    print('Release, rebuild and all searches checked.',pre['windows'])
    if '--preflight' not in sys.argv:
        summary=certify(pre);save('summary',summary)
        print(summary['status'],summary['verified_shots_total'],summary['score'],summary['saved_vs_86'])

