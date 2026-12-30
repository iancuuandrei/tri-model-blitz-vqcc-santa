# SPDX-License-Identifier: Apache-2.0
"""Build a self-contained results ledger from measurements in the current workspace."""
import json,hashlib,subprocess,datetime,os
from pathlib import Path
import numpy as np,grids
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def lines(p):return [json.loads(k) for k in Path(p).read_text().splitlines() if k.strip()]
def write(p,x):
    file=Path(p)
    tmp=file.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf8')
    tmp.replace(file)
def device():
    def query(k,v):return subprocess.check_output(['nvidia-smi','--query-'+k+'='+v,'--format=csv,noheader,nounits','-i','0']).decode().strip()
    return dict(observed=datetime.datetime.now().astimezone().isoformat(),whole_device_mib=int(query('gpu','memory.used')),compute_pids=query('compute-apps','pid').splitlines())
def collect():
    P=Path
    events=lines('runs/events.jsonl')
    samples=lines('logs/gpu.jsonl')
    probe={p.stem:read(p) for p in sorted(P('probe').glob('*.json'))}
    for name,q in probe.items():
        v=q['verified']
        assert v['verified'] and v['sha256']==digest('probe/'+name+'.kmb')
        assert v['shots_per_addr_per_dir']==64 and v['mutations_rejected']>=11 and v['qubits']<=128
        assert not any(v[k] for k in ('selection_errors','phase_errors','scratch_errors','word_errors','z_pow'))
    receipts={p.stem:read(p) for p in sorted(P('receipts').glob('*.json')) if not p.stem.startswith('diagnostic')}
    for k,item in receipts.items():
        assert item['sha256']==digest(item['file'])
    angles={k[6:]:v for k,v in receipts.items() if k.startswith('angle_')}
    continuous={k[11:]:v for k,v in receipts.items() if k.startswith('continuous_')}
    for tag in angles:
        if not tag.startswith('H1'):
            with np.load('checks/'+tag+'.npz') as z:grids.check(z['angle_words'],tag.removeprefix('cpu_').removeprefix('hybrid_'))
    cpu_logs=[e['rss_peak'] for e in events]
    cpu_logs+=[v['peak_rss'] for v in receipts.values()]
    cpu_logs+=[q['summary']['rss'] for q in probe.values()]
    if P('bank/search_cpu.jsonl').exists():cpu_logs.extend(t['peak_rss'] for t in lines('bank/search_cpu.jsonl'))
    diagnostic={k:read('receipts/diagnostic_P7.'+k+'.json') for k in ('compiled','native','windows')}
    family=diagnostic['compiled']['family']
    native=diagnostic['native']
    assert native['native_faults_rejected']==30 and native['clean_shots_per_address']==64
    assert native['clean_ccx_both']==2*family['expected_one_way_pass']
    assert family['submission_or_family_sha256']==native['submission_sha256']
    assert digest('compiled/diagnostic_P7/submission.npz')==angles['P7_m16_35']['sha256']
    for name,pin in native['loader_sha256'].items():assert digest(Path('compiled/diagnostic_P7')/name)==pin
    cpu_logs.extend([native['resources'],diagnostic['windows']['peak_rss']])
    dense={k:read('receipts/diagnostic_dense15.'+k+'.json') for k in ('compiled','native','windows')}
    family=dense['compiled']['family']
    native=dense['native']
    win=dense['windows']
    assert native['native_faults_rejected']==30 and native['clean_shots_per_address']==64
    assert native['clean_word_errors']==0 and native['clean_ccx_both']==2*family['expected_one_way_pass']
    assert family['submission_or_family_sha256']==native['submission_sha256']==win['submission_sha256']
    assert digest('compiled/diagnostic_dense15/submission.npz')==angles['dense15']['sha256']
    for name,pin in native['loader_sha256'].items():assert digest(Path('compiled/diagnostic_dense15')/name)==pin
    assert win['status']=='PASS' and win['score']>=255352138.89
    assert abs(win['lambda_eff']-angles['dense15']['metrics']['lambda_eff'])<1e-8
    cpu_logs.extend([native['resources'],win['peak_rss']])
    dev=device()
    ids={v['pid'] for v in events if v['kind']=='device'}
    resource=dict(status='VERIFIED',peak_host_worker_bytes=max(cpu_logs),torch_peak_reserved=max(e.get('max_reserved',0) for e in events),
        torch_peak_allocated=max(e.get('max_allocated',0) for e in events),sampled_whole_device_peak_mib=max(r['used'] for r in samples),sampled_exclusive_peak_mib=max(r['used'] for r in samples if not r['foreign']),
        worker_pids=sorted(ids),device_after=dev,worker_gone=not any(int(i) in ids for i in dev['compute_pids']),
        final_zero=dev['whole_device_mib']==0,foreign_during_worker=[r for r in samples if r['foreign']],contention_log='logs/availability.log')
    assert resource['peak_host_worker_bytes']<=1200000000 and resource['torch_peak_reserved']<=2560<<20
    base=next(P.cwd().parent.glob('chem_v10_149_*'))/'receipts/scale149.official.json'
    baseline=read(base)
    assert baseline['status']=='PASS'
    locks={e['tag']:e for e in events if e['kind']=='locked'}
    runs=[e for e in events if e['kind']=='input']
    a=dict(status='VERIFIED',scope='FeMoCo76o113e dfthcsos only',pins=read('official.json'),
         baselines=[dict(status='CERTIFIED',source='supplied #148',score=255449772.35),dict(status='VERIFIED',source='#149 existing Windows receipt',sha256=digest(base),score=baseline['score'])],
         targets=dict(status='PROJECTED',scores=[250000000,243730000],provenance='supplied goals'),
         continuous=continuous,angle_replays=angles,pass_names=[k for k,v in angles.items() if v['chemistry_pass']],
         resources=resource,deep_snapshots=[e for e in events if e['kind']=='snapshot'],inputs=runs,completed_gpu=locks,
         cpu_controls={p.stem:read(p) for p in sorted(P('checks').glob('control_*.json'))},
         grid_tests=read('checks/grid_exhaustive.json'),kickmix_pairs=probe,
         diagnostic_P7=diagnostic,projections=read('projections.json'),new_certification=None,best_zip=None,windows_score=None)
    a['diagnostic_dense15']=dense
    a['windows_score']=win['score']
    a['score_gap_vs_149']=win['score']-baseline['score']
    a['release_observation_mib']=int(P('logs/post_gpu.csv').read_text().splitlines()[-1].split(',')[-1].split()[0])
    assert a['release_observation_mib']==0 and resource['worker_gone']
    a['lock_state']={}
    for tag in grids.arms:
        p=Path('work')/(tag+'.npz')
        if not p.exists():continue
        with np.load(p) as z:
            a['lock_state'][tag]=dict(stage=int(z['stage']),total=len(z['counts']),locked=int((~z['active']).sum()),steps=int(z['it']),lm=int(z['lm']),alternate=int(z['alt']),sha256=digest(p))
    a['pending_gpu']=[tag for tag in ('P7_m16_35','P9_mix_35','P11_sota_35','P9_mix_37','P7_m16_12','shared7_37','dense15') if tag not in locks]
    a['unreplayed_tables']=[p.name for p in P('checks').glob('*.npz') if p.stem not in angles]
    a['progress_logs']=['runs/events.jsonl','logs/gpu.jsonl','logs/availability.log']
    a['hybrid_control']=dict(status='VERIFIED',source_hash=digest('work/dense15_stage103.npz'),gpu_stages=103,locked_before_continuation=213,cpu_stages=44,fully_locked='checks/hybrid_dense15.npz')
    a['device_policy']=dict(tf32=False,normal_product='FP32',anchors_and_trust_tests='FP64',allocated_limit_bytes=1520<<20,host_limit_bytes=1200000000,exclusive_resume=True)
    assert not a['pending_gpu'] and not a['unreplayed_tables']
    write('results.json',a)
    return a
if __name__=='__main__':
    a=collect()
    print(a['resources'])
    print('passed',a['pass_names'])



