# SPDX-License-Identifier: Apache-2.0
"""Assemble the #146 receipts. Requires the complete campaign and final idle sample."""
from working_set import limit_rss,peak_rss
limit_rss(160)
import json,sys,hashlib,math,csv
from pathlib import Path
assert Path.cwd()==Path(__file__).parent.resolve()
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get_raw(name):
 r=read('receipts/'+name+'.raw.json')
 assert r['sha256']==sha(r['path']) and r['rss_peak']<=240000000
 return r
def log(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def compact(r):
 m=r['metrics']
 return dict(path=r['path'],sha256=r['sha256'],e1_mHa=r['e1_mHa'],e2_mHa=r['e2_mHa'],**{k:m[k] for k in ('Lambda','E_gap','lambda_eff','gap_in_domain')},raw_pass=r['chemistry_pass'] if r['kind']=='7-bit' else None)
def rawfile(p):return p.name.removesuffix('.raw.json')
def main():
 costs=read('receipts/cost146.json')
 baseline=read('receipts/baseline144.json')
 assert baseline['status']=='PASS'
 events=log('runs/events.jsonl')
 warm=get_raw('corrected')
 trials={}
 for name,res in costs['shapes'].items():
    shape=list(map(int,name.split('_')))
    ctr=read(f'receipts/{name}.continuous.json')
    c=get_raw(name)
    assert c['sha256']==ctr['sha256'] and abs(ctr['e_c_mHa']-c['e2_mHa'])<1e-8
    assert all(c['resources'][k]==res[k] for k in ['Q','T_nl'])
    snaps=[e for e in events if e['kind']=='snapshot' and e['shape']==shape]
    settings=next(x for x in events if x['kind']=='continuous_begin' and x['name']==name)
    entry=trials[name]=dict(shape=shape,mode=settings['mode'],budget_s=settings['budget_s'],resources=res,continuous=compact(c),e_c_mHa=c['e2_mHa'],training_e_c_mHa=ctr['e_c_mHa'],snapshot_progression=snaps,locked=False,base=None,raw_trials={},official_score=None,CCX_per_pass=None)
    if not Path('receipts/'+name+'_base.raw.json').is_file():
        assert settings['mode']=='cold' and c['e2_mHa']>15
        entry['reason']='Continuous error exceeds the 15 mHa cold-start gate'
        continue
    e=get_raw(name+'_base')
    locks=[x for x in events if x['kind']=='lock' and x['tag']==name]
    assert locks[-1]['locked']==shape[0]*shape[1]*75 and locks[-1]['j']==320
    fit=read('receipts/'+name+'.fit.json')
    history={k:compact(get_raw(name+'_'+k)) for k in fit['history']}
    for k,row in history.items():
        assert max(abs(row[m]-fit['history'][k][m]) for m in ['e1_mHa','e2_mHa','lambda_eff','Lambda','E_gap'])<1e-7
    entry.update(locked=True,stages=320,initial_steps=200 if name=='9_127_48' else 240,tree=read('runs/'+name+'.tree.json')['best'],lock_state_sha256=sha('runs/'+name+'.npz'),lock_final=locks[-1],lock_progression=[dict(stage=x['j'],locked=x['locked'],e2_mHa=x['e2']) for x in locks],selected=fit['selected'],base=compact(e),raw_trials=history)
    assert history[fit['selected']]['sha256']==e['sha256']
    entry['best_coupled']=min((k for k in history if k.startswith('fit')),key=lambda k:max(history[k]['e1_mHa'],history[k]['e2_mHa']))
    entry['reason']='Raw replay failed the 20 mHa chemistry gate' if not e['chemistry_pass'] else 'Raw chemistry passed'
    entry['excess_mHa']=max(e['e1_mHa'],e['e2_mHa'])-20
    eff=e['metrics']['lambda_eff']
    entry['projection']=dict(tag='PROJECTED',meaning='Whole CCX/pass ceiling at this effective lambda if chemistry were to pass, not an achieved score',limits={str(target):math.ceil((target/(eff*res['Q'])-res['T_nl'])/2)-1 for target in (255829990.81,baseline['score'],243730000)})
 ranks=[(v['excess_mHa'],s) for s,v in trials.items() if v['locked']]
 best=trials[min(ranks)[1]]
 assert not any(t['raw_pass'] for e in trials.values() for t in e['raw_trials'].values())
 assert not Path('best.zip').exists()
 table=list(csv.reader(Path('logs/hardware.csv').read_text().splitlines()))
 starts=[x for x in table if x[2]=='before']
 assert all(int(x[3])==0 and int(x[4])>=5200 for x in starts)
 assert len(starts)==sum(e['kind']=='release' for e in events)
 device=dict(gpu_workers=len(starts),admission_free_MiB=[int(x[4]) for x in starts],samples=len(table),peak_sampled_used_MiB=max(int(x[3]) for x in table),minimum_sampled_free_MiB=min(int(x[4]) for x in table),cuda_allocator_cap_MiB=1540,peak_cuda_reserved_bytes=max(e.get('max_reserved',0) for e in events),peak_worker_rss_bytes=max(int(x[5]) for x in table),peak_replay_rss_bytes=max(read(x)['rss_peak'] for x in Path('receipts').glob('*.raw.json')),idle_receipt='logs/final-nvidia-smi.txt')
 assert device['peak_sampled_used_MiB']<=2200 and device['minimum_sampled_free_MiB']>=2400 and device['peak_worker_rss_bytes']<=1100000000
 assert device['peak_cuda_reserved_bytes']<=1540<<20
 assert '0MiB /' in Path(device['idle_receipt']).read_text()
 device['final_used_MiB']=0
 device['final_receipt_sha256']=sha(device['idle_receipt'])
 smoke=[]
 for a in [1219,1075,1020]:
    f=Path('comp')/('smoke10' if a==1020 else 'smoke')/str(a)/'loader_1.json'
    row=read(f)
    z=row['verify']
    assert z['verified'] and z['qubits']<=128 and z['mutations_rejected']>0 and not any(z[k] for k in ('word_errors','scratch_errors','selection_errors','phase_errors','z_pow'))
    assert row['peak_rss']<=240000000
    smoke.append(dict(test_only=True,addresses=a,selection_bits=(a-1).bit_length(),receipt=f.as_posix(),receipt_sha256=sha(f),qubits=z['qubits'],mutations_rejected=z['mutations_rejected'],peak_rss=row['peak_rss']))
 result=dict(experiment=146,system='FeMoCo76o113e',license='Apache-2.0',raw_evidence_tag='VERIFIED',evidence_scope='FCIDUMP numerical replay only',outcome='NO PASS',official_score=None,CCX_per_pass=None,submission=None,certification=None,upload=False,reference_hashes=warm['inputs'],official_verifier_sha256=costs['verifier'],warm_input=compact(warm),reference_points=dict(supplied_134=dict(tag='CERTIFIED',source='brief',score=259119820.10),supplied_144=dict(tag='VERIFIED',source='brief',score=255829990.81),local_144=dict(tag='VERIFIED',source='receipts/baseline144.json',score=baseline['score'],sha256=sha('receipts/baseline144.json')),supplied_public_target=243730000),trials=trials,hardware=device,synthetic_loader_smoke_only=smoke)
 Path('results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 lines=['# FeMoCo76o113e · Experiment 146','',f"**No passing submission.** The closest seven-bit table was {'/'.join(map(str,best['shape']))}. Its larger error exceeded 20 mHa by {best['excess_mHa']:.9f} mHa. No base qualified for the follower portfolio, full 15-loader verification, or a ZIP.",'', '## VERIFIED numerical replay','', 'The unmodified official vector and angle evaluators used the raw FCIDUMP and fixed shifts. The results below measure chemistry only. There is no official score, verified submission CCX/pass, or CERTIFIED result for this run.','', '| R/B/C | Continuous e_c (mHa) | Lock e₂ (mHa) | Selected e₁ (mHa) | Selected e₂ (mHa) | E_gap (Ha) | Lambda | λ_eff | Outcome |','|---|---:|---:|---:|---:|---:|---:|---:|---|']
 for s,e in trials.items():
    b=e['base']
    left=f"| {s.replace('_','/')} | {e['e_c_mHa']:.12f} |"
    lines.append(left+(f" {e['lock_final']['e2']:.9f} | {b['e1_mHa']:.12f} | {b['e2_mHa']:.12f} | {b['E_gap']:.12f} | {b['Lambda']:.12f} | {b['lambda_eff']:.12f} | e₂ above 20 |" if b else " — | — | — | — | — | — | e_c above 15 |"))
 lines+=['',f"The input replay measured {warm['e2_mHa']:.12f} mHa. The 48-copy LM polish ran for 200 seconds. Covariance trimming from the polished checkpoint and a 525-second LM polish produced the 45-copy seed. Both used the selected Givens chart, 320 sinusoidal locking stages, grid sweeps, a one-body solve and four coupled refits. The cold starts each used a 1,020-second DirectContinuation and LM budget.",'', '### Coupled refits','']
 for s,e in trials.items():
    if not e['locked']:continue
    k=e['best_coupled']; z=e['raw_trials'][k]
    lines.append(f"- {s.replace('_','/')} selected {e['selected']}. The best coupled refit was {k} with e₁ {z['e1_mHa']:.12f} mHa, e₂ {z['e2_mHa']:.12f} mHa and λ_eff {z['lambda_eff']:.12f}.")
 lines+=['','## Resource checks','',f"The supplied #144 target was 255,829,990.81. The later local #144 Windows receipt records {baseline['score']:,.2f}. The supplied public target was 243,730,000. The PROJECTED ceilings in [results.json](results.json) assume passing chemistry and a maximum loader width of 128. They are conditional limits only.",'', 'Synthetic single-loader checks passed on 1,219, 1,075 and 1,020 addresses. The 1,020-address circuit used 10 selection bits. These checks used synthetic data and furnish no submission score.', '', f"Across {device['samples']} GPU samples the highest usage was {device['peak_sampled_used_MiB']:,} MiB and the lowest free memory was {device['minimum_sampled_free_MiB']:,} MiB. Peak worker RSS was {device['peak_worker_rss_bytes']:,} bytes. Raw replay peaked at {device['peak_replay_rss_bytes']:,} bytes. [Final GPU receipt](logs/final-nvidia-smi.txt) shows 0 MiB. No WSL or upload was used.",'', '## SHA-256','', '| File | SHA-256 |','|---|---|']
 for p in ['inputs/corrected.npz']+[t['continuous']['path'] for t in trials.values()]+[t['base']['path'] for t in trials.values() if t['base']]+['results.json',device['idle_receipt']]:
    lines.append(f'| [{p}]({p}) | {sha(p)} |')
 lines+=['',f"FCIDUMP SHA-256 is {warm['inputs']['FCIDUMP']}. See [results.json](results.json) for all trial hashes, full-precision values and checkpoints. [SHA256SUMS.txt](SHA256SUMS.txt) covers retained source, measurements and outputs."]
 Path('RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
 files=sorted(p for p in Path('.').rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt' and not set(p.parts).intersection({'_tmp','fci_cache','__pycache__'}))
 Path('SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.as_posix()}\n' for p in files))
 print(len(files),'hashes',device,peak_rss())
if __name__=='__main__':main()
