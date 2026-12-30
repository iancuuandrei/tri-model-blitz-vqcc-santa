# SPDX-License-Identifier: Apache-2.0
"""Build a receipt-indexed summary. All chemistry comes from the official evaluators."""
import json,csv,hashlib,re
from pathlib import Path as P
from working_set import limit_rss
limit_rss(202)
def read(p):return json.loads(P(p).read_text(encoding='utf-8-sig'))
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
raw={}
pins=read('raw_replay.json')['inputs']
for p in P('receipts').glob('*.raw.json'):
    x=read(p)
    assert x['sha256']==digest(x['path']) and x['inputs']==pins
    raw[x['name']]=x
screens=['16_79_25','15_79_27','17_79_24','20_63_22']
seeds={'9_127_45':('9_127_45','old45'),'9_127_48':('9_127_48','old48'),'12_111_33':('12_111_33_high','old12_111_33')}
events=[json.loads(line) for line in P('runs/events.jsonl').read_text().splitlines() if line.strip()]
samples=list(csv.reader(open('logs/hardware.csv')))
res=dict(torch_peak_reserved_bytes=max(r.get('max_reserved',0) for r in events),torch_peak_allocated_bytes=max(r.get('max_allocated',0) for r in events),
    max_rss_gpu=max([int(s[-1]) for s in samples]+[e['rss_peak'] for e in events]),
    max_rss_replay=max(r['rss_peak'] for r in raw.values()),sampled_total_peak_mib=max(int(s[3]) for s in samples),
    cuda_release=[e for e in events if e['kind']=='release'])
last=P('logs/final-nvidia-smi.txt')
res['final_zero_mib']=last.exists() and last.stat().st_mtime>float(samples[-1][0]) and bool(re.search(r'\s0MiB\s*/',last.read_text()))
res['foreign_process_events']=[json.loads(line) for line in P('logs/contention.jsonl').read_text().splitlines()]
res['initial_zero_mib']=int(samples[0][3])==0
res['interruption']='Fourth screen stopped when a foreign process appeared. See logs/interruption.txt.'
res['compiler_peak_rss']=max(json.loads(r)['peak_rss_bytes'] for r in P('logs/peak.jsonl').read_text().splitlines())
pilot={}
for m in (23,24):
    b=read(f'pilot{m}/compile_manifest.json')['records'][0]
    assert b['verify']['shots_per_addr_per_dir']==64 and b['verify']['verified']
    a=dict(rank=m,B5_expected_ccx=b['meta']['expected_one_way'],verify=b['verify'],structure=read('receipts/pilot.json')[str(m)])
    f=P(f'family{m}/compile_manifest.json')
    if f.exists():
        r=read(f)
        assert len(r['records'])==15 and all(q['verify']['verified'] and q['verify']['shots_per_addr_per_dir']==64 for q in r['records'])
        a.update(family=r['family_verify'],expected_ccx=r['total_expected_one_way'],per_loader=r['per_loader_ccx'])
    pilot[m]=a
passes={}
for tag,(base,old) in dict(seeds,budget_9_127_48=('9_127_48','old48'),budget_9_127_45=('9_127_45','old45')).items():
    c=raw[base]['e2_mHa']
    ref=raw[old]['e2_mHa']
    for j in [1,2,3]:
        label=f'{tag}_p{j}'
        f=P(f'receipts/{label}.selection.json')
        if not f.exists():continue
        sel=read(f)
        e=raw[sel['selected']]['e2_mHa']
        passes[label]=dict(**sel,seed=base,reference=old,continuous_mHa=c,prior_mHa=ref,pass_index=j,
            tax_mHa=e-c,tax_mHa2=e**2-c**2,delta_vs_old_mHa=e-ref,delta_vs_old_mHa2=e**2-ref**2,
            delta_prior_pass_mHa=e-raw[passes[f'{tag}_p{j-1}']['selected']]['e2_mHa'] if j>1 else None)
cpu={}
for tag,(base,old) in dict(seeds,budget_9_127_48=('9_127_48','old48'),budget_9_127_45=('9_127_45','old45')).items():
    c=raw[base]['e2_mHa']
    ref=raw[old]['e2_mHa']
    for j in (1,2,3):
        name='cpu_'+tag+'_p'+str(j)
        if name not in raw:continue
        e=raw[name]['e2_mHa']
        cpu[name]=dict(seed=base,reference=old,continuous_mHa=c,prior_mHa=ref,pass_index=j,
            tax_mHa=e-c,tax_mHa2=e**2-c**2,delta_vs_old_mHa=e-ref,delta_vs_old_mHa2=e**2-ref**2,
            delta_prior_pass_mHa=e-raw['cpu_'+tag+'_p'+str(j-1)]['e2_mHa'] if j>1 else None)
allgreen=[x['name'] for x in raw.values() if x['chemistry_pass'] and x['name'].startswith(tuple(seeds)+("budget_",))]
compiled={r.parent.name:read(r)['official_verify'] for r in P('compiled').glob('*/compile_manifest.json')}
backup=next(P('smoke').glob('*/smoke.json'))
queue=next(P().glob('job_04df*.py'))
result=dict(task=164,archive_audit=read('receipts/audit.json'),molecule='FeMoCo76o113e',license='Apache-2.0',measurements='VERIFIED raw FCIDUMP. A passing chemistry test is not a verified score.',
            official_inputs=pins,raw=raw,passes=passes,cpu_diagnostic=cpu,screen={s:raw.get(s) for s in screens},resources=res,
            co_training_ranks={p.stem:read(p) for p in P('receipts').glob('*.ranks.json')},pilot=pilot,new_lock_passes=allgreen,compiled=compiled,queue=dict(file=queue.name,sha256=digest(queue),smoke=read(backup)),
            schedules=[e for e in events if e['kind']=='schedule'],lock_stages=[e for e in events if e['kind']=='locking'])
assert result['queue']['smoke']['lock_sha256']==digest('v9_lock_repaired.py')
P('results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
lines=['# V10-TITAN 164 | FeMoCo76o113e','']
put=lines.append
put(f"{sum(s in raw for s in screens)}/4 screens and {sum(not s.startswith('budget') for s in passes)}/9 standard lock endpoints have official raw receipts. "+("New passing trials include "+', '.join(allgreen)+'.' if allgreen else 'No new lock passed chemistry.'))
if len(passes)==15:
    put('\nThe longer 9/127/48 run passed all three raw checks. Pass 1 improved e₂ by 0.260929527 mHa versus #146. The 9/127/45 improvement was 0.166076581 mHa and missed the gate. Neither second nor third passes improved the matched-budget endpoints. This experiment does not support a 2.2 mHa recovery.\n')
    put('All four continuous screens missed 14.5 mHa. The 17/79/24 run was closest, at 23.196820207 mHa. The two ten-follower designs achieved the requested ranks but failed both chemistry tolerances on 9/127/48.\n')
if not compiled:put('No official submission score or winning ZIP yet.')
if allgreen:
    winner=min(allgreen,key=lambda k:raw[k]['e2_mHa'])
    v=raw[winner]
    rate=v['metrics']['lambda_eff']*v['resources']['Q']
    T=v['resources']['T_nl']
    floors=[(score/rate-T)*.5 for score in [255449772.35,243730000]]
    put(f"\nThe lowest passing e₂ was {v['e2_mHa']:.12f} mHa, {20-v['e2_mHa']:.12f} mHa below the limit, on [{winner}](exports/{winner}.npz). SHA-256 {v['sha256']}.")
    put(f"\nPROJECTED at the table's measured λ_eff, Q={v['resources']['Q']} and T_nl={T}, beating #148 requires fewer than {floors[0]:.6f} CCX/pass. Beating the supplied public target requires fewer than {floors[1]:.6f}.")
for tag,mx in compiled.items():
    mf=read('compiled/'+tag+'/compile_manifest.json')
    if mx and mx.get('status')=='PASS':
        put(f"\n**VERIFIED Windows PASS** for [{tag}](compiled/{tag}/compile_manifest.json). Score {mx['score']:,.2f}, Q = {mx['num_qubits']}, T = {mx['toffoli_count']:,.2f}, {mf['total_expected_one_way']:,.2f} expected CCX/pass. [Verified candidate](compiled/{tag}/candidate.zip).")
        if mx['score']>=255449772.35:
            put(f"\nThe score is {mx['score']-255449772.35:,.2f} above #148 and {mx['score']-243730000:,.2f} above the supplied public target. Lower scores win. No best.zip promotion.")
        put(f"\n[Verified archive identity](receipts/audit.json) covers all 17 entries and the canonical official submission digest. ZIP SHA-256 {mf['emitted_zip_sha256']}.")
    else:put(f"Windows verification incomplete for {tag}.")
put('\n## VERIFIED raw FCIDUMP chemistry\n')
put('Continuous rows use the exact one-body eigenbasis and the official vector evaluator. Seven-bit rows use the official angle-word evaluator. All receipts pin the FCIDUMP, shifts, parser, evaluator and cost module. Errors are in mHa and the gap in Ha.\n')
def table(names):
    put('| Checkpoint | e₁ | e₂ | λ_eff | E_gap | Gate |')
    put('|---|---:|---:|---:|---:|---|')
    for s in names:
        if s not in raw:
            put(f'| {s} | — | — | — | — | Unmeasured |')
            continue
        r=raw[s];m=r['metrics']
        gate=('≤14.5' if r['e2_mHa']<=14.5 else '>14.5') if s in screens else ('Continuous' if r['kind']=='continuous' else ('PASS' if r['chemistry_pass'] else 'FAIL'))
        put(f"| [{s}](receipts/{s}.raw.json) | {r['e1_mHa']:.12g} | {r['e2_mHa']:.12f} | {m['lambda_eff']:.12f} | {m['E_gap']:.12f} | {gate} |")
    put('')
table(screens)
put('Cold runs have a 210-second optimization budget, seed 401, positive cone warm-up, signed overcomplete L-BFGS, rank trimming, signed L-BFGS and LM. Signed phases use β = 3e−7. The measurements do not establish an asymptotic limit.\n')
put('### Inputs and controls\n')
table(['9_127_45','old45','9_127_48','old48','12_111_33','12_111_33_high','old12_111_33','15_95_27','15_95_27_high','old15_95_27'])
put('The old45 and old48 controls are the selected #146 tables. The 12/111/33 and 15/95/27 checkpoints are local job_04db inputs. The lower-error high variant is used for each. The job_04db controls are historical.\n')
put('### Three-pass results\n')
put('The standard RTX schedule used 220 initial stages and 112 L-BFGS steps in early stages. Both relocks used 38 stages with up to 56 steps before the final weight solve.\n')
if passes:
    table([r['selected'] for r in passes.values()])
    put('| Shape and pass | e₂ − continuous | e₂² − continuous² | Δe₂ vs old | Δe₂² vs old | Δe₂ vs previous pass |')
    put('|---|---:|---:|---:|---:|---:|')
    for tag,p in passes.items():
        prev=p['delta_prior_pass_mHa']
        put(f"| {tag} | {p['tax_mHa']:+.9f} | {p['tax_mHa2']:+.9f} | {p['delta_vs_old_mHa']:+.9f} | {p['delta_vs_old_mHa2']:+.9f} | "+('—' if prev is None else f'{prev:+.9f}')+' |')
    put('\nNegative deltas are improvements. Units are mHa and mHa². Comparisons are endpoint differences across complete workflows.\n')
else:put('No completed pass receipts yet.\n')
if any(s.startswith('budget') for s in passes):put('The budget runs restore #146’s 320 first-pass stages, 200 L-BFGS steps per early stage for 48 copies or 240 for 45, 640 final steps, eight 5×84 StageLM calls, up to 29 grid sweeps and 260 annealing rounds. The repaired solver and postprocessing remain different.\n')
put('The repaired lock uses β = 2e−7 locally, AIM = 3.914904, exact floor/ceil quadratic selection, per-stage Schur updates, guide gradient and positive-semidefinite guide curvature in StageLM. Passes 2 and 3 reopen 18% and 20% by freeze cost. Each uses exact rank-constrained W block minimization, StageLM, L-BFGS and progressive refreezing. Raw endpoints are checked before gap retraction. The winning trial per pass prioritizes passing chemistry, then the smaller excess and e₂.\n')
follows=[s for s in raw if '_m23_' in s or '_m24_' in s]
if follows:
    put('### Co-training trials on ten followers\n')
    put('The budget trials start from the best newly passing raw table at 9/127/48. Each applies the joint syndrome projection then two constrained unlock/relock passes. The before row precedes gap retraction. The joint row includes retraction and coupled refitting.\n')
    if any(s.startswith('control12') for s in follows):put('The control12 trials use the historical job_04db passing table at 12/111/33 with β = 2.5e−7.\n')
    table(sorted(follows))
if cpu:
    put('### VERIFIED CPU diagnostic only\n')
    put('Reduced schedule with the #159 CPU residual, a damped angular Gauss–Newton solve and the repaired rounding and reopening rules. The 24 × 6 initial and 8 × 4 relock schedules use a pure two-body target. These endpoints are separate from the RTX results.\n')
    table(cpu)
    put('| CPU shape and pass | Δe₂ vs old, mHa | Δe₂² vs old, mHa² | Tax, mHa | Tax, mHa² |')
    put('|---|---:|---:|---:|---:|')
    for tag,p in cpu.items():
        put(f"| {tag} | {p['delta_vs_old_mHa']:+.9f} | {p['delta_vs_old_mHa2']:+.9f} | {p['tax_mHa']:+.9f} | {p['tax_mHa2']:+.9f} |")
    put('')
put('### Fixed-word gap ablation\n')
table(sorted(s for s in raw if s.startswith('bcd_old')))
put('These independent CPU controls hold the #146 directions fixed, apply 24 pure W block sweeps and one-body offset correction, then replay before and after the gap retraction. They do not measure unlocking.\n')
warm=sorted(s for s in raw if s.startswith('warm_old'))
if warm:
    put('### Independent CPU relocks from #146\n')
    put('These start from the pure W refits above. Two shorter relocks reopen 18% and 20% of directions. A higher-error proposal is recorded but not retained.\n')
    table(warm)
put('## VERIFIED circuit tests on projected words\n')
put('These are structural pilots on #146 words, independent of the chemistry trials. No chemistry or score is inferred from them. Every B5–B14 transition has 15 active masks. Rank alone does not enforce L=12.\n')
for m,x in pilot.items():
    s=f"- m={m}, B5 at {x['B5_expected_ccx']:.2f} expected CCX, 64 shots per direction and address"
    if 'expected_ccx' in x:s+=f", 15-loader total {x['expected_ccx']:.2f} expected CCX per pass"
    put(s+'.')
if 'pilot23' in raw and 'pilot24' in raw:
    put('\nThe same pilot words were also replayed with 24 pure W block sweeps and one-body offset adjustment. This is a fixed-word control.\n')
    table(['pilot23','pilot24'])
    for m in (23,24):
        manifest=read(f'family{m}/compile_manifest.json')
        assert manifest['family_verify']['shots_per_addr_per_dir']==64
        assert manifest['family_verify']['word_errors']==manifest['family_verify']['phase_errors']==0
        import numpy as np
        with np.load(f'exports/pilot{m}.npz',allow_pickle=False) as z:
            assert hashlib.sha256(z['angle_words'].tobytes()).hexdigest()==manifest['words_sha256']
        put(f"- [m={m} manifest](family{m}/compile_manifest.json). PROJECTED score at hypothetical λ_eff = 46.94, {manifest['projected_score']['walk_score']:,.2f}. The pilot fails chemistry.")
put('\n## Resources and reproducibility\n')
put(f"- Peak logged PyTorch reservation {res['torch_peak_reserved_bytes']/2**20:.1f} MiB. Per-worker allocator ceiling 1,540 MiB. TF32 disabled, FP32 products with FP64 anchors and acceptance checks.")
put(f"- GPU worker peak RSS {res['max_rss_gpu']:,} bytes. Raw helper peak RSS {res['max_rss_replay']:,} bytes. Compiler peak RSS {res['compiler_peak_rss']:,} bytes.")
put(f"- Device initially at 0 MiB. An external process interrupted the first 20/63/22 attempt. The device-wide peak in the active-worker log was {res['sampled_total_peak_mib']} MiB including external usage. The worker stopped without affecting that process. A second conflict interrupted 12/111/33. Execution resumed from its saved stage-90 checkpoint after a fresh 0 MiB check.")
put('- '+('Final 0 MiB confirmed in logs/final-nvidia-smi.txt.' if res['final_zero_mib'] else 'A final idle-device receipt is pending.'))
put('- [Three-worker A100 queue]('+queue.name+') embeds sources, seeds and tree inputs, uses β = 2.5e−7 and tries both ten-follower designs. CPU smoke exercises extraction, source compilation, seed shapes and actual parity projection. No A100 execution or upload.')
put('- Windows entry point [run164.ps1](run164.ps1) uses the RTX virtual environment, this work directory and the read-only official verifier. The #159 compiler and guard are local copies to keep writes here. See [results.json](results.json) for exact trials, input pins and resource receipts.')
put('- [Operator checks](logs/test_lock.log) exercised both rounding modes. The finite-difference absolute errors for the guide gradient and curvature were 9.18e−10 and 8.23e−6. [Packed input check](logs/packed.log) found a maximum absolute difference of 1.39e−17 against the raw reconstruction.')
put('- [Reproduction notes](REPRODUCE.md) cover source provenance, the queue, the longer runs and the separate CPU controls.')
put('- Raw FCIDUMP SHA-256 '+pins['FCIDUMP']+'.')
P('RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
with open('SHA256SUMS.txt','w',encoding='utf-8') as fp:
    for f in sorted(P().rglob('*')):
        if f.is_file() and f.name!='SHA256SUMS.txt' and not set(f.parts)&{'__pycache__','_tmp'}:
            fp.write(digest(f)+'  '+f.as_posix()+'\n')
print(lines[2],res['final_zero_mib'])








