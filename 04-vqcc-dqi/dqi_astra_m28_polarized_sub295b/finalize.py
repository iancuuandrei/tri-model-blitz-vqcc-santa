# SPDX-License-Identifier: Apache-2.0
"""Reconcile locally measured receipts, the published source ZIP and fresh build evidence."""
from pathlib import Path
import json,sys,hashlib,zipfile,statistics,csv,math,re
root=Path(__file__).resolve().parent
src=root/'focus'
generators=root/'coldproof'
sys.path.insert(0,str(src))
import report_runs
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,obj):
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def resources(glob,token):
    matched=[]
    for p in (src/'receipts').glob(glob):
        content=p.read_text(encoding='utf-8',errors='replace').replace('\x00','')
        if token not in content or 'memory.peak=' not in content:continue
        cpus,cap=re.search(r'cpu=(\d+,\d+) memory.max=(\d+)',content).groups()
        fields={k:int(re.search(re.escape(k)+r'=(\d+)',content).group(1)) for k in ('memory.peak','swap.peak')}
        assert len(set(cpus.split(',')))==2 and int(cap)==3456*1024**2
        assert fields['memory.peak']<=int(cap)
        assert re.search(r'^oom_kill 0$',content,re.M) and 'workspace storage allocated' not in content
        matched.append(dict(path=p.relative_to(root).as_posix(),CPUs=cpus,limit_bytes=int(cap),
                    peak_bytes=fields['memory.peak'],swap_peak_bytes=fields['swap.peak']))
    assert len(matched)==1,(glob,matched)
    return matched[0]
control=read(root/'receipts/build-check.json')
assert control['match'] and control['independent_outputs']==4 and control['cold_full_search_replay']
summary=report_runs.summarize()
assert all(x['sha256']==summary['sha256'] for x in control['runs'])
assert sha(root/'dqi.kmb')==summary['sha256']
summary['source_zip_sha256']=sha(root/'source.zip')
assert control['archive']['sha256']==summary['source_zip_sha256']
summary['bytes']=(root/'dqi.kmb').stat().st_size
summary['rebuild']=control
records=src/'receipts/full'
draws=[]
summary['resources']={'engine':resources('sweep-*.log','engine4 '),'official':[]}
for i in range(3):
    meta=read(records/f'verifier-run-{i}.json')
    assert meta['workers']==2 and meta['circuit_sha256']==summary['sha256']
    assert meta['draws'][0]['salt']==report_runs.SALTS[i] and meta['draws'][0]['draw']==i
    assert meta['verifier_sha256']=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
    assert meta['kickmix_sha256']=='c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e'
    official=read(records/f'official-{i}.json')
    engine=read(records/f'engine-{i}.json')
    assert official['status']=='PASS'
    assert all(engine[k]==v for k,v in official.items()),(i,[k for k,v in official.items() if engine.get(k)!=v])
    draws.append(meta['draws'][0])
    summary['resources']['official'].append(resources(f'official-{i}-*.log',f'official{i} '))
summary['independent_draws']=5
summary['official_metadata']=draws
summary['repeated_shots']=307200
summary['algorithm_costs']=read(src/'receipts/charges/engine-groups.json')
summary['native_replays']=read(root/'receipts/failure-recheck.json')
summary['stage_trace']=read(root/'receipts/stage-trace.json')
summary['correction_space']=read(generators/'receipts/correction-space.json')
summary['site_audit']=read(generators/'receipts/site_audit.json')
assert summary['stage_trace']['circuit_sha256']==summary['native_replays']['inputs_from']==summary['sha256']
engine=summary['runs']['engine']
off=summary['runs']['official']
rows=off['rows']
assert sum(engine['errors'].values())==read(records/'sweep.json')['errors']
assert len(summary['native_replays']['circuits']['combined']['checks'])==sum(len(read(p)) for p in records.glob('failures-*.json'))
all_fail=[]
for r in summary['native_replays']['circuits']['combined']['checks']:
    matches=[s for s in summary['stage_trace']['rows'] if s['draw']==r['draw'] and s['batch']==r['batch']]
    trace,=matches
    assert trace['flagged']==[x['lane'] for x in r['detail']]
    for j,d in enumerate(r['detail']):
        assert d['wrong_syndrome_bits']==trace['syndrome_bits'][j] and d['wrong_scratch_bits']==trace['scratch_bits'][j]
        entry=next(step for step in trace['boundaries'] if step['failed'][j]>step['clean_max'])
        all_fail.append(dict(draw=r['draw'],salt=report_runs.SALTS[r['draw']],batch=r['batch'],**d,
            simultaneous_phase_difference=d['lane'] in trace['simultaneous_phase_differences'],
            first_unusual_boundary=entry['after'],delta_at_boundary=entry['failed'][j],
            comparison_with=entry['before'],clean_max=entry['clean_max'],clean_count=entry['clean_count']))
assert len(all_fail)==sum(engine['errors'].values())
assert not any(x['simultaneous_phase_difference'] for x in all_fail)
summary['failed_lanes']=all_fail
sa=summary['algorithm_costs']['groups']
assert abs(sum(sa.values())-off['mean_T'])<1e-8
for i,r in enumerate(engine['rows']):
    data=read(src/f'receipts/charges/engine-{i}.json')
    actual=read(records/f'engine-{i}.json')
    assert data['shots']==r['verified_shots'] and data['digest']==r['circuit_sha256'] and data['salt']==r['salt']
    assert data['total']==r['toffoli_count']
    for k in ('CCX','CCZ','CSWAP'):
        assert sum(t['gate_shots'][k] for t in data['table'])==actual['shot_operation_counts'][k]
ref={'S1':122342,'S2':67361,'S3':82789,'S4':44162.39}
invariant=read(root/'receipts/chart-invariants.json')
assert invariant['steps_per_direction']==190 and invariant['absolute_degree']=={'12':190}
summary['direct_chart_invariant']={k:v for k,v in invariant.items() if k!='entries'}
summary['ledger_reference']=ref
history=read(root/'receipts/reference-comparison.json')
assert history['ledger']==ref and history['candidate']['sha256']==summary['sha256']
assert history['candidate']['mean_cost']==off['mean_score'] and history['candidate']['mean_T']==off['mean_T']
summary['baseline_comparison']=history
summary['nominal_deltas']={k:x-ref[k] for k,x in sa.items()}
summary['score_thresholds']=[]
for i,row in enumerate(rows):
    rep=read(records/f'official-{i}.json')['repetition_factor']
    factor=rep*summary['qubits']**2
    summary['score_thresholds'].append(dict(draw=i,errors=row['value_errors']+row['phase_errors'],
        fixed_repetition_factor=rep,required_mean_T_below={str(c):c*1e9/factor for c in [310.47,304.332,295]},
        projected_ledger_S1_S3_same_factor=(sa['S2']+sa['S4']+ref['S1']+ref['S3'])*factor))
save(root/'results.json',summary)
with (root/'draws.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f)
    w.writerow(['verifier','draw','salt','shots','Q','static_T','mean_T','value_errors','phase_errors','score','status','sha256'])
    for k in ('official','engine'):
        for i,r in enumerate(summary['runs'][k]['rows']):
            w.writerow([k,i,r['salt'],r['verified_shots'],r['num_qubits'],r['max_toffoli_count'],r['toffoli_count'],r['value_errors'],r['phase_errors'],r['score'],r['status'],r['circuit_sha256']])
lines=['# DQI verification results','',
       f"The unmodified Google verifier accepted {sum(x['status']=='PASS' for x in rows)}/3 local draws, with {off['errors']['value_errors']} value errors and {off['errors']['phase_errors']} phase-only errors in {off['shots']:,} shots. The arithmetic mean of the three separately priced scores was {off['mean_score']/1e9:.6f} billion. The circuit missed all three targets on that mean. Only one of the three draws was below 310.47 billion. No Kaggle upload was made.",'',
       f"The circuit uses {summary['qubits']} qubits, {summary['static_T']:,} static Toffoli-like gates and {off['mean_T']:,.6f} charged gates per shot on the three draws. It has 66,851,953 operations and reaction depth {read(records/'official-0.json')['reaction_depth']:,}. The static reduction from V2 is 636 gates. Of these, 231 come from extraction and terminal handling and 405 from conversion.",'',
       f"Against the prior V2 three-draw engine sweep, the new circuit used {history['candidate']['effective_saving']:.3f} fewer mean gates per shot. V2 recorded zero errors and {history['V2']['mean_cost']/1e9:.6f} billion. The new mean cost was {history['candidate']['score_increase']/1e9:.6f} billion higher after the error penalty. The salt names match, but the different circuit digests produce different inputs. These observations cannot establish which circuit has a lower population error rate.",'',
       '## Draws','',
       '| Salt | Checked by | Shots | Mean T | Value | Phase only | Score in billions |',
       '|---|---|---:|---:|---:|---:|---:|']
for i,r in enumerate(engine['rows']):
    name='Google and engine' if i<3 else 'Engine'
    lines.append(f"| {r['salt'] or 'Default'} | {name} | {r['verified_shots']:,} | {r['toffoli_count']:.6f} | {r['value_errors']} | {r['phase_errors']} | {r['score']/1e9:.6f} |")
lines.extend(['',f"The first three engine draws used the same circuit bytes and salts as Google. Every Google result field agreed with the engine for these draws. Counting each draw once gives 512,000 shots, {engine['errors']['value_errors']} value errors and {engine['errors']['phase_errors']} phase-only errors. The five-draw mean was {engine['mean_score']/1e9:.6f} billion. The averages summarize the experiment. The competition scores each draw separately.",'',
              '## All failing shots','',
              'Indices start at zero. The native replay used the original input and measurement seeds. All four value failures changed syndrome bits. All scratch qubits were clean. There were no simultaneous phase differences on these four shots.','',
              '| Salt | Batch | Lane | Error weight | Wrong syndrome bits | First unusual return | Changed bits there | Max in 255 good shots |',
              '|---|---:|---:|---:|---:|---|---:|---:|'])
for x in all_fail:
    stage=x['first_unusual_boundary'].removesuffix('_return').capitalize()
    lines.append(f"| {x['salt'] or 'Default'} | {x['batch']} | {x['lane']} | {x['weight']} | {x['wrong_syndrome_bits']} | {stage} | {x['delta_at_boundary']} | {x['clean_max']} |")
lines.extend(['','The stage replay compares physical qubit values before and after each calculation and its inverse. The table shows the first boundary at which a failing lane had more mismatches than any of the other lanes in its batch. That is a diagnostic observation. It does not identify a unique defective instruction. The earlier terminal-only control also failed the same lanes on those inputs.','',
              '## Measured functional groups','',
              '| Group | Static | Mean T | M28 ledger | Nominal difference |',
              '|---|---:|---:|---:|---:|'])
for k,name in [('S1','Extraction and terminal'),('S2','Synthesis'),('S3','Conversion'),('S4','Chien')]:
    lines.append(f"| {name} | {summary['group_static_T'][k]:,} | {sa[k]:,.3f} | {ref[k]:,} | {sa[k]-ref[k]:+,.3f} |")
lines+=['','Means use the first three full draws. Conditional gates outside Chien are reproduced from their classical controls. Chien is the residual of each gate-type total. All three gate-type totals reconcile on all five draws. The public M28 account supplies aggregates with uncertain stage boundaries and no reproducible full verification. METHOD.md gives the original arithmetic, the inferred forward split, source comparison and limits of the transfer.','',
        f"The earlier 900-qubit width experiment raised Q²T from {history['width_experiment']['889']['Q2T']/1e9:.3f} to {history['width_experiment']['900']['Q2T']/1e9:.3f} billion. At the same repetition factor a 900-qubit alternative must now use fewer than {history['candidate']['required_T_at_900_for_same_factor']:,.3f} mean gates to win. This release stays at 889.",'',
        'The physical extractor has 190 aligned half-steps per direction. All 190 require a determinant invariant of binary degree 12 when the two output roles are preserved. This prevents a direct coefficient lift of the proposed small model, even after reweighting within GF(4), GF(8) or GF(16). The calculation and its limits are in chart_invariants.md. It does not exclude other decompositions.','',
        'The original width CSV sums to 132,348.095 for S1. It puts the initial S1 and S3 gaps at 10,006.095 and 8,519.182 gates respectively. The current two groups are still a nominal 15,890.806 gates over the ledger. Matching both entries would price a zero-error draw at about 294.904 billion, with only 102.3 charged gates of headroom. It would miss 295 billion at either observed nonzero error count. This is a projection.','',
        '## Reproduction and evidence','',
        f"Four independently emitted files matched across all {summary['bytes']:,} bytes each. The release archive contains {control['archive']['files']:,} UTF-8 members. The clean extraction rebuilt the native Kickmix extension, replayed the search scripts and reproduced the circuit without competition files or a sibling project. Search timeouts remain unknown. The upstream 19-gate inverse uses an attributed fixed Boolean layout. The source includes its independent 64-input verification.",'',
        f"Circuit SHA-256  \n{summary['sha256']}",'',f"Source ZIP SHA-256  \n{summary['source_zip_sha256']}",'',
        '## Runtime','',
        'The engine used two threads in one WSL scope. The three Google runs each used two workers in separate sequential WSL scopes. The hard physical limit was 3,456 MiB including descendants. The competition verifier and Kickmix extension are pinned by SHA-256. All completed draws used the standard allocator. Allow 3 GiB of free Linux swap in addition to the RAM limit for reaction-depth accounting.','',
        '| Job | Peak RAM in MiB | Peak swap in MiB |',
        '|---|---:|---:|']
for name,r in [('Engine sweep',summary['resources']['engine'])]+[(f'Google {i}',r) for i,r in enumerate(summary['resources']['official'])]:
    lines.append(f"| {name} | {r['peak_bytes']/2**20:.1f} | {r['swap_peak_bytes']/2**20:.1f} |")
lines+=['','Earlier WSL attempts were interrupted by service failures. One used an optional file-backed heap. A separate diagnostic Windows run was interrupted before it returned a report. None contributed to the results. The source package uses only the standard allocator for verification. The supplementary stage replays and unit tests add no independent competition shots. A deliberately broken phase-test control showed 1,499 phase errors out of 12,288. Its intact counterpart showed zero.','',
        'The [competition evaluation](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/overview/evaluation) describes the cost model. The [host clarification](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/768065) could not be retrieved directly. Prize eligibility remains unconfirmed.']
(root/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
out=root/'evidence.zip'
items={}
def include(p):
    if p.is_file():items[p.relative_to(root).as_posix()]=p
for p in ['verify_integrity.py','RESULTS.md','results.json','draws.csv','stages.csv','METHOD.md','REBUILD.md','SOURCES.json','diagnose_draws.py','finalize.py','freeze_evidence.py','proof_builds.py','reference_comparison.py','chart_invariants.py','chart_invariants.md','comparison.html']:include(root/p)
for n in ['reproduction.json','build-check.json','chart-invariants.json','reference-comparison.json','archive-manifest.json','failure-recheck.json','diagnostic-all.log','minor.json','multi.log','seams.json','site_audit.json','focus.log','charge-first.log','charge-all.log','focus-prep.log','heap-test2.log','package.log','sweep-run.log','google-run.log','wsl-recovery.txt','release-pack.log','stage-trace.json','stage-trace2.log','coldproof.log','offline-build.log','windows-official2.log']:
    include(root/'receipts'/n)
for p in (root/'receipts').glob('google-*.log'):include(p)
bundle=root/'standalone'
for d in [src,bundle,generators]:
    for p in (d/'receipts').rglob('*'):
        if p.suffix in ['.json','.log']:include(p)
for d in [root,root/'replay',root/'final_replay',src,bundle,generators]:
    for k in ['stack/wires.json','stack/stages.json','stack/placement.json','stack/fusion_counts.json','stack/full.resources.json','stack/local/merged.resources.json','stack/lowering.json','stack/jet.json','stack/input.json','stack/native_runtime.json','receipts/repeat.log','pair_test.json']:include(d/k)
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for n,p in sorted(items.items()):z.write(p,n)
with zipfile.ZipFile(out) as z:assert z.testzip() is None
files=['README.md','dqi.kmb','source.zip','evidence.zip','results.json','draws.csv','stages.csv','RESULTS.md','METHOD.md','REBUILD.md','SOURCES.json','release-LICENSE','release-NOTICE','chart_invariants.md']
if (root/'comparison.html').is_file():files.append('comparison.html')
(root/'SHA256SUMS.txt').write_text(''.join(f"{sha(root/name)}  {name}\n" for name in files))
print('\n'.join(lines))

