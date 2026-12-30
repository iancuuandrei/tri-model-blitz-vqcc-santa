# SPDX-License-Identifier: Apache-2.0
"""Build a continuous-only report when the Stage 2 admission set is empty."""
import csv,json,sys,os
from pathlib import Path
from ledger91 import collect,HERE,digest,write_csv,ADAPT
from audit91 import validate_rows,validate_run
from chart91 import render
def save(name,data):
    (HERE/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def branches(summary):
    def end(k):return summary[k]['e_c_mHa']
    rules=[
        ('Either B=16 endpoint < 18',min(end('87_16_5'),end('60_16_8'))),
        ('22/63/26 ≤ 13',end('22_63_26')),
        ('12.5 ≤ 22/63/30 ≤ 14.5',end('22_63_30')),
        ('28/47/28 ≤ 14.5',end('28_47_28'))]
    return [dict(shape=k.replace('_','/'),criterion=cond,input_mHa=x,taken=k in summary) for k,(cond,x) in zip(ADAPT,rules)]
def data():
    rows,summary,ranked=collect()
    validate_rows(rows)
    hardware=validate_run(rows,summary)
    assert not ranked,'Admission set has changed. Continue with Stage 2.'
    endpoints=sorted([x['endpoint'] for x in summary.values()],key=lambda r:r['e_c_mHa'])
    best=endpoints[0]
    assert all(r['e_c_mHa']>13 for r in rows)
    indep=json.loads((HERE/'independent_best.json').read_text())
    assert indep['source']==best['path'] and indep['reference_reparsed'] and indep['metrics_equal_exactly']
    assert indep['corrected_sha256']==best['corrected_sha256'] and indep['e_c_mHa']==best['e_c_mHa']
    assert indep['official']==json.loads((HERE/best['receipt']).read_text())['official']
    assert indep['replay_process']['peak_host_bytes']<1.3*1024**3
    assert indep['replay_process']['torch_imported']==False and indep['replay_process']['CUDA_VISIBLE_DEVICES']=='-1'
    g=list(csv.reader((HERE/'gpu_final.csv').open(),skipinitialspace=True))
    assert len(g)==2 and g[1][3]=='0 MiB'
    hardware.update(final_MiB=0,device=g[1][2],final_timestamp_local=g[1][0],independent_peak_host_bytes=indep['replay_process']['peak_host_bytes'])
    raw_audit=json.loads((HERE/'raw_audit.json').read_text())
    assert raw_audit['reference_reparsed'] and raw_audit['checked']==len(rows)==len(raw_audit['checks'])
    assert raw_audit['process']['script_sha256']==digest(HERE/'raw_audit91.py') and not raw_audit['process']['torch_imported']
    assert raw_audit['process']['CUDA_VISIBLE_DEVICES']=='-1' and raw_audit['process']['peak_host_bytes']<1.3*1024**3
    assert {v['receipt_sha256'] for v in raw_audit['checks'] if v['matches_exactly']}=={r['receipt_sha256'] for r in rows}
    hardware['all_raw_peak_host_bytes']=raw_audit['process']['peak_host_bytes']
    budgets=['shape','Q','T_nl','projected_ccx_per_pass','projected_score','projected_score_3817','b243','b200','headroom_integer_b243']
    p={k:dict(status='PROJECTED',**{item:rec['endpoint'][item] for item in budgets}) for k,rec in summary.items()}
    return dict(experiment='Astra GPU Scout #91',system='FeMoCo76o113e',license='Apache-2.0',stage='continuous',
        status='VERIFIED',scope='Continuous-vector measurements only, with conditional score projections',
        inputs=json.loads((HERE/'provenance91.json').read_text()),cold=True,seed=42,flatness=0,weight_penalty=1e-5,
        solver='600 PSD projection steps, 7600 cone steps and 15k or 30k signed block Kronecker L-BFGS steps',
        source_run=HERE.name,hardware=hardware,checkpoints=len(rows),shapes=len(summary),stage1=summary,atlas=rows,
        best_continuous=best,independent_best=dict(path='independent_best.json',sha256=digest(HERE/'independent_best.json'),metrics_exact=True),
        raw_audit=dict(path='raw_audit.json',sha256=digest(HERE/'raw_audit.json'),exact_matches=len(rows)),
        branches=branches(summary),gate_mHa=13.0,admitted_by_projected_score=ranked,
        stage2=dict(status='GATED_OFF',reason='No measured checkpoint reached 13 mHa',seven_bit_pass=None,
                    compiled_ccx_per_pass=None,exact_modeled_score=None,official_score=None,certification_runs=0,uploaded=False),
        projected=dict(status='PROJECTED',assumptions='J=5, beta=7, chi=10, width up to 128, measured continuous lambda_eff, CCX=3817*H16/93. No loader inferred.',
                       threshold='b243 and b200 are greatest integer CCX/pass strictly under 243M and 200M',endpoints=p),
        limitations=['One seed per shape, finite training budget. No impossibility bound or exact asymptotic minimum.',
                     'Full-precision one-body eigenvectors. No seven-bit error or sign-gauge claim.',
                     'Bank scaling is an assumption. No scratch, eviction, transition, phase or circuit checks.'])
def discovery(d):
    b=d['best_continuous']
    compact=[]
    for k,item in d['stage1'].items():
        r=item['endpoint']
        compact.append(dict(shape=r['shape'],steps=r['signed_steps'],e_c_mHa=r['e_c_mHa'],lambda_eff=r['lambda_eff'],
                            A=r['A'],H16=r['H16'],Q=r['Q'],T_nl=r['T_nl'],receipt=r['receipt'],receipt_sha256=r['receipt_sha256']))
    return dict(discovery_id='D-CHEM-0023',title=f"{b['shape']} reached {b['e_c_mHa']:.6f} mHa, the lowest measured error across {d['shapes']} cold shapes",
        source_run='Astra GPU Scout #91 · '+d['source_run'],status_tag='VERIFIED',parent_experiment_passed=False,
        hypothesis='Lowering B or trading groups for copies at nearly fixed RC can lower the preparation cost while preserving 13 mHa continuous capacity within 30k signed steps.',
        mechanism='Apply the same disjoint, seed-42 FCIDUMP initialization and Cartesian fit at each shape. Retract offsets toward gap 3.914912 and evaluate the rotated factors on the full reference. Use the corrected error to admit seven-bit work.',
        component='shape',requires=['Official FCIDUMP and fixed shifts','Unmodified dfthc_math and SpinFreeData_V1','Fresh private orbital rows','Isolated CPU measurement'],
        provides=[f"{d['checkpoints']} continuous checkpoint receipts",f"{d['shapes']} shape endpoints with exact preparation resources and conditional CCX budgets",'Independent raw-FCIDUMP replay of the best corrected state'],
        incompatible_with=['Interpreting the bank-scaled score as compiled','Inferring an asymptotic lower bound or an integer-table pass from this test'],
        relaxes_assumptions=['Enumerate B below 33 and RC above 512 in one controlled screen.'],
        resource_delta=dict(reference_shape='11/127/37',shape=b['shape'],A=b['A']-1473,H16=b['H16']-93,Q=b['Q']-405,T_nl=b['T_nl']-6439,
                            CCX_per_pass=None,score=None,excess_over_13_mHa=b['e_c_mHa']-13),
        assumptions=['One cold seed per shape','Zero signed flatness penalty','15k early stop for high flat B=16 runs, 30k otherwise',
                     'Only the resource projections assume 3817 times H16/93 CCX per pass.'],
        evidence=compact+[d['raw_audit'],dict(path='independent_best.json',sha256=d['independent_best']['sha256'],equal_raw_replay=True)],
        counterexamples=[f"{r['shape']} finished at {r['e_c_mHa']:.6f} mHa after {r['steps']} signed steps." for r in compact if r['shape'] in ('87/16/5','60/16/8','22/63/30','28/47/28')],
        implementation_patch=['scout91.py','check91.py','campaign91.py','ledger91.py','independent91.py','audit91.py'],
        reproduction_command='pwsh -NoProfile -File .\\replay91.ps1',
        unresolved_questions=['Would another seed or more signed steps cross 13 mHa on the closest shape?','How much seven-bit rounding error and verified loader cost would remain after a successful continuous fit?'])
def markdown(d):
    b=d['best_continuous']
    hw=d['hardware']
    rows=d['atlas']
    end=[x['endpoint'] for x in d['stage1'].values()]
    byshape={r['shape']:r for r in end}
    c26,c30=byshape['22/63/26'],byshape['22/63/30']
    r14,r15=byshape['14/95/31'],byshape['15/95/29']
    low=min((r for r in end if r['headroom_integer_b243']>=0),key=lambda r:r['e_c_mHa'])
    mid=next(r for r in rows if r['shape']==b['shape'] and r['signed_steps']==15000)
    slow=byshape['28/47/28']
    lines=['# Astra GPU Scout 91 · FeMoCo76o113e','',
      f"**No shape reached 13 mHa.** The lowest gap-corrected continuous error was **{b['e_c_mHa']:.8f} mHa** at **{b['shape']}**, {b['e_c_mHa']-13:.8f} mHa above admission. A new CPU process reparsed the official FCIDUMP and reproduced every metric of this state exactly.",
      '',f"{d['shapes']} independent cold fits produced {d['checkpoints']} verified measurements. The Stage 2 gate stayed closed. There is no seven-bit table, M16 test, loader synthesis, symbolic CCX count, certification or upload from this run.",
      '', '[Interactive trajectories](comparison.html) · [Trial ledger](trials.csv) · [Raw replay](independent_best.json) · [Reproduction](REPRODUCE.md)','',
      '## Verified continuous atlas','',
      'Error columns are in mHa. Each step column gives corrected continuous error. Raw is the endpoint before offset correction and rotation. The last column is the difference from the 13 mHa gate.','',
      '| R/B/C | RC | 5k | 10k | 15k | 30k | Raw | λ_eff | Above gate |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in end:
        pts={t['signed_steps']:t for t in rows if t['shape']==r['shape']}
        vals=' | '.join(f"{pts[k]['e_c_mHa']:.6f}" if k in pts else '—' for k in (5000,10000,15000,30000))
        lines.append(f"| [{r['shape']}]({r['receipt']}) | {r['RC']} | {vals} | {r['raw_e_c_mHa']:.6f} | {r['lambda_eff']:.9f} | +{r['e_c_mHa']-13:.6f} |")
    lines+=['', 'The evaluator used continuous vectors with exact one-body eigenvectors. Its e₁ is a reconstruction check. The ledger records e₁, e₂, Λ and the gap for every checkpoint, as well as hashes and process identity.','',
        '### What the screen resolves','',
        f"- **The closest shape was still improving.** {b['shape']} gained {mid['e_c_mHa']-b['e_c_mHa']:.6f} mHa from 15k to 30k. Correcting its gap changed e_c by {b['e_c_mHa']-b['raw_e_c_mHa']:+.6f} mHa. A single cold trajectory cannot establish the asymptotic minimum.",
        f"- **Copy count had a measurable cost at fixed R and B.** Raising C from 26 to 30 at 22/63 lowered endpoint error by {c26['e_c_mHa']-c30['e_c_mHa']:.6f} mHa and added {c30['T_nl']-c26['T_nl']} non-loader Toffolis. Both used 92 banks and 390 qubits.",
        f"- **RC alone gave the wrong ordering.** 28/47/28 had RC = 784 and finished at {slow['e_c_mHa']:.6f} mHa. The two B = 95 shapes had RC = 434 and 435 and reached {r14['e_c_mHa']:.6f} and {r15['e_c_mHa']:.6f} mHa, respectively.",
        '','### B = 16 early stops','']
    for k,s in d['stage1'].items():
        if s['stop'].startswith('15k'):
            p=s['endpoint'];prev=next(r for r in rows if r['shape']==p['shape'] and r['signed_steps']==10000)
            lines.append(f"- {p['shape']} stopped at 15k. Its error remained above 35 mHa and fell by {prev['e_c_mHa']-p['e_c_mHa']:.6f} mHa since 10k.")
    lines+=['','### Conditional fits','','| Extra shape | Trigger in mHa | Observed | Decision |','|---|---|---:|---|']
    for z in d['branches']:
        lines.append(f"| {z['shape']} | {z['criterion']} | {z['input_mHa']:.6f} | {'Run' if z['taken'] else 'Skipped'} |")
    if '24_63_26' in d['stage1']:lines+=['','24/63/26 is the requested H16 = 100 diagnostic outside the main H16 ≤ 94 range.']
    lines+=['','## Verified preparation costs and projected scores','',
        'Q and T_nl come from SpinFreeData_V1 with five seven-bit words, χ = 10 and a loader width up to 128. For each endpoint, b243 and b200 are the largest integer CCX counts per pass strictly under the respective million-point targets at the measured continuous λ_eff.',
        '', 'The score columns assume a successful future table. Scaled uses 3,817 × H16 / 93 CCX per pass, unrounded. Margin is b243 less the ceiling of that estimate. These calculations cannot establish physical feasibility or predict actual compiler evictions.','',
        '| R/B/C | A | H16 | Q | T_nl | b243 | b200 | Scaled CCX | Margin | Scaled score (M) | Score at 3,817 (M) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in end:
        lines.append(f"| {r['shape']} | {r['A']} | {r['H16']} | {r['Q']} | {r['T_nl']} | {r['b243']} | {r['b200']} | {r['projected_ccx_per_pass']:.2f} | {r['headroom_integer_b243']:+d} | {r['projected_score']/1e6:.3f} | {r['projected_score_3817']/1e6:.3f} |")
    lines+=['',f"Among the shapes projected to fit below 243M, **{low['shape']}** came closest to the chemistry gate. Its corrected error still exceeded the gate by **{low['e_c_mHa']-13:.6f} mHa**. Its {low['headroom_integer_b243']:+d} CCX/pass margin is conditional on the bank model and unchanged normalization.",
        '','## Evidence and limits','',
        f"- Best state [{b['shape']}]({b['path']}/corrected/state.json) with SHA-256 \u0060{b['corrected_sha256']}\u0060. The independent replay measured gap {b['E_gap']:.12f} Ha, Λ {b['Lambda']:.9f} and λ_eff {b['lambda_eff']:.9f}.",
        f"- A second [raw audit](raw_audit.json) replayed every corrected state in one independent CPU process. All {len(rows)} full metric dictionaries matched exactly. Peak RSS was {hw['all_raw_peak_host_bytes']/2**20:.1f} MiB.",
        f"- All {len(rows)} CPU readers ran with CUDA hidden and no Torch. The largest checkpoint worker used {hw['cpu_reader_peak_host_bytes']/2**20:.1f} MiB RSS. The raw replay used {hw['independent_peak_host_bytes']/2**20:.1f} MiB.",
        f"- The serial GPU jobs peaked at {hw['sampled_gpu_peak_MiB']} MiB of sampled device memory and {hw['allocator_peak_MiB']:.0f} MiB of reserved Torch memory. Their peak host working set was {hw['gpu_worker_peak_host_bytes']/2**20:.1f} MiB. [Sampling log](gpu_samples.csv) and [exit reading](gpu_final.csv) show zero between shapes and on exit.",
        '- The solver uses disjoint orbital rows, seed 42, 600 PSD projection steps, 7,600 positive warmup steps and a Cartesian signed solve with zero flatness penalty. This screen compares finite trajectories. It does not isolate B from simultaneous changes to R and C.',
        '','[Machine-readable results](RESULTS.json) · [Discovery](discovery.json) · [Checksums](SHA256SUMS.txt)','']
    return '\n'.join(lines)
if __name__=='__main__':
    d=data()
    write_csv(d['atlas'])
    save('RESULTS.json',d)
    save('discovery.json',discovery(d))
    (HERE/'RESULTS.md').write_text(markdown(d),encoding='utf-8')
    (HERE/'comparison.html').write_text(render(d['atlas']),encoding='utf-8')
    print(d['best_continuous']['shape'],d['best_continuous']['e_c_mHa'],d['hardware'])
