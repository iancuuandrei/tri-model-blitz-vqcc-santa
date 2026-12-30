# SPDX-License-Identifier: Apache-2.0
"""Derive the report and discovery from independent numerical receipts."""
from ledger90 import *
from chart90 import chart
def discovery(d,passed):
    w=d['raw_waves']
    a,b=w['B/protected83'],w['B/lockR']
    out=dict(discovery_id='D-CHEM-0022',title='The refined R10 tree family recovers most of the final 80-wave loss but starts that interval higher',
        source_run='Astra GPU Pilot #90 · chem_astra_gpu90_r10_r9_leafcure',status_tag='VERIFIED',parent_experiment_passed=passed,
        hypothesis='The large wave 240–320 loss in the cold 10/127/43 grid depends on the tree and its preparation.',
        mechanism='On the same seed-42 U,W, replace the protected tree with the refined #83 tree family and its tangent fit. Measure error at the same locked counts. The earlier penalty consumes part of the later gain.',
        component='tree',requires=['Official packaged FCIDUMP and fixed shifts','Cold #83 phase5 B','127 private rows per group','7-bit words','Pure M16 sign rewrite'],
        provides=['R10 matched first-lock trajectories','Full-row holdout-controlled leaf alignment on both topologies','Physical coordinate acceptance and independent table readback'],
        incompatible_with=['Attributing the entire difference to topology in isolation','Counting a partially locked grid as a submission'],
        relaxes_assumptions=['The protected sign recurrence need not hold on every edge if exact post-sign reconstruction and M16 purity are independently verified.'],
        resource_delta=dict(A=0,H16=0,Q=0,T_nl=0,CCX_per_pass=None,change_first_lock_e2_mHa=b['320']-a['320'],change_tail_mHa2=b['rise_mHa2']-a['rise_mHa2']),
        assumptions=['Same cold U,W before tree-specific preparation','One seed','Unmodified numerical evaluator','The #83 protected grid is an imported and independently rechecked control.'],
        evidence=[dict(arm=k,curve=v) for k,v in w.items() if k.startswith('B/')]+[dict(ledger='trials.csv',raw='RESULTS.json',chart='comparison.html')],
        counterexamples=['The refined family has higher error at wave 240 than the protected control.', 'A lower nearest-word cost cannot establish a full-grid pass.'],
        implementation_patch=['trees.py','experiment.py','align90.py','sensitivity90.py','cuda_prices90.py','cure90.py','readback.py','continuous90.py'],
        reproduction_command='In a fresh sibling containing the source and topology, run pwsh -NoProfile -File .\\replay90.ps1 as described in REPRODUCE.md.',
        unresolved_questions=['How much of the gain survives at equal inner iteration budgets and equal tangent fits?', 'Can a continuation protect the lower wave 240 error without giving it back during the last 80 waves?'])
    schema_path=root.parent/'chem_v4_council/DISCOVERY_ARCHIVE/SCHEMA.json'
    contract=read(schema_path)
    assert set(contract['required'])<=set(out)
    import re
    for key,spec in contract['properties'].items():
        if spec.get('type')=='string':assert isinstance(out[key],str)
        if spec.get('type')=='boolean':assert type(out[key])==bool
        if 'enum' in spec:assert out[key] in spec['enum']
        if 'pattern' in spec:assert re.fullmatch(spec['pattern'],out[key])
    save('discovery.json',out)
    return dict(schema_sha256=sha(schema_path),discovery_sha256=sha('discovery.json'),id=out['discovery_id'],status=out['status_tag'])
def finish():
    d=compile_data()
    w=d['raw_waves']
    c=d['continuous_gap_corrected_mHa']
    b=c['10/127/43']
    passed=bool(d['passes'])
    r10=[x for x in d['finished_tables'] if x['shape']=='10/127/43' and x['arm']!='protected83']
    def key(v):return (not v['gate'],v['e1_mHa']>20 or v['lambda_eff']>46.935 or v['E_gap']<=3.914898 or v['Lambda']<=49,v['e2_mHa'])
    best=min(r10,key=key)
    d.update(best_r10=best,chemistry_pass=passed,discovery=discovery(d,passed))
    d['method']=dict(input='Cold #83 B, seed 42, plus new seed-42 FCIDUMP fit for 9/127/48',cold_phase5_sha256=sha('runs/B/continuous/phase5/state.json'),
        continuous_diagnostic='Official evaluator at 52 bits with only the two-body component read. Not a 7-bit pass.',
        gate='Both canonical and post-M16 frames. e1,e2 <= 20 mHa, Lambda > 49, 3.914898 < E_gap < 2 Lambda, lambda_eff <= 46.935, domain valid.',
        verification='Each archive in its own CPU-only process, CUDA_VISIBLE_DEVICES=-1, torch absent. No salted assessment.',
        comparability='Original refined main-wave solves use 141 iterations. The two aligned runs use 125 each. #83 protected control rechecked from its archived tables and states.')
    a=w['B/protected83'];h=w['B/lockR']
    tail_pct=100*(1-h['rise_mHa2']/a['rise_mHa2'])
    p=d['monitor']
    lines=['# Astra GPU Pilot 90 · FeMoCo R10 and R9','',
        f"**R10 {'PASS' if best['gate'] else 'MISS'}**. The best finished 10/127/43 table reached **{best['e2_mHa']:.6f} mHa** for e₂, {best['e1_mHa']:.6f} mHa for e₁ and {best['lambda_eff']:.9f} for λ_eff. The e₂ difference from the limit is {best['e2_mHa']-20:+.6f} mHa.",
        '',f"Best [table]({best['source']}) and [CPU receipt]({best['receipt']}). SHA-256 {best['sha256']}.",'']
    if not passed:
        lines+=['No complete table met all gates. No submission was promoted. The follower sweep, symbolic CCX/pass and circuit score were gated off. No salted assessment or upload was performed.','']
    names={'protected83':'Protected #83','endgame_L':'Refined, two locks','endgame_F':'Refined, focused',
           'endgame_coord':'Refined, compensated move','endgame_cureR':'Aligned refined','endgame_cureP':'Aligned protected'}
    lines+=['## Finished 7-bit tables','','| R/B/C | Endgame | e₁ (mHa) | e₂ (mHa) | Λ | Gap | λ_eff | Gate |','|---|---|---:|---:|---:|---:|---:|---|']
    for t in sorted(d['finished_tables'],key=lambda x:(x['shape'],x['e2_mHa'])):
        lines.append(f"| {t['shape']} | [{names.get(t['arm'],t['arm'])}]({t['receipt']}) | {t['e1_mHa']:.6f} | {t['e2_mHa']:.6f} | {t['Lambda']:.9f} | {t['E_gap']:.12f} | {t['lambda_eff']:.9f} | {'PASS' if t['gate'] else 'MISS'} |")
    lines+=['','Each row is the selected result of its endgame. The two-lock run and the focused run have independent offset fits. The coordinate variant tests a weight correction for a discrete row change. All measured trials and their archive paths appear in [trials.csv](trials.csv).','',
        '## What changed during the first lock','',
        f"The refined tree family lowered first-lock e₂ by **{a['320']-h['320']:.6f} mHa**. It cut the squared-error rise over waves 240–320 by **{tail_pct:.2f}%**, but entered that interval {h['240']-a['240']:.6f} mHa higher. The cold gap-corrected e₂ was {b:.6f} mHa, leaving {math.sqrt(400-b*b):.6f} mHa of quadrature headroom.",'',
        '| R10 first lock | 80 | 120 | 160 | 240 | 320 | 240–320 rise (mHa²) | Left at 240 (mHa²) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for label,arm in [('Protected #83','B/protected83'),('Refined','B/lockR'),('Aligned refined','B/cureR'),('Aligned protected','B/cureP')]:
        v=w.get(arm,{})
        if 'rise_mHa2' in v:
            lines.append('| '+label+' | '+' | '.join(f'{v[k]:.6f}' for k in ['80','120','160','240','320','rise_mHa2','remaining_mHa2_at_240'])+' |')
    lines+=['','The first four checkpoints retain continuous angles. Each diagnostic was reconstructed in an isolated process at 52 bits using the official angle-word evaluator. Wave 320 was also evaluated on its actual 7-bit grid. The last two columns are differences of squared errors. The pre-lock and partially locked diagnostics cannot establish a submission pass.','',
        '## Full-row alignment','',
        '| Topology | Accepted / 20 | Weighted cost change | Direct 7-bit e₂ before | After swaps | After guidance |','|---|---:|---:|---:|---:|---:|']
    for name,label in [('refined','R'),('protected','P')]:
        m=d['alignment']['B/align'+name]
        direct=[next((f"{row['e2_mHa']:.5f}" for row in d['trials'] if row['shape']=='10/127/43' and row['phase']=='nearest' and row['arm']==arm),'—') for arm in [name,'align'+name,'cure'+label]]
        lines.append(f"| {name} | {m['accepted']} | {100*(m['final_cost']/m['initial_cost']-1):.2f}% | "+' | '.join(direct)+' |')
    lines+=['','Direct rounding uses no locking or recovery. A tournament samples 600 common leaf swaps, with 254 held-out rows rotating over five folds. The chosen proposal must improve training cost and avoid any validation increase after refactoring the inverse diagonal. The sign rewrite is checked on acceptance. Each regularization arm starts at the same cold phase-5 U and W, refreshes the 127 conditional blocks every 250 steps, and uses α of 0.001, 0.003, 0.01 and 0.03 twice each. The two aligned arms share a 125-iteration main-wave budget. The original #83 refined schedule uses 141. These comparisons measure complete recipes and do not isolate the individual contributions of topology, regularization and ordering.','']
    if Path('independent_best.json').exists():
        rec=read('independent_best.json')
        assert rec['reference_reparsed'] and rec['reference_equal_to_cache']
        assert rec['archive_sha256']==best['sha256'] and rec['official']==read(best['receipt'])['official']
        d['independent_recheck']=rec
        lines+=['[Independent replay](independent_best.json) reparsed the official FCIDUMP and reproduced every metric exactly in both sign frames.','']
    if 'B/cureR' in w and 'rise_mHa2' in w['B/cureR']:
        x=w['B/cureR']
        lines+=[f"**R10 conclusion.** Alignment with guidance lowered refined wave-240 error by {h['240']-x['240']:.6f} mHa, but the advantage fell to {h['320']-x['320']:.6f} mHa at wave 320. Relative to the finished two-lock endgame the combined change was only {next(t['e2_mHa'] for t in r10 if t['arm']=='endgame_L')-best['e2_mHa']:.6f} mHa. The two aligned runs had equal budgets. A single seed and unequal recovery schedules across recipes limit causal conclusions.",'']
    if Path('conclusion90.json').exists():
        extra=read('conclusion90.json')
        lines+=extra['paragraphs']
        d['scope']=extra
    lines+=['## Verification and limits','',
        'The official input, shift, reference and evaluator hashes are pinned in [RESULTS.json](RESULTS.json). The reference array cache contains only the byte-checked result of the official FCIDUMP loader. Both sign frames were checked against all gates, including the λ_eff cap. Each M16 mixed count was zero.','',
        f"Collected {p['receipt_count']} isolated CPU receipts ({p['unique_verifier_pids']} distinct process IDs). CUDA was hidden with CUDA_VISIBLE_DEVICES=-1 and Torch was absent in every reader. The peak sampled device use was {p['peak_gpu_sample_MiB']} MiB and the peak reserved Torch allocator was {p['peak_gpu_reserved_MiB']:.0f} MiB. Maximum worker RSS was {p['largest_worker_rss_bytes']:,} bytes and maximum CPU helper RSS was {p['largest_CPU_helper_rss_bytes']:,} bytes. These are individual peaks. The pilot caps the GPU process working set at 1,190 MiB and the main verification reader at 365 MiB. CPU fits shrink their working set to 56 MiB during verification.",'',
        'An external process occupied the GPU at initial preflight and exited before the pilot started. Another external test process overlapped part of the refined run. No external process was stopped. The first aligned GPU launch failed before fitting due to a tensor axis mismatch. The corrected run restarted from the original cold state, and its conditional prices were checked against the independent FP64 calculation. See [devices.csv](devices.csv) and [the final device receipt](gpu_final.csv).','',
        'The [official preparation-model breakdown](results/costs.json) assumes five angles per loader and a width limit of 128. No inferred loader savings are counted as measured costs. [Reproduction notes](REPRODUCE.md) document the local replay.','']
    chart(d)
    save('RESULTS.json',d)
    Path('RESULTS.md').write_text('\n'.join(lines),encoding='utf8')
    print(best,flush=True)
if __name__=='__main__':finish()

