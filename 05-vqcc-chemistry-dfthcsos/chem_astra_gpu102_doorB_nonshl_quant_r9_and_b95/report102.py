# SPDX-License-Identifier: Apache-2.0
"""Derive the evidence package from the fresh numerical replay."""
from gates102 import *
from chart102 import chart
import csv
def save(f,x):(D/f).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def count(f):return int(list(csv.reader((D/f).read_text().splitlines()))[1][1])
def main():
    audit=read(D/'audit102.json')
    g=assess()
    assert not g['transfer'] and not g['follower']
    b=decision()
    assert not b or not b['pass_gate']
    names={
        'SHL320':('SHL320','SHL320, published local grid at 137k'),
        'SHL64_native':('SHL64 native','64-wave probe, native'),
        'SHL64_refined':('SHL64 refined','64-wave probe, refined'),
        'SHL_refit':('SHL + 32 W','SHL320, 32 W cycles'),
        'SHL_match':('SHL + 50 W','SHL320, 50 W cycles'),
        'A_unif':('A · uniform','A, uniform periodic, native'),
        'A_weight':('A · weighted','A, stiffness weighted, refined'),
        'A_focus':('A · adaptive','A, adaptive periodic, native'),
        'B_ste':('B · STE','B, soft to STE, refined'),
        'C_A':('C on A','C, adaptive A start, CPU'),
        'C_B':('C on B','C, STE start, CPU'),
        'C_shlCPU':('C on SHL · CPU','C, direct SHL320 start, CPU'),
        'C_shl':('C on SHL · GPU','C, direct SHL320 start, GPU'),
        'D_cpu':('D · CPU check','D, shorter FP64 CPU check'),
        'C_Dcpu':('C on D · CPU','C, shorter D start, CPU'),
        'D_admm':('D · ADMM','D, ADMM, refined'),
        'C_D':('C on D','C, ADMM start, GPU')}
    cont=audit['continuous']
    ec=cont['r9']['e_c_mHa']
    old=cont['old9']['e_c_mHa']
    base=g['baseline_mHa']
    endpoints={}
    for key,(short,title) in names.items():
        p=audit['probes'].get(key) or audit['tables'].get(key)
        if not p: continue
        snapped=key not in audit['probes']
        src='old9' if key in ['SHL320','SHL_refit','SHL_match','C_shlCPU','C_shl'] else 'r9'
        x=cont[src]['e_c_mHa']
        file='table.npz' if snapped else None
        if key in audit['onecheck'] and audit['onecheck'][key]['official']['error_1']<p['official']['error_1']:
            p=audit['onecheck'][key];file='onecheck.npz'
        v=p['official']
        e2=1000*v['error_2']
        endpoints[key]=dict(short=short,title=title,source=src,e_c_mHa=x,e1_mHa=1000*v['error_1'] if snapped else None,e2_mHa=e2,tax_mHa2=e2*e2-x*x,headroom_mHa2=400-e2**2,
              gain_vs_SHL320_mHa=base-e2,passes=bool(p.get('passes',False)),path='runs/'+key+'/'+file if file else None,sha256=p['sha256'],official=v,
              one_body='integer words' if snapped else 'continuous eigenvectors')
    bpoints=sorted((v for k,v in cont.items() if k=='b95' or k.startswith('B95/')),key=lambda z:z['steps'])
    if b:assert [x['steps'] for x in bpoints]==[30000,45000,60000,75000,90000,100000]
    winner=g['winner']
    champ=endpoints[winner]
    m=endpoints['SHL_match'];c=endpoints['C_shlCPU']
    gain=m['e2_mHa']-c['e2_mHa']
    gain2=m['e2_mHa']**2-c['e2_mHa']**2
    word_fraction=gain2/(base**2-c['e2_mHa']**2)
    a=read(D/'screen_SHL.json')
    pairs=audit['pair_audits']['pairs_50000']
    pairs2=audit['pair_audits']['pairs_50000SHL_match']
    release=count('gpu_final.csv') if (D/'gpu_final.csv').exists() else None
    samples=(D/'slot.csv').read_text().splitlines() if (D/'slot.csv').exists() else []
    resources=dict(start_MiB=count('gpu_start.csv'),end_MiB=release,peak_sampled_MiB=audit['sampled_peak_MiB'],peak_allocator_MiB=audit['allocator_peak_MiB'],
        peak_working_set_MiB=audit['host_peak_bytes']/2**20,external_occupied_samples=sum(int(row.split(',')[-1])>0 for row in samples),
        overlap_during_STE=True,external_hold_observed_MiB=246,own_processes_only=True)
    ready=g['all_endpoints'] and b is not None
    verdict='NO-GO' if ready else 'INCOMPLETE'
    delta=dict(word_gain_mHa=gain,word_gain_mHa2=gain2,word_fraction_of_total_squared_gain=word_fraction,matched_cycles=50,
           deficit_to_20_mHa2=champ['e2_mHa']**2-400,deficit_to_19_7_mHa2=champ['e2_mHa']**2-19.7**2)
    result=dict(status='VERIFIED',verdict=verdict,certified=False,score=None,shape=[9,127,48],raw_FCIDUMP=audit['inputs']['FCIDUMP'],winner=winner,
        endpoints=endpoints,matched_ablation=delta,polish=audit['polish'],gates=g,
        control=dict(k227=cont['k227'],k227reset=cont['r11'],SHL1280=audit['probes']['SHL1280'],transfer_measured=False),
        B95=dict(trajectory=bpoints,gate=b),resources=resources,
        screens=dict(singles=a,pairs=pairs,matched_pairs=pairs2),kaggle_uploads=0,colab_units=0)
    save('RESULTS.json',result)
    chart(result)
    lines=['# Door B · Non-SHL quantization and the B95 gate','',
        f'**{verdict} for a sub-243M claim or Colab promotion.** The lowest measured two-body error was **{champ["e2_mHa"]:.6f} mHa** ({champ["title"]}). That misses 20 mHa by {champ["e2_mHa"]-20:.6f} mHa and would require another {delta["deficit_to_20_mHa2"]:.3f} mHa² reduction. No new table passed both chemistry gates. There is no new verified circuit score or submission.',
        '', '## Seven-bit results','',
        f'Using the original FCIDUMP and fixed shifts, the 212k state reproduced at {ec:.9f} mHa and the 137k state at {old:.9f} mHa. Tax is e₂² − e_c² in mHa² against the state that generated each grid. SHL320 and all its descendants use 137k. The other R9 results use 212k. Each new table has 1,219 addresses, with all 75 words per address stored in the signed range −32 through 31 modulo 128.','',
        '| Run | Start | e₁ (mHa) | e₂ (mHa) | Tax (mHa²) | 400 − e₂² (mHa²) |',
        '|---|---:|---:|---:|---:|---:|']
    for k,r in endpoints.items():
        title=r['title'] if r['path'] is None else '['+r['title']+']('+r['path'].replace('.npz','.json').replace('table.json','cpu.json')+')'
        e1=f'{r["e1_mHa"]:.6f}' if r['e1_mHa'] is not None else 'continuous'
        steps=cont[r['source']]['steps']//1000
        lines.append(f'| {title} | {steps}k | {e1} | {r["e2_mHa"]:.6f} | {r["tax_mHa2"]:.3f} | {r["headroom_mHa2"]:.3f} |')
    lines+=['','The initial SHL benchmarks have exact two-body words and continuous one-body eigenvectors. All new rows use the official integer-word evaluator. Where a separate one-body solve reduced e₁ without changing W or e₂, the table shows that receipt. The original measurements remain in audit102.json. No projection of loader cost enters the chemistry comparison.','',
       '## What reopening the grid bought','',
       f'* With the same 50 complete W cycles, SHL320 reached {m["e2_mHa"]:.9f} mHa with all words fixed and {c["e2_mHa"]:.9f} mHa with six unlocked sweeps. The additional reduction was **{gain:.9f} mHa**, or **{gain2:.6f} mHa²**. That is {100*word_fraction:.2f}% of the squared improvement over the supplied SHL320 endpoint.',
       f'* On the original grid, {a["improving"]:,} of {a["trials"]:,} single changes lowered the fixed-W residual. The stiffest improving word ranked {a["stiffest_rank"]:,} by current curvature. The sum of the best independent single improvement on each row was {a["sum_best_per_row_ignoring_interactions_mHa2"]:.6f} mHa². Cross terms make this a diagnostic only.',
       f'* The fixed-W screen ruled out every one of {pairs["trials"]:,} within-row pairs touching the stiffest 50,000 positions. The smallest lower bound on the cost increase was {pairs["min_bound_mHa2"]:.6f} mHa². The same check after 50 W cycles ruled out {pairs2["trials"]:,} pairs with a minimum bound of {pairs2["min_bound_mHa2"]:.6f} mHa². Both screens used all 16 increment combinations and checked 3,429 pairs directly. The rank is recomputed for the current W.',
       '* These are local, numerical results. They leave open changes across rows, changing W at the same time as a proposed jump, and different continuous basins. Equal row counts alone give no guarantee of equal tax. The historical 282–307 mHa² estimate is not the measured tax of these pinned baselines.',
       '', '## Scope and promotion','',
       f'The 1 mHa transfer threshold was {g["threshold_mHa"]:.9f} mHa. No tested method crossed it. The raw R11 controls gave {cont["k227"]["e_c_mHa"]:.9f} mHa for k227 and {cont["r11"]["e_c_mHa"]:.9f} mHa for k227reset. The latter was the SHL1280 seed. Its joint0_1 table re-evaluated to {audit["probes"]["SHL1280"]["e2_mHa"]:.9f} mHa. No new R11 transfer was measured. No dual-error R9 pass triggered the follower compiler, symbolic tests or the 48-to-45 reduction.',
       '', 'A, B and D use different schedules and budgets. Their comparison describes these executions only. Exact W refitting means a closed-form conditional optimum for each block per sweep. There is no claim of global optimality over all W or of an exhaustive search over every pair in the multi-pass optimizer. The exhaustive stiffness screen is a separate fixed-state calculation.',
       '', '## B95 continuity test','']
    if b:lines.append(f'**{b["decision"]} at 100k.** The continuous error was {b["e_c_mHa"]:.9f} mHa, {b["e_c_mHa"]-12.10:+.6f} mHa relative to the 12.10 pass criterion and {b["e_c_mHa"]-12.30:+.6f} mHa relative to the 12.30 hard stop. No 175k extension or B95 quantization was promoted.')
    else:lines.append('The 30k seed is verified. The 100k result is pending.')
    lines+=['','| Steps | Raw e_c (mHa) | State manifest SHA-256 |','|---:|---:|---|']
    for r in bpoints: lines.append(f'| {r["steps"]:,} | {r["e_c_mHa"]:.9f} | '+chr(96)+r['state_sha256']+chr(96)+' |')
    lines+=['','## Verification and resource limits','',f'VERIFIED refers to the raw numerical replay. The maximum measured process working set was {resources["peak_working_set_MiB"]:.3f} MiB, the peak allocator reservation {resources["peak_allocator_MiB"]:.0f} MiB and the largest sampled device usage {resources["peak_sampled_MiB"]} MiB. GPU memory was {resources["start_MiB"]} MiB at startup and {release} MiB in the final sample.',
       '', 'An unrelated Python job opened a GPU context during STE. It held 246 MiB after STE exited. Exclusive ownership could not be maintained during that overlap. The next GPU launch stopped at the idle check. CPU work continued with CUDA hidden. The external process was left untouched. The failed admission check is retained separately from successful training logs.',
       '', 'No WSL operation, circuit binary, Kaggle upload, external certification or Colab job was used. Reproduction instructions and the residual identity are in [REPRODUCE.md](REPRODUCE.md). See [full data](RESULTS.json), [independent audit](audit102.json), [the fixed-W pair screen](pairs_50000.json) and [the matched control](pairs_50000SHL_match.json).']
    (D/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    record=dict(discovery_id='D-CHEM-0041',title='Stiff SHL320 angles resist all one- and two-split local changes at fixed weights',
         source_run=D.name,status_tag='VERIFIED',parent_experiment_passed=False,component='quantizer',
         hypothesis='The extra cost of SHL320 can be recovered by revisiting early stiff angles with one or two integer word changes and alternating block refits.',
         mechanism='Evaluate low-rank residual changes on the exact signed chart. Use a spectral lower bound for pair moves touching the 50000 stiffest positions and compare reopened sweeps against a matched 50-cycle W-only control.',
         requires=['Cold R9 solver state','SHL320 grid f1e85a2b7dd843fe31866328e135981f99915d28e6990889b00140453e9ce7ec','Unmodified raw FCIDUMP evaluator'],
         provides=['Exact conditional rank-C solver','Sign-safe discrete coordinate sweeps','Fixed-W sensitivity screens','Raw integer-table replay'],
         incompatible_with=['Treating a one-row screen as a global impossibility proof','Attributing W-only recovery to discrete word changes'],
         relaxes_assumptions=['Permanent freezing of early words','Unchanging W across passes'],
         resource_delta=dict(score=None,ccx=None,qubits=None,chemistry_pass=False,**delta),
         assumptions=['The initial and refitted W are held separately fixed for the pair screens.','The stiffness order is computed from the current carrier and split amplitude.','FP64 eigensolver and sign-safe tree tolerances are numerical.'],
         evidence=dict(report='RESULTS.md',audit=sha(D/'audit102.json'),data=sha(D/'RESULTS.json'),screens=[pairs,pairs2],best_r9_e2_mHa=champ['e2_mHa'],B95=b,resources=resources),
         counterexamples=['Lowering the continuous error does not guarantee a lower discrete endpoint.','Some soft angle changes still lower the loss.'],
         implementation_patch=['refit102.py','polish102.py','polishcpu102.py','screen102.py','pairs102.py','audit102.py'],
         reproduction_command='pwsh -NoProfile -File ./verify102.ps1',
         unresolved_questions=['Can proposals that change the local W block jointly with multiple rows bypass the fixed-weight barriers?','Can an alternative cold factorization produce a more favorable discrete basin?'])
    save('discovery.json',record)
    print(verdict,winner,champ['e2_mHa'],delta,b)
if __name__=='__main__':main()
