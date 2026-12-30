# SPDX-License-Identifier: Apache-2.0
"""Markdown, JSON, decision record and chart data. No synthetic chemical predictions."""
from report92 import *
from collections import defaultdict
def values(z):
    return f"{z['e1_mHa']:.6f} / {z['e2_mHa']:.6f} / {z['lambda_eff']:.9f}"
def label(r):
    s=r['shape']
    kind=r['kind']
    n=r['d_or_r_or_m']
    return s+' '+(f"local L{r['L16']} d{n}" if kind=='local' else f'P_LSB r{n} m{30-n}' if kind=='plant' else '#85 m16 L12')
def unit(r):return '+'.join(map(str,r['ccx']))
def publish():
    d=collect()
    a=read('audit.json');span=read('span.json')
    assert a['errors']==0 and a['tables']==len(d['pilot2'])
    rows=d['pilot2']
    best=d['independent_best']
    ctrl=d['imported_two_lock_control']
    primary=[r for r in rows if r['variant']=='joint' and r['stage']=='primary']
    assert len(primary)==22
    by_name={(r['trial'],r['stage']):r for r in rows}
    pairs=[]
    for r in primary:
        key=(r['trial']+'_seq','primary')
        if key in by_name:
            alt=by_name[key]
            pairs.append(dict(joint=r,terminal_first=alt,de2_mHa=r['e2_mHa']-alt['e2_mHa']))
    assert len(pairs)==6
    grouped=defaultdict(list)
    for r in rows:
        if r['variant']!='frozen B14':grouped[(label(r),r['locks'])].append(r)
    def select(group):
        return min(group,key=lambda r:(not r['passed'],r['lambda_eff']>46.935,max(r['e1_mHa'],r['e2_mHa']),r['stage']))
    selected=[select(g) for k,g in sorted(grouped.items())]
    assert len(selected)==22
    local=[r for r in selected if r['kind']=='local']
    one=select([r for r in local if r['locks']==1])
    two=select([r for r in selected if r['locks']==2])
    choices=[r for r in rows if r['passed'] and 'full_ccx' in r and r['stage'].endswith('_gauge')]
    assert min(choices,key=lambda r:r['projected_score'])['sha256']==best['sha256']
    assert len(choices)>=3
    win=next(r for r in choices if r['kind']=='local')
    raw=read('raw_replays.json')
    assert all(any(e['sha256']==r['sha256'] and e['metrics_equal_exactly'] for e in raw['records']) for r in rows if r['passed'])
    assert win['ccx']==[132] and win['width']==99 and win['all_loaders'][0]==286
    d['strongest_local_terminal']=win
    d['raw_replay_receipt']='raw_replays.json'
    proj=d['projected_budget']
    floors=[r for r in span['records'] if '/local_' in r['table'] and ('_2/' in r['table'] or '_2_' in r['table'])]
    assert len(floors)==12 and all(row['span_mHa']>20 for row in floors)
    fl=min(floors,key=lambda r:r['span_mHa'])
    lo,hi=min(r['span_mHa'] for r in floors),max(r['span_mHa'] for r in floors)
    d.update(paired_controls=pairs,best_by_setting=selected,verified_span=span['records'],verified_local_two_lock_span_range_mHa=[lo,hi],
        replay_summary={k:v for k,v in a.items() if k not in ('records','external_control')},
        colab=dict(decision='NO-GO for 12-14 locks',champion='#89',
            research_priority='11/127/37, J=5, m=16, L=12, terminal XOR comparison and constrained re-opening',
            positive_control='#85 V9 on 11/127/42',warm='continuous gap_corrected U,W from #78 or #60, same guide tree and permutation',
            gate='Two adjacent full-grid locks must beat or match frozen terminal, pass both errors below 19.6 mHa and meet lambda, gap, width, phases and pass budget before 4, then 8, then 12-14.',
            max_pass_ccx_at_230M_37=2830,max_pass_ccx_at_195M_37=1909))
    d['colab']['terminal_control']='11/127/42 D26 L8 d80 132 CCX. Reproduce exact B14 for the local control. Keep the two-lock local cases gated.'
    save('RESULTS.json',d)
    certified=d['certified_reference']
    hardware=d['hardware']
    local_pass=sum(r['passed'] for r in local)
    fresh_two=sum(r['passed'] and r['locks']==2 for r in selected)
    md=[]
    add=md.append
    add('# V8-OMEGA · FeMoCo76o113e · RTX 5050 pilot 92\n')
    add(f"**A 132-CCX terminal transition passed on 11/127/42.** D26 local L16=8, d=80 used 99 local qubits and no bank patch. Its [full table]({win['archive']}) gave e₁ **{win['e1_mHa']:.6f} mHa**, e₂ **{win['e2_mHa']:.6f} mHa** and λ_eff **{win['lambda_eff']:.9f}**. The second adjacent lock failed.\n")
    add('**Hold the 12–14 follower campaign. Keep #89.** No new two-lock fit cleared the expansion gate. '
        f"The closest fresh pair was {label(two)} at **{values(two)}**. The previously trained #85 control does pass the chemistry gate, with only 0.007439 mHa of two-body margin.\n")
    add(f"**CERTIFIED · inherited #89** scored {certified['score']:,.8f} in three official runs ({certified['shots']:,} shots). Its submission-table hash and summary were checked locally. "
        f"**VERIFIED · this pilot** includes CPU chemistry and gate replay. The lowest modeled cost from a new passing table uses **{best['full_ccx']:,} CCX/pass**. "
        f"**PROJECTED** at its measured normalization and Q, that gives **{best['projected_score']/1e6:.6f}M**. No new certification, uploads or submission packaging took place.\n")
    add('[All trials](trials.csv) · [Machine-readable results](RESULTS.json) · [Trajectory](trajectory.csv) · [Best raw replay](independent_best.json) · [Circuit replay](audit.json) · [Budget arithmetic](budgets.csv) · [Reproduction](REPRODUCE.md)\n')
    add('[Comparison chart](comparison.html) · [Raw replay of each passing archive](raw_replays.json) · [Experiment schedule](replay92.ps1)\n')
    add('## VERIFIED · 1A, unrestricted orbital signs\n')
    add('All 1,397 rows start from the #78 continuous 37-copy solution. Weighted spherical clustering acts on absolute components. Given each template, the starting signs maximize overlap. The chart shares unit magnitudes and averages signed tangent gradients. A group Gram factor W Wᵀ keeps weights PSD. Every 500 steps, the search prices all single-orbital sign flips, takes the best negative proposal per row and accepts a batch only after a full FP64 decrease. Class membership stays fixed. All 76 one-body eigenvectors are recomputed without quantization. e₁ is a reconstruction check here.\n')
    add('| M | GPU steps | Sign changes | End e_c | End λ_eff | After PSD e_c | After PSD λ_eff | Fixed-span floor |')
    add('|---:|---:|---:|---:|---:|---:|---:|---:|')
    for v,w in zip(d['pilot1'][::2],d['pilot1'][1::2]):
        add(f"| {v['M']} | {v['steps']:,} | {v['flips']:,} | [{v['e2_mHa']:.6f}]({v['receipt']}) | {v['lambda_eff']:.9f} | [{w['e2_mHa']:.6f}]({w['receipt']}) | {w['lambda_eff']:.9f} | {w['fixed_span_mHa']:.6f} |")
    add('\nAll error values are mHa after gap correction unless marked raw. The second fit solves the conditional rank-C PSD problem exactly per ρ for 12 sweeps before retraction. Its normalization worsens. The packed trajectories retain step zero and every 500 steps. The 15 mHa gate stayed shut, so no affine training or projector-rank admission test followed.\n')
    add('**Scope of the negative result.** Let P stack the isometrically packed projectors and Q span the columns of Pᵀ. The unrestricted nearest matrix with both sides in this span is Q(Qᵀ M Q)Qᵀ. Its residual lower-bounds the error for every W at the measured U. This is floating-point evidence for fixed directions. A local fit supplies an upper bound on the best attainable error. Other class assignments, templates and signs remain unexcluded.\n')
    add('**PROJECTED · A1.** Council 2’s separate synthetic J=15 circuits cost 205 × 5 and 332 × 5 CCX with 126 local qubits and Q=475. Their modeled scores are 189.23M and 217.54M at the council normalization. The unrestricted fits use neither the required address-indexed class map nor an affine sign map, so those prices cannot be attached to these checkpoints.\n')
    add('## VERIFIED · Seven-bit controls\n')
    add('The gate requires e₁ and e₂ ≤20.0 mHa, λ_eff ≤46.935, Λ >49 and a valid gap above 3.914898 Ha and at most 2Λ. Every seven-bit receipt below evaluates all addresses with the unmodified official angle-word evaluator in a separate CPU process. All links point to exact receipts. Values in the following tables are **e₁ / e₂ / λ_eff**.\n')
    add('| Cold source | Shape | Continuous e_c | Grid e₁ / e₂ / λ_eff | Q | T_nl |')
    add('|---|---|---:|---|---:|---:|')
    for c,b in d['baseline'].items():
        v=b['table'];r=v['resources']
        add(f"| {'#60' if c=='24' else '#78'} | {'/'.join(map(str,v['shape']))} | {get(b['continuous'])['e2_mHa']:.6f} | [{values(get(v))}](baseline_{c}.json) | {r['Q']} | {r['T_nl']} |")
    add('\n## VERIFIED · Best measured result per setting\n')
    add('Each cell links to a complete seven-bit table receipt. A ✓ requires all gates together. CCX counts apply to the actual locked transitions only. The table shows the strongest joint version at each setting, including extra work. Selection favors a pass, then the λ cap, then the smaller maximum error. Fixed-budget results follow separately.\n')
    add('| Code and shape | B14 | B13 + B14 | CCX one / pair | Peak local Q |')
    add('|---|---|---|---:|---:|')
    def cell(r):return f"[{values(r)}]({r['receipt']})"+(' ✓' if r['passed'] else '')
    for first,second in zip(selected[::2],selected[1::2]):
        assert label(first)==label(second) and first['locks']==1 and second['locks']==2
        add(f"| {label(first)} | {cell(first)} | {cell(second)} | {unit(first)} / {unit(second)} | {max(first['width'],second['width'])} |")
    add(f"\n**Imported positive control.** The archived #85 V9 42-copy table independently reproduced [{values(ctrl)}]({ctrl['receipt']}) with {unit(ctrl)} CCX and Q_local={ctrl['width']}. No optimizer reads this archive. It misses the stricter scaling threshold. Fresh two-lock chemistry passes in the 11 settings above total {fresh_two}. No 4–8 lock run qualified.\n")
    add(f"**Local bank result.** The strongest 132/247-class trial across the one-lock local settings was {label(one)} at {cell(one)}. "
        f"The numerical span floors for all {len(floors)} two-lock local dictionaries, including lower budgets, swaps and frozen controls, range from [{lo:.6f} to {hi:.6f} mHa](span.json). Even unrestricted cross-group weights cannot repair these fixed dictionaries. Reopen directions or change the address code. This inference is specific to the measured rows.\n")
    add(f"**What changed on the 132-CCX fit.** Repricing potential row exchanges reduced initial projection cost. Five further recovery passes reopened the legal deltas and refit the free prefix, W and offsets. Two-coordinate edits on the one-body prefix and gap-tangent offset changes gave the passing result. A sixth pass independently continued the same checkpoint to a second pass without the paired one-body edit. Both share the same starting run. [Raw replays](raw_replays.json) cover every passing table and the A1 endpoints. The 42-copy full circuit costs {win['full_ccx']:,} CCX/pass. Only B14 costs 132. Assuming the same price on all fourteen followers with B0=286 would project to {46.935*407*(6935+2*(286+14*132))/1e6:.3f}M.\n")
    mx=d['mixed_extension']
    assert not mx['passed']
    add(f"**VERIFIED · mixed follow-up.** We continued the passing d80 table on CPU, held D14 fixed and added #85 m16 L12 at B13. The [independent receipt]({mx['receipt']}) gives {values(mx)} at [{unit(mx)} CCX](mixed/recovery.json), with a fixed-span floor of {mx['span_mHa']:.6f} mHa. This separate diagnostic missed the gates. **PROJECTED** six isolated local locks and eight #85 locks with B0=286 would cost 2,542/pass or 229.593M at the normalization cap. The tested mixed pair gives no basis to promote that schedule.\n")
    add('## VERIFIED · Matched comparison\n')
    add('Both fits use identical continuous U, W, offsets, tree, address permutation, quantized guide, stiffness, code and training budget. The sequential arm fits B14 first and freezes that XOR while extending to B13. The joint arm can choose both together. Δ is joint minus sequential e₂ in mHa. A negative value favors joint. The comparison excludes all later recovery passes.\n')
    add('| Code and shape | Joint B13 + B14 | Frozen B14 | Δe₂ |')
    add('|---|---|---|---:|')
    for p in pairs:add(f"| {label(p['joint'])} | {cell(p['joint'])} | {cell(p['terminal_first'])} | {p['de2_mHa']:+.5f} |")
    add('\nJoint fitting reduced e₂ in four of six matched pairs. The largest reversal came on 28/63/24 at d=186. Holding the terminal XOR fixed reduced e₂ there by 21.378 mHa. Both methods remained well above the limit. The separately tested repriced swaps narrow this gap, and they use a different initialization budget.\n')
    add('### Same initial budget, all settings\n')
    add('| Code and shape | Terminal only | Adjacent pair |')
    add('|---|---|---|')
    for r in sorted([v for v in primary if v['locks']==1],key=label):
        v=next(v for v in primary if label(v)==label(r) and v['locks']==2)
        add(f"| {label(r)} | {cell(r)} | {cell(v)} |")
    add('\n**Training choices.** Terminal-only measurements precede the corresponding adjacent tests. The latter are independent diagnostics even after a terminal miss. They restart from the same converged factors. The guide is the passing grid for each shape. We commute disjoint terminal leaves into five triples to reduce simultaneous stiffness. Row changes stay within a single ρ or within one-body rows. The seed includes a factor permutation and a reciprocal sign-frame check. The GPU begins at the continuous error, takes 24 unconstrained chart steps and 180 steps with the exact legal suffix. For closure it uses a strong prior from the known grid, with 91% of prefix entries pinned by stiffness. It keeps 16% of the free angular displacement and 5.5% of the weight displacement. The next 160 guide steps, two straight-through proposals and twelve re-lock waves give a budget of 746 accepted steps. The solver uses packed 2,926 × 2,926 residuals, periodic FP64 anchors and exact FP64 acceptance for straight-through changes. CPU recovery uses 94 and 104 joint weight / offset iterations around nine discrete sweeps, then copy rotations. Early line-search exits and accepted edits are in each recovery file.\n')
    add('**Extra recovery.** Repriced swaps revisit low-bit costs across 32-address blocks. For two transitions the improved initializer eliminates unfinished low bits and prices the two current planes together by Walsh correlations. Deep runs add two weight fits and 16 sweeps. Reopening fits can change the legal deltas themselves using both physical adjoints. Only the trials shown in the ledger received these follow-ups. The grid guide is part of the warm start, so the results measure a guided continuation from previous cold runs.\n')
    add('**Encoding.** All one-body addresses, including 64–75, share the same code as two-body addresses 76–79. There is no patch or free bank. D26 uses 32-address parents, two child banks and bit-specific low masks. Offsets are shared within a parent. The product (u⊕q)(v⊕p) contributes two mixed terms after pure terms are removed. A singleton tail at address 1472 cannot have d independent columns when d exceeds 30. d denotes the full-bank coefficient budget. The recovered tail uses the exact terminal path and the trace includes its cost. Pure-high P_LSB has no support on bits 3–5. It plants r independent checks on the physical words, repeated within each 16-row bank and across all locked nodes. Its L12 construction uses eight nonlinear low monomials, 80−r high products and six writes per kernel coordinate. #85 uses a dense 16-dimensional kernel with three low parity checks. All quoted prices include phase cleanup by HMR and conditional CZ.\n')
    add('## VERIFIED loaders and PROJECTED full scores\n')
    add('| Shape and version | Full pass CCX | B0 | Final CCX | Peak local Q | Projected score |')
    add('|---|---:|---:|---:|---:|---:|')
    for r in sorted(choices,key=lambda z:z['projected_score']):
        add(f"| [{label(r)}]({r['archive']}) | [{r['full_ccx']:,}]({r['full_proof']}) | {r['all_loaders'][0]} | {unit(r)} | {r['max_q']} | {r['projected_score']/1e6:.6f}M |")
    add(f"\nThe selected [table]({best['archive']}) has SHA-256 \u0060{best['sha256']}\u0060. Its [independent replay](independent_best.json) exactly matches the original metrics. Replanting the high sign gauge repairs prefix drift without changing the locked words. The ledger also keeps the slower ungauged full-pass controls. The gate-level simulator verified both directions, every address, selection, scratch and every linear phase coefficient. It checked {a['directed_locked']:,} directed locked steps and separately {a['directed_full']:,} full-pass steps. Repeated trials share data. These are replay counts, not independent samples.\n")
    add('The last 16-address bank contains one valid address on 11/127. Its active-mask ranks are 15 for d=30 and 25 for d=80. The full banks have the requested d. On 28/63 every child bank is complete. These counts describe the fitted code, not an optimality certificate.\n')
    add('### PROJECTED thresholds at λ_eff = 46.935\n')
    add('Score = λ_eff × Q × (T_nl + 2 × CCX/pass). The pass cap is the largest integer satisfying the strict target. B0 is an observed construction on one table. Its transfer to another table is hypothetical. The 12-lock case assumes two additional 276-CCX leaders. The entries are integer ceilings on a uniform follower price.\n')
    add('| Shape | Target | Pass cap | B0 | 14 followers | 12 followers |')
    add('|---|---:|---:|---:|---:|---:|')
    for p in proj:
        if p['target']==243000000 or (p['target']==243730000 and p['c']!=24):continue
        add(f"| {'/'.join(map(str,d['baseline'][str(p['c'])]['table']['shape']))} | {p['target']/1e6:g}M | {p['cap']} | {p['B0']} | {p['max_flat_14']} | {p['max_flat_12']} |")
    add('\nAt 37 copies, 287 + 14 × 183 gives 230.708M. Even perfect chemical transfer at 132 gives 203.564M. Getting below 195M needs 115 CCX per uniform follower at that B0. On 28/63/24 the tempting 3,705/pass assumes B0 also costs 247. For 243.73M the actual budget with 14 × 247 leaves **257** for B0. An uncompressed D26 first batch on the #60 control [replayed at 562](control26.json). This is one construction, not a lower bound. Combining it with 14 × 247 would give 254.892M. No full 247-CCX-loader chemistry pass was obtained.\n')
    add('## PROJECTED · V8-OMEGA build specification for Colab\n')
    add('**Decision.** Approve only a two-lock research job. Use the 42-copy local B14 as a regression fixture. The 37-copy m16 L12 code is the starting point for the cost target. Replacing one 183-CCX follower with a 132-CCX follower on 37 copies would yield 2,798/pass and 228.769M. The measured 37-copy local fit misses e₂ and the mixed 42-copy fit misses both errors. Neither schedule is ready for deployment.\n')
    add('1. **Start with a two-lock recovery job.** Keep #89 as the release. Use the #78 11/127/37 continuous state, same guide tree and 16-address gauge, and m16 L12 as the chemistry control. Reproduce the imported #85 V9 on 42 copies as a separate positive control. Keep the 128/256 sign template search and the sampled D26 two-lock dictionaries out of the scaling queue.\n2. **Train jointly.** Port the process cap and mutex wrappers to Linux. Rebuild the C++ libraries, replace native Windows loading with shared-object loading and retain the independent CPU reader. Cache the pinned raw reference, then train in packed coordinates with FP64 anchors and TF32 off. Alternate exact code projection, prefix hardening, W / offset fitting and legal delta re-opening. Optimize multiple seeds in serial first. Preserve the same tree, row permutation, guide and number of gradient evaluations in the frozen comparison.\n3. **Price before scaling.** At 37 copies the 230M cap is 2,830/pass. With B0=287, fourteen 183-CCX followers exceed it by 19 CCX. The compiler must remove at least 19 more CCX across that pass. For 195M target ≤1,909/pass. Count the emitted B0 and every unlocked batch. Keep the shared one-body code and a zero patch budget. Require local Q ≤128, no rotations and complete bidirectional phase replay.\n4. **Gate every transition.** Start at B14 and reopen B13+B14 together. Admit a 4-lock trial only if both full-grid errors are below 19.6 mHa, λ_eff ≤46.935, Λ and the gap are valid, the joint run matches or beats the frozen control and the full modeled budget works. Rerun after each gap correction. Apply the same gate at 4 and 8 before 12–14. Reparse raw FCIDUMP on every promoted table. This is a build specification. No cloud run was launched.\n')
    add(f"## Resource record\n\n{hardware['completed_gpu_jobs']} completed serial GPU jobs. Maximum boundary reading {hardware['peak_gpu_sample_MiB']} MiB, peak allocator reservation {hardware['peak_cuda_reserved_MiB']:.0f} MiB, maximum recorded process working set {hardware['peak_process_bytes']:,} bytes. The sampling interval does not establish a continuous system-wide VRAM maximum. [Final device reading](gpu_final.csv) was 0 MiB. A tensor-shape error stopped the first #85 attempt before a table was written. It was corrected and the run restarted. Its log stays outside the trial count. [Input hashes](source_pins.json) and [checksums](SHA256SUMS.txt) accompany the stored evidence.\n")
    add('The council P_LSB source file changed after extraction. The only function used from it, build_cross_lsb_rref, was compared line for line after newline normalization and matched the retained implementation. The [audit](audit.json) keeps the original and updated file hashes and the exact function hash.\n')
    (W/'RESULTS.md').write_text('\n'.join(md),encoding='utf8')
    discovery=dict(discovery_id='D-CHEM-0028',title='Verified 132-CCX FeMoCo terminal lock and fixed-projector limits on adjacent locks',
        source_run='sota_strike/chem_astra_gpu92_v8omega_pilot/RESULTS.json',status_tag='VERIFIED',parent_experiment_passed=False,
        hypothesis='Low cost at one terminal transition will survive joint coupling of two adjacent transitions at the same bank width.',
        mechanism='Warm continuous U,W with joint signed endpoint projection, legal row swaps, packed residuals, repeated W and offset refits and independent bit-sliced replay. Orthogonal projection tests whether a fixed set of orbital projectors could be rescued by any weighting.',
        component='unified_solver',requires=['cold #78 or #60 factors and matching grid','full 7-bit fixed-shift check','M16 gauge','unmodified CPU vector and angle evaluator'],
        provides=['fixed_dictionary_span_screen','costed_conditional_joint_projection','no_patch_mixed_bank','matched_frozen_B14'],
        incompatible_with=['claiming isolated terminal cost for every loader','automatic promotion to 12-14 locks','infeasibility claims from local optimization'],
        relaxes_assumptions=['independent sign oracle in the continuous A1 screen','joint low-bit and terminal endpoint decisions'],
        resource_delta=dict(best_new_passCCX=best['full_ccx'],certified_reference_passCCX=3817,delta=best['full_ccx']-3817,min_local_two_lock_span_mHa=lo,
            adjacent_best=values(two),terminal_local_best=values(one),patch_CCX=0),
        assumptions=['fixed cold bases and specified guide continuation','float64 numerical lower bounds only for fixed U','same stopping budget for the matched comparison'],
        evidence=['RESULTS.json','audit.json','trials.csv','span.json','independent_best.json','control85/cpu.json'],
        counterexamples=['Imported #85 passes both locks on 42 copies but e2 exceeds 19.6 mHa.',f'{len(floors)} local two-lock measured dictionaries have span residuals at least {lo:.6f} mHa.'],
        implementation_patch='codes92.py, train92.py, recover92.py, reopen92.py and sequential92.py',
        reproduction_command='powershell -NoProfile -File replay92.ps1 in a fresh source-only directory as documented in REPRODUCE.md',
        unresolved_questions=['Can a new 37-copy two-lock code reach 19.6 mHa below 182 CCX per follower?', 'Can the class assignment and affine twists reach the 15 mHa continuous threshold with a different search?'])
    discovery['resource_delta'].update(terminal_CCX=132,terminal_width=99,local_42_full_pass=3998,
        local_42_table_sha256=win['sha256'],local_42_mixed_ccx=mx['ccx'],mixed_values=values(mx))
    discovery['evidence'].extend(['raw_replays.json','mixed/recovery.json',win['proof'],win['full_proof']])
    discovery['provides'].append('joint_gate_pass_for_d80_terminal_on_11_127_42')
    save('discovery.json',discovery)
    print('published',len(rows),'tables,',len(primary),'primary comparisons,',len(pairs),'matched pairs')
if __name__=='__main__':publish()
