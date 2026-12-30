# SPDX-License-Identifier: Apache-2.0
from data96 import *
r=read('RESULTS.json')
b=r['best'];c=b['symbolic'];d=r['verdicts'];v=b['official']
s=r['stage1'];t=r['stage2'];ref=r['historical83']
grid=t['SHL320_deep'];early=t['SHL1280_early']
rows=r['stage3'];real=[a for a in rows if a['cohort']=='arms']
champ=next(a for a in rows if a['sha256']==b['sha256'])
winner=min((a for a in real if a['passes']),key=lambda z:z['projected_score'],default=None)
proof=read('proof_best.json')
trajectory=r['winner_continuation']
a=[]
add=a.append
def desc(rule):
    return ' · '.join(f"B{j} "+({'local':'d80','omega':'L12'}.get(m,'m'+str(m))) for j,m in rule.items())
add('# FeMoCo76o113e · Astra 96')
add(f"""**PROJECTED · {b['projected_score']:,.2f}** on the locally verified {b['cohort']}/{b['arm']} table. This is {r['improvement_vs_89']:,.2f} ({r['improvement_pct']:.4f}%) below the historical incumbent. The sub-260M target was {'reached' if b['projected_score']<260e6 else 'missed'}. The sub-253M stretch target was {'reached' if b['projected_score']<253e6 else 'missed'}.

**VERIFIED ·** At 11/127/37, the unmodified angle-word evaluator returned e₁ {1000*v['error_1']:.9f} mHa, e₂ {1000*v['error_2']:.9f} mHa, Λ {v['Lambda']:.12f}, E_gap {v['E_gap']:.12f} and λ_eff {v['lambda_eff']:.12f}. The independent raw parse exactly reproduced all recorded metrics. The error margins to 20 mHa are {20-1000*v['error_1']:.6f} and {20-1000*v['error_2']:.6f} mHa respectively.

The actual 15 symbolic traces use {c['ccx']:,} CCX per pass. The local score model gives (6,439 + 2 × {c['ccx']:,}) × 405 × {v['lambda_eff']:.12f}. Every traced load was checked on 1,473 valid addresses in both directions. Each decoder covered 44,190 directed cases. There were 90 rejections in 90 mutations, peak width {c['max_nq']}, no Z_POW and zero HMR phase or scratch residual. See [the trace index](proof_best.json), [the fresh CPU replay](independent_best.json) and [the exported table](best_submission.npz).

The winning follower positions are {desc(champ['batches'])}. The measured CCX counts in B0 through B14 order are {', '.join(map(str,champ['measured_schedule']))}. At this exact normalization and shape, a sub-260M score requires at most {d['max_integer_ccx_for_strict_target_millions_at_fixed_lambda']['260']:,} CCX. The remaining gap is {c['ccx']-d['max_integer_ccx_for_strict_target_millions_at_fixed_lambda']['260']} CCX. Reaching the nominal 3,668 CCX for this placement would still miss the target.

On the same words, [copy scaling]({trajectory['scaling_receipt']}) reduced λ_eff from {trajectory['pre_scaling']['official']['lambda_eff']:.9f} to {trajectory['selected_scaling']['official']['lambda_eff']:.9f}. The final coefficient and offset fit reached {v['lambda_eff']:.9f}, above the proposed 46.916–46.921 range. The 132-CCX terminal was realized in B3fit and B3joint. Their whole-table scores exceeded the score of the three-L12 design.

The table SHA-256 is `{b['sha256']}`. The angle-word SHA-256 is `{c['word_sha256']}`.

**CERTIFIED · Historical reference only.** The three supplied #89 verification records report PASS and 267,477,822.73494348 with 3,817 CCX/pass. Their file digests are identical. [Reference pins](references96.json) identify the source files. This local run did not perform official assessment, submit work or launch cloud resources.""")
add('## Continuous depth · VERIFIED')
add('The #83 refined manifest, all source arrays and the #95 signed branch were hash-checked. The 77k receipt matched exactly when recomputed. The new 60k continuation preserved L-BFGS memory between snapshots and used β = 10⁻⁵, γ = 0 and signed W. The table gives CPU vector results after gap retraction and 140 copy rotations.')
add(f"A second [raw vector replay](raw_vectors96.json) reconstructed {r['vector_check']['endpoints']} saved continuous and locking endpoints. Every field returned by evaluate_dfthc_vectors was identical to its original receipt.")
add('| Steps | e_c (mHa) | Λ | E_gap | λ_eff | Drop (mHa) |\n|---:|---:|---:|---:|---:|---:|')
for i,x in enumerate(s['continuous']):
    m=x['official'];change='—' if not i else f"{s['reduction_per_15k'][i-1]:.6f}"
    a[-1]+=f"\n| {x['steps']:,} | {x['e_c_mHa']:.9f} | {m['Lambda']:.9f} | {m['E_gap']:.9f} | {m['lambda_eff']:.9f} | {change} |"
add(f"""The 60k extension recovered {s['recovered_mHa2']:.4f} mHa². Marginal gains decreased at each 15k interval. The 122k and 127k results ({s['continuous'][3]['e_c_mHa']:.6f} and {s['branches'][0]['e_c_mHa']:.6f} mHa) bracket the 124k budget for which the three forecasts were 11.41, 11.65 and 11.99 mHa. Both measurements beat all three values. No 124k sample was taken. Five points from one trajectory cannot identify a long-run error floor.""")
add('| State | γ in final segment | e_c (mHa) | 64-wave e₂ (mHa) |\n|---|---:|---:|---:|')
for x in s['branches'][1:]:
    a[-1]+=f"\n| {x['folder']} | {x['gamma']:.7g} | {x['e_c_mHa']:.6f} | {x['probe64_mHa']:.6f} |"
add('The paired 137k reset and flat runs share the 127k checkpoint and both reset optimizer history. The 147k polish starts at the uninterrupted 137k state. Both long schedules used the winning reset state, selected solely on unshifted probe e₂ before the main lock trials.')
add('## Matched 7-bit locking · VERIFIED')
add(f"""Both schedules use the same refined tree, physical 16-address sign gauge at readback and β. The 1,144-wave pilot used 984 waves through 11,182 locked entries and 160 more to closure. It spent 113,808 steps on the first segment versus 30,480 for SHL320 ({t['prefix_step_ratio']:.2f}×). The full runs accepted 127,178 and 37,720 steps respectively. The early schedule took {t['matched_runtime_seconds']['SHL1280_early']/60:.2f} minutes versus {t['matched_runtime_seconds']['SHL320_deep']/60:.2f} on this laptop. This comparison varies wave spacing and compute together.""")
add('| Locked | #83 fit | 320 wave | 320 fit | 320 CPU e₂ | Early wave | Early fit | Early CPU e₂ |\n|---:|---:|---:|---:|---:|---:|---:|---:|')
for old,i,j in zip(t['reference83_lock_ledger'],grid,early):
    a[-1]+=f"\n| {i['locked']:,} | {old['fit_mHa']:.6f} | {i['wave']} | {i['fit_mHa']:.6f} | {i['e2_mHa']:.6f} | {j['wave']} | {j['fit_mHa']:.6f} | {j['e2_mHa']:.6f} |"
add(f"""All errors are mHa. Fit denotes the dual-shifted target used in #83's original ledger. CPU e₂ denotes the original unshifted two-body error. Intermediate vector measurements keep still-unlocked coordinates continuous. At 11,182 entries, the 17.6 fit gate passed in both runs. The measured early-wave advantage on this target was {grid[3]['fit_mHa']-early[3]['fit_mHa']:.6f} mHa.

Headroom is 400 − e₂² in mHa². The old first grid retained {400-ref['rounds']['SHL320']**2:.4f}. The deeper SHL320 grid retained {grid[-1]['headroom']:.4f}, a gain of {t['headroom_gain_320_vs_83_first_mHa2']:.4f} over the historical first grid. The denser grid retained {early[-1]['headroom']:.4f}, an additional {t['headroom_gain_mHa2']:.4f}. Its excess squared error relative to the selected continuous state was {t['extra_quant_fraction']:.4%} of the matched baseline. The measured wave gain falls short of the projected 20–47 mHa². The comparison with #83 also includes the change in the continuous optimization path.

Relock 2 and focus produced {t['post']['errors']['relock2']:.6f} and {t['post']['errors']['focus']:.6f} mHa. The endgame started from {t['post']['winner']}. The best passing joint refit gave {t['endgame_e2_mHa']:.6f} mHa and {t['headroom_final_mHa2']:.4f} mHa², a gain of {t['headroom_gain_vs83_final_mHa2']:.4f} over the earlier endgame at {ref['endgame']['error_2']*1000:.6f} mHa. Passing each two-body checkpoint alone does not establish one-body or loader feasibility.""")
add('## Disjoint followers · VERIFIED measurements and PROJECTED scores')
add('Each B index denotes a follower from the immediately preceding packet. Adjacent runs have at most two links. The rank checks apply to the XOR across a transition. L12 denotes the rank-16 bank constraint with three four-address checks. The local d80 mask uses L16 = 8. Every table covers the one-body prefix and mixed bank with zero bank exemptions. The 132-CCX precedent passed on 42 copies, while the earlier 37-copy measurement missed. New tables here all have 37 copies.')
if winner:add(f"The lowest projection from the selected deep grid was {winner['projected_score']:,.2f} in {winner['arm']}. The export compares every independently replayed passing grid, including the separately labeled SHL320 controls.")
else:add('No final-base arm passed both gates. The export therefore comes from the independently replayed SHL320 controls.')
add(f"Of {len(rows)} completed arm and control results, {sum(z['passes'] for z in rows)} passed the chemistry checks. The final terminal-functional search on the leading grid tested {len(trajectory['terminal_trials'])} ordinary leaders and saved {trajectory['terminal_savings']} CCX per pass. The ranked rows below include those savings.")
for name,cohort in [('Selected deep grid','arms'),('SHL320 development controls','development')]:
    add('### '+name)
    section=[x for x in rows if x['cohort']==cohort]
    add('| Run | Followers | e₁ | e₂ | λ_eff | CCX | Projected score |\n|---|---|---:|---:|---:|---:|---:|')
    for row in sorted(section,key=lambda z:(not z['passes'],z['projected_score'] or 1e10,z['arm'])):
        score=f"{row['projected_score']:,.2f}" if row['passes'] else 'Miss'
        a[-1]+=f"\n| [{row['arm']}]({row['config']}) | {desc(row['batches'])} | {row['e1_mHa']:.6f} | {row['e2_mHa']:.6f} | {row['official']['lambda_eff']:.6f} | {row['pass_ccx'] or '—'} | {score} |"
add("""All physical passes have a raw CPU receipt and a full trace replay. Misses have no score. The recipe counts in [RESULTS.json](RESULTS.json) are planning estimates. The tables above use emitted gates only. Some nominal scores in the brief used fewer leaders than the placements require. For example, four ordinary rank-22 followers and three L12 followers leave eight leaders. Their nominal total is 281 + 7 × 270 + 4 × 237 + 3 × 183 = 3,668 CCX.

The lowest-error endgame weights had λ_eff = 46.990170. On the first ten configurations the one-body adjustment frequently degraded both errors. The w suffix marks a controlled repeat with identical projected words, starting further optimization with a coefficient fit at λ_eff = 46.927684 and e₂ = 17.683519 mHa on the very same base grid. The remaining configurations use that handoff directly. The per-row coefficient_anchor field in RESULTS.json records it. Those repeats isolate an initialization decision on the dense grid. Their initial projection, one-body sweeps and final readbacks are stored separately.

The r variant optimizes the order of commuting rotations with a stiffness-based bit allocation model. The s variant also screens parity matrices with complementary subspaces on pairs of lanes. Each two-node code uses an exact ten-word cost minimization for a chosen syndrome. For two-link islands the three five-word prices are minimized over their shared free syndrome. Row assignment, choice of code, L12 lists, local masks and angular polishing remain heuristic. The tests establish feasible tables and measured misses without proving optimality.

In the SHL320 controls, A1fixed and B1fixed continue A1mixr and B1mixs respectively. Close one-body misses sometimes stalled at an eigenvalue-assignment change. The recovery follows one fixed assignment during optimization and ranks the actual unrestricted assignment along the path. Official readback always recomputes the original assignment. Copy scaling preserves all words. A subsequent fixed-word fit can lower λ_eff further. This is separate from changing the number of CCX.""")
add('### Joint recovery and limits')
add("""The continuation solver prices both chemistry errors during discrete row updates and keeps the selected parity rules. A second search gives the softest angles a longer sweep before one-body recovery. Passing continuations are listed above after copy scaling and any accepted fixed-word coefficient fit. The table below gives intermediate misses before any further recovery. Its nominal costs are projections. The full set of intermediate receipts is in the continuations section of [RESULTS.json](RESULTS.json).

The three-L12 B2fit trajectory first stopped at e₂ = 20.000568 mHa. A discrete sweep and fixed-assignment continuation from step3.npz restored feasibility, then copy scaling and a fixed-word fit produced B2close. The separate B2wdeep continuation from the same initial grid also passed. Four L12 followers missed in B2fourdeep and B2tightfit. The terminal substitution in B3wdeep also missed. These limits apply to the tested search budgets.""")
add('| Attempt | Nominal CCX | e₁ (mHa) | e₂ (mHa) |\n|---|---:|---:|---:|')
for x in r['continuations']:
    if not x['passes']:
        a[-1]+=f"\n| [{x['arm']}]({x['best_receipt']}) | {x['recipe_ccx']} | {x['e1_mHa']:.6f} | {x['e2_mHa']:.6f} |"
add('## Decision and resource limits')
hardware=r['telemetry']
add(f"""**{d['wsl_certification']} for later 3/3 certification.** The rule uses an independently replayed passing table with a projected score below 265M. The local proof is symbolic. Binary generation and official scoring remain outside this run.

**{d['colab_scaling']} for a controlled Colab scaling test.** The depth gate, 11,182-word gate and combined target are the decision criteria in [colab_ready_v8.json](colab_ready_v8.json). The independent wave forecast overshot the observed gain. Repeat paired seeds and retain a matched wave control at each depth. Throughput on A100 or H100 and the outcome of a 250k–500k fit remain unmeasured.

One GPU trainer ran at a time. Peak sampled GPU usage was {hardware['peak_sampled_GPU_MiB']} MiB. Peak recorded process working set was {hardware['peak_reported_host_MiB']:.6f} MiB. [The final device sample](gpu_final.csv) reports 0 MiB. CPU readers used separate single-threaded interpreters with CUDA hidden. [Reproduction details](REPRODUCE.md) include source provenance and the fitted-grid limitations.""")
(D/'RESULTS.md').write_text('\n\n'.join(a)+'\n',encoding='utf-8')

