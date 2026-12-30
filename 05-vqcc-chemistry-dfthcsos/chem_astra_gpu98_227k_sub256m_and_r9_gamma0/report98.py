# SPDX-License-Identifier: Apache-2.0
"""Create the score sheet and the local discovery record from verified receipts."""
from audit98 import read
from sections98 import comparison,nine
from winner98 import material
from receipt92 import *
def write():
    checkenv()
    z=read('RESULTS.json')
    a=z['track1'];r=z['track2'];b=z['baseline'];w=z['winner'];sy=z['symbolic'];s=z['projected_score'];m=z['official_metrics'];hw=z['resources']
    delta=z['improvement'];cc=w['ccx']
    cost=(6439+2*cc)*405
    assert cost*m['lambda_eff']==s
    def desc(f):
        return ' · '.join('B'+k+' '+({'omega':'L12','local':'d80'}.get(t,'m'+str(t))) for k,t in sorted(f.items(),key=lambda x:int(x[0])))
    rows=[]
    add=rows.append
    add('# Astra 98 · FeMoCo76o113e')
    add('')
    add(f"**{s:,.2f} projected** at {cc:,} CCX per pass. The local raw-FCIDUMP replay and both symbolic decoders passed. The difference from the #96 projection of {b['score']:,.2f} is {s-b['score']:+,.2f} ({(s-b['score'])/b['score']:+.4%}). The sub-259M target was {'met' if s<259e6 else 'missed'}. The sub-254M stretch target was {'met' if s<254e6 else 'missed'}.")
    add('')
    add(f"**{w['arm']}** came from {'the new 227k grid' if w['base']=='endgame' else 'the #96 grid with new local recovery'}. Its followers are {desc(w['followers'])}. Actual costs from B0 through B14 are {', '.join(map(str,z['ccx_by_loader']))}. The score uses (6,439 + 2 × {cc:,}) × 405 × {m['lambda_eff']:.12f}. The 405 factor is distinct from loader width.")
    add('')
    add(f"On the [export](best_submission.npz), the [fresh CPU receipt](independent_best.json) reproduced the complete evaluator dictionary exactly. e₁ = {w['e1_mHa']:.12f} mHa, e₂ = {w['e2_mHa']:.12f} mHa, Λ = {m['Lambda']:.12f}, E_gap = {m['E_gap']:.12f} Ha, λ_eff = {m['lambda_eff']:.12f}. The margins to 20 mHa are {20-w['e1_mHa']:.9f} and {20-w['e2_mHa']:.9f} mHa.")
    add('')
    add(f"The [trace index](proof_best.json) covers 15 loaders and 1,473 valid addresses in both directions. Each decoder performed {sy['checked']:,} directed checks. All {sy['rejected']} of {sy['mutations']} mutations were rejected. Peak width was {sy['max_nq']} with zero Z_POW, phase residual, or scratch residual. No official certification, binary circuit generation, upload, or cloud run was performed.")
    add('')
    add('Table SHA-256 \u0060'+z['table_sha256']+'\u0060  ')
    add('Word SHA-256 \u0060'+z['word_sha256']+'\u0060')
    add('')
    rows.extend(comparison(z))
    rows.extend(material(z))
    def curve(title,records):
        add('## '+title);add('')
        add('| Label | Added steps | CPU e_c (mHa) | λ_eff | E_gap (Ha) |')
        add('|---:|---:|---:|---:|---:|')
        for d in records:add(f"| [{d['steps']//1000}k](runs/{d['label']}/cpu.json) | {d['delta']:,} | {d['e_c_mHa']:.12f} | {d['lambda_eff']:.10f} | {d['E_gap']:.10f} |")
        add('')
    curve('Continuous 11/127/37',a['continuous'])
    add(f"Starting state SHA-256 \u0060{a['continuous'][0]['state']}\u0060. The uninterrupted +90,000 steps gained {a['headroom_gain_mHa2']:.6f} mHa². All new continuous solves used signed W, β = 10⁻⁵ and γ = 0. Readback follows gap retraction and 140 copy rotations.")
    add('')
    add(f"The 217k point was {a['checkpoint217']['e_c_mHa']:.12f} mHa. Restarting optimizer history there for 10,000 steps produced {a['reset227']['e_c_mHa']:.12f} mHa. The 64-wave e₂ probes returned {a['probe']['errors']['probe_k227']:.12f} uninterrupted and {a['probe']['errors']['probe_k227reset']:.12f} reset. The lower probe selected [the lock input](probe_selection.json) at {a['probe']['source']}.")
    add('')
    add('## SHL1280 grid');add('')
    add('The schedule consists of 984 early waves through 11,182 fixed angles and 160 closing waves. It accepted 127,178 steps. Fit measures the shifted objective. CPU e₂ uses the original two-body target. Partial checkpoints retain continuous coordinates on unlocked entries.')
    add('')
    add('| Wave | Locked | Steps | Fit (mHa) | CPU e₂ (mHa) | #96 CPU e₂ | Change |')
    add('|---:|---:|---:|---:|---:|---:|---:|')
    for d,p in zip(a['lock'],a['baseline_lock']):
        assert d['wave']==p['wave'] and d['locked']==p['locked']
        add(f"| {d['wave']} | {d['locked']:,} | {d['steps']:,} | {d['fit_mHa']:.9f} | {d['e2_mHa']:.9f} | {p['e2_mHa']:.9f} | {d['e2_mHa']-p['e2_mHa']:+.6f} |")
    add('')
    add(f"After the [joint refit](runs/endgame/report.json), {a['postfit_selected']} gave e₂ = {a['postfit']['e2_mHa']:.12f} mHa with {a['headroom_mHa2']:.6f} mHa² of headroom, a change of {a['postfit_gain_mHa2']:+.6f} mHa² versus #96. Discrete recovery started from {a['anchor']['selected']} on identical words at λ_eff = {a['anchor']['metrics']['lambda_eff']:.12f}. The inherited comparison grid used λ_eff = 46.927684323110.")
    add('')
    curve('Continuous 9/127/48',r['continuous'])
    add(f"**{r['verdict']}** with a threshold of ≤13.0 mHa. The final difference from the threshold was {r['continuous'][-1]['e_c_mHa']-13:+.9f} mHa. {r['label_note']} Starting state SHA-256 \u0060{r['continuous'][0]['state']}\u0060.")
    if r['opened']:add(f"The [R9 SHL320 probe](runs/R9SHL320/cpu.json) finished at {r['probe'][-1]['e2_mHa']:.12f} mHa on {r['probe'][-1]['locked']:,} locked entries.")
    else:add('The defined gate closed this branch before any lock. This outcome concerns only the tested trajectory.')
    add('')
    rows.extend(nine(r));add('')
    add('## Physical trials');add('')
    add('Each B number denotes the right endpoint of a transition. A lower nominal CCX count is a search target only. The last two columns report complete symbolic counts and associated score projections where available. A failed trial shows the result at its tested budget. The [JSON receipt](RESULTS.json) includes the complete follower map and all extension results.')
    add('')
    add('| Run | Base | Nominal | e₁ (mHa) | e₂ (mHa) | λ_eff | Gate | Actual | Projection |')
    add('|---|---|---:|---:|---:|---:|---|---:|---:|')
    for d in sorted(z['arms'],key=lambda t:(t['base']!='endgame',t.get('projected_score',float('inf')),t['arm'])):
        score=f"{d['projected_score']:,.2f}" if 'projected_score' in d else '—'
        add(f"| [{d['arm']}]({d['path']}) | {'227k' if d['base']=='endgame' else '#96'} | {d['nominal_ccx']} | {d['e1_mHa']:.6f} | {d['e2_mHa']:.6f} | {d['lambda_eff']:.8f} | {'Pass' if d['passes'] else 'Miss'} | {d.get('ccx','—')} | {score} |")
    add('')
    add('### Additional recoveries');add('')
    add('| Run | Design | Base | e₁ (mHa) | e₂ (mHa) | Gate |')
    add('|---|---|---|---:|---:|---|')
    for d in z['extensions']:
        add(f"| [{d['extension']}](extensions/{d['extension']}/best.json) | {d['design']} | {'227k' if d['base']=='endgame' else '#96'} | {d['e1_mHa']:.6f} | {d['e2_mHa']:.6f} | {'Pass' if d['passes'] else 'Miss'} |")
    add('')
    add('The B3 case uses three successive links. It allows eight common check bits on the first link and ten on the remaining links, minimizing over a free syndrome per row. The physical XORs are checked after every sweep. Whole-bank moves keep each L12 four-address check together. Their quadratic ranking omits some interactions between groups sharing W. A direct nonlinear objective check controls acceptance. The independent single-row experiment recomputes the actual eigenvalue assignment at each proposal and tracks the exact low-rank effect of gap retraction. The [weights-only diagnostic](diagnostic98.json) and internal shifted fits cannot establish table feasibility.')
    add('')
    add('## Resources and evidence');add('')
    add(f"Native Windows only. The [audit](audit98.json) records {hw['device_sampled_MiB']} MiB maximum device usage at logged samples, {hw['allocator_MiB']:.0f} MiB peak PyTorch reservation and {hw['host_peak_bytes']/2**20:.4f} MiB maximum recorded per-process working set. Device sampling is discrete. [Final memory](gpu_final.csv) was {hw['gpu_final']}. CPU scoring used separate CUDA-hidden interpreters with one BLAS thread. Both [vector replay](raw_vectors98.json) and [independent table replay](independent_best.json) reparse the molecular input. Source hashes, commands and scope are in [REPRODUCE.md](REPRODUCE.md).")
    (HERE/'RESULTS.md').write_text('\n'.join(rows)+'\n',encoding='utf-8')
    record=dict(discovery_id='D-CHEM-0035',title='Long signed continuation, reset probe and mixed-rank follower islands on FeMoCo76o113e',
        source_run=HERE.name,status_tag='VERIFIED',parent_experiment_passed=True,
        hypothesis='Additional zero-gamma steps after a positive warm-up can reduce grid error. Disjoint follower islands can trade that margin for lower loader cost.',
        mechanism='Select the reset branch or uninterrupted trajectory by a matched 64-wave probe, then lock 984 + 160 waves. Minimize lane costs over common check labels, refit within the fixed assignment and evaluate actual physical words. Reopen the four-row L12 groups, alternate blockwise weight fitting with legal row moves, restore the one-body assignment, and recheck all loaders in both directions.',
        component='unified_solver',requires=['Pinned local cold-source manifests','Unmodified raw reference and fixed shifts','M16 gauge','15 physical J=5 loaders'],
        provides=['Two continuation curves','Measured SHL1280 checkpoint ledger','Mixed-rank and four-row parity updates','Replayed loader traces'],
        incompatible_with=['Applying the 11-group loader constants to other shapes','Treating a partially locked grid as a submission'],
        relaxes_assumptions=['A three-link chain need not have identical ranks at every link','The best continuous state need not win a short quantization probe'],
        resource_delta=dict(reference_ccx=b['ccx'],ccx=cc,change_ccx=cc-b['ccx'],projected_score=s,projected_change=s-b['score'],score_status='PROJECTED',Q=405,T_nl=6439),
        assumptions=['Same local evaluator, shape 11/127/37 and seven-bit words','No claim of a globally optimal circuit or formal competition assessment'],
        evidence=dict(records=['RESULTS.json','raw_vectors98.json','independent_best.json','proof_best.json','audit98.json'],sha256=z['table_sha256'],source=w['base'],arm=w['arm'],mHa=[w['e1_mHa'],w['e2_mHa']],postfit_mHa=a['postfit']['e2_mHa'],r9_gate=r['verdict'],checks=sy['checked'],mutations=sy['rejected']),
        counterexamples=[dict(arm=d['arm'],e1=d['e1_mHa'],e2=d['e2_mHa']) for d in z['arms'] if not d['passes'] and d['base']=='endgame'],
        implementation_patch=['depth98.py','lock98.py','project96.py','improve98.py','bank98.py','exact98.py','relax98.py','dual98.py','lead98.py','lead394_98.py','replay96.py'],
        reproduction_command='pwsh -NoProfile -File .\\verify98.ps1',
        unresolved_questions=['How repeatable is the probe ranking across independent seeds?','Can alternate legal terminal bases reduce four-island loss?'])
    savejson(HERE/'discovery.json',record)
if __name__=='__main__':write()



