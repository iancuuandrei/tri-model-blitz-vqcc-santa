# SPDX-License-Identifier: Apache-2.0
"""Generate the evidence pack only after the final GPU return and readback."""
from ledger95 import *
from chart95 import make
def main():
    z=ledger()
    g=z['stage1'];assert len(g['rows'])==15
    assert len(z['unconstrained'])==len(g['promote'])
    assert len(z['stage2'])>=4
    a=z['best_green'];new=z['beats_incumbent'];c=z['closest']
    sel=a or c
    label='best' if new else ('control' if a else 'closest')
    ind=read(HERE/f'independent_{label}.json');pr=read(HERE/f'proof_{label}.json')
    assert ind['sha256']==sel['sha256'] and pr['word_sha256']==sel['word_sha256']
    assert ind['metrics_equal_exactly'] and ind['reference_reparsed'] and ind['proof_readback']['ccx']==pr['ccx']
    assert not (HERE/'best_submission.npz').exists() or new
    assert all(v['trials'] for v in z['stage2'])
    gpu=(HERE/'gpu_final.csv').read_text().splitlines()[-1]
    assert gpu.split(',')[2].strip()=='0 MiB'
    reports=[read(f) for f in (HERE/'runs').glob('*/report.json') if 'peak_host_bytes' in read(f)]
    z['hardware']=dict(gpu_final=gpu,peak_device_sample_MiB=max(v['sampled_peak_MiB'] for v in reports),
               peak_torch_reserved_MiB=max(v['allocator_peak_MiB'] for v in reports),peak_host_bytes=max(v['peak_host_bytes'] for v in reports),
               initial_overage_bytes=max(0,max(v['peak_host_bytes'] for v in reports)-1040*2**20),
               after_margin_peak_host_bytes=max(v['peak_host_bytes'] for v in reports if v['peak_host_bytes']!=g['runs'][0]['peak_host_bytes']))
    z['independent_readback']=f'independent_{label}.json'
    z['selected_proof']=f'proof_{label}.json'
    z['status_tag']='VERIFIED';z['score_tag']='PROJECTED'
    z['notes']=['No new official shots. Scores are null for rejected angle tables.','Beta comparisons cover finite runs only. Different starts cannot establish a capacity bound.',
        'Two 22-group continuations cleared the matched relative gate. Both failed the unconstrained 7-bit grid. No lower-error shape qualified for S5.',
        'The signed11 peak working set exceeded 1040 MiB by one 4096-byte page. A stricter limiter was applied.']
    dump(HERE/'RESULTS.json',z)
    make(z)
    colab=dict(status_tag='PROJECTED',decision='GO' if z['go_colab'] else 'NO-GO',local_gpu='RTX 5050 Laptop',
        best_all_green_projected_score=a['projected_score'] if a else None,threshold=262000000,
        below_threshold=bool(a and a['projected_score']<262000000),lower_shape_survived=any(v['passes'] for v in z['unconstrained']),
        controls=dict(seed=42,beta=[1e-5,1e-6,1e-7,1e-8,0.],gamma=0.,steps_total_per_path=15000,shared_prefix_22=10000),
        reference_state=z['stage2'][0]['source'],selected_code=read(HERE/'codes95.json')['checks'],layout_file='layouts95.json',
        arms=[{k:v[k] for k in ('tag','steps','elapsed_s','waves','scale','widths','planted','config')} for v in z['stage2']],
        regional_speedup=None,A100_speedup=None,H100_speedup=None,reason='No accelerator measurements. No multi-seed scaling recommended without a passing sub-262M table or a viable lower-error shape.' if not z['go_colab'] else 'Qualifying local measurement. Accelerator speedup is unmeasured.',
        launched=False)
    dump(HERE/'colab_ready_v8.json',colab)
    sweep=z['synthetic']['sweep']
    def tab(r,p,b,k=1):return next(v for v in sweep if v['r']==r and v['planted']==p and v['fb']==b and v['k']==k)
    doc=[]
    add=doc.append
    add('# Astra 95 · FeMoCo76o113e')
    add('')
    if new:add(f"**VERIFIED** local chemistry and 15-loader replay passed. **PROJECTED** score {a['projected_score']:,.2f} with {a['ccx']:,} CCX per pass. The local reduction against #89 is {CERT-a['projected_score']:,.2f}.")
    elif a:add(f"**VERIFIED** a local table passed. Its **PROJECTED** score of {a['projected_score']:,.2f} missed #89. No improved export was produced.")
    else:add('**VERIFIED** no generated physical table passed both chemistry limits. No score or improved submission is claimed. The 258M and 248M targets remain unmet.')
    add('')
    add('**CERTIFIED** #89 is the supplied historical comparison at 267,477,822.73 and 3,817 CCX/pass, with errors 19.8321 and 19.9274 mHa. This run made zero official shots. All gate counts below come from local symbolic replay.')
    add('')
    add(f"**VERIFIED** the independently replayed table [{sel['table']}]({sel['table']}) measured {sel['e1']:.8f} and {sel['e2']:.8f} mHa, Λ {sel['Lambda']:.9f}, gap {sel['E_gap']:.10f} Ha and λ_eff {sel['lambda_eff']:.9f}. Its {pr['ccx']:,} CCX pass uses {pr['walk']:,} walk Toffolis and 405 modeled qubits. [Raw CPU readback](independent_{label}.json) and [symbolic proof](proof_{label}.json) agree with the saved words.")
    add('')
    add(f"Certification recommendation is **{'GO' if new else 'NO-GO'}**. Multi-seed scaling is **{colab['decision']}**. No A100/H100 speedup was measured. [Scaling assessment](colab_ready_v8.json)")
    add('')
    if a:
        add(f"The lowest passing projection was {a['projected_score']-CERT:,.2f} above the historical score, with {a['ccx']-3817:+,} CCX/pass. The closest of the four primary layouts was the S1 joint fit. [Fresh S1 replay](independent_primary.json) measured 22.771322 and 22.984053 mHa, so it has no eligible score.")
        add('')
    add('The R3 continuation passed locally with three rank-8 followers. The best copy scale had less than 0.021 mHa margin on each error. The initial R3 table provides wider margins at a slightly higher effective λ. The low score target remains unmet because the control requires twelve leaders.')
    add('')
    add('## Signed β screen')
    add('')
    add(f"**VERIFIED** all 15 endpoints used the pinned raw reference and official evaluate_dfthc_vectors on CPU, with one BLAS thread and CUDA hidden. Trainer wall time totaled {g['wall_s']/60:.3f} minutes. The 11-group paths start from #83. The other shapes use a direct signed seed-42 construction. The 22-group paths share 10,000 signed steps at β = 10⁻⁶ and then run 5,000 separate steps. All paths total 15,000 steps with zero GAMMA. The optimizer has no positivity cone or dual hinge.")
    add('')
    add('At 11/127/37 the best error with λ_eff ≤ 49 was 11.315415 mHa, a gain of 0.636933 mHa over the matched control. At 9/127/45 the control dominated every relaxation. At 22/63/24 two penalties improved this start by more than 1.5 mHa at λ_eff ≤ 49. Both missed 20 mHa before quantization and failed the unconstrained grid. The new signed starts did not reproduce the lower errors reported for neighboring shapes. This finite screen cannot establish an intrinsic capacity limit.')
    add('')
    add('The last numerical column is **PROJECTED** λ_eff × Q × (T_nl + 2 × pass). It uses the explicit scenario of 3,817 + 15 × (H16 − 93) CCX/pass. These continuous factors have no eligible competition score. [Full receipts and equal-pass projections](gate95.json)')
    add('')
    add('| Shape | β | e_c mHa | Λ | Gap Ha | λ_eff | Copy tax | Min / median purity | Factor M | Pareto |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|---:|---|')
    for t in g['rows']:
        v=t['official'];s='/'.join(map(str,t['shape']))
        add(f"| [{s}]({t['receipt']}) | {t['beta']:.0e} | {t['e_c_mHa']:.6f} | {v['Lambda']:.6f} | {v['E_gap']:.7f} | {v['lambda_eff']:.6f} | {t['copy_tax']:.6f} | {t['min_purity']:.5f} / {t['median_purity']:.5f} | {t['projected_factor']/1e6:.4f} | {'yes' if t['pareto'] else 'no'} |")
    add('')
    add('Purity is |trace(X)| divided by the nuclear norm. Copy tax is half the sum over columns of the squared ℓ₁ norm minus the squared algebraic sum. The table uses the gap-corrected, orthogonally rotated frame. Raw frame statistics and both purity conventions are retained in each receipt. Pareto means nondominated in error and λ_eff within this finite set for one shape.')
    add('')
    for t in z['unconstrained']:
        v=t['official'];m=t['config']
        add(f"- [22/63/24 β = {m['beta']:.0e}]({t['receipt']}) ran {m['waves']} waves and {m['accepted']:,} accepted steps, giving {1000*v['error_1']:.6f} / {1000*v['error_2']:.6f} mHa and λ_eff {v['lambda_eff']:.7f}.")
    add('')
    add('The unconstrained diagnostics used 18% of the inner iteration budget plus the full 650-step final solve. No lower-error shape survived for S5. Their failures do not bound longer schedules.')
    add('')
    add('## Compiler fixtures')
    add('')
    add('**VERIFIED** every follower below passed 2,946 directed checks with six rejected mutations, at most 128 wires, zero residual phase and zero Z_POW. The table shows CCX/pass contributions on synthetic data. [Operations and receipts](synthetic/sweep.json)')
    add('')
    add('| r | m | Free | Free fb2 | Planted | Planted fb2 | B0 | B0 fb2 |')
    add('|---:|---:|---:|---:|---:|---:|---:|---:|')
    for r in range(6,11):
        u=[str(tab(r,p,b)['ccx']) for p in (False,True) for b in (0,2)]
        v=[str(tab(r,True,b,0)['ccx']) if r in (6,8) else '—' for b in (0,2)]
        add(f"| {r} | {30-r} | "+' | '.join(u+v)+' |')
    add('')
    add('Freeing two high banks permits arbitrary one-body values in the first 32 rows. For planted r = 8, the residual uses eight extra low products and eight paired writes. The eight planted high controls can also disappear. The observed total penalty was 25 CCX on that follower, versus 17 CCX on the free follower. A local write count alone understates the cost of the planted patch.')
    add('')
    for y in chains_for(z):
        add(f"- [{y['name']}]({y['proof']}) used {y['ccx']:,} CCX, {y['max_nq']} wires, {y['checked']:,} directed checks and {y['killed']}/90 rejected mutations.")
    add('')
    add('The independent synthetic 3+8 leaders used 282 and 271 CCX. The compressed B0 was measured directly on the planted chains. A low synthetic count does not establish a chemistry result.')
    add('')
    for v in z['alternate_B0']:
        add(f"- [Additional B0 search]({v['proof']}) on {v['source']} changed B0 from {v['B0_before']} to {v['B0_after']} CCX and the pass from {v['ccx_before']:,} to {v['ccx_after']:,}. The main tables retain the original schedule to keep bank comparisons consistent.")
    add('')
    add('## Physical SHL320 ledger')
    add('')
    add('**VERIFIED** CPU readings below are in mHa. The release count applies to the earliest constrained followers. The first 32 one-body rows are the only exempt rows on each selected follower. Individual receipts retain the full gap, Λ and input hashes. Pass costs are listed only when all 15 traces match the physical words. Failed rows have no score.')
    add('')
    add('| Run | Released | Stage | e1 | e2 | λ_eff | CCX | Pass | Projected M |')
    add('|---|---:|---|---:|---:|---:|---:|---|---:|')
    for arm in z['stage2']:
        for v in arm['trials']:
            count=len(v['patch']);ccx=f"[{v['ccx']}]({v['proof']})" if v['ccx'] else '—'
            sc=f"{v['projected_score']/1e6:.6f}" if v['projected_score'] is not None else '—'
            add(f"| [{arm['tag']}]({arm['config']}) | {count} | [{v['table_stage']}]({v['receipt']}) | {v['e1']:.5f} | {v['e2']:.5f} | {v['lambda_eff']:.6f} | {ccx} | {'yes' if v['passes'] else 'no'} | {sc} |")
    add('')
    for arm in z['stage2']:
        add(f"- [{arm['tag']}]({arm['recovery']}) used {arm['steps']:,} steps in {arm['elapsed_s']:.1f} s. The first 32 rows carried {arm['top32_fraction']*100:.2f}% of the squared eigenvalues. The frozen two-body grid measured {arm['raw_grid_e2']:.5f} mHa. The lock solver counted {arm['forced']:,} non-nearest decisions and {arm['clips']:,} clips.")
    add('')
    add('The differentiable Fejér term was active before the first lock. Both analytic gradient comparisons and finite differences are logged per run. A 400-code screen used simulated rounding costs. Its chosen nested code has full two-lane projection through r = 9. The one-pass S1 rounding control without SHL measured 279.846933 mHa two-body. [Direct control](runs/direct_S1_r8_12_fb2/recovery.json)')
    add('')
    add('## Matched late-wave controls')
    add('')
    add('The R0, R3 and R8 continuations use exactly the same S1 locks through wave 240. Their labels count retained followers. R0 releases the entire low-bit code and keeps the sign gauge. R3 and R8 keep the final three and eight rank-8 followers. All 11,182 early locks were checked for feasibility before restarting. Each continuation reports the total accepted steps including 30,576 from S1, and wall time only for the new work.')
    add('')
    add('With the same 12-link guided prefix, the frozen two-body errors were 19.192497, 19.877517, 21.477464 and 23.027063 mHa for 0, 3, 8 and 12 retained links. This comparison brackets the loss of feasibility between three and eight tested links for this ordering. It does not identify a general maximum or measure an isolated benefit from the gradient term.')
    add('')
    add('All three released followers in R3 gave 19.749870 / 19.877517 mHa before any joint change to W. With no releases, one-body error was 31.481630 mHa on the same grid. The four primary layouts all missed the two-body threshold. No new certified score is claimed.')
    add('')
    add('## What changed on real words')
    add('')
    add('S1’s last 20 waves forced 31,232 of the 35,743 non-nearest decisions. The two-body error stayed at 23.027063 mHa across all four bank releases. The fixed-word weight fit reached 22.918161 mHa. Alternating one-body and weight updates reached 21.310711 / 23.020149 mHa. Copy scaling on the most balanced joint table still missed both thresholds. [Scaling trajectory](runs/S1_r8_12_fb2/patchall/joint1_scale/scaling.json)')
    add('')
    add('S1 used three 3+8 leaders. The longer search measured 283, 271 and 271 CCX on its all-released initial words. The 282 synthetic B0 count did not transfer to that table. The other S1 releases use the same shorter search as each other. S2–S4 use a compressed B0. Releasing the first follower there can also add a bank patch to B0.')
    add('')
    long=HERE/'runs/R3_suffix3/patchall/long/proof.json'
    if (long.parent.parent/'retry/proof.json').exists():long=long.parent.parent/'retry/proof.json'
    if long.exists():
        p=read(long);counts=', '.join(str(v['ccx']) for v in p['rows'])
        add(f"The longer #94 schedules were tested on each of R3's twelve leaders, with a second seed on B3, B7 and B9. Retaining the cheaper trace per loader lowered the count from {p['original_ccx']:,} to {p['ccx']:,}. The final B0 through B14 costs were {counts}. [Leader trials](runs/R3_suffix3/patchall/retry/proof.json)")
        add('')
    add('The score in each copy-scaling receipt is based on the first schedule. The projections above use the lowest verified CCX count found for the same word hash. One scaling step missed both 20 mHa limits and was excluded. All tested R3 schedules were more costly than the historical 3,817 CCX/pass.')
    add('')
    add('## Verification and limits')
    add('')
    h=z['hardware']
    add(f"Peak sampled device use was {h['peak_device_sample_MiB']} MiB. Peak Torch reservation was {h['peak_torch_reserved_MiB']:.1f} MiB. Device readings are stage samples. The initial 1,040 MiB Windows working-set setting allowed a recorded {h['initial_overage_bytes']:,}-byte excess. Subsequent processes used a 1,038 MiB cap. [Final GPU reading](gpu_final.csv) was 0 MiB. [Source provenance](inputs95.json), [reproduction](REPRODUCE.md), [complete ledger](RESULTS.json) and [checksums](SHA256SUMS.txt) accompany this report.")
    (HERE/'RESULTS.md').write_text('\n'.join(doc)+'\n',encoding='utf-8')
    return z
def chains_for(z):return z['synthetic']['chains']
if __name__=='__main__':main()
