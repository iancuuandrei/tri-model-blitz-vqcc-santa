# SPDX-License-Identifier: Apache-2.0
"""Validate the #133 ledger against its artifacts. Never promote projections."""
from common import *
def read(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def stagepath(k):return Path(f'receipts/{k}_trajectory.json')
def report():
    raw=read('receipts/raw_waves.json')
    waves=raw['checks']
    assert all(sha('waves/'+k+'.npz')==v['sha256'] for k,v in waves.items())
    old=read('baseline/B1_k3_trajectory.json')
    before=read('baseline/raw_B1_k3.json')['checks'][-1]
    source=read('receipts/source_pins.json')
    assert before['sha256']==source['132/exports/B1_k3.npz']
    assert waves['B1_k3']['sha256']==source['132/waves/B1_k3.npz']
    checks={};traces={};floors={};winners=[]
    rows=[json.loads(line) for line in Path('events.jsonl').read_text().splitlines()]
    devices=[z for z in rows if z['kind']=='device']
    release=[z for z in rows if z['kind']=='release']
    assert all(z['allocated']==z['reserved']==0 and z['max_reserved']<=2800*2**20 for z in release)
    assert all(z['cap_bytes']<=2800*2**20 and z['free_mib']>=2400 for z in devices)
    for path in sorted(Path('receipts').glob('*_trajectory.json')):
        key=path.stem.removesuffix('_trajectory')
        trace=read(path);traces[key]=trace
        n=read(f'waves/{key}.json')['free'];num=200 if key[0] in 'BP' else 240
        done=0
        for i,z in enumerate(trace):
            done+=math.ceil((n-done)/(num-i))
            assert z['stage']==i+1 and z['locked']==done and z['mode']=='fine4' and z['sign_error']<2e-11
            assert z['min_deferred_cost'] is None or .94*z['max_added_cost']<=1.06*z['min_deferred_cost']+1e-16
        file=Path(f'receipts/raw_{key}.json')
        if not file.exists():continue
        info=read(file)
        if 'stage_sha256' not in info:continue
        assert done==n and len(trace)==num and sha(path)==info['stage_sha256']
        assert all(raw['pins'][k if k!='dfthc_math' else 'math']==v for k,v in info['pins'].items())
        assert waves[key]['sha256']==info['wave_sha256']
        for z in info['checks']:
            assert sha(z['file'])==z['sha256']
            ok=z['gap_in_domain'] and z['passes_accuracy'] and z['E_gap']>=3.914912 and max(z['e1_mHa'],z['e2_mHa'])<=20
            assert ok==z['strict_pass']
        checks[key]=info
        if info['checks'][-1]['strict_pass']:winners.append(key)
        for label in ('bound','floors'):
            f=Path(f'receipts/{key}_{label}.json')
            if f.exists():
                obj=read(f)
                assert obj.get('file_sha256',obj.get('sha256'))==info['checks'][-1]['sha256']
                floors.setdefault(key,{})[label]=obj
    keys=['B1_k3','D24_k2','D34_k3']
    if 'B1_k3' in checks:
        b=checks['B1_k3']['checks'][-1]
        if max(b['e1_mHa'],b['e2_mHa'])<=20.5:keys.append('P1_k2')
    complete=set(keys)<=checks.keys() and len(release)==len(devices)
    # #131 receipt is a single diagnostic transition. Its price is conditional.
    ext=ROOT.parent/'chem_v10_131_neon_cczif_gl11_tensor_rank_1588_compiler'
    leader=read(ext/'track1a_38_final_results.json')['A1588_r30_sign']
    assert leader['verify']['sha256']==sha(ext/'kmb_track1a'/leader['kmb'])
    assert leader['verify']['observed_mean_one_way']==301
    proj=[]
    for key in ['T24_k1','T24_k2','T24_k3','T24_k4','D24_k2','D34_k3']:
        w=waves[key];assert w['resources']==dict(A=1588,Q=390,T_nl=5462)
        spec=read(f'waves/{key}.json')['spec']
        prices=[{12:166,16:202,20:218}[r] for r,l in spec.values()]
        total=301*(15-len(prices))+sum(prices)
        lam=w['official']['lambda_eff']
        proj.append(dict(key=key,lambda_eff=lam,followers=prices,CCX=total,score=lam*390*(5462+2*total)))
    rss=max([peak(),raw['peak_rss']]+[r['rss_peak'] for r in rows]+[v['peak_rss_bytes'] for v in checks.values()]+[r['rss'] for a in floors.values() for r in a.values()])
    assert rss<280000000
    maxres=max(r.get('max_reserved',0) for r in rows)
    maxmem=max(r.get('max_allocated',0) for r in rows)
    concurrent=0
    for start in devices:
        subtotal=0
        for d in devices:
            if d['time']>start['time']:continue
            end=next((v['time'] for v in release if v['pid']==d['pid']),math.inf)
            if start['time']>end:continue
            nextend=min([v['time'] for v in release if v['time']>=start['time']]+[math.inf])
            subtotal+=max([r.get('max_reserved',0) for r in rows if r['pid']==d['pid'] and r['time']<=nextend]+[0])
        concurrent=max(concurrent,subtotal)
    assert concurrent<=2800*2**20
    resources=dict(host_rss_bytes=rss,max_reserved_bytes=maxres,max_allocated_bytes=maxmem,overlap_logged_reserved_bytes=concurrent,admissions=devices,releases=release)
    order=read('receipts/order_control.json')
    result=dict(experiment=133,scope='FeMoCo dfthcsos, native Windows',certified=None,complete_chemistry=complete,pending=sorted(set(keys)-checks.keys()),qualified=winners,official_score=None,verified=dict(waves=raw,locked=checks,trajectories=traces,order_control=order,relaxed_bounds=floors),baseline132=dict(trajectory=old,raw=before),projected=proj,source_hashes=source,compiler_reference=leader,resources=resources)
    costs={}
    for key in checks:
        tr=traces[key]
        total=sum(v['damage_sum'] for v in tr)
        last=tr[-1]
        failed=[v for v in tr if v.get('e2',0)>20]
        costs[key]=dict(final_stage_fraction=last['damage_sum']/total,last_5pct_stage_fraction=sum(v['damage_sum'] for v in tr[-round(.05*len(tr)):])/total,
                       first_sample_over_20=failed[0]['stage'] if failed else None,final_stage_size=last['added'],accepted_steps=sum(v['stage113']['accepted'] for v in tr),
                       postfit_e2=checks[key]['checks'][-1]['e2_mHa'],pre_final_stage_e2=tr[-2]['e2'],last_e2=last['e2'])
    result['verified']['tail']=costs
    result['resources']['post_exit_gpu']=Path('receipts/post_D34_k3.csv').read_text(encoding='utf-8-sig').strip()
    result['resources']['saved_partial_stages']={p.name:sha(p) for p in Path('runs').glob('*_at_*.npz')}
    result['verified']['cpu_coefficients_k2']=read('receipts/T24_k2_joint.json')
    result['verified']['extensions']={key:read('receipts/'+key+'_extended.json') for key in ('T24_k2','T24_k3')}
    save('results.json',result)
    lines=['<!-- SPDX-License-Identifier: Apache-2.0 -->','# FeMoCo #133 · Softest-first seven-bit locking','']
    if complete and not winners:lines+=['**No seven-bit table passed both chemistry limits.** The #129 Windows reference of 259,195,847.33 remains unbeaten. No family qualified for loader compilation, mutation tests, an official 64-shot score or best.zip.','']
    if not complete:lines+=['**Interim report.** Pending raw replay for '+', '.join(result['pending'])+'.','']
    lines+=['**CERTIFIED** · None. Native Windows only. **VERIFIED** · [Raw molecular replay](receipts/raw_waves.json), fixed entries, ranks and mask checks. **PROJECTED** · Hypothetical prices only.','',
    '## VERIFIED · Final raw FCIDUMP replay','',
    '| Table | e₁ pre → final (mHa) | e₂ (mHa) | Gap (Ha) | λ_eff | Strict gate |','|---|---:|---:|---:|---:|---|']
    for k in keys:
        if k not in checks:continue
        a,b=checks[k]['checks']
        lines.append(f"| [{k}](exports/{k}.npz) | {a['e1_mHa']:.6f} → {b['e1_mHa']:.6f} | {b['e2_mHa']:.6f} | {b['E_gap']:.10f} | {b['lambda_eff']:.6f} | [{'PASS' if b['strict_pass'] else 'FAIL'}](receipts/raw_{k}.json) |")
    if costs:
        lines+=['','### Where the error grew','',
               '| Run | First measured e₂ > 20 at stage | Last packet size | e₂ before → after last packet | Last 5% of stages, cost share | Last packet, cost share |',
               '|---|---:|---:|---:|---:|---:|']
        for k,r in costs.items():
            lines.append(f"| {k} | {r['first_sample_over_20']} | {r['final_stage_size']} | {r['pre_final_stage_e2']:.3f} → {r['last_e2']:.3f} | {100*r['last_5pct_stage_fraction']:.2f}% | {100*r['final_stage_fraction']:.2f}% |")
        lines+=['','The cost shares use the unjittered sum of stiffness × squared grid distance at each decision. They describe the ranking proxy. The e₂ values are separate physical measurements before final polishing. In particular, the last packet fixes hundreds of expensive angles at once with no free two-body angles left for compensation. [Interactive comparison](trajectory.html).']
    if complete and not winners:
        lines+=['','B1 missed the 0.5 mHa follow-up condition, so P1_k2 received a raw checkpoint replay only. The opposite ordering substantially reduced early error but produced a worse final B1 e₂ than #132.']
    lines+=['','Each replay parsed the pinned FCIDUMP, evaluated the seven-bit words with the unmodified official math and checked passes_accuracy. The strict gate also requires e₁ and e₂ ≤ 20.0 mHa, a valid gap and E_gap ≥ 3.914912 Ha. The pre-snap and final tables share W and every two-body word. The #126 offset snap uses the corrected #132 packing and alternates with protected one-body polish.','',
    '## VERIFIED · Same B1 checkpoint, different locking schedules','',
    'The #113 campaign calls turbo.py → fine4.lock. It ranks by ascending mean Schur stiffness times squared word displacement, multiplied by uniform jitter in [0.94, 1.06]. Each stage takes ceil(free / stages remaining). The prefix has singleton packets, including the last 5%. The standalone v9_lock.py uses descending top-k with geometric counts. #132 used its own descending score s(1.015 − 2|x − round(x)|)^0.68, geometric counts and ten final fine4 stages.','',
    'The table aligns measurements by nearby locked counts. A dash means no sample at a comparable count. e₁ still has continuous one-body prefix angles. Physical e₂ includes gap correction.','',
    '| #132 stage | Locked | e₁ | e₂ | #133 stage | Locked | e₁ | e₂ |','|---:|---:|---:|---:|---:|---:|---:|---:|']
    def cells(v):
        return f"{v['stage']} | {v['locked']:,} | {v['e1']:.3f} | {v['e2']:.3f}" if v and 'e1' in v else '— | — | — | —'
    for i,j in [(1,None),(60,1),(80,None),(100,None),(120,15),(140,40),(160,120),(170,190),(180,200)]:
        h=traces.get('B1_k3',[])
        lines.append('| '+cells(old[i-1])+' | '+cells(h[j-1] if j and j<=len(h) else None)+' |')
    lines+=['','The raw #132 endpoint was 46.761325 / 33.757674 mHa. This end-to-end comparison also changes the warm-up, whitening, boundary handling and solver budget. The [fixed-state control](receipts/order_control.json) isolates ranking at identical clipping and W. In one unrelaxed batch of 4,880 angles, e₂ was 320.242495 mHa for the descending order and 16.910037 for the ascending order. Rounding all 64,125 at once gave both orders the same 354.256128 mHa. This control measures immediate rounding cost only.','',
    '## VERIFIED · Continuous 24/63/24 wave','',
    '| Wave | Added pair or continuation | Free | e₁ (mHa) | e₂ (mHa) | Gap (Ha) | λ_eff |','|---|---|---:|---:|---:|---:|---:|']
    for key,label in zip(['T24_k0','T24_k1','T24_k2','T24_k3','T24_k4','D24_k2','D34_k3'],['#111 seed','B13/14 r12','B11/12 r12','B9/10 r12','B7/8 r16','k2 extended','k3 extended']):
        w=waves[key];v=w['official']
        lines.append(f"| [{key}](waves/{key}.npz) | {label} | {1512*(75-5*len(w['locked'])):,} | {1000*v['error_1']:.6f} | {1000*v['error_2']:.6f} | {v['E_gap']:.10f} | {v['lambda_eff']:.5f} |")
    lines+=['','All followers use L12. k4 exceeded the 17.5 mHa e₂ condition for k5 and k6. The two extensions used up to 96 more projected LM steps, with fixed pair words. Only the k2 extension met its continuous targets. The 24/63/24 locks start from D24_k2 and D34_k3. A separate [k2 W and offset fit](receipts/T24_k2_joint.json) gave 16.50 / 15.90 mHa and was excluded.','',
    '## VERIFIED · Locking measurements','',
    '| Run | Stage | Locked | e₁ (mHa) | e₂ (mHa) | Seconds |','|---|---:|---:|---:|---:|---:|']
    for k in keys:
        for v in traces.get(k,[]):
            if 'e1' in v and v['stage'] in {1,len(traces[k])//2,len(traces[k])-20,len(traces[k])-10,len(traces[k])}:lines.append(f"| [{k}](receipts/{k}_trajectory.json) | {v['stage']} | {v['locked']:,} | {v['e1']:.4f} | {v['e2']:.4f} | {v['elapsed']:.1f} |")
    lines+=['','The #113 source hashes match for fine4, StageLM, shared_residue and schur_fast. Canonical rephasing precedes every packet. All locked suffix words remain fixed. Seed 133, 200 stages for B1 and 240 for each 24/63/24 run. Each stage uses FP64 fine4 L-BFGS capped at 20 iterations (100 on the last stage), whitening every tenth stage and one StageLM step with 12 CG iterations. This is a reduced solve budget compared with the Colab preset of 4,000 iterations and two 32-CG steps. No CUDA graphs. Stage times exclude discrete descent, W refitting, one-body quantization, snapping and raw replay.','']
    if floors:
        lines+=['## VERIFIED · Numerical limits at fixed words','',
        '| Table | e₁ lower bound with arbitrary W | Relaxed e₂ interval (mHa) |','|---|---:|---:|']
        for k,r in floors.items():
            if 'bound' in r and 'floors' in r:lines.append(f"| {k} | [{r['floors']['e1_free_W']['optimistic_mHa']:.4f}](receipts/{k}_floors.json) | [{r['bound']['lower_mHa']:.4f} – {r['bound']['upper_mHa']:.4f}](receipts/{k}_bound.json) |")
        lines+=['','FP64 diagnostics only. The first relaxation allows arbitrary coefficients on all projector rows. The second keeps the groups but replaces their W Wᵀ blocks with unrestricted symmetric matrices and bounds the remaining least-squares improvement from the normal residual. Different words or different groups may do better.','']
    lines+=['## PROJECTED · Conditional loader arithmetic','',
    'At A = 1,588, Q = 390 and T_nl = 5,462, the formula is λ_eff × 390 × (5,462 + 2 × CCX). #131’s hash-matched 301-CCX receipt covers one diagnostic transition. The projections assume that price for every dense leader and #124 reference costs of 166 and 202 for r12 and r16 followers. They use the measured continuous λ_eff. No claim is made that these prices transfer to another transition.','',
    '| Wave | CCX/pass | Hypothetical score |','|---|---:|---:|']
    for q in proj:lines.append(f"| {q['key']} | {q['CCX']:,} | {q['score']:,.2f} |")
    lines+=['','## Resource and integrity receipts','',f"RTX 5050, peak per-process PyTorch allocated / reserved {maxmem/2**20:.1f} / {maxres/2**20:.1f} MiB. Largest sum of logged overlapping high-water marks {concurrent/2**20:.1f} MiB. Peak host RSS {rss:,} bytes. {len(release)}/{len(devices)} GPU processes recorded zero bytes allocated and reserved at release. The allocator fraction was at most 0.34 and the overlapping wave and extension helpers used a 1,250 MiB cap. Four numerical thread settings were fixed at one. M.npy was mapped read-only from #106. [Final device sample](receipts/post_D34_k3.csv) recorded 7,910 MiB free, matching the first admission.",'',
    '[Full results and digests](results.json) · [SHA-256 manifest](SHA256SUMS.txt) · [Provenance](receipts/source_pins.json) · [Run instructions](REPRODUCE.md)','',
    'FCIDUMP SHA-256 `'+raw['pins']['FCIDUMP']+'`','']
    for k,rec in checks.items():lines.append(f"- {k} SHA-256 `{rec['checks'][-1]['sha256']}`")
    Path('RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(result['pending'],winners,peak())
if __name__=='__main__':report()
