# SPDX-License-Identifier: Apache-2.0
"""Assemble the structured results from the local immutable receipts."""
from common import *
from fractions import Fraction as F
import statistics
def rd(s):return json.loads((BASE/s).read_text(encoding='utf-8-sig'))
def receipt(s):return rd('receipts/'+s+'.json')
def trim(d,keys):return {k:d[k] for k in keys.split() if k in d}
def dump(s,x):
    (BASE/s).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
def vq(s):
    f=f'receipts/vqk_{s}.json' if not s.startswith('neon/') else s
    a=rd(f);assert a['status']=='PASS' and a['verified_shots']==N and not a['failed_shots']
    return dict(receipt=f,**{j:y for j,y in a.items() if j!='run'})
def ledger(s):
    a=rd(f'work/{s}/output/stages.json')
    return trim(a,'expected_toffolis expected_score direct_t rotation_equivalents kmb_sha256')
def native_row(s):
    a=receipt(s)
    m=a['measured'];assert m['status']=='PASS' and m['inputs']==N and m['failures']==0
    assert m['phase_disagreement']==0 and m['dirty_scratch']==m['input_not_restored']==0
    return dict(receipt='receipts/'+s+'.json',native=m,analytical_score=a['analytical_score'],**trim(a,'scheme profile emitter'))
def combine(s):
    a=rd(f'work/{s}/output/stages.json') if isinstance(s,str) else receipt('base_r'+str(s))['ledger']
    b={r['stage']:r['expected'] for r in a['stages']}
    d={k:sum(v for j,v in b.items() if j in keys.split()) for k,keys in {
        'normalize':'NORM','root_and_centre':'ROOT CENTRE','div1':'DIV1 DIV1_LOW','div2':'DIV2',
        'high_order':'FIVE LIFT RECOVER','main':'BM_HEAD BM BM_TAIL','fold_and_end':'FOLD_K END'}.items()}
    assert sum(d.values())==a['expected_toffolis'],(b,d)
    return dict(**trim(a,'expected_toffolis expected_score direct_t rotation_equivalents kmb_sha256'),combined=d,stages=b)
def reopened():
    def frontier(k):
        a=receipt('frontier64_'+k)
        return {'receipt':'receipts/frontier64_'+k+'.json','label':a['label'],
          'trials':[dict(**trim(z,'name overflows sign_flips bits rows postponed_x1_to_4 free_offset raw_failures'),
              fit=trim(z['fit'],'bound rejected min_margin inputs min_x failures')) for z in a['trials']]}
    def ddfull(k):
        d=receipt(k);z=d['measured']
        assert z['inputs']==N and z['status']=='PASS' and z['roundtrip']
        assert z['failures']==z['phase_disagreement']==z['dirty_scratch']==z['input_not_restored']==0
        return dict(receipt='receipts/'+k+'.json',**trim(d,'measured emitter kmx_sha256 model script code_sha256'))
    s=receipt('dd7code');v=receipt('ride65_variants')
    grid=receipt('dd64_shapes')
    return {'64':dict(f23_cr=frontier('cr'),f23_dd=frontier('dd'),divider_kernel=receipt('dd64_kernel'),
       calibrated=trim(s['numeric'],'tag lower excluded first_errors stats fit rot bad_early'),
       correction_shape_screen=trim(grid,'scope'),shape_count=len(grid['solutions']),
       all_x_circuits=[ddfull('dd64_q36_v1'),ddfull('dd64_q36_v2')],modular_third=receipt('dd_tri'),correction_bound=receipt('dd64_rank'),two_clean=receipt('two_clean')['tests'],
       scope='Only the complete circuits have a submission score. Short screens include explicitly relaxed rows.'),
      '65':dict(fold_key=dict(vqk=vq('key1'),audit='receipts/audit_key1.json',masks=receipt('leaf65_2b_hit'),
           certified_products=combine('key1'),split_counts=[364592,2859364],support=255,temporary_inputs=['DIV2 c2','DIV2 c3','DIV2 c4'],
           inverse_cleanup='HMR and phase repair on the recovered prior carry and both original operands',
           source='research/foldkey.py',search=['receipts/tree65_all.log','receipts/tree65_c1.log','receipts/leaf65_h03b.log','receipts/leaf65_h1a.log','receipts/qfit65_h1b.log']),
        div1_precision=dict(f4=receipt('frac_4_class'),scans=['receipts/fz65_scan.csv','receipts/fz0_hybrid.csv','receipts/fz_taper.csv','receipts/fz_skip.csv'],
           affine=receipt('affine65'),last_cell=receipt('edge65_local'),fractional='receipts/fzfour_lp.json',alternate='receipts/fzedge_lp.json',
           scope='Repriced numerical screens only. The per-input better setting has no reversible implementation as a selector in the score ledger.'),
        marker_search=dict(receipt='receipts/ride65_variants.json',small_x=v['domain'],
         fixed_angle_margin=v['minimum_slack'],runs=[dict(x4_patch=t['p4'],tested=len(t['assignments']),
              minimum_actual=min(t['assignments'],key=lambda a:len(a['fail'])),minimum_ideal=min(len(a['unavoidable']) for a in t['assignments'])) for t in v['variants']]),
         inverse_trials='receipts/unfold65.json',scale_alias='receipts/scale8_alias.json',
         transposition_experiments=['receipts/shift_11_16_127108.log','receipts/shift_10_14_877511.log'],
         scope='Low scale marker and alternate shift subword tests are restricted screens only.')}
def aggregate():
    p=receipt('published');s=p['name'];audit=receipt('audit_'+s);q=vq(s);cost=rd('work/'+s+'/output/cost_proof.json')
    assert audit['all_assertions']=='PASS'
    assert audit['published']==p and p['binary_sha256']==q['circuit_sha256']==sha(BASE/'invsqrt.kmb') and p['source_sha256']==sha(BASE/'source.zip')
    salts=['default','astra_sub55k_A','astra_sub55k_B']
    history={}
    for k in dict.fromkeys(['adapt1','cascade2','cube3','key1','key3','key4','key7','key9','key11','key12',s]):
        f=[f'receipts/official_{k}_{j}.json' for j in salts];a=[rd(x) for x in f]
        assert all(y['status']=='PASS' and y['verified_shots']==64*N for y in a)
        assert len({y['circuit_sha256'] for y in a})==1 and a[0]['circuit_sha256']==vq(k)['circuit_sha256']
        history[k]=dict(sha256=a[0]['circuit_sha256'],scores=[y['score'] for y in a],mean=statistics.mean(y['score'] for y in a),
                        official_receipts=f,shots_per_salt=64*N,status='3/3 PASS')
    a69=combine(69);a56=combine(56);a=combine(s)
    ladder=['delay1','burst1','adapt1','cascade2','bitflow1','bitflow2','cube1','cube2','cube3','key1']
    if s not in ladder:ladder.append(s)
    rows={k:dict(**ledger(k),vqk=vq(k)) for k in ladder}
    ext=BASE.parent/'invsqrt_astra_blitz_competitor_sub54k'/'analysis'
    agg=rd(ext/'public.json');stage=rd(ext/'v30_stages.json')
    public={k:sum(v['expected'] for j,v in stage.items() if j in keys.split()) for k,keys in {
        'normalize':'norm norm_back','root_and_centre':'root root_back centre centre_back','div1':'div1 div1_back',
        'div2':'div2 div2_back','high_order':'h1 h1_back','main':'bm bm_back','fold_and_end':'end'}.items()}
    assert sum(public.values())==F(agg['mean_toffoli'])
    targets={'supplied_public':58583.97,'stretch':55000.0,'published_clean69_vqk':61050.717592}
    def budget(a,t):
        r=a['rotation_equivalents']+a['direct_t']/4
        return dict(target=t,score_delta=a['expected_score']-t,arithmetic_strict_upper=t/36-r,
            products_to_save_strict=(a['expected_score']-t)/36,assumption='Q=36, same phase cost')
    globalb=receipt('universal')
    floor=receipt('floor');p24=globalb['rotation']['perfect_price']['24']
    astr=lambda z:rd('astra/'+z+'.json')
    profiles=astr('r2_rankcheck')['profiles']
    for z in profiles:
        z['Q33_lower_bound_using_R24']=(z['prices']['33']['products']+p24)*33
    bkm=astr('bkm_more')['variants']['(26, 27, (7, 22), 1, 0)']
    polekeys=['single_minimax_64_F26_g16_u4','single_minimax_128_F25_g18_u1','single_pade_128_F25_g18_u2','single_pade_256_F25_g18_u0']
    pa=receipt('pade_scan')['candidates']
    grid=receipt('taper_grid')['grid']
    mr=receipt('material_rank')
    passed=mr['passing_profiles']
    assert set(passed)=={k for k,v in grid.items() if not v['failures']}
    mat=dict(witness_count=mr['witness_size'],receipt='receipts/material_rank.json',
       scope='Only the required co-live word columns and two disjoint traversals, with arbitrary sharing within each. R24 price floor.',
       selected={k:z['rank_cost'] for k,z in mr['profiles'].items()},
       all_passers_minimum={key:min((v[key]['from_raw_lower'],k) for k,v in passed.items()) for key in next(iter(passed.values()))})
    packaged=dict(schema=1,benchmark=dict(task='invsqrt',n_p=10,x_min=1,x_max=N,input_width=22,precision_bits=24,
       tick='2^-64 turn',reference=receipt('reference'),working_dir=str(BASE),verifier='Google verify_submission_invsqrt.py, unmodified',network_uploads=0),
       conclusion=dict(winner=s,status='3/3 PASS',new_clean_room_improvement=history[s]['mean']<61050,below_supplied_V30=history[s]['mean']<58583.97,
         below_stretch=history[s]['mean']<55000,achieved_official_mean=history[s]['mean'],mean_gain_vs_reported_69_61050_717592=61050.717592-history[s]['mean'],
         gain_model_vs_model=a69['expected_score']-a['expected_score'],gain_products=a69['expected_toffolis']-a['expected_toffolis'],
         gain_local_vqk_vs_reported_69=61050.717592-q['score'],official_gap_to_supplied=history[s]['mean']-58583.97,
         official_gap_to_55000=history[s]['mean']-55000),
       winner=dict(**a,artifacts=p,audit=audit,proof_directory=f'work/{s}/output/',cost_proof=cost,local_vqk=q),
       verification_notes={'official':'3 salts, 64 shots per x per salt, unchanged original verifier',
           'native':'Windows Kickmix input, scratch and rounded phase walk in batches. One shot per x unless otherwise stated.',
           'vqk':'Independent WSL local verifier. Full domain x one measurement sample per x, unless otherwise stated.',
           'proof':'Exact support and dual certificates, all-input phase and HMR sign proofs recorded separately from sampling.',
           'scores':'Expected-score fields use exact arithmetic counts and the official floating-point logarithm. Finite samples have random counts.'},
       certified_runs=history,baselines=dict(local56=a56,local69=a69,reported56_official=61334.68,reported69_vqk=61050.717592,
         supplied_target=58583.97,pinned_competitor_aggregate=agg,competitor_inferred_intervals=public,
         competitor_source_hashes={k:sha(ext/(k+'.json')) for k in ('public','v30_stages')},
         attribution_caveat='Only aggregate local files consulted. Their pinned score differs from the requested target. Stage boundaries are inferred.'),
       milestone_circuits=rows,
       RQ1=dict(scope='Arbitrary weighted binary selectors on every input-independent transcript valid over the full domain. No distributional or verifier loopholes.',
             bound=trim(globalb,'rotation subset'),LP_winner=audit['lp'],LP_69=trim(receipt('phase_basis69')['original'],'min_margin bound inputs failures'),
             all_stream=vq('zeroroute'),all_stream_products=receipt('stream_all')['measured']['emitted_products'],
             folded=[vq('neon/'+f+'.json') for f in ('exp8c_vqk_q36_r32_receipt','exp13d_vqk_q36_r32_2prod_receipt','exp13e_vqk_q36_r31_receipt')],
             signed_lp='receipts/fold_inputs.json',signed_emitters='neon/ROUND2_RECEIPTS.json',dual_scope='Fixed selector words and specified whole-turn lifts only'),
       RQ2=dict(direct35=dict(**vq('direct35_score'),regenerated=receipt('direct35_rebuild'),generator='astra/source.zip',
            resources='one thread, --no-reaction-depth, 960 MiB address space'),
         multiplicative=dict(numerical_only=bkm,first_step_only=trim(astr('r2_prefix'),'method cases expected expected_total static_products num_ops Q retained_tags all_clear failures'),
             mixed_kernel_only=trim(astr('r2_decoder'),'kernel checked method isolated_cost restored_all_35 phase_mismatches'),
             suffix_only=trim(astr('r2_replay'),'native_count hash products rotations direct_t packed restored Q method price'),
             full_circuit=False,missing='Reversible intervening steps and full integration. Excluded in the specified carry-trace class.',
             rank_profiles=profiles,rows_for_rank=8192,scope='Actual reachable traces restricted to the indicated encoding, traversal count and carry signals')),
       RQ3=dict(budgets={k:{j:budget(v,t) for j,t in targets.items()} for k,v in [('69',a69),('winner',a)]},
            measured_savings_69_to_winner={k:v-a['combined'][k] for k,v in a69['combined'].items()},
            phase_fix=receipt('phase_short_exact'),restricted_bound=trim(floor,'N seed rows_sha256 adder_count adder_lb adder_T isolated_lb sum_rank row_expected row_ranks phase_lb with_individual_nonadder_cuts with_nonadder_cost_frozen'),
            scope='Fixed cuts in #69 only. No lower bound of 55000 established for unrestricted CR7.',
            lift_test={'signals':9,'first_products':9416,'pairs':3136,'final_assignments':6272,'wins':0,'receipt':'receipts/lift_census.log'}),
       RQ4=dict(real_pole_minimum=dict(**trim(receipt('pade_obstruction'),'segments_at_least least_gap'),
           constructive=trim(receipt('pade_36_real'),'count lower_margin witness F guard rounded'),
           scope='Contiguous pole-free common-lift real pieces over the indicated two octaves. Bound uses disjoint four-point witnesses.'),
           fixed_grid_lower_bounds={z['F']:z['n']+1 for z in astr('r2_pade')['proofs']},
           tapered=trim(astr('r2_taper_proof'),'g_le denominator_at_least maximum octaves intervals_per_octave segments_at_least least_gap_float'),
           scan_count=len(pa),ideal_scan={k:trim(v,'inputs failures first_failure min_margin min_x worst_ratio') for k,v in pa.items()},
           tapered_scan=dict(count=len(grid),passing=sum(v['failures']==0 for v in grid.values()),file='receipts/taper_grid.json'),
           affine_rank_witnesses=mat,actual_one_division=[native_row(k) for k in polekeys],
           shared_feedback=dict(**ledger('feed1'),vqk=vq('feed1')),root_pole=native_row('rootpole_circuit')),
       specialists={'A':'GPT 6.3 Astra max, rounds 1 and 2, replacement explicitly requested for unavailable Opus result',
           'B':'Gemini 4 Neon xhigh, rounds 1 and 2',
           'files':{f:sha(BASE/f) for f in ['astra/ROUND1.md','astra/ROUND2.md','neon/ROUND1.md','neon/ROUND2.md','neon/ROUND2_RECEIPTS.json']}},
       resources={'gpu_used':False,'wsl_max_workers':2,'wsl_address_limit_MiB':960,'official_binary_caps':'MemoryMax=388M MemoryHigh=345M MemorySwapMax=520M CPUQuota=185%',
          'exceptions':['Early #69 unbatched auxiliary proof peaked at 605204480 bytes. Retired and replaced by eight disjoint batches and a hard working-set ceiling.',
              'WSL reference-only sizing test peaked at 496744 KiB, above 500000000 bytes. Subsequent official runs used OS memory control.',
              'An early salt run for adapt1 under a lower swap ceiling terminated without a verdict. Same salt rerun passed.',
              'A first Q35 vqk traversal exhausted its address limit while computing reaction depth. Scoring completed without that diagnostic.']})
    packaged['reopened']=reopened()
    progress=['key1','key2','key3','key4','key5','key6','key7','key8','key9','key10','key11','key12','key13']
    for k in progress:
        if k not in packaged['milestone_circuits']:
            packaged['milestone_circuits'][k]=dict(**ledger(k),vqk=vq(k))
        p=rd(f'work/{k}/output/measurement_proof.json')
        assert len(p['scenarios'])==8 and p['domain']==N and p['residual_signs']==0
        assert p['scratch_clean'] and p['input_restored']
        assert rd(f'work/{k}/output/domain.json')['phase_mismatches']==0
    release=packaged['milestone_circuits']
    packaged['local_best']=min(release,key=lambda k:release[k]['vqk']['score'])
    packaged['reopened']['65'].update(
        carry_decoder=dict(previous=8,intermediate=7,selected=6,source='research/carry6.py',witness=[141,3,8,6,80,36,70,126,138,74,244,236,294],
           projection_direction=72,selected_control=6,transformed_input=3,logical_grid=523267,legal_unique_P=447324,care=113,
           receipts=['receipts/one2.log','receipts/rc0.log','receipts/rc2.log','receipts/qu0.log','receipts/qu2.log','receipts/delta0.log']),
        combined={k:dict(**combine(k),verification=f'work/{k}/output/measurement_proof.json',phase=f'work/{k}/output/domain.json') for k in progress},
        endpoint=dict(report='neon/follow_end/REPORT.md',record='neon/follow_end/RECEIPT.json',patch_sha256=sha(BASE/'neon/follow_end/end_opt.patch'),
           costs={'digits':8,'class':9.5,'rotation_routing':102.5,'unclass':0,'inverse_digits':14.5}),
        norm=dict(report='astra/follow_norm/FOLLOW_NORM.md',record='astra/follow_norm/RESULTS.json',patch_sha256=sha(BASE/'astra/follow_norm/norm9475.patch'),
           proof_sha256=sha(BASE/'astra/follow_norm/branches_nested.patch'),forward=52,reverse=42.75))
    tr=receipt('trit65')
    packaged['RQ1'].update(terminal_classes=receipt('hot65'),three_level=dict(cases=tr['candidates'],raw=tr['best_screen'][0][0],
        max_separated_margin=max(w['fit']['min_margin'] for w in tr['separated']),receipt='receipts/trit65.json'))
    packaged['RQ3']['higher_prefix']=receipt('highcut')
    packaged['reopened']['65'].update(
        endpoint_early_retirement=dict(before=134.5,after=132.5,by_step=[7,9.5,102.5,0,13.5],projected_choices=3047982,
          care_per_problem=48,after_projection=130,after_rank=44,simultaneous_order_hits=0,delayed_order_hits=4,
          witnesses=[receipt('endpoint65')['results'][0][0],receipt('extend65')['results'][0]],
          files=['research/pulse65.py','research/pulse2.py','receipts/prefix65.log','receipts/switch65.json',
               'receipts/endpoint65.json','receipts/extend65.json']),
        joint_carry_and_lift=dict(projected_cases=7935844,candidates=40,winners=[12,13,15,16],
          witness=receipt('allcarry65')['results'][12],before=9,after=8,offset_axes=[2,3,4],combined_ho=119,
          files=['receipts/allcarry65.log','receipts/allcarry65.json','research/jointlift65.py']),
        norm_subspaces=receipt('span65'),norm_elimination='receipts/clean65.json',additional_shift_screen='receipts/median11_16a.log')
    packaged['RQ3']['two_digit_terminal']=receipt('leafrank65')
    packaged['RQ3']['later_carry_degree']=receipt('adjacent65')
    packaged['RQ3']['fourth_rounding']={'source':'research/muxemit.py','control':'first discarded divisor digit',
       'initial':receipt('mux65'),'search':'receipts/soft65_129.json','exchange':'receipts/air4_search.json',
       'search_masks':receipt('air4_search')['tested'][-1][1],'decoder':receipt('stump65_air4_winner'),
       'reviewed_costs':{k:combine(k)for k in ('key7','key8','key9')},
       'third_screen':'receipts/third65.json'}
    packaged['RQ3']['folded_low_controls']={'sign_rank':receipt('biasdir65'),'tested_offsets':receipt('bias65')}
    packaged['reopened']['65']['linear_shift_test']={'file':'receipts/arc65_1.log','source':'research/arc65.cc',
      'gates':'controlled binary transvections with arbitrary parity input and fanout',
      'count':1844271,'nodes':599123744,'limited':281506,'shorter_found':0,
      'claim':'restricted search only'}
    gr=receipt('wildref')
    pal=receipt('wildpalette')
    packaged['RQ1']['coarse_fine']=dict(grid=gr['phase'],ideal='perfect rounded phase word, arbitrary rotation charge only',
        palette=trim(pal,'base_offsets shift stats angular_ticks'),ideal_R31=pal['scores']['16'],
        direct='receipts/wildpalette.json',code='research/wildpalette.py')
    packaged['RQ4']['numerator_feedback']=dict(
        sites=[f'receipts/wildpade_{j}_{v}.json'for j,v in ((7,12),(8,12),(8,13),(9,12),(9,13))],
        grids={f'{j}_{v}':receipt(f'wildpade_{j}_{v}')['trials'] for j,v in ((7,12),(8,12),(8,13),(9,12),(9,13))},
        full_binaries=[native_row(f'wildemit_R{j}')for j in (32,31)],
        circuit_source='research/wildemit.py',lookup='research/wildanf.py')
    packaged['RQ2']['odd_centres']=dict(label='CR6 and CR5 using shared continued-root precision and recentering',
        sweep={j:dict(receipt=f'receipts/wildcr{j}.json',count=len(receipt(f'wildcr{j}')['trials']),calibration=receipt(f'wildcrfit{j}')) for j in (5,6)},
        odd_sublattice=gr['odd'],full_binaries=[native_row(j)for j in ('wildwall6_0','wildwall5_2')])
    packaged['RQ3']['cross_stage']=dict(
        table={k:combine(k)for k in ('key9','key10','key11')},programs=receipt('key11_basis')['inverse_projection'],
        conditional_cubic=receipt('wildbilinear'),signs_screen=trim(receipt('wildtrace_key11'),'tag digest sample milestones'),
        rejected_projection=receipt('wilddebtfull_key11')['sol']['proof'],wider_projection=receipt('wilddebtwide_key11'),
        idle_pair=receipt('wildduo'),zero_tail=dict(support=gr['zero_tail'],programs=receipt('wildpack')['cases'],
        cost=combine('packed11'),verification=vq('packed11')),trajectory=receipt('window0'),post=receipt('stump65_window0'),
        reachable=receipt('wildcells'),grid=receipt('wgrid00'),grid_scope='Propagated uint64 screens at fixed angles before final LP and physical validation')
    packaged['RQ3']['cross_stage'].update(
        low_divisor_recovery=dict(source='research/wildeageremit.py',outputs=receipt('wildeager')['cases'],
            gap=receipt('wildslice')['cases']['3']['trials'][4],cost=combine('eager11'),verification=vq('eager11')),
        combined_grid=dict(log='receipts/wgrid00.log',logical_comparisons=131072*N,
            designs=131072,dividends=5806797,branches=29448806,leaves=30468852,words=10369382,flagged_combinations=448732808,
            retained_families=receipt('wc_initial'),disclaimer='Optimistic LP bounds allow a different U0 at every x. Labels and angular wrap classes outside the tested family are unconstrained.'),
        j16_direct=dict(source='research/wildfront16.py',initial_response=receipt('wco_1')['winner']['upper'],
            separated=receipt('wfull1')['winner']['fit']['min_margin'],mask_exchanges=receipt('wvp1_search')['tested'][-1][1],
            adjusted=receipt('wvs1')['winner'],pre=receipt('wpre1_hit'),post=receipt('stump65_wvs1'),
            affected_dividends=213005,old_failures=29,optimistic_failures=5,
            arithmetic=combine('key12'),verification=vq('key12'),unary=['receipts/flowone11.json','receipts/flowone12_exact.json']),
        natural_x4=dict(removed_products=2,changed_labels=[4,7,10],delta_Y_transmitted_at_bit=11,
            position='First residue-three permutation to inverse permutation',source=['research/aliasemit.py','research/aliasfix.py'],
            raw_quotient=261119,high_candidate=receipt('aliasflow_key12'),parities=receipt('aliasjoin'),
            adverse_overflows=receipt('carryfull_key12'),fixed_overflows=receipt('carryfull_key13'),exchanges=receipt('aliascols2'),
            pre=receipt('wpre21_hit'),post=receipt('stump65_alias21'),arithmetic=combine('key13'),verification=vq('key13'),
            proof='work/key13/output/measurement_proof.json',replay='work/clean_key13/retry_proof.log'))
    packaged['resources']['exceptions']+=['An auxiliary screen accidentally loaded an older cubic. It failed the control run and was retired. flowone12_exact uses an isolated import and reproduces zero baseline failures.',
       'Temporary Windows commit pressure interrupted an optional source replay, an R32 calculation and a superseded terminal driver. Missing source checks were rerun successfully. The R32 pass completed in smaller batches. No claim is based on the interrupted sweeps.']
    chair=BASE/'council_01/chair'
    tactical={q.stem:rd(q)for q in sorted(chair.glob('direct_key*.json'))}
    packaged['RQ1']['R32_tactical']=dict(fixed_passes=tactical,code='council_01/chair/rotation.py',
        scope='Anchored reductions on the candidate and the retained rows invariant under both U0 choices. A negative signed upper bound is local to the specified two-bank mapping.')
    packaged['schema']=7
    dump('RESULTS.json',packaged)
    print(packaged['conclusion']);print('bytes',(BASE/'RESULTS.json').stat().st_size,'peak',check_rss())
if __name__=='__main__':aggregate()
