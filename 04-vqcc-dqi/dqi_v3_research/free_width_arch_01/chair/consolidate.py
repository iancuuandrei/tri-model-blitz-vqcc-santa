# SPDX-License-Identifier: Apache-2.0
"""One reconciled set of model costs and actual test scopes. Read members on delivery only."""
from core import *
def writeback(rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return buf.getvalue()
def verify():
    receipt=ROOT/'receipts'
    files='budget euclid17 direct lifting pivot leaf chart screen scan joint splice bridge cross seed seeded flags twin horner align council'.split()
    docs={k:read(receipt/(k+'.json')) for k in files}
    ver={k:x['VERIFIED'] for k,x in docs.items()}
    est={k:x['PROJECTED'] for k,x in docs.items()}
    for k in files:
        assert 0<ver[k]['peak_RSS_bytes']<400_000_000 and est[k]['build'] is False
    assert docs['budget']['CERTIFIED']==cert
    assert ver['budget']['source_manifest']==559 and ver['budget']['old_round_manifest']==68
    assert ver['budget']['sha_input']==ver['euclid17']['sha_input']==ver['chart']['sha_input']
    d=ver['direct'];e=ver['euclid17'];l=ver['lifting'];c=ver['chart']
    assert d['weighted']==l['weighted']==e['weighted']==102400
    assert d['historical']==l['historical']==e['historical']==14
    assert d['raw_70_moments_sha256']==l['sha_input']
    assert d['monic_D_K_sha256']==c['monic_D_K_sha256']
    assert d['restored_K76_sha256']==e['original_chart_K_sha256']==old['VERIFIED']['local_sample']['S3_output_sha256']
    assert d['zero_word_failures']==l['zero_reconstruction_errors']==c['errors']==e['word_inverse_errors']==e['modular_errors']==0
    assert d['designed']==l['directed_total']==631 and e['directed']==612
    counts=d['cohorts'][0]['counts']
    assert counts['any_trace_jump']==e['cases_by_missing_pivots'][0]['1']==409
    assert counts['any_locator_jump']+counts['any_trace_jump']-counts['both']==1138
    assert d['cohorts'][0]['non_normal']['18']==l['cohorts'][0]['cut']['17']==l['old_r7_status_on_missed_indices']['non_normal_pade_order_lt_2m']==38
    assert l['directed']['no_progress']==154
    assert digest(R7/'gemini_workspace'/'hgcd_lifting.py')==l['old_code_sha256']
    assert digest(C1/'neon_walk'/'check.py')==ver['pivot']['imported_gate_model']
    ledger=ver['pivot']['ledger'];leaf=ver['leaf']['ledger'];ct=c['chart']
    assert ledger['forward']==ledger['reverse']==ct['subtotals']['isolated_first_pivot_forward']==ct['subtotals']['isolated_first_pivot_return']==622
    assert ledger['peak']==ct['with_pivot_Q']==932 and ct['chart_Q']==840
    assert ledger['HMR_total']==ct['HMR_per_instance']==408
    for v in ver['pivot']['cases'].values():
        assert v['value_errors']==v['phase_errors']==0 and v['checked_coefficients']==v['rows']*408
    assert ver['pivot']['all_HMR_checked']==(2*102414+16384)*408
    assert c['pivot_checks_same_as_standalone_not_additive']==102414*408
    assert ct['chart_T']==31584 and ct['chart_HMR']==0
    assert leaf['forward']==leaf['reverse']==130 and leaf['total_masks']==124 and leaf['aux']==43
    for k in ('matched','all_denominators'):
        t=ver['leaf'][k]
        assert t['mask_coefficients']==t['rows']*124 and t['value_errors']==t['residual_masks']==0
    sc=ver['scan']
    assert sc['independent_bit_test_pairs']==4026*4*144 and sc['linear_value_errors']==sc['mask_inverse_errors']==sc['extra_T']==0
    assert ver['screen']['table_sha256']==digest(receipt/'screen.csv')
    grid=list(csv.DictReader((receipt/'screen.csv').open()))
    caps=list(csv.DictReader((receipt/'width.csv').open()))
    assert len(grid)==len(caps)==262
    sp=est['screen']
    for q,(v,w) in enumerate(zip(grid,caps,strict=True),889):
        assert int(w['Q'])==int(v['Q'])==q
        for key in ('total','S3','DN','DK'):
            t=limits(q)[key];assert math.ceil(t)-1==int(w['max_'+key+'_integer_T'])
        z=int(v['front_T'])
        assert abs(float(v['DN'])-score(q,z+S3+COST))<1e-8
        assert abs(float(v['DK'])-score(q,z+sp['direct_middle']['whole_both_ways']+COST))<1e-8
    assert min(float(t['DN']) for t in grid)==sp['DN_best']['DN']
    assert all(300<float(t['DN'])<float(t['DK']) for t in grid)
    assert est['euclid17']['subtotal_T']>limits(889)['S3']
    assert sp['extra_leaf_T']==(leaf['forward']-42)*70
    assert sp['DN_best']['front_T']==sum(sp['best_front_ledger_one_way'].values())*84+sp['extra_leaf_T']
    assert sp['direct_middle']['whole_both_ways']==31584+84*sum(sp['direct_middle']['separate_products_one_way'].values())
    joint=ver['joint'];j=est['joint']
    assert joint['sha_DN']==d['monic_D_N_sha256'] and joint['sha_DK']==d['monic_D_K_sha256']
    assert joint['ledger']['T']==17046 and joint['ledger']['peak_Q']==840 and joint['value_errors']==joint['phase_errors']==0
    assert j['most_favorable']['excess_even_if_free_T']>0 and j['after_gift_S3_T']==85590
    assert j['front_plus_S3']['missing_boundaries_B']<300<j['most_favorable']['all_scale_calls_free_B']
    roster=read(ROOT/'COUNCIL.json')
    assert len(roster)==8
    council=dict(requested=len(roster),delivered=[],replayed=[],pending=[],reports={})
    for k,obj in roster.items():
        assert k.isidentifier()
        if obj['status']=='pending':
            council['pending'].append(k);continue
        if obj['status']!='delivered':
            council.setdefault('unavailable',[]).append(k);continue
        council['delivered'].append(k)
        if obj['replayed']:council['replayed'].append(k)
        f=ROOT/k
        assert (f/'REPORT.md').is_file()
        for fp in ('handoff.json','receipt.json'):read(f/fp)
        council['reports'][k]=dict(report=f'{k}/REPORT.md',tag=obj['scope'],model=obj['executed_model'],level=obj['setting'],
            script_sha256=digest(f/'check.py'),receipt_sha256=digest(f/'receipt.json'),evidence=obj['summary'])
    # A member is admitted here only after deterministic replay. Verify the input scales
    # and disjoint ledgers against the composed circuit on the same live registers.
    assert 'astra_trace' in council['replayed']
    trace=read(ROOT/'astra_trace'/'receipt.json')
    m=trace['VERIFIED'];t=trace['PROJECTED']['tariff'];x=ver['splice'];y=est['splice']
    assert m['all_masks_individually_checked'] and m['directed_edges']==153
    assert m['own_check_sha256']==x['member_source']==council['reports']['astra_trace']['script_sha256']
    assert x['member_receipt']==council['reports']['astra_trace']['receipt_sha256']
    assert all(digest(ROOT/a)==h for a,h in m['dependencies'].items())
    assert m['fixture_hashes']['monic_D_K_sha256']==x['sha_DK']==d['monic_D_K_sha256']
    assert x['sha_DN']==d['monic_D_N_sha256'] and x['missed_degrees']==409
    assert x['weighted']==m['weighted']==102400 and x['historical']==m['historical']==14
    for part,size in (('full',102414),('directed',153*36)):
        a=m[part]
        assert a['rows']==size and a['peak_Q']==x['peak_Q']==936
        assert a['state_errors']==a['phase_errors']==a['dirty_scratch']==0
        assert a['forward_T']==a['return_T']==t['middle_each_T']==2029398
        assert a['HMR_checks']==size*x['HMR_masks']==size*2*a['HMR_each']
    assert x['value_errors']==x['phase_errors']==x['dirty_scratch']==0
    assert x['HMR_coefficients']==m['full']['HMR_checks']==24928386912
    assert x['T_both']==2*sum(x['parts_each'].values())==2*x['ops_each']['CCX']==4063326
    assert x['boundary_both']==x['T_both']-2*x['parts_each']['packed']==22674
    assert x['same_input_prior_T']==ct['chart_T']+2*t['middle_each_T']==4090380
    assert x['both_T_if_input_is_D_and_low_moments']==x['T_both']+2*x['triangular_low_to_n_T_each']==4075674
    assert x['same_input_prior_T']-x['both_T_if_input_is_D_and_low_moments']==x['same_input_local_delta_T']==14706
    # For one generic normalized update on two RHS, including the overwritten
    # diagonal slot, there are 2*17 independent bilinear coordinate forms.
    # This charge is only for the separated model. No claim for fused bit circuits.
    norm_data=2*17*17*2*42
    room={int(row['Q']):limits(int(row['Q']))['DK']-int(row['front_T'])-x['boundary_both'] for row in grid}
    best=max((r,q) for q,r in room.items() if q>=x['peak_Q'])
    assert (best[0],best[1])==(y['slides_budget_exclusive_Q936'],936)
    assert max(room.values())==y['best_slides_budget_exclusive']
    assert best[0]<norm_data==48552 and max(q for q,r in room.items() if r>norm_data)==931
    splice_model=dict(**y,normalized_generic_RHS_both_T=norm_data,largest_Q_passing_data_only=931,
        max_budget_Q936_up=best[0],at_Q=best[1],excess_at_or_above_936_T=norm_data-best[0])
    from assembly_check import verify_members
    combo,conditional=verify_members(ver,est,council)
    assert len(council['replayed'])==len(council['delivered'])==8 and not council['pending']
    from council import audit as check_assembly, evaluate as screens
    summary=check_assembly();results=ver['council'];model=est['council']
    for key,v in summary.items():assert results[key]==v
    for tag,hsh in results['partner_receipts'].items():assert hsh==council['reports']['neon_'+tag]['receipt_sha256']
    assert digest(receipt/'council.csv')==results['model_table_sha']
    assert (receipt/'council.csv').read_text()==writeback(screens(summary['including_rotations_T']))
    assert model['forced_18_with_M1_children']['front_T']==222892 and model['most_room']['Q']==889
    assert model['remaining_excess_if_free_T']>0 and model['budget_290B_exclusive_T']<13000
    return dict(schema="free_width_arch_01/2",CERTIFIED=cert,
        VERIFIED=dict(cohort=dict(weighted=102400,historical_singular=14,seed=ver['budget']['seed'],
                    S_sha256=l['sha_input'],K76_sha256=d['restored_K76_sha256'],DK_monic_sha256=d['monic_D_K_sha256']),
            audit_files=559,word_errors=0,locator_and_trace=counts,skips_union=1138,
            corrected_top_cuts=38,nonprogress_directed=154,reference_cases=631,
            pivot=ledger,leaf=leaf,chart_T=ct['chart_T'],scan_basis_pairs=sc['independent_bit_test_pairs'],monic_S3_boundary_T=joint['ledger']['T'],
            monic_splice=x,joined_approaches=combo,completed_council=results,
            included_tests={k:'receipts/'+k+'.json' for k in files},largest_receipt_RSS=max(t['peak_RSS_bytes'] for t in ver.values())),
        PROJECTED=dict(R0=R0,global_target_B=300,completed_council=model,joined_screens=conditional,splice_model=splice_model,limits=est['budget']['cap_exclusive'],euclid17_screen=est['euclid17'],
            split_program=sp['DN_best'],split_program_920_plus=sp['DN_best_ge_920'],
            direct_separate_model_932_plus=sp['DK_best_ge_932'],combined_screen=j['most_favorable'],net_charged_saving=None,new_Q=None,new_score=None),
        council=council,decision=dict(keep=76,eligibility=False,credited_saving_T=0,build=False,official_reverification=False,upload=False))
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';z=verify()
    if '--verify' in sys.argv:assert read(dest)==z
    elif '--freeze' in sys.argv:dest.write_text(json.dumps(z,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('VERIFIED cross-checks',len(z['VERIFIED']['included_tests']),len(z['council']['delivered']),len(z['council']['replayed']),z['decision'])
