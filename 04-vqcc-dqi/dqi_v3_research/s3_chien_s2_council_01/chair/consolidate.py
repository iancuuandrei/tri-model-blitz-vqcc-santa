# SPDX-License-Identifier: Apache-2.0
"""Reconcile evidence without assigning a CPU reference, partial circuit or negative screen a score."""
from fixtures76 import *
import argparse
ROSTER=('astra_fusion','astra_return','astra_scan','neon_walk','neon_chien','neon_width','neon_cross','neon_s2')
RETURNED=ROSTER
CHAIR=('audit','fixtures','native','cross_move','bridge1','lowered','lift','trace_width','trace_route','jet_signs')
def combine():
    home=HOME
    raw={x:read(home/'receipts'/(x+'.json')) for x in CHAIR}
    vv={x:v['VERIFIED'] for x,v in raw.items()}
    for o in vv.values():assert 0<o["peak_RSS_bytes"]<400_000_000
    hist=raw['audit']['CERTIFIED'];a=vv['audit'];words=vv['fixtures'];phys=vv['native']
    assert len(words['historical'])==14 and sum(words['weight_hist'])==words['weighted']==102400
    assert phys['reference_sha256']==words['full_hash']
    assert phys['proportionality_errors']==0 and phys['counts']['different_scale']==102396
    assert vv['cross_move']['corrected_errors']==vv['cross_move']['modular_errors']==0
    assert vv['cross_move']['results'][0][0]['uncorrected_differences']==204688
    for name in ('cross_move','bridge1','lowered'):
        q=vv[name]
        assert q['sha_input']==phys['sha256'] and q['sha_output']==vv['cross_move']['sha_output']
        assert q['weighted']==102400 and q['historical']==14
        assert raw[name]['PROJECTED']['build'] is False
    lowered=vv['lowered'];local=lowered['isolated']
    assert lowered['errors']==0 and lowered['omission_controls']==168
    assert lowered['coefficients_checked']==168*102414
    assert local['peak_Q']==889 and local['new_forward_subtotal']+local['explicit_return_T']==local['ops']['CCX']
    assert local['ops']['HMR']==168 and local['external_Q']==865
    assert vv['lift']['extension']['standalone_g_floor']==18 and vv['lift']['original_static']==11040
    assert vv['trace_width']['min_extra_width']==30 and vv['trace_width']['minimum_added_depth_one_T']==51
    receipts={};info={};members={}
    for tag in RETURNED:
        root=home/tag
        assert (root/'REPORT.md').is_file() and (root/'check.py').is_file()
        receipts[tag]=read(root/'receipt.json')
        info[tag]=read(root/'handoff.json')
        assert info[tag]['track'].startswith(tag)
        assert info[tag].get('build_eligible') is not True
        members[tag]=dict(report=f'{tag}/REPORT.md',receipt=f'{tag}/receipt.json',
            model='gpt-6.3-astra' if tag.startswith('astra_') else 'gemini-4-neon-xhigh',
            effort='max' if tag.startswith('astra_') else 'xhigh',qualified=False,
            receipt_sha256=digest(root/'receipt.json'),check_sha256=digest(root/'check.py'))
    assert vv['trace_width']['input_sha256']==members['neon_walk']['check_sha256']
    ref=read(BASE/'audit'/'intake.json')['VERIFIED']
    assert ref['phase17_equivalent'] and ref['quotient59_static']['converter_return']==59
    assert ref['S3_static']==a['converter'] and ref['stages_static']==a['stages']
    assert math.isclose(sum(ref['replayed_premiums'].values()),ref['total_premium'],abs_tol=1e-8)
    width=receipts['neon_width'];crosswidth=width['exp4_q900_structural_audit']
    listw=crosswidth['structural_candidates']
    assert len(listw)==11 and all(not (q['passes_Q900'] and q['passes_10k_T']) for q in listw)
    means=width['exp1_baseline_and_economics']['certified_76']['stage_means']
    assert abs(sum(means.values())-hist['charged_T'])<1e-7
    for key,v in ref['replayed_premiums'].items():assert abs(means[key+'_return']-means[key]-v)<1e-7
    s3ret=means['converter_return'];s3=means['converter']+s3ret
    chien=receipts['neon_chien']
    assert chien['VERIFIED_cohort']['dn_sha256']==words['full_hash']
    cp=chien['VERIFIED_archive']
    assert cp['middle_locator_sweeps_total_T']==18128
    assert abs(cp['s3_plus_chien_charged']-s3-means['chien'])<1e-5
    assert sum(cp['s3_disjoint_buckets'].values())==cp['s3_total_static']==88959
    walk=receipts['neon_walk']['VERIFIED'];cost=walk['experiment_1_s3_ledger']
    parts=cost['buckets'].copy();parts['final_cells_fwd_1to7_raw']-=273
    parts['final_cells_fwd_1to7_after_jet']=parts.pop('final_cells_fwd_1to7_raw')
    assert sum(parts.values())==cost['s3_total_static']==88959
    assert parts['walk_services_fwd']+parts['walk_services_rev']==25864
    calls=cost['walk_services']
    assert calls['W5_restore_divide_rev']==7*calls['W6_restore_divide_fused0_rev']==3899
    old=calls['W4_source_to_payloads_fwd']//7+parts['final_cells_fwd_1to7_after_jet']//7+1458
    assert old==2326 and old-local['new_forward_subtotal']==93
    m=walk['experiment_2_already_present']
    assert (m['gf64_mul_source76_CCX'],m['inv3_source76_inplace_CCX'],m['inv3_source76_inplace_aux'])==(15,3,0)
    assert m['phase17_verified_4096_pairs']['errors']==0
    exp=walk['experiment_3_4_gates_and_obstructions']
    assert exp['cohort']['dn_sha256']==words['full_hash']
    summary=[]
    for letter in 'ABC':
        z,=[v for k,v in exp['gate_experiments'].items() if k.startswith('exp_3'+letter+'_')]
        assert z['phase_errors']==0 and z['samples']==102400 and z['witness_and_edge']==175
        summary.append([z['T_static'],z['peak_Q']])
    assert summary==[[218,889],[158,910],[225,889]]
    join=receipts['astra_fusion']
    assert join['eligible'] is False and join['verified']['places']==words['places']
    reject=join['projected']
    assert reject['partial_T_even_dropping_all_in_scope_guards']-reject['old_optimistic_allocated_static_T']==930
    sc=receipts['astra_scan'];ret=receipts['astra_return']
    assert sc['script_sha256']==members['astra_scan']['check_sha256'] and ret['sha256_check_py']==members['astra_return']['check_sha256']
    assert sc['pilot']['n']==102400
    cap=[sc['cost']['selected_bit']['14']['archived_mean_net_cap'],sc['cost']['quadratic_full_K']['upper_mean_net_T']]
    assert all(0<k<294 for k in cap)
    count=ret['weighted']['counts']
    assert count['zero_sources']==128753 and count['steps']==3379200 and count['gauge_low_zero']==phys['counts']['low_carry_zero']
    assert ret['affine_witness']['upper_bound_T_if_only_suffix_after_adjoint_removed']==478
    assert not ret['build_eligible'] and ret['HMR_obstruction']['min_products_one_layer']==15
    route=vv['trace_route']
    assert route['sha_input']==phys['sha256']
    checksums=0
    for v in route['cases'].values():
        assert v['control_samples']==102414
        gate,control=v['phase'],v['controls']
        assert gate['phase_errors']==gate['hmr_error_lanes']==control['restoration_errors']==control['linear_value_errors']==0
        assert gate['T']==158 and gate['peak_Q']==910 and control['no_pivot']==907
        assert control['extra_T']==control['extra_qubits']==0 and min(control['pivot_counts'])>0
        checksums+=gate['hmr_checked_lanes']
    assert checksums==45*2*102414
    cr=receipts['neon_cross']
    jet=vv['jet_signs']
    assert jet['agent_source_sha256']==members['neon_cross']['check_sha256'] and jet['sha_input']==phys['sha256']
    assert cr['summary']['net_saved_static_T']==-104 and not cr['summary']['build_eligible']
    assert cr['wk2_sample_audit']['lvl0_cross_hermite_identity_errors']==0
    assert cr['wk2_sample_audit']['lvl0_cross_hermite_identity_checks']==716800
    for v,z,q,h in [('incumbent_76','hermite_incumbent_76',810,244),('s2_shared','hermite_s2_shared_candidate',823,221)]:
        check=jet['comparison'][v];oldrun=cr['bitplane_verifications'][z]['wk2']
        assert oldrun['T_ret_static']==check['return_T']==q and check['peak_Q']==889
        assert check['nonzero_before_payment']==check['exposed_HMR']==oldrun['hmr_bits_per_shot']==h
        assert check['checked']==102414*h and check['remaining_sign_coefficients']==check['local_value_errors']==0
    s2=receipts['neon_s2']
    e2=s2['s2_dn_replay'];flags=s2['retire_flag_opt_verification']
    assert e2['dn_data_sha256']==words['full_hash'] and e2['total_s2_closing_transitions']==102414*33
    assert e2['singular_transitions_weighted']==count['zero_sources'] and e2['singular_transitions_historical']==14
    assert e2['norm12_zero_equiv_errors']==e2['norm6_zero_equiv_errors']==e2['remainder_errors_regular']==e2['remainder_errors_singular']==0
    f=flags['candidate_retire_flag_opt'];delta=flags['net_delta_over_7_calls_in_extract_return']
    assert f['peak_Q']==889 and f['total_state_branch_evals']==3*(1<<24)
    assert f['phase_errors']==f['value_errors']==0 and flags['negative_control']['caught']
    assert delta['saved_static_T']==7 and delta['saved_mean_T']==1.75 and not delta['meets_500T_review_gate']
    extra=dict(hermite_compare=jet['comparison'],S2_including_history=e2['total_s2_closing_transitions'],
        flag_states_times_branches=f['total_state_branch_evals'],flag_local_Q=f['peak_Q'])
    targets=raw['audit']['PROJECTED']['required_mean_saving_strict_T']
    exact={q:{k:math.floor(c)+1 for k,c in prices.items() if k!='306.231705418'} for q,prices in targets.items()}
    assert exact['889']=={'304.332':2018,'300':6620,'299':7682,'290':17241}
    return dict(schema="s3_chien_s2_council_01/1",CERTIFIED=hist,VERIFIED=dict(
        input_limit="14 archived shifted witnesses. Official, native and historical qualification counts apply only to #76.",
        source_entries=a['manifest_entries'],source_manifest=a['manifest_sha256'],
        stages_static=a['stages'],reconstructed_means=means,return_premiums=ref['replayed_premiums'],return_total=ref['total_premium'],
        S3_static=parts,S3_charged=s3,S3_middle_locator_subset_T=cp['middle_locator_sweeps_total_T'],
        local_sample=dict(weighted=words['weighted'],historical=len(words['historical']),seed=words['seed'],
            original_scale_sha256=words['full_hash'],native_scale_sha256=phys['sha256'],different_scales=phys['counts']['different_scale'],
            swapped_carry=phys['counts']['low_carry_zero'],nontrivial_escrow=count['nontrivial_escrow'],S3_output_sha256=lowered['sha_output']),
        new_forward_joint=local,checked_mask_coefficients=lowered['coefficients_checked'],mask_negative_controls=lowered['omission_controls'],
        new_forward_local_errors=lowered['errors'],q_move_changed_rows=204688,S2_zero_pivots=count['zero_sources'],
        locally_tested_stream_static_T_Q=summary,dual_cut_min_Q=vv['trace_width']['minimum_Q'],dual_retested_mask_coefficients=checksums,
        unqualified_width_candidates=len(listw),receipt_files={k:'receipts/'+k+'.json' for k in CHAIR},
        members=members,extra=extra,member_count=len(members),pending=[k for k in ROSTER if k not in RETURNED]),
        PROJECTED=dict(reference_B_user=304.332,R0=a['R0'],strict_mean_T_saving_thresholds=targets,min_integer_savings=exact,
        structural_minimum_Q900_strict=10000,local_forward_static_difference=old-local['new_forward_subtotal'],
        scan_W14_conditional_mean_caps=cap,scale_alternation_best_static_cap=478,separate_join_regression_floor=930,flag_7_static_saving_T=7,flag_7_expected_saving_T=1.75,
        measured_global_Q=None,measured_net_charged_T_saved=None,new_score=None),
        decision=dict(keep=76,verified_credit_T=0,gate_T=500,build=False,official_or_native_requalification=False,upload=False,
            note="No candidate complete on both directions. Isolated margins and restricted upper bounds cannot be added."))
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--freeze',action='store_true')
    args=parser.parse_args()
    dest=HOME/'RESULTS.json'
    obj=combine()
    if args.verify:
        assert not args.freeze
        assert read(dest)==obj
    if args.freeze:
        dest.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print("VERIFIED cross-checks",obj['VERIFIED']['member_count'],obj['VERIFIED']['pending'],obj['decision'])
if __name__=='__main__':main()
