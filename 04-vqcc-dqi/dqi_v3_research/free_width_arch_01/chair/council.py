# SPDX-License-Identifier: Apache-2.0
"""Reconcile five reproduced Neon reports with the three Astra interfaces.
All prices involving unsynthesized operations are conditional screens only."""
from core import *
from price import merge,tri,refresh
from functools import cache
def receipt(name):return read(ROOT/'receipts'/(name+'.json'))['VERIFIED']
def submission(name):return read(ROOT/name/'receipt.json')
@cache
def dp(n,b,req):
    # Reproduce the M1 optimistic model: grant prefix access, block regeneration
    # and reuse of the left buffer in the refresh branch. Never price as a circuit.
    if n==1:return (1,0,'leaf')
    def split(m):
        r=n-m;l=2*r
        def value(sp,kind):
            nc=l-2
            c=nc+math.ceil(nc/sp)*(m-1)
            t=merge(m,r)+m+l-1+c+tri(l)+(refresh(m) if kind=='refresh' else 0)
            return dp(m,b,req)[0]+dp(r,sp,req)[0]+t,m,kind
        v=value(b,'refresh')
        if b>=m+req:v=min(v,value(b-m,'hold'))
        return v
    return min(split(m) for m in range(1,n))
def evaluate(cost):
    # Fix the top operation at 18+17. Replace the ENTIRE root C+tri cost
    # by the coherent E,F kernel, including two rotations in each direction.
    # Do not introduce the HMR count or extra D multiplication a second time.
    rows=[];leaf=receipt('leaf')['ledger']
    extra=35*(leaf['forward']+leaf['reverse']-84)
    assert extra==6160
    for q in range(889,1151):
        words,rem=divmod(q-840,12)
        req=math.ceil((leaf['aux']-rem)/12)
        best,m,k=dp(35,words,req)
        loose=best*84+extra
        candidates=[]
        for kind,b in [('refresh',words),('hold',words-18)]:
            if b<req or (kind=='hold' and b<4):continue
            children=(dp(18,words,req)[0]+dp(17,b,req)[0])*84+extra
            root=(merge(18,17)+18+34-1+(refresh(18) if kind=='refresh' else 0))*84
            candidates.append((children+root,kind,children,root))
        base,kind,children,root=min(candidates)
        room=limits(q)['DN']-base
        rows.append(dict(Q=q,M1_top=m,M1_action=k,M1_T=loose,M1_score_B=round(score(q,loose+S3+COST),9),
            root_mode=kind,children_T=children,root_except_EF_T=root,EF_both_T=cost,EF_exclusive_budget_T=round(room,6),
            front_T=base+cost,excess_T=round(cost-room,6),whole_B=round(score(q,base+cost+S3+COST),9)))
    return rows
def audit():
    b= submission('neon_blocks');u=submission('neon_dual');k=submission('neon_cuts')
    w=submission('neon_gram');g=submission('neon_geometry')
    for s in (b,u,k,w,g):
        assert s['PROJECTED']['build'] is False and s['PROJECTED']['net_saving'] is None
    d=receipt('direct');t=receipt('twin');a=receipt('align');h=receipt('horner')
    bv,uv,kv,wv,gv=(s['VERIFIED'] for s in (b,u,k,w,g))
    assert bv['input_S_sha256']==uv['inputs']['S_npy_sha256']==kv['input_S_sha256']==gv['raw_70_moments_sha256']==d['raw_70_moments_sha256']
    assert t['source_hash']==a['source_hash']==h['source_hash']==d['raw_70_moments_sha256']
    assert bv['imported_gate_library_sha256']==kv['imported_gate_library_sha256']==receipt('pivot')['imported_gate_model']
    assert wv['sha_input']==receipt('budget')['sha_input']
    coeff=digest(ROOT/'chair'/'price.py');assert coeff==uv['inputs']['chair_price_sha256']
    assert gv['monic_D_K_branch_free_sha256']==wv['monic_D_K_sha256']==d['monic_D_K_sha256']==h['sha_DK']
    assert gv['restored_K76_branch_free_sha256']==d['restored_K76_sha256']
    assert gv['monic_D_N_sha256']==d['monic_D_N_sha256']
    assert gv['zero_algebraic_errors']==wv['errors']==0
    geo=gv['polar_divisor_counterexamples']
    assert geo['count']==34 and geo['all_disc_D_zero'] and geo['all_principal_minors_nonzero']
    assert gv['gate_primitive_F_D']['ledger']['peak_Q']==1260
    pivot=gv['gate_primitive_dual_pivot']
    assert pivot['total_checked_HMR_coefficients']==48666528 and pivot['ledger']['forward_T']==286
    assert h['sha_r']==wv['r_bez_sha256'] and h['sha_y']==wv['y_bez_sha256']
    assert h['T_both']==4079124 and h['peak_Q']==936 and h['delta_vs_splice']==3450
    assert h['value_errors']==h['phase_errors']==h['dirty_scratch']==0
    assert h['HMR_checks']==102414*243408
    assert wv['jtilde_chart']['chart_T']==26544 and wv['verified_chart_saving_vs_chair_chart_T']==5040
    assert wv['euclid17_jump_cases_observed']==409
    cuts=kv['cohorts_tested']['total_shots'];assert cuts==103078
    ct1=kv['gate_circuit_1_coherent_cut_boundary'];ct2=kv['gate_circuit_2_slack_d1sq_and_cut_probe']
    assert ct1['ledger']['peak_Q']==1402 and ct2['ledger']['peak_Q']==875
    assert ct1['total_hmr_checked_lanes']+ct2['total_hmr_checked_lanes']==cuts*(2490+88)==265735084
    for tag in ('zero_shift_pair','lifting_raw_pair'):
        both=kv['lemma1_zero_slack_70word_collisions'][tag]
        assert both['S_A_sha256']!=both['S_B_sha256'] and (both['cut_A'],both['cut_B'])==(18,17)
    assert kv['theorem2_bezout_uncomputation_and_1slack_algebra']['bezout_endpoint_nonvanishing_violations']==0
    assert sum(v.get('hmr_checked_lanes',0) for v in uv['gate_verified_kernels'].values())==14815764
    jet=uv['gate_verified_kernels']['lifting_RE_wrap_m18']
    assert jet['jet_T_one_way']==1110 and jet['saving_T_one_way']==360
    alg=uv['pade_split_identities']['weighted']
    assert alg['zero_Dm']==26 and alg['zero_Q0']==30
    B=bv['gate_verified_circuits']
    assert sum(z['hmr_checked_lanes'] for z in B.values())==bv['total_hmr_lanes_checked']==4692380640
    assert bv['all_value_phase_hmr_errors']==0
    assert B['B4_E_to_F_L34_main']['both_ways_T']==97440 and B['B4_E_to_F_L36_main']['both_ways_T']==109200
    assert t['labels']==a['local']['cuts']=={'18':102376,'17':38}
    assert t['local']['input_hash']==a['local']['joint']['aligned_input_sha']
    assert t['local']['T_each']==29754==sum(t['local']['parts_each'].values())
    assert t['local']['peak_Q']==889 and t['HMR_checks']==1433376720
    assert t['local']['hmr_checked']==102414*13680
    assert t['extras']['rows']==2048+317 and t['unsupported_directed']==314
    for v in (t['local'],t['extras']):assert v['value_errors']==v['phase_errors']==v['dirty_scratch']==0
    for z in (a['local'],a['directed_plus_targeted']):
        assert z['alignment_all']['T_roundtrip']==1944 and z['alignment_all']['peak_Q']==845
        j=z['joint']
        assert j['forward_T']==j['return_T']==t['local']['T_each']+408 and j['peak_Q']==889
        assert j['phase_errors']==j['value_errors']==j['dirty_scratch']==0
    assert a['local']['matched_gate_rows']==102414 and a['directed_plus_targeted']['matched_gate_rows']==325
    assert a['directed_plus_targeted']['unmatched_gate_rows']==339 and a['HMR_checks']==(102414+325)*13680
    assert len(a['directed_plus_targeted']['cuts'])==19
    return dict(local=a['local']['joint'],cohorts=dict(weighted=102400,historical=14,extra_aligned_covered=325,
        extra_aligned_unsupported=339,local_cut_counts=a['local']['cuts']),
        new_T_aligned=59508,including_rotations_T=60324,primary_local_delta_T=97440-60324,
        secondary_local_delta_T=109200-60324,HMR_checked_including_extra=a['HMR_checks'],
        horner_same_frame_delta_T=h['delta_vs_splice'],horner_chart_T=wv['jtilde_chart']['chart_T'],
        partner_receipts={tag:digest(ROOT/('neon_'+tag)/'receipt.json') for tag in ('blocks','dual','cuts','gram','geometry')})
def main():
    ver=audit()
    rows=evaluate(ver['including_rotations_T'])
    du=submission('neon_dual')['VERIFIED']['dp_sensitivity_Q889_to_960']['best_by_mode']
    best=min(rows,key=lambda x:x['whole_B']);most=max(rows,key=lambda x:x['EF_exclusive_budget_T'])
    m1=min(rows,key=lambda x:x['M1_score_B'])
    assert m1['M1_T']==du['M1']['front_T']==184156 and m1['M1_top']==14
    assert du['M1']['Q']==m1['Q']==889 and abs(du['M1']['DN_B']-m1['M1_score_B'])<1e-6
    assert all(t['whole_B']>300 for t in rows)
    # Different model: replace only the last D multiplication in Astra's root,
    # and replace the prefix product by the cheaper isolated short product.
    fees=submission('astra_lift')['PROJECTED']['tariff']['root_normal_one_way']
    jet=submission('neon_dual')['VERIFIED']['gate_verified_kernels']['lifting_RE_wrap_m18']
    assert fees['E_and_final_D']==2*5922 and fees['overlap']==jet['vdm_f4096_T_one_way']
    adjusted=2*(sum(fees.values())-5922-jet['saving_T_one_way'])+60324
    assert adjusted==226236
    # Original separated screen on the same forced split at 889, with a different
    # child model. Swap only the root operation. No credit vs #76.
    b=submission('neon_blocks')['PROJECTED']['global_DP_screen_with_real_inplace_moebius']
    original=b['selected_Q']['889']['forced_m18_front_T']
    swapped=original-97440+60324
    assert original==265300 and swapped==228184
    # The upper budget is the best across all widths in this particular tree model.
    parts=receipt('twin')['local']['parts_each']
    free_pair=60324-2*(parts['prepare']+parts['restore'])
    assert free_pair==29748 and free_pair>most['EF_exclusive_budget_T']
    moon=max((290e9/R0/(z['Q']**2)-COST-S3-z['children_T']-z['root_except_EF_T'],z['Q']) for z in rows)
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    dest=ROOT/'receipts'/'council.csv'
    if '--replay' in sys.argv:assert dest.read_text()==buf.getvalue()
    else:dest.write_text(buf.getvalue(),encoding='utf-8')
    ver.update(widths=len(rows),model_table_sha=digest(dest))
    print('PROJECTED best',best,'M1',m1['M1_score_B'],'alternate',adjusted,flush=True)
    store('council',dict(VERIFIED=ver,PROJECTED=dict(
        separate_screen_models_only=True,optimistic_M1_without_access=dict(Q=m1['Q'],front_T=m1['M1_T'],top=m1['M1_top'],B=m1['M1_score_B']),
        forced_18_with_M1_children=best,most_room=most,
        free_paired_preparation_and_restoration_T=free_pair,remaining_excess_if_free_T=free_pair-most['EF_exclusive_budget_T'],
        budget_290B_exclusive_T=moon[0],budget_290B_best_Q=moon[1],
        forced_18_with_blocks_children_Q889=dict(prior_T=original,replaced_T=swapped,whole_B=score(889,swapped+S3+COST)),
        transport_model_root_only=dict(assumed_Q=906,T=adjusted,excess_DN=adjusted-limits(906)['DN'],whole_without_children_B=score(906,adjusted+S3+COST)),
        excluded=['unpriced coherent cut generation, cleanup and variable-depth control','no complete elementary-gate implementation of the two children',
                  'free access to overwritten data and to scratch in the optimistic DP','monic to native converter contract, no full KMB'],
        front_T=None,complete_Q=None,new_score=None,net_saving=None,build=False)))
if __name__=='__main__':main()
