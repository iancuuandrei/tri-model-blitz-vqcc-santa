# SPDX-License-Identifier: Apache-2.0
"""Join only matching interfaces, dimensions, costs and hashes. No score for uncompiled stages."""
from pathlib import Path
import hashlib,json,sys
home=Path(__file__).resolve().parents[1]
r5=home.parent/'pair_council_05'
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def price(o):return sum(o.get(k,0) for k in ('CCX','CCZ','CSWAP'))
def member(s):return read(home/s/'receipt.json')['VERIFIED']
def ok(x):
    for k,item in x.items():
        if k.endswith('errors') or k=='unpaid_HMR':assert item==0,(k,item)
        if k=='peak_RSS_bytes':assert 0<item<400_000_000
        if isinstance(item,dict):ok(item)
        if isinstance(item,list):
            for y in item:
                if isinstance(y,dict):ok(y)
def main():
    c=read(home.parent.parent/'dqi_astra76_grandfusion_q889'/'RESULTS.json')
    assert c['Q']==889 and c['status']=='PASS' and c['static_T']==325796
    assert c['sha256']=='cb87bbce768c4f85efbb8a13e436e7e2335ae5a43db02ac3b266165dee8053e6'
    assert c['official']['verified_shots']==307200 and c['official']['passes']==3
    assert not(c['official']['value_errors'] or c['official']['phase_errors'])
    prior=read(r5/'RESULTS.json')
    certified=dict(prior['CERTIFIED'],charged_mean_T=c['official_mean_T'],static_T=c['static_T'],sha256=c['sha256'])
    assert round(c['official_mean_score']/1e9,9)==certified['score_B']
    oldH=read(r5/'receipts'/'linked_H.json')
    o={p.stem:read(p)['VERIFIED'] for p in (home/'receipts').glob('*.json')}
    for d in o.values():ok(d)
    f=o['fixtures'];f9=o['fixtures9'];t=o['tower'];u=o['restore'];j=o['root_join'];nm=o['norm']
    common=oldH['VERIFIED']['pair_sha256']
    assert common==f['sha_common']==t['sha_common']==u['sha_common']
    assert j['sha_packet']==t['sha_root_packets']==u['sha_h1']
    assert j['sha_pairs']==t['sha_root_inputs'] and u['root_common']==j['weighted']+j['directed']==102626
    assert j['weighted']==t['weighted']==u['weighted']==nm['weighted']==102400
    assert min(j['n_by_right_degree'])>0 and len(j['n_by_right_degree'])==36
    assert nm['packet_bytes']==105 and nm['groups_6']==sum(t['bins'][0]) and nm['groups_9']==sum(t['bins'][1])
    assert nm['groups_6']==sum(sum(g[1]) for g in nm['second_largest_by_pass'])
    for k in ['h6','h9']:assert nm['sha256'][k]==u['sha_'+k]==t['sha_'+k]
    sy=member('synthesis')
    assert nm['sha256']['sample']==sy['compact_subset_sha256']
    assert sy['local_h6_mask']['output_sha256']==nm['sha256']['shift6']
    assert sy['local_h6_mask']['T_forward']==sy['local_h6_mask']['T_inverse']==nm['local_mask_gates_each']['CCX']==844
    assert sy['local_h6_mask']['HMR']==nm['h6_mask_HMR']==0
    assert sy['second_largest_h6_102400_cache_only']==nm['second_largest_by_pass'][0][0]
    assert sum(nm['second_largest_by_pass'][0][0])==102400
    assert nm['directed']==t['directed']==u['directed']==14593
    for side in ['down','up']:
        b=j[side];core=b['polynomial_core'];rt=b['routing_and_header']
        assert core['T']==sum(it['T'] for it in core['breakdown'].values())==2800173
        assert rt['T']==price(rt['ops'])==4537 and rt['Q']==875
        assert b['Q']==876 and b['T_to_boundary']==core['T']+rt['T']==2804710
        assert b['T_with_read']==b['T_to_boundary']+b['optional_division']['T']+b['optional_read']['T']==2806440
        assert b['HMR_to_boundary']==core['HMR']+rt['ops']['HMR']==2455808
    rootboth=sum(j[side]['T_to_boundary'] for side in ['down','up'])
    scancost=sum(j['down']['polynomial_core']['breakdown'][side]['T'] for side in ('left','right'))
    assert scancost==2592081
    direct=nm['sha256']
    a=o['mask'];b=o['small'];s=o['subspace'];chart=o['chart']
    assert a['sha_parent']==b['sha_parent']==chart['sha_parent']==direct['parent']
    assert a['masked_sha256']==direct['shift0'] and b['degree_histogram']==a['right_degree_histogram']
    assert s['rank_mod_affine_D']==b['reduced_binary_span']==198
    assert chart['chart']==chart['restore'] and price(chart['chart']['ops'])==3864
    for tag in ('moments','counted_moments'):
        v=a[tag]
        assert v['T']==a[tag+'_inverse']['T']==price(v['ops'])
        assert v['HMR_lanes_checked']==116993*v['ops']['HMR']
    assert a['numerator_T_each']==a['moments']['T']+2*6174==34876
    assert a['counted_numerator_T_each']==a['counted_moments']['T']+2*6174==45116
    assert b['T_each']==a['counted_numerator_T_each']+price(b['decision']['ops'])==45323
    assert b['Q']==861 and b['HMR_each']==30723 and b['smaller_left']+b['smaller_right']==116993
    assert b['scan_down']['T']==b['scan_up']['T']==32768
    obs=o['obstruction']
    assert obs['positions']==[33,31,27,19,3] and obs['minimum_bits_each']==12
    assert all(r['missing']==0 and r['normalized_pairs']==65*4094 for r in obs['additive'])
    assert all(r['nonzero_differences']==4095 for r in obs['additional_affine_only'])
    tail=o['tail'];raw=o['tail8'];rolling,align=o['roll']['rows']
    assert raw['sha_frontier']==rolling['sha_frontier']==f9['sha_h9']
    assert raw['sha_leaves']==rolling['sha_leaves']==f9['sha_pairs']
    assert align['sha_frontier']==t['sha_h9'] and align['directed']==14593
    assert tail['sha_leaves']==o['deferred']['sha_leaves']==f['sha_pairs']
    assert tail['rows'][0]['T_both']==1496 and tail['rows'][1]['T_both']==13196
    assert tail['rows'][0]['input_sha256']==f['sha_h11'] and tail['rows'][1]['input_sha256']==f['sha_h10']
    phases={}
    for name,p,dn,up in [('end_to_end',tail['rows'][1],'split','merge'),('end_to_end8',raw,'forward','inverse'),
                         ('end_roll',rolling,'forward','inverse'),('end_tower',align,'forward','inverse')]:
        run=o[name];l=run['ledger']
        assert run['sha_common']==common and run['cohorts']==o['end_tower']['cohorts']
        assert run['weighted']==102400 and run['directed']==40 and run['negative_phase_shots']==51168
        assert l['down_sha256']==p[dn]['ledger_sha256'] and l['up_sha256']==p[up]['ledger_sha256']
        assert l['down_T']==p[dn]['T'] and l['up_T']==p[up]['T']
        assert l['T']==price(l['quantum_ops'])==l['down_T']+l['up_T']+1722+19215
        assert l['HMR_per_shot']==l['quantum_ops']['HMR'] and l['HMR_per_shot']*102400==run['HMR_coefficients_weighted']
        assert l['Q']==876 and l['packing_boundary']==750
        phases[name]={k:l[k] for k in ('depth','down_T','up_T','packing_both','phase_T','T','Q','HMR_per_shot')}
    assert [row['T'] for row in phases.values()]==[34133,73652,69872,65381]
    gp=member('gemini_phase');gp11=gp['depth11_fused_circuit']
    assert gp['pair_sha256_102440']==common and gp11['ledger']['T_total']==25131
    assert gp11['phase_errors']==gp11['restoration_errors']==gp11['unpaid_HMR']==0
    gc=member('gemini_code')
    assert gc['common_shots_sha256']==common and gc['total_cases']==102554 and gc['peak_Q']==876
    meta=gc['full_h4_to_h12_metadata_totals']
    assert meta['sum_T_split_update_one_way_h4_to_11']==1099258
    assert read(home/'gemini_group'/'receipt.json')['PROJECTED']['dyadic_hybrid_arith_only_both_dirs_T']==326088
    assert o['deferred']['T_both']==176190
    rate=prior['PROJECTED']['R0'];cap=290e9/(876**2*rate)
    assert abs(cap-317236.4320781094)<1e-6
    end=phases['end_tower']['T']
    v=dict(scope='Isolated gate circuits with distinct boundaries. Norms and reconstruction are word references. No summed global circuit.',
        common_samples_sha256=common,weighted=102400,phase_directed=40,phase_negative_weighted=51168,local_errors=0,local_unpaid_HMR=0,
        root=dict(cases=102626,Q=876,boundary=851,T_each=2804710,scan_T_each=scancost,router_T_each=4537,T_both=rootboth,packet_sha256=j['sha_packet']),
        norms=dict(cases=116993,saved_bits=8*nm['packet_bytes'],groups_6=nm['groups_6'],groups_9=nm['groups_9'],packet_sha256=direct['compact'],
            h6_sha256=direct['h6'],h9_sha256=direct['h9'],sample_match=nm['graded_common'],local_mask_T_each=844,local_mask_Q=876),
        mask=dict(cases=116993,chart_only_T_each=3864,odd_bits=204,rank_mod_affine_D=198,clean_description_min_bits_at_17=s['clean_lower_bound_17'],
            moments_T_each=22528,numerator_T_each=34876,Q=851,counted_moments_T_each=32768,counted_numerator_T_each=45116,counted_Q=861,
            smaller_numerator_T_each=b['T_each'],smaller_Q=b['Q'],smaller_order_17=b['degree_seventeen'],small_odd_padding=b['odd_padding'],
            children='CPU only from difference of input and output and D,n'),
        independent_coefficient_obstruction=dict(companion='F and unchanged N only',full_word=obs['positions'],
            full_word_if_affine_also=[r['coordinate'] for r in obs['additional_affine_only']],normalized_pairs_each=65*4094,
            scope='Fixed maps of individual D_i. Does not apply to maps mixing coefficients.'),
        ends=phases,h9_control_saving_same_interface=3780,h9_additional_difference_changed_interface=4491,
        h11_translated_to_pairs_each=748,h11_untranslated_packed_through_phase=25131,deferred_weights_both=176190,
        h9_gate_samples=116993,h9_phase_samples=102440,chair_receipt_RSS_max_bytes=max(z.get('peak_RSS_bytes',0) for z in o.values()))
    proj=dict(goal_B=290,R0=rate,Q_if_held=876,strict_cap_T=cap,full_score_B=None,full_T=None,full_peak_Q=None,
        direct_norm_path=dict(known_tail_T=end,strict_remaining_H_and_two_transfers_both_T=cap-end,integer_allowance=int(cap-end),norm_T=None,norm_Q=None,
        full_order_first_norm_product_model_T_forward=6*35*(6*17+1)*42),
        complete_root_path=dict(known_subtotal=rootboth+end,excluded='H, inverse H and h1 to local h9 both directions'),
        delayed_weights_path=dict(known_subtotal=176190+20937,strict_remaining_H_and_positions_both_T=cap-176190-20937),
        earlier_H_word_program_T_each=oldH['PROJECTED']['T_forward'],fixed_node_header_loop_one_way=meta['sum_T_split_update_one_way_h4_to_11'],
        fixed_dyadic_arithmetic_both=326088,verified_net_saving_vs_76=None,build=False,official_run=False,upload=False)
    report=dict(CERTIFIED=certified,VERIFIED=v,PROJECTED=proj)
    report_file=home/'RESULTS.json'
    if '--check' in sys.argv:assert read(report_file)==report
    else:report_file.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print("VERIFIED",len(o),"receipts, confirmed",v['norms']['cases'],"norm rows, tail",end,"T, no complete price")
if __name__=='__main__':main()
