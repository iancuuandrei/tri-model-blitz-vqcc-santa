# SPDX-License-Identifier: Apache-2.0
"""Cross-check only completed, replayed Padé and S3 submissions against the joined tests."""
from core import *
def verify_members(ver,est,council):
    assert {'astra_s3','astra_lift'}<=set(council['replayed'])
    x,y=[read(ROOT/t/'receipt.json') for t in ('astra_lift','astra_s3')]
    u,v=x['VERIFIED'],y['VERIFIED']
    f=x['PROJECTED']['tariff'];w=y['PROJECTED']
    d=ver['direct'];r=ver['lifting']
    assert u['input_sha256']==d['raw_70_moments_sha256']
    assert u['check_sha256']==council['reports']['astra_lift']['script_sha256']
    assert u['words']['merged_sha256']==r['merged_sha256']
    assert u['words']['padded_sha256']==d['monic_D_N_sha256']
    assert u['words']['weighted']['cuts']=={'17':38,'18':102362}
    assert u['words']['directed']['no_progress']==154 and u['words']['errors']==0
    assert u['affine']['binary_affine_rank']==1056 and u['affine']['mirror']['cases']==2048
    groups=u['gate_cell']['weighted_and_historical'];built=u['gate_cell']['directed']
    assert sum(o['cases'] for o in groups)==102414 and sum(o['cases'] for o in built)==896
    assert all(o['peak_Q']==906 and o['errors']==0 and o['forward_T']==o['return_T'] for o in groups+built)
    assert {(o['h'],o['forward_T']) for o in groups}=={(1,1896),(2,2190)}
    assert sum(o['masks_checked'] for o in groups+built)==u['gate_cell']['masks_all_cohorts']==22758768
    dp=f['only_merge_D_maps_leaves']
    assert 2*sum(dp['one_way_ledger'].values())==dp['roundtrip_T']==225076
    assert abs(dp['margin_at_906']-(limits(906)['DN']-225076))<1e-6
    assert v['errors']==0 and v['sha_input']==ver['budget']['sha_input']
    assert v['out_K76']==d['restored_K76_sha256']
    assert v['rank']['F']['rank']==7344 and v['rank']['B']['rank']==14292
    assert v['four_rhs_native']['rows']==1038 and v['directed']['four_rhs']['rows']==1225
    assert v['historical']==14 and v['weighted']==102400 and v['missing_pivots'][0]['1']==409
    mix=w['model'];panels=w['other_screens']['panels']
    assert mix['excluded']==len(mix['rows'])==92
    assert mix['best']['Q']==889 and panels['best']['Q']==945
    assert all(row['whole_model_B']>300 for row in mix['rows'])
    assert abs(mix['best']['whole_model_B']-score(889,FRONT+COST+96450))<1e-7
    assert abs(panels['best']['whole_B']-score(945,FRONT+COST+5*272*42*101991/102400))<1e-7
    b,c,h,j,z=[ver[k] for k in ('bridge','cross','seed','seeded','flags')]
    for a in b,c,h,j,z:
        assert (a['weighted'],a['historical'])==(102400,14)
        assert a['source_hash']==u['input_sha256'] and a['local']['rows']==102414 and a['directed']['rows']==631
    assert c['native_hash']==j['native_hash']==v['sha_input']
    assert c['local']['K76_sha']==j['local']['K76_sha']==v['out_K76']
    assert all(council['reports'][tag]['script_sha256']==val for tag,val in c['member_check_sha'].items())
    assert c['local']['equal_active_slots']==j['local']['physical_positions']==3179405
    assert c['local']['new_missing']==367 and j['local']['jumps']==386 and c['local']['native_missing']==409
    assert h['field_cases']==36*4096 and h['place_checks']==36*8
    assert b['local']['singular_without_conversion']==sum(b['local']['deficits'][2:])==90091
    for part in ('local','directed'):
        i,ii,iii,iv,vv=[a[part] for a in (b,c,h,j,z)]
        assert i['deficits']==iii['deficit_histogram']==iv['deficits']
        assert i['converted_DN_sha']==ii['converted_DN_sha']==vv['converted_DN_sha']
        assert i['raw_DN_sha']==ii['raw_DN_sha']==vv['raw_DN_sha']
        assert i['ledger']['T_both']==8332 and i['ledger']['peak_Q']==887
        assert i['ledger']['HMR_masks']==2600 and i['HMR_checks']==2600*i['rows']
        assert ii['generator_errors']==ii['payload_errors']==ii['modular_errors']==0
        assert iii['ops_each']=={'CX':29} and iii['T_both']==iii['HMR']==0 and iii['peak_Q']==845
        assert iv['word_errors']==iv['cut_errors']==iv['mask_factor_errors']==vv['inverse_moment_errors']==0
        assert iv['cuts']==vv['cut']
        for op in i,iii,vv['inject'],vv['erase']:assert op['phase_errors']==op['value_errors']==op['dirty_scratch']==0
        assert vv['inject']['ops_each']['CCX']==29 and vv['erase']['ops_each']['CCX']==126
        assert vv['inject']['peak_Q']==850 and vv['erase']['peak_Q']==868
        assert vv['checked_HMR_coefficients']==298*i['rows']
    assert b['HMR_checks']==267917000 and z['HMR_checks']==298*(102414+631)
    assert z['isolated_T_both']==310 and z['largest_local_Q']==868
    assert j['local']['cuts']=={'18':102376,'17':38} and j['directed']['cuts']['0']==154
    assert all(est[k]['net_saving'] is None for k in ('bridge','cross','seed','seeded','flags'))
    return (dict(lift_cell_Q=906,lift_cell_HMR_checks=22758768,s3_scale_hash=v['out_K76'],affected_before_padding=90091,
            available_DN_conversion=b['local']['ledger'],linear_seed=h['local']['ops_each'],binary_seed_components_T=z['isolated_T_both'],
            binary_seed_HMR_checks=z['HMR_checks'],active_positions_compared=j['local']['physical_positions'],
            recovered_s3_native=c['local']['rows'],native_skips=409,binary_skips=367,linear_skips=386),
        dict(restricted_front_at_Q906=dp['roundtrip_T'],
            one_mixed_layer_model=mix['best'],panels_model=panels['best'],
            guardrail='Different programs. Do not add these costs or subtract a hypothetical padding saving from #76.',
            complete_ledger_T=None,new_score=None,net_saving=None,build=False))
