# SPDX-License-Identifier: Apache-2.0
"""Numerical checks for the assembled cohort, gate and projection ledgers."""
from base import *
from reprice import screen
EXTRA='bind_carry two blocks exchange opening bridge reprice bind_all frontier'.split()
def verify_extra(src,sw,win,ver,est,roster):
    assert len(roster['replayed'])==len(roster['delivered'])==roster['requested']==8
    assert not roster['pending'] and not roster['unavailable']
    agents={k:read(ROUND/k/'receipt.json') for k in roster['delivered']}
    m={k:v['VERIFIED'] for k,v in agents.items()}
    for tag,obj in agents.items():
        h=read(ROUND/tag/'handoff.json')
        for a in (obj['PROJECTED'],h):
            assert a['net_saving'] is None and a['build'] is False
    for name in EXTRA:
        r=ver[name];s=est[name]
        assert s['build'] is False and s['net_saving'] is None
        assert r['source_hash']==src and 0<r['peak_RSS_bytes']<400_000_000
        if name!='bind_carry':assert (r['weighted'],r['historical'])==(102400,14)
    b,t,g,x,o,br,c,j,fr=(ver[k] for k in EXTRA)
    assert b['member_sha']==digest(ROUND/'astra_carry'/'receipt.json')
    assert b['common_cases']==103045 and b['hash_differences']==0
    assert b['own_final_DQ']==j['combined']['DQ']==sw['local']['final_DQ_sha']
    assert b['own_child']==j['combined']['UV']==win['local']['child_padded_sha']
    assert j['different_digests']==0 and j['contributors']==roster['delivered']
    assert j['combined']['ND']==sw['local']['padded_ND_sha']
    for k,n in [('local',102414),('designed',664)]:
        a=t[k]
        assert n==a['rows']==g[k]['rows']==x[k]['rows']
        assert a['T_both']==12124 and a['peak_Q']==889 and a['HMR_checks']==2248*n
        assert a['phase_errors']==a['value_errors']==a['dirty_scratch']==a['inverse_word_errors']==0
        assert a['padded_sha']==win[k]['child_padded_sha']
        assert x[k]['final']==g[k]['terminal_hash']==sw[k]['final_DQ_sha']
        assert x[k]['initial']==g[k]['frame_hash']==sw[k]['frame_sha']
        assert x[k]['tail_errors']==x[k]['decode_errors']==x[k]['frame_errors']==0
        assert g[k]['reverse_errors']==g[k]['state_errors']==0
    assert t['local']['first_degrees']==[0,14,9,41,102350]
    assert t['designed']['first_degrees']==[408,32,25,24,175] and t['HMR_checks']==231719344
    assert g['schedule']==x['schedule']==[23,27,30,32,34,35]
    assert x['first_cut']['bits']==x['first_cut']['rank']==840
    assert [r['rank'] for r in g['rank_witnesses']]==[1080,1104,1128,1152,1176,1200,1236]
    assert x['designed']['histogram']['split']==83
    for a,T,masks in [(o,2202,1104),(br,11850,5472)]:
        for name,n,nlive in [('weighted',102400,102243),('historical',14,14),('designed',664,155)]:
            v=a['cohorts'][name]
            assert v['active']==nlive and v['rows']==n==v['active']+v['disabled']
            assert v['peak_Q']==883 and sum(v['ledger'].values())==v['forward_T']==v['return_T']==T
            assert v['ops_forward']==v['ops_return'] and v['ops_forward']['CCX']==T
            assert v['phase_errors']==v['value_errors']==v['dirty_scratch']==0
            assert v['HMR_all']==n*masks and v['HMR_both']==masks==2*v['ops_forward']['HMR']
            assert v['flag_sha']==o['cohorts'][name]['flag_sha']
        assert a['HMR_checks']==103078*masks
    assert o['cohorts']['weighted']['bypass']==dict(delay=19,short=100,different_cut=38)
    assert br['HMR_checks']==564042816 and o['HMR_checks']==113798112
    cost=est['blocks'];re=est['reprice']
    assert cost['best']==min(cost['table']['schedules'],key=lambda x:x['profile_averaged_T'])
    assert cost['best']['profile_averaged_T']==80259.5653125 and cost['full_normal_optimum']['profile_averaged_T']==102228
    assert c['bridge_T']==23700 and c['weighted_first']['T_both']==7140.3084375
    for key,variant in [('weighted','best'),('normal','full_normal_optimum')]:
        assert cost[variant]['cuts']==x['schedule'] and re[key]==screen(cost[variant],c[key+'_first'],23700)
    assert re['normal']['target']['300']['cap_bridge_T']<0
    assert re['weighted']['target']['300']['excess_T']>5959
    assert fr['partitions']==65536 and fr['widths']==262 and fr['winning_Q']==[889]*17
    assert fr['accepted_each']=={'300':163,'290':37}
    assert est['frontier']['first_under_B']=={'300':2,'290':6}
    assert [v['price_T'] for v in est['frontier']['rows'][:3]]==[102228,95088,89544]
    # Compare delivered claims on the exact same problem. Do not sum HMR
    # checks from different simulators as though they were distinct shots.
    a=m['astra_carry']
    assert a['gate']['signed_checks']+a['degree']['HMR_checks']==1191475760
    assert any((k['j'],k['h'],k['peak_Q'],k['forward_T'])==(18,1,888,14226) for k in a['gate']['details'])
    joint=m['astra_join']['sample']['weighted']
    assert joint['paired_blocks']==642099
    saved=joint['skipped_intermediate_words']-2*joint['paired_blocks']
    assert saved==12233930
    assert agents['astra_join']['PROJECTED']['per_path_models']['weighted']['paired_T']==92684.38921875
    assert not any(m['astra_cell']['mismatches'].values())
    assert m['astra_cell']['ledger']['twice']['components_each']==t['local']['parts_forward']
    assert m['astra_cell']['HMR_checks']['twice']==286892008
    df=m['neon_defects'];sc=m['neon_schur'];tr=m['neon_tree'];pa=m['neon_parity'];md=m['neon_module']
    assert df['total_hmr_lanes_checked']==1245384364 and df['all_value_phase_hmr_errors']==0
    assert df['directed_previously_unsupported_m0_16']==339
    assert tr['word_tree']['errors']==tr['gate_circuits']['all_value_phase_hmr_errors']==0
    assert tr['gate_circuits']['total_hmr_lanes_checked']==25187012
    wt=sc['cohorts']['weighted_102400']['stats']
    assert wt['rank_deficient']==99582 and wt['full_rank']==2818
    assert sc['gate_schur2x2_summary']['all_value_phase_hmr_errors']==0
    assert sc['gate_schur2x2_summary']['total_HMR_checked_lanes']==74676926
    assert pa['total_hmr_checked_lanes']==612697908 and pa['all_gate_value_phase_scratch_errors']==0
    assert pa['binary_affine_obstruction_DWQOmega']['binary_affine_rank']==1020
    assert md['word_algorithms_zero_Fr']['all_value_and_inverse_errors']==0
    assert md['word_algorithms_zero_Fr']['weighted_stats']['deficit_pos']==wt['rank_deficient']
    assert md['gate_primitive_implicit_A_over_D']['total_hmr_checked_lanes']==624764448
    assert md['gate_primitive_implicit_A_over_D']['ledger']['both_T']==24276
    return dict(bound_outputs=j['combined'],cross_checks='receipts/bind_all.json',group_plan=x['schedule'],
                nonlinear_boundary=x['first_cut'],rank_witnesses=g['rank_witnesses'],
                opening=o,bridge=br,paired_intermediate_words_avoided=saved,
                deficient_weighted=wt['rank_deficient'],full_rank_weighted=wt['full_rank'])
