# SPDX-License-Identifier: Apache-2.0
"""Combine only submissions which have returned. Never combine overlapping gains."""
from common import *
def council():
    roster=read(HERE3/'COUNCIL.json');assert len(roster)==8
    reports={};replayed=[];pending=[];unavailable=[]
    for name,v in roster.items():
        assert name.isidentifier()
        if v['status']=='pending':
            pending.append(name);continue
        if v['status']!='delivered':
            unavailable.append(name);continue
        f=HERE3/name
        assert (f/'REPORT.md').is_file()
        for item in ('receipt.json','handoff.json'):read(f/item)
        assert read(f/'handoff.json')['build'] is False
        assert read(f/'receipt.json')['PROJECTED']['build'] is False
        if v['replayed']:replayed.append(name)
        reports[name]=dict(scope=v['scope'],model=v['executed_model'],setting=v['setting'],
             script_sha256=digest(f/'check.py'),receipt_sha256=digest(f/'receipt.json'),
             report=name+'/REPORT.md',summary=v['summary'])
    return dict(requested=len(roster),delivered=list(reports),pending=pending,unavailable=unavailable,replayed=replayed,reports=reports)
def verify():
    from sanity import n as prior
    assert prior==84
    prior_ref=receipt('sweep')['VERIFIED']
    src=sha(source())
    names='strips cyclic screen physical ranks'.split()
    docs={tag:rec3(tag) for tag in names}
    v={k:r['VERIFIED'] for k,r in docs.items()}
    est={k:r['PROJECTED'] for k,r in docs.items()}
    for key in names:
        assert est[key]['build'] is False and est[key]['net_saving'] is None
        if key!='screen':assert v[key]['source_hash']==src
    for key in ('local','designed'):
        for tag in ('strips','cyclic'):
            r=v[tag][key]
            assert r['reverse_errors']==r['state_errors']==0
            for prop in ('rows','final_DQ_sha','frame_sha'):assert r[prop]==prior_ref[key][prop]
    assert v['strips']['local']['stats']['deferred_blocks']==347657
    assert v['cyclic']['local']['evaluation']==dict(point_actions=6795555,zero_pivots=1451,blocks_with_zero=1448)
    assert v['cyclic']['designed']['evaluation']['zero_pivots']==2
    p=v['physical'];tab=p['cohorts']
    assert p['HMR_checks']==103078*600
    for k,n,a in [('weighted',102400,102311),('historical',14,14),('designed',664,180)]:
        r=tab[k]
        assert r['rows']==n and r['active']==a and r['disabled']==n-a
        assert r['peak_Q']==1045 and r['T_each']==3996
        assert r['HMR_both']==600 and r['HMR_checks']==600*n
        assert r['dirty_scratch']==r['value_errors']==r['phase_errors']==0
        assert sum(r['components'].values())==r['T_each']==r['forward_ops']['CCX']==r['reverse_ops']['CCX']
    assert tab['weighted']['subcases']['at_least_one_zero_pivot']==208
    ranks=v['ranks']['table']
    assert [row['joint']['rank'] for row in ranks]==[1008,1008,960,960,960]
    for row in ranks:
        assert row['data']['rank']==840 and row['joint']['rank']==row['omit_known']['rank']
        assert all(w['rank']==888 for w in row['one_point'].values())
        assert row['two_points']['rank']==936
    prices=est['screen']['table']
    assert prices['previous']['products']==1217
    assert prices['provided']['plan']==v['strips']['plan']
    assert prices['cyclic']['plan']==v['cyclic']['plan']
    assert prices['pay_once']['products']==1068
    for a in prices.values():
        assert a['charged_both_projection_T']==84*a['products']
        assert a['projected_B_Q889']==whole3(a['charged_both_projection_T'])
    extra='point reprice pivot_scale twin gauge_tree tree_ranks serial connected raw fusion borrow cascade retree direct3'.split()
    for k in extra:
        obj=rec3(k);v[k]=obj['VERIFIED'];est[k]=obj['PROJECTED']
        assert est[k]['net_saving'] is None and not est[k]['build']
        if k not in ('reprice','retree'):assert v[k]['source_hash']==src
    names+=extra
    roster=council()
    members={tag:read(HERE3/tag/'receipt.json') for tag in roster['delivered']}
    g=members['astra_gauge']['VERIFIED'];ab=members['astra_blocks']
    assert v['twin']['member_script']==digest(HERE3/'astra_blocks'/'check.py')
    assert est['twin']['screens']==ab['PROJECTED']['shared_border']['screens']
    for k in ('local','designed'):
        assert v['twin'][k]['final_DQ_sha']==prior_ref[k]['final_DQ_sha']
        assert v['twin'][k]['frame_sha']==v['twin'][k]['inverse_frame_sha']==prior_ref[k]['frame_sha']
        assert v['twin'][k]['mismatches']==0
    assert g['measurement_sign_pairs']==5759174016
    assert g['physical_18_23_27']['forward_T']==127470
    assert members['astra_wires']['VERIFIED']['HMR_checks_both_experiments']==781743552
    assert members['neon_adjoints']['VERIFIED']['gate_prototypes']['total_HMR_checks_all_prototypes']==162038616
    for name,n,nactive in [('weighted',102400,102329),('historical',14,14),('directed',664,214)]:
        a=g['cohorts'][name]
        for tag in ('gauge_tree','raw'):
            b=v[tag]['cohorts'][name]
            assert a['rows']==n==b['rows']
            assert a['gauge_sha']==b['retained_scale'] and a['normal_with_scale_sha']==b['gauge_normal']
            assert b['value_errors' if tag=='raw' else 'forward_errors']==b['reverse_errors']==0
            for key in ('frame_sha','final_DQ_sha'):assert a[key]==b[key]
        row=v['connected']['cohorts'][name]
        assert row['active']==nactive and row['rows']==n and row['peak_Q']==889
        assert row['failed_values']==row['failed_phases']==row['unclean_scratch']==0
        assert row['sign_lane_pairs']==672*n and row['forward_T']==row['return_T']==2724
        assert sum(row['ledger'].values())==2724 and row['ledger']['pivot1']==row['ledger']['pivot2']==147
    assert v['point']['cohorts']['weighted']['points']==921600
    for k,r in v['point']['cohorts'].items():
        assert r['T_each_point_each_direction']==138 and r['Q_one_point_supplied']==877
        assert r['value_errors']==r['phase_errors']==r['dirty_scratch']==r['HMR_checks']==0
        assert r['active_exceptional_points']==p['cohorts'][k]['singular_points']
    assert est['reprice']['cases']['168_given']['T_both']==99888
    assert est['reprice']['cases']['138_given']['T_both']==95844
    assert v['pivot_scale']['total_HMR']==129371232
    for row in v['pivot_scale']['cohorts'].values():
        assert row['failed_values']==row['failed_phases']==row['unclean_scratch']==row['active_zero']==0
        assert row['forward_T']==row['return_T']==147 and row['peak_Q']==889
    assert v['connected']['total_HMR']==69268416
    assert v['fusion']['total_HMR']==59372928 and v['fusion']['exact_local_delta_both']==-246
    assert est['fusion']['model_T']==79260 and est['fusion']['model_B']==whole3(79260)
    for name,row in v['fusion']['cohorts'].items():
        old=v['connected']['cohorts'][name]
        for field in ('active','inactive','exclusions','first_sha','final_sha','selected_sha','input_sha'):
            assert row[field]==old[field]
        assert row['failed_values']==row['failed_phases']==row['unclean_scratch']==0
        assert row['forward_T']==row['return_T']==sum(row['ledger'].values())==2601
        assert row['peak_Q']==889 and row['sign_lane_pairs']==576*row['rows']
    assert v['raw']['cohorts']['weighted']['stats']['nonzero_raw_terminal']==99582
    assert est['raw']['literal_Horner_only_products_each']==23800
    t=est['gauge_tree'];w=v['gauge_tree']['cohorts']['weighted']['stats']
    assert w['jump_1']==1335199 and w['jump_2']==302
    assert w['block_actions']==w['nonzero_boundary']==1477776 and w['nonempty_subtail']==145093
    assert t['binary_trees']==35357670 and t['minimizers']==4 and t['tail_products_each']==257
    assert t['pivots_and_rows_each_T']==est['pivot_scale']['rows_and_edges_T_each']==28725
    assert t['new_pivot']['T']==2*(28725+42*257)==79038
    assert t['new_pivot']['B']==whole3(79038)
    assert est['connected']['extra_T_both']==468
    assert len(v['tree_ranks']['rows'])==len(v['serial']['ranks'])==136
    assert v['tree_ranks']['first_dependency'] is None and v['tree_ranks']['active']==2500
    assert v['serial']['idx_hash']==v['tree_ranks']['idx_hash']
    assert min(r['any_route_at_least'] for r in v['tree_ranks']['rows'] if r['t']>=2)==900
    assert est['tree_ranks']['at_889']['allowed_trees']==1 and est['tree_ranks']['best']['Q']==900
    assert est['serial']['screens']['H']['best']['T']==80684
    assert est['serial']['screens']['H_D']['best']['T']==81500
    assert members['neon_tensor']['VERIFIED']['experiment_4_isolated_gate_kernel']['total_HMR_sign_checks']==4947744
    assert members['neon_convolution']['VERIFIED']['gate_prototype_bruhat_high_m18_t5']['total_HMR_checked_lanes']==482405040
    for name in ('local','designed'):
        assert members['neon_tensor']['VERIFIED']['canonical_'+name+'_final_DQ_sha']==prior_ref[name]['final_DQ_sha']
        assert members['neon_adjoints']['VERIFIED']['canonical_hashes'][name+'_final_DQ_sha']==prior_ref[name]['final_DQ_sha']
        for route in members['neon_coordinates']['VERIFIED']['sl2_block_transfer'].values():
            assert route[name]['final_DQ_sha']==prior_ref[name]['final_DQ_sha']
    assert v['borrow']['total_HMR']==373554672 and v['cascade']['total_HMR']==158327808
    for name,n,nlive in [('weighted',102400,102293),('historical',14,14),('directed',664,185)]:
        for tag in ('borrow','cascade'):
            row=v[tag]['cohorts'][name]
            assert row['rows']==n and row['active']==nlive and row['inactive']==n-nlive
            assert row['failed_values']==row['failed_phases']==row['unclean_scratch']==0
            assert row['peak_Q']==889 and row['forward_T']==row['return_T']==sum(row['ledger'].values())
            assert row['forward_T']==(10764 if tag=='borrow' else 5166)
            assert row['sign_lane_pairs']==n*(row['HMR_forward']+row['HMR_return'])
            for col in ('first_sha','final_sha','input_sha','selected_sha'):assert row[col]==v['borrow']['cohorts'][name][col]
    assert est['cascade']['model_T']==81180 and est['borrow']['model_T']==92376
    assert est['retree']['screens']['free_long']['T']==80868
    assert est['retree']['screens']['separate_H_D']['T']==83566
    assert est['retree']['forced_unit_screen_889']['2']['separate_H_D']['T']==88022
    assert est['retree']['forced_unit_screen_889']['3']['separate_H_D']['T']==93030
    assert len(roster['delivered'])==8 and not roster['pending']
    for name in ('local','designed'):
        assert members['neon_bezout']['VERIFIED']['sweep_ref_'+name+'_final_DQ_sha']==prior_ref[name]['final_DQ_sha']
    assert members['neon_bezout']['VERIFIED']['gate_pack_C_9']['total_HMR_checked_lanes']==7421616
    assert members['neon_bezout']['VERIFIED']['gate_bezout_open_9']['forward_T']==1386
    assert est['retree']['t3_sensitivity']['extra_T_per_t3_per_direction']==709
    assert est['retree']['t3_sensitivity']['passes']['T']==90858 and est['retree']['t3_sensitivity']['fails']['T']==90862
    for name,n,n18,n28 in [('weighted',102400,102293,64708),('historical',14,14,10),('directed',664,185,145)]:
        row=v['direct3']['cohorts'][name]
        assert row['rows']==n and row['errors']==0
        assert row['stats']['18']['active']==n18 and row['stats']['28']['active']==n28
    ref=est['retree']['forced_unit_screen_889']['2']['separate_H_D']
    credit=sum(b+c for i,k,p,b,c in ref['tree'] if k==i+3)
    assert credit==1030
    F=sum(r['products'] for r in est['direct3']['cost'].values())
    T=ref['T']+2*(F*42-credit)
    assert F==90 and T==93522
    scenarios={tag:est[tag] for tag in extra}
    scenarios['two_direct_corrections']=dict(products_each=F,removed_T_each=credit,T=T,B=whole3(T),room300=budget3()-T)
    scenarios['one_physical_node']=dict(T=79506,B=whole3(79506),margin290=budget3(889,290)-79506)
    return dict(schema='free_width_arch_03/1',CERTIFIED=cert,
        VERIFIED=dict(previous_manifest_sha256=digest(R2/'RESEARCH.sha256'),source_hash=src,weighted=102400,historical=14,
             directed=664,programs={k:'receipts/'+k+'.json' for k in names},delayed=v['strips'],cyclic=v['cyclic'],
             physical=p,affine_witnesses=ranks,gauge_tree=v["gauge_tree"],connected=v["connected"],fusion=v["fusion"],cascade=v["cascade"],branch_comparison=v["borrow"],final_DQ=prior_ref['local']['final_DQ_sha']),
        PROJECTED=dict(budget_at_889_Q={str(b):budget3(889,b) for b in (300,290)},tariffs=est['screen'],scenarios=scenarios),
        council=roster,decision=dict(keep=76,eligibility=False,credited_saving_T=0,build=False,official_reverification=False,upload=False))
if __name__=='__main__':
    dest=HERE3/'RESULTS.json'
    z=verify()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(z,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    else:assert read(dest)==z
    print('VERIFIED',len(z['VERIFIED']['programs']),'chair checks, member receipts',len(z['council']['delivered']),
        'replayed',len(z['council']['replayed']),z['decision'])
