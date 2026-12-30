# SPDX-License-Identifier: Apache-2.0
"""Combine only submissions which have returned. Never combine overlapping gains."""
from local4 import *
def council():
    roster=read(HERE4/'COUNCIL.json');assert len(roster)==10
    memos={}
    reports={};replayed=[];pending=[];unavailable=[]
    for name,v in roster.items():
        assert name.isidentifier()
        if v['status']=='memo':
            m=HERE4/name/'REPORT.md'
            memos[name]=dict(scope=v['scope'],report=name+'/REPORT.md',digest=digest(m),model=v['executed_model'],setting=v['setting'])
            continue
        if v['status']=='pending':
            pending.append(name);continue
        if v['status']!='delivered':
            unavailable.append(name);continue
        f=HERE4/name
        assert (f/'REPORT.md').is_file()
        for item in ('receipt.json','handoff.json'):read(f/item)
        assert read(f/'handoff.json')['build'] is False
        assert read(f/'receipt.json')['PROJECTED']['build'] is False
        if v['replayed']:replayed.append(name)
        reports[name]=dict(scope=v['scope'],model=v['executed_model'],setting=v['setting'],
             script_sha256=digest(f/'check.py'),receipt_sha256=digest(f/'receipt.json'),
             report=name+'/REPORT.md',summary=v['summary'])
    return dict(requested=len(roster),memos=memos,delivered=list(reports),pending=pending,unavailable=unavailable,replayed=replayed,reports=reports)
def verify():
    from stream_data import data
    names='fixtures pricing middle4 stream_data stream live chain retime split hot share rootcore pricepath nine shape offsets mask3 compact limits'.split()
    docs={tag:rec4(tag) for tag in names}
    v={k:r['VERIFIED'] for k,r in docs.items()}
    est={k:r['PROJECTED'] for k,r in docs.items()}
    for key in names:
        assert est[key]['build'] is False and est[key]['net_saving'] is None
    assert sha(source())==v['fixtures']['source']
    assert v['pricing']['fixed_T']==85962 and v['pricing']['prior_M']==90
    assert est['middle4']['M']==81
    for m in ['18','28']:
        assert sha(data(int(m)))==v['stream_data']['data'][m]['sha']
        assert sha(fixture(int(m)))==v['fixtures']['site_hashes'][m]
        for k,r in v['fixtures']['cohorts'].items():
            f=v['stream']['sites'][m][k]
            assert f['rows']==r['rows'] and f['active']==r['hits'][m]
            assert f['errors']==0 and f['hashes']['restore']==f['hashes']['input']
            assert f['hashes']['output']==v['middle4']['sites'][m]['cohorts'][k]['output_sha']
    t=est['stream']
    assert (t['forward_M'],t['reverse_M'],t['total_I'])==(44,50,7)
    for row in t['screen']:
        cost=(44+50)*42+7*row['T_per_inverse']
        assert row['T_both']==cost and row['whole_B']==project4(cost)
    from live import live
    for m in ['18','28']:
        assert sha(live(int(m)))==v['live']['data'][m]['sha']
        f=v['chain']['sites'][m]['8'];p=v['share']['sites'][m]
        for k in ('rows','input_sha','output_sha','control_sha','peak_Q'):
            assert f[k]==p[k]
        for t in ('split','retime'):
            assert v[t]['sites'][m]['errors']==0
    assert v['share']['increase_above_base_T']==5994
    assert v['share']['all_signs']==351289824
    assert v['hot']['incremental_T']==1344
    assert v['rootcore']['local']['forward_T']==4536
    assert est['rootcore']['substituted_T']==93524
    assert v['pricepath']['restricted_forms']==72725
    assert est['pricepath']['selection']['floor']['variable_T']==88904
    assert v['shape']['tree']==est['pricepath']['selection']['floor']['tree']
    for k,r in v['shape']['cohorts'].items():
        assert r['forward_errors']==r['reverse_errors']==0
        assert r['final_DQ_sha']==rec3('gauge_tree')['VERIFIED']['cohorts'][k]['final_DQ_sha']
    assert v['nine']['real_cohorts']==dict(weighted=2805,historical=0,directed=13)
    assert v['nine']['total_signs']==590018472
    assert v['mask3']['all_signs']==21363840
    assert (v['compact']['forward_T'],v['compact']['return_T'])==(30672,30756)
    assert v['compact']['local_rows_delta']==-192
    assert est['compact']['fixed_T']==67512
    assert est['compact']['score_with_grants']==whole3(88712)
    assert v['limits']['correction_rank']==158 and v['limits']['numerator_rank']==166
    assert est['limits']['numerator_tariff_by_family']['34_False']['variable_T']==81396
    assert len(v['offsets']['joins'])==8
    for r in v['offsets']['joins']:
        assert r['rank']['with_old_den_and_bias']=={2:900,4:948}[r['n']]
    verified_gates=[]
    def audit(x):
        if isinstance(x,dict):
            if 'sign_lane_pairs' in x:
                assert x['peak_Q']<=889
                assert x['failed_values']==x['failed_phases']==x['unclean_scratch']==0
                assert x['sign_lane_pairs']==x['rows']*(x['HMR_forward']+x['HMR_return'])
                assert x['forward_ops']['CCX']==x['forward_T'] and x['return_ops']['CCX']==x['return_T']
                verified_gates.append(x['sign_lane_pairs'])
            for y in x.values():audit(y)
        elif isinstance(x,list):
            for y in x:audit(y)
    for k in ('chain','hot','share','rootcore','nine','mask3','compact'):audit(v[k])
    assert len(verified_gates)==35
    roster=council()
    assert len(roster['memos'])==2 and len(roster['replayed'])==7
    assert set(roster['replayed'])==set(roster['delivered'])
    if 'astra_front' in roster['replayed']:
        a=read(HERE4/'astra_front'/'receipt.json')['VERIFIED']
        assert a['peak_Q']==889 and a['both_directions_T']==19836
        assert a['failed_values']==a['failed_phases']==a['unclean_scratch']==0
        assert a['HMR']['sign_lane_pairs']==390871776
    return dict(schema='free_width_arch_04/1',CERTIFIED=cert,
        VERIFIED=dict(previous_manifest_sha256=digest(OLD3/'RESEARCH.sha256'),source_hash=v['fixtures']['source'],
              weighted=102400,historical=14,directed=664,programs={k:'receipts/'+k+'.json' for k in names},
              sites=v['stream']['sites'],word_level=v['shape']['cohorts'],shared_rows=v['compact'],
              aggregate_separate_checks=dict(circuits=len(verified_gates),sign_lane_pairs=sum(verified_gates)),
              folds=v['offsets']['joins']),
        PROJECTED=dict(budget_at_889_Q={str(b):room4(889,b) for b in (300,290)},scenarios=est),
        council=roster,decision=dict(keep=76,eligibility=False,credited_saving_T=0,build=False,official_reverification=False,upload=False))
if __name__=='__main__':
    dest=HERE4/'RESULTS.json'
    z=verify()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(z,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    else:assert read(dest)==z
    print('VERIFIED',len(z['VERIFIED']['programs']),'chair checks, member receipts',len(z['council']['delivered']),
        'replayed',len(z['council']['replayed']),z['decision'])
