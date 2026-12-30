# SPDX-License-Identifier: Apache-2.0
"""Audit the identities, word paths and controlled subcircuits."""
from local7 import *
def council():
    roster=read(HERE7/'COUNCIL.json')
    assert len(roster)==7
    for name,r in roster.items():
        assert name.isidentifier() and r['status']=='delivered' and r['replayed']
        assert r['requested_model']==r['executed_model']=='gpt-6.3-astra' and r['setting']=='max'
        f=HERE7/name
        for key,path in [('script_sha256','check.py'),('receipt_sha256','receipt.json')]:
            assert digest(f/path)==r[key]
        for x in [read(f/'receipt.json')['PROJECTED'],read(f/'handoff.json')]:
            assert x['build'] is False and x['net_saving'] is None
        r['report']=name+'/REPORT.md'
        assert (f/'REPORT.md').is_file()
    return dict(delivered=list(roster),replayed=list(roster),reports=roster)
def collect():
    check6()
    cert=read(OLD6/'RESULTS.json')['CERTIFIED']
    assert cert['archive']==76 and cert['official_score']==306231705417.759
    roster=council()
    names='fixed order causal combined short chain adversarial budget'.split()
    docs={k:rec7(k) for k in names}
    v={k:r['VERIFIED'] for k,r in docs.items()}
    est={k:r['PROJECTED'] for k,r in docs.items()}
    for k in names:assert est[k]['build'] is False and est[k]['net_saving'] is None
    def mem(tag):return read(HERE7/tag/'receipt.json')['VERIFIED']
    for k in ('astra_nine','astra_look'):v[k]=mem(k)
    x=mem('astra_bound')['trajectories']
    assert x['short_after_7']==v['chain']['control_difference']==59
    assert len(x['A7_zero'])==28
    assert v['chain']['gate_output']==v['combined']['prefix']['output_sha']==x['sha256']['out_DQ']
    assert v['short']['common']['output_sha']==x['sha256']['in_ABT']
    assert v['short']['common']['control_sha']==x['sha256']['control']
    for key in ('input_sha','output_sha','control_sha'):
        assert v['short']['seven'][key]==read(OLD6/'astra_seven'/'receipt.json')['VERIFIED']['measured'][key]
    assert v['short']['closed_T']==13886
    assert v['budget']['exact_missing_to_strict_target']==3089
    assert v['budget']['missing_to_repriced_strict']==3429
    assert v['budget']['best_prefix']==23434 and v['budget']['best_join']==32036
    assert v['budget']['reduction_vs_previous_prefix']==8048
    for tag in ('weighted','historical','directed'):
        q=v['chain']['cohorts'][tag];old=rec6('chain')['VERIFIED']['cohorts'][tag]
        assert q['hashes']['D_K']==old['hashes']['D_K'] and q['hashes']['pk']==old['pk_sha']
        assert q['rows']==old['rows'] and q['failed']==0
        assert q['active']==x['hits'][tag]
        assert q['statistics']['joins']==13*q['rows']
        for k,r in old['stats'].items():
            if k.startswith('jump_'):assert q['statistics'][k]==r
    assert mem('astra_route')['summary']['all_nonunit_steps']==1721
    assert mem('astra_fuse')['joint_bilinear_exact_M']==[36,39]
    assert mem('astra_direct')['exact_per_lane']['folded']['forward']['total']['M']==146
    assert mem('astra_trace')['gate_T'] is None
    audits=[]
    def walk(k,r):
        if isinstance(r,list):
            for x in r:walk(k,x)
        if isinstance(r,dict):
            if 'sign_lane_pairs' in r:
                assert r['rows']==(106470 if k=='adversarial' else 103078) and r['peak_Q']<=889
                assert r['sign_lane_pairs']==r['rows']*(r['HMR_forward']+r['HMR_return'])
                assert r['forward_T']==r['forward_ops']['CCX'] and r['return_T']==r['return_ops']['CCX']
                assert r['failed_values']==r['failed_phases']==r['unclean_scratch']==0
                audits.append((k,r['sign_lane_pairs'],r['peak_Q']))
            for x in r.values():walk(k,x)
    walkset=('fixed','order','causal','combined','short','astra_nine','astra_look')
    for k in walkset:walk(k,v[k])
    assert len(audits)==11
    primary=list(audits)
    adv=v['adversarial']
    assert adv['active_by_degree']==[12285]*8
    assert adv['control_pairs']==adv['conditional_output_changes']==4095
    for z in ('prefix','fixed'):
        for key in ('forward_ops','return_ops','counted_both_T'):
            assert adv[z][key]==v['combined'][z][key]
    walk('adversarial',adv)
    assert len(audits)==13
    assert sum(y for x,y,z in primary)==4048491528
    assert sum(y for x,y,z in audits)==4831046028
    for z in ('tensor.py','polarized_gf16_kernels.py'):
        path=OLD6.parent/'source76'/z
        assert digest(path)=={'tensor.py':'55e736a682f8503d7ea0ff465762207455e78414f0f1c96f68916e1a73e0ed96','polarized_gf16_kernels.py':'e254d08b6073311f1f0cb9a9c6d7aeb2c58c8ea308ff51bd9b3145face380ab2'}[z]
    return dict(schema='free_width_arch_07/1',CERTIFIED=cert,
      VERIFIED=dict(cohorts=dict(weighted=102400,historical=14,directed=664),
        parent_sha256=digest(OLD6/'RESEARCH.sha256'),
        programs={k:'receipts/'+k+'.json' for k in names},
        connected_prefix=v['combined']['prefix'],fixed_cut=v['combined']['fixed'],
        supplemental=adv,continuation=v['chain'],comparison=v['budget'],
        checks_with_overlaps=dict(tests=len(audits),peak_Q=max(z for _,_,z in audits),
        signs=sum(y for _,y,_ in audits),common_signs=sum(y for x,y,z in primary),by_program={k:sum(y for x,y,z in audits if x==k) for k in (*walkset,'adversarial')})),
      PROJECTED=est['budget'],council=roster,
      decision=dict(keep=76,build=False,official_reverification=False,upload=False,net_saving=None,new_score=None))
if __name__=='__main__':
    dest=HERE7/'RESULTS.json';o=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(o,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    else:assert read(dest)==o
    print('VERIFIED',len(o['VERIFIED']['programs']),'chair checks',len(o['council']['replayed']),'member replays',
          o['VERIFIED']['checks_with_overlaps'],o['decision'])
