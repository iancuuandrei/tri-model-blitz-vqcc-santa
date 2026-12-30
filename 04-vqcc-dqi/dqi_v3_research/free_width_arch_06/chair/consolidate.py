# SPDX-License-Identifier: Apache-2.0
"""Audit the identities, word paths and controlled subcircuits."""
from local6 import *
from tape import verify_prior
def council():
    roster=read(HERE6/'COUNCIL.json')
    assert len(roster)==7
    for name,r in roster.items():
        assert name.isidentifier() and r['status']=='delivered' and r['replayed']
        assert r['requested_model']==r['executed_model']=='gpt-6.3-astra' and r['setting']=='max'
        f=HERE6/name
        for key,path in [('script_sha256','check.py'),('receipt_sha256','receipt.json')]:
            assert digest(f/path)==r[key]
        for x in [read(f/'receipt.json')['PROJECTED'],read(f/'handoff.json')]:
            assert x['build'] is False and x['net_saving'] is None
        r['report']=name+'/REPORT.md'
        assert (f/'REPORT.md').is_file()
    return dict(delivered=list(roster),replayed=list(roster),reports=roster)
def collect():
    verify_prior()
    cert=read(OLD5/'RESULTS.json')['CERTIFIED']
    assert cert['archive']==76 and cert['official_score']==306231705417.759
    roster=council()
    names='tape hybrid ladder recent exchange path35 involution chain collisions budget'.split()
    docs={k:rec6(k) for k in names}
    v={k:r['VERIFIED'] for k,r in docs.items()}
    est={k:r['PROJECTED'] for k,r in docs.items()}
    for k in names:assert est[k]['build'] is False and est[k]['net_saving'] is None
    assert sha(data6())==v['tape']['hash']
    def mem(tag):return read(HERE6/tag/'receipt.json')['VERIFIED']
    for k in ('astra_seven','astra_phase'):v[k]=mem(k)
    ex=mem('astra_exit')
    assert v['involution']['native_K76_sha']==ex['native_K76_sha']
    assert v['chain']['masks']['basis_pairs']==579744 and v['chain']['masks']['failed']==0
    for name,n in (('weighted',102400),('historical',14),('directed',664)):
        q=v['path35']['cohorts'][name];w=v['chain']['cohorts'][name];e=v['involution']['cohorts'][name]
        assert q['rows']==w['rows']==e['rows']==n and w['stats']==q['stats']
        assert w['failed']==e['failed']==q['forward_errors']==q['reverse_errors']==0
        assert e['hashes']['D_K']==w['hashes']['D_K'] and q['input']==w['hashes']['raw_S']
        assert e['hashes']['gauge_normal']==q['gauge_normal']
        assert w['pk_sha']==ex['cohorts'][name]['sha256']['carrier_without_U']
    assert v['chain']['cohorts']['weighted']['stats']['jump_2']==731
    for i in range(7,35,2):
        a,b=[v[k]['sites'][str(i)] for k in ('exchange','recent')]
        assert a['units']>=b['active'] and b['exchange_T'] is None
        for tag in ('weighted','historical','directed'):
            nums=v['tape']['cohorts'][tag]['hits']
            assert a['cohorts'][tag]==nums[str(i)]
            assert b['active_cohorts'][tag]==nums[str(i+2)]
    out=v['budget']
    assert out['chosen_prefix']=='astra_seven'
    assert out['active_chart_hits']==1299199 and out['active_chart_defective']==308
    assert out['active_ports']==1199725 and out['active_port_defects']==300
    assert est['budget']['regular_core_subtotal_T']==145434
    assert abs(est['budget']['limits']['285']['fused_remaining_if_separate_charts_T']-99876.4250819399)<1e-8
    audits=[]
    def walk(k,r):
        if isinstance(r,list):
            for x in r:walk(k,x)
        if isinstance(r,dict):
            if 'sign_lane_pairs' in r:
                assert r['rows']==103078 and r['peak_Q']<=889
                assert r['sign_lane_pairs']==r['rows']*(r['HMR_forward']+r['HMR_return'])
                assert r['forward_T']==r['forward_ops']['CCX'] and r['return_T']==r['return_ops']['CCX']
                assert r['failed_values']==r['failed_phases']==r['unclean_scratch']==0
                audits.append((k,r['sign_lane_pairs'],r['peak_Q']))
            for x in r.values():walk(k,x)
    walkset=('hybrid','ladder','recent','collisions','astra_phase','astra_seven')
    for k in walkset:walk(k,v[k])
    assert len(audits)==35
    assert sum(o['pairs'] for o in v['collisions']['adversarial'].values())==12285
    assert all(o['corrected_collisions']==0 for o in v['collisions']['adversarial'].values())
    return dict(schema='free_width_arch_06/1',CERTIFIED=cert,
      VERIFIED=dict(cohorts=dict(weighted=102400,historical=14,directed=664),
        parent_sha256=digest(OLD5/'RESEARCH.sha256'),
        programs={k:'receipts/'+k+'.json' for k in names},
        connected_prefix=v['astra_seven'],word_run=v['chain'],terminal=v['involution'],
        comparison=out,
        checks_with_overlaps=dict(tests=len(audits),peak_Q=max(z for _,_,z in audits),
        signs=sum(y for _,y,_ in audits),by_program={k:sum(y for x,y,z in audits if x==k) for k in walkset})),
      PROJECTED=est['budget'],council=roster,
      decision=dict(keep=76,build=False,official_reverification=False,upload=False,net_saving=None,new_score=None))
if __name__=='__main__':
    dest=HERE6/'RESULTS.json';o=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(o,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    else:assert read(dest)==o
    print('VERIFIED',len(o['VERIFIED']['programs']),'chair checks',len(o['council']['replayed']),'member replays',
          o['VERIFIED']['checks_with_overlaps'],o['decision'])
