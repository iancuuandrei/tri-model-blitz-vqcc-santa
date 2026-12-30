# SPDX-License-Identifier: Apache-2.0
"""Audit the regular-path ledgers and the all-branch word experiments."""
from local5 import *
from route import verify_prior
def council():
    roster=read(HERE5/'COUNCIL.json')
    assert len(roster)==6
    for name,r in roster.items():
        assert name.isidentifier() and r['status']=='delivered' and r['replayed']
        assert r['requested_model']==r['executed_model']=='gpt-6.3-astra' and r['setting']=='max'
        f=HERE5/name
        for key,path in [('script_sha256','check.py'),('receipt_sha256','receipt.json')]:
            assert digest(f/path)==r[key]
        for x in [read(f/'receipt.json')['PROJECTED'],read(f/'handoff.json')]:
            assert x['build'] is False and x['net_saving'] is None
        r['report']=name+'/REPORT.md'
        assert (f/'REPORT.md').is_file()
    return dict(delivered=list(roster),replayed=list(roster),reports=roster)
def collect():
    verify_prior()
    names='route xwalk xgate xpair hpair hwalk raw35 rows35 prefix five_rows seven_rows absorbing project35 parity ledger stress'.split()
    docs={k:rec5(k) for k in names}
    v={k:r['VERIFIED'] for k,r in docs.items()}
    est={k:r['PROJECTED'] for k,r in docs.items()}
    for k in names:assert est[k]['build'] is False and est[k]['net_saving'] is None
    assert sha(bank())==v['route']['hash']
    old=rec4('shape')['VERIFIED']['cohorts']
    for cohort,ref in old.items():
        for key in ('xwalk','hwalk','raw35'):
            r=v[key]['cohorts'][cohort]
            assert r['final_DQ_sha']==ref['final_DQ_sha'] and r['rows']==ref['rows']
            assert r['forward_errors']==r['reverse_errors']==0
            if key!='raw35':
                assert all(r[j]==ref[j] for j in ('retained_scale','gauge_normal','frame_sha'))
    assert v['hwalk']['cohorts']['weighted']['stats']['long']==819200
    assert v['raw35']['cohorts']['weighted']['stats']['jump_2']==731
    assert v['raw35']['cohorts']['weighted']['input']==sha(source()[:102400].astype('<u2'))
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
    walkset=('xgate','xpair','hpair','prefix','five_rows','seven_rows','rows35','parity','absorbing')
    for k in walkset:walk(k,v[k])
    assert len(audits)==56,len(audits)
    assert v['hpair']['local_price_difference_T']==-2520
    assert v['xpair']['local_price_difference_T']==-300
    for k,x in v['hpair']['sites'].items():
        y=v['xpair']['sites'][k]
        assert x['output_sha']==y['output_sha']
        assert x['internal_forward']+222==y['internal_forward']
    assert v['rows35']['total_signs']==991404204
    assert v['absorbing']['all_signs']==1007484372
    assert v['absorbing']['cohorts']['weighted']==dict(rows=102400,active=101669,full=2794,stop=98875,gap=731)
    assert v['absorbing']['inner_T']==v['ledger']['measured_inner_T']==88392
    assert v['seven_rows']['measured']['forward_T']==v['seven_rows']['measured']['return_T']==9927
    assert v['stress']['third_join_each_T']==4161
    assert est['ledger']['scenarios']['conditional_access']['front_T']==174576
    assert est['stress']['scenarios']['with_access_proxy']['front_T']==180582
    assert est['stress']['scenarios']['with_access_proxy']['room']['290']<0
    rks=v['project35']['witness']['table']
    assert [rks[str(k)]['raw'] for k in (5,25,33)]==[984,1464,1656]
    for m in ['5','25','33']:
        assert all(r['forward_T']==42*(int(m)+5)==r['return_T'] for r in v['parity']['cases'][m])
    tags=council()
    return dict(schema='free_width_arch_05/1',CERTIFIED=cert,
        VERIFIED=dict(cohorts=dict(weighted=102400,historical=14,directed=664),
               parent_sha256=digest(OLD4/'RESEARCH.sha256'),programs={k:'receipts/'+k+'.json' for k in names},
               raw35=v['raw35'],cases_by_interface=v['absorbing']['cohorts'],
               connected_prefix=v['seven_rows'],checks_with_overlaps=dict(tests=len(audits),peak_Q=max(z for _,_,z in audits),
                   signs=sum(y for _,y,_ in audits),by_program={k:sum(y for x,y,z in audits if x==k) for k in walkset})),
        PROJECTED=dict(five=est['ledger'],seven=est['stress'],unverified_interfaces=list(range(7,35,2)),
            missing=['old moment reconstruction and release','coherent control','gaps and terminal routing','final export and S3']),
        council=tags,decision=dict(keep=76,build=False,official_reverification=False,upload=False,net_saving=None))
if __name__=='__main__':
    dest=HERE5/'RESULTS.json';o=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(o,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    else:assert read(dest)==o
    print('VERIFIED',len(o['VERIFIED']['programs']),'chair checks',len(o['council']['replayed']),'member replays',
          o['VERIFIED']['checks_with_overlaps'],o['decision'])
