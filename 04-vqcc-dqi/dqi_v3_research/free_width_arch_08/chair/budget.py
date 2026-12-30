# SPDX-License-Identifier: Apache-2.0
"""Reprice fixed ports, and separately the two complete choices of local selectors."""
from local8 import *
from math import floor
def program(r):
    assert r['rows']==103078 and r['peak_Q']<=889
    assert not (r['failed_values'] or r['unclean_scratch'] or r['failed_phases'])
    assert r['T']==r['ops']['CCX']+r['ops'].get('CCZ',0)
    assert r['sign_lane_pairs']==r['HMR']*r['rows']
    return r['T']
def aggregate(v,kind):
    units=kind=='units';n=v['summary']
    scans=[*v['prefix']]
    sites=v['sites']
    assert len(sites)==13
    by={}
    for m in range(9,35,2):
        tab=sites[str(m)]
        dd=0;nodes=[];comb=[]
        for d in ('f','b'):
            r=tab['proj_'+d]
            assert program(r)==42*(m+12)+102 and r['peak_Q']==882
            scans.append(r);dd+=r['T']
            piv=tab['piv_'+d]
            rows=list(piv['steps'].values()) if units else [piv]
            for a in rows:
                assert a['peak_Q']==889
                program(a)
                if units:
                    assert a['T']==a['inside_T']+172 and a['selector_T']==68
                    nodes.append(a['inside_T']+a['packet_T'])
                    comb.append(68)
                elif kind=='remask':
                    assert a['T']==a['inside_T']+273
                    assert (a['handoff_T'],a['selector_T'],a['packet_T'])==(123,46,104)
                    nodes.append(a['inside_T']+a['packet_T'])
                    comb.append(169)
                else:
                    assert a['T']==a['inside_T']+108
                    nodes.append(a['T'])
                    if kind=='routed':
                        for key in ('open','close'):
                            scans.append(a[key])
                            comb.append(program(a[key]))
                        assert sorted(comb[-2:])==[290,580]
                scans.append(a)
        assert sum(nodes)==(168*m+2396+4*104 if units else 168*m+2396+2*104 if kind=='remask' else 168*m+2628+2*108)
        by[m]=dict(project_T=dd,rows_T=sum(nodes),select_T=sum(comb),both_T=dd+sum(nodes)+sum(comb))
    total=sum(program(r) for r in scans)
    assert total==23434+sum(a['both_T'] for a in by.values())
    assert total==n.get('gate_T_with_selectors',n['all_local_closed_T'])
    assert sum(a['sign_lane_pairs'] for a in scans)==n.get('signs_with_selectors',n['signs'])
    assert total==dict(padded=144958,routed=167578,units=148078,remask=146232)[kind]
    return dict(total_T=total,sites=by,prefix_T=23434,
       projection_T=sum(t['project_T'] for t in by.values()),
       rows_T=sum(t['rows_T'] for t in by.values()),selector_T=sum(t['select_T'] for t in by.values()),
       signs=sum(a['sign_lane_pairs'] for a in scans),HMR=sum(a['HMR'] for a in scans),
       local_peak=max(a['peak_Q'] for a in scans),gate_invocations=len(scans),sample_count=n['rows'])
def main(expanded=False):
    check7()
    cert=read(OLD7/'RESULTS.json')['CERTIFIED']
    assert cert['Q']==889 and cert['official_score']==306231705417.759
    prior=rec7('budget')
    old=prior['PROJECTED']['scenarios']['connected']
    assert old['regular_core_T']==148858 and old['rank_if_separate']==13104
    wide=rec8('pool64')['VERIFIED']
    e=read(HERE8/'max_hmr'/'receipt.json')['VERIFIED']
    costs=read(HERE8/'max_cost'/'receipt.json')
    oldproj=0;oldrow=0;newproj=0;newrow=0;prices={}
    for m in range(9,35,2):
        record=rec6('recent')['VERIFIED']['sites'][str(m)]
        a=wide['sites'][str(m)]
        b=e['sites'][str(m)]
        assert a['control_sha']==record['control_sha']==b['control_sha']
        assert b['inside_fwd']==b['inside_back']==84*m+1192
        for field in ('input_hash','output_hash'):assert b[field]==record['rows_E'][field]
        assert b['peak_Q']==889 and b['rows']==103078
        assert b['sign_lane_pairs']==103078*(b['HMR_forward']+b['HMR_return'])
        assert not (b['failed_values'] or b['failed_phases'] or b['unclean_scratch'])
        for field in ('input_hash','output_hash'):assert a[field]==record['port'][field]
        assert a['inside_fwd']==a['inside_back']==45*m+657
        assert a['peak_Q']==889 and a['rows']==103078
        assert a['sign_lane_pairs']==103078*(a['HMR_forward']+a['HMR_return'])
        assert not (a['failed_values'] or a['failed_phases'] or a['unclean_scratch'])
        pp=2*(54*m+612);rr=168*m+2628
        na=a['inside_fwd']+a['inside_back'];nb=2*(84*m+1192)
        oldproj+=pp;oldrow+=rr;newproj+=na;newrow+=nb
        prices[m]=dict(old_projection=pp,old_pivots=rr,pool_projection=na,new_pivots=nb,drop_local=pp+rr-na-nb)
    assert (oldproj,oldrow,newproj,newrow)==(45396,80028,41652,76856)
    same_port=dict(legacy_projections=oldproj,legacy_pivots=oldrow,pooled_projections=newproj,
        improved_pivots=newrow,unjoined_local_drop_T=oldproj+oldrow-newproj-newrow,sites=prices,
        previous_subtotal=23434+oldproj+oldrow,conditional_replacement_subtotal=23434+newproj+newrow)
    assert same_port['unjoined_local_drop_T']==6916
    names=['padded','routed','units']+(['remask'] if expanded else [])
    runs={name:rec8(name)['VERIFIED'] for name in names}
    base=runs['padded']
    assert all(v['terminal']==base['terminal'] and v['jumps']==base['jumps'] for v in runs.values())
    for name in ('weighted','directed','historical'):
        oldhash=rec7('chain')['VERIFIED']['cohorts'][name]['hashes']
        for k,r in base['terminal'][name].items():assert r==oldhash[k]
    routes={k:aggregate(v,k) for k,v in runs.items()}
    revised=routes['units']['total_T']
    if expanded:
        revised=routes['remask']['total_T']
        for k,row in runs['remask']['sites'].items():
            for key in ('piv_f','piv_b'):
                old_gate=runs['units']['sites'][k][key]
                for field in ('input_sha','output_sha','inside_T','peak_Q'):
                    assert row[key][field]==old_gate[field]
                for i,small in row[key]['steps'].items():
                    assert all(old_gate['steps'][i][field]==x for field,x in small.items())
        assert routes['units']['total_T']-revised==1846
    reserve=old['rank_if_separate'];scalar=reserve*42//12
    limits={}
    for goal in (300,295,290,285,280,275):
        budget=goal*1e9/(R0*889**2)
        gap=budget-COST-revised
        limits[goal]=dict(limit_exclusive=budget,required_drop_from_76=cert['charged_T']-budget,
             all_missing_with_Chien_kept=gap,after_separate_chart_rank=gap-reserve,
             after_separate_rank_and_old_exit=gap-reserve-6084-662-S3,
             after_scalar_model_and_old_exit=gap-scalar-6084-662-S3)
    v=dict(same_ports=same_port,mixed_gate_sections=routes,alternate_selector_and_pivot_delta=routes['routed']['total_T']-revised,
           partial=base['summary']['partial'],pending_nonzero=base['summary']['pending_nonzero'],
           sites_x_cases=base['summary']['projected_cases'],jumps=base['jumps'],
           common_exit_hashes=base['terminal'],certified_baseline=cert)
    p=dict(unchanged_Chien_mean=COST,old_S3_mean=S3,separate_clean_charts_floor=reserve,
           scalar_charts_if_only_42T_products=scalar,legacy_normalization=6084,legacy_separate_exit_rank=662,
           limits=limits,net_saving=None,new_score=None,build=False,full_T=None,full_Q=None,
           missing=['prefix activation and prefix fallback','reversible B/R exchange and degree alignment',
            'execution of non-unit and stopped paths','terminal map, mask transfer and Chien gates','global width, retention and stage interactions'],
           scope='Repriced gate portions on different ports. Only the three complete local selector strategies can be compared after charging all local packets. No subtraction from #76.')
    if expanded:v['packet_handoff_delta']=routes['units']['total_T']-revised
    else:p['scope']=p['scope'].replace('the three complete','the two complete')
    print('VERIFIED',revised,v['alternate_selector_and_pivot_delta'],flush=True)
    print('PROJECTED',limits[285],flush=True)
    done8('handoff_budget' if expanded else 'budget',v,p)
if __name__=='__main__':main()
