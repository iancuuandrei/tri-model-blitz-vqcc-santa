# SPDX-License-Identifier: Apache-2.0
"""No duplicate local credit. Price the *entire* front from the raw array."""
from local5 import *
def screen(T):
    return dict(front_T=T,score_B=score(889,T+COST+S3),
        room={str(g):entry_budget(889,g)['DN_exclusive_T']-T for g in (300,295,290,285)})
def main():
    rows=rec5('rows35')['VERIFIED']
    full=rec5('raw35')['VERIFIED']
    ctl=rec5('prefix')['VERIFIED'];begin=rec5('five_rows')['VERIFIED']
    pr=rec5('project35')['VERIFIED'];gates=rec5('parity')['VERIFIED']
    first=begin['measured'];tab=rows['segments']
    first_f=first['forward_T']-39
    first_r=first['return_T']-69
    paid=first_f+first_r
    early=0
    for m in ['0','1','3']:
        early+=tab[m]['forward_inside_T']+tab[m]['reverse_inside_T']
    assert paid-early==2*(ctl['join_T_per_direction']+begin['second_join_increase_T_per_direction'])
    core=paid+sum(r['forward_inside_T']+r['reverse_inside_T'] for k,r in tab.items() if int(k)>=5)
    assert core==88392
    # Conditional interface cost: same earlier accounting, no #76 gain.
    edge=6084
    reference=entry_budget(889,290)['left_T']+28392+4284
    assert reference==94896
    assert abs(score(889,COST+S3+core+edge)-whole3(core+edge-reference))<1e-8
    oracle=0;port=0;access=0;parts=[]
    for m in range(5,35,2):
        a=pr['multiplications'][str(m)]
        term=sum(a.values())*42
        assert term==42*(2*(m+1)+6+5)
        # 2 parities, 4 products for each normalized update, 5 products
        # and a one-word mask for the quadratic H change on the next pair.
        per=(m+5)*42
        following=222
        if str(m) in gates['cases']:
            for r in gates['cases'][str(m)]:
                assert r['forward_T']==r['return_T']==per
        if m>=25:
            a0=rec5('xpair')['VERIFIED']['sites'][str(m)]
            a1=rec5('hpair')['VERIFIED']['sites'][str(m)]
            for k in ('internal_forward','internal_return'):
                assert a0[k]-a1[k]==following
        raw=pr['witness']['table'][str(m)]['raw']
        assert raw==864+24*m
        penalty=max(0,raw-888)
        oracle+=2*term
        port+=2*(2*per+following)
        access+=2*penalty
        parts.append(dict(degree=m,ideal_each=term,parity_each=per,post_each=following,
           access_sensitivity_each=penalty,access_rank=raw))
    assert (oracle,port,access)==(64260,67140,12960)
    base=core+edge;remask=15*138
    assert len(parts)==15
    results=dict(ideal_words=screen(base+oracle),conditional_kernel=screen(base+port),
        word_access_switches=screen(base+oracle+access+remask),
        conditional_access=screen(base+port+access),conditional_access_switches=screen(base+port+access+remask))
    assert abs(results['conditional_access']['room']['290']-558.4589786054)<1e-6
    limits={}
    for b in (300,295,290,285):
        t=entry_budget(889,b)['DN_exclusive_T']-base
        limits[b]=dict(room_for_15_and_missing=t,mean_each_direction=t/30,
            extra_beyond_ports=t-port,extra_each_direction=(t-port)/30)
    # A concrete, deliberately favorable cost for repeating the ordinary
    # backward row-recovery loop in raw35. Even just the scalar L applied
    # to each d[2:] in that explicit schedule has the following count.
    trail=sum(k*(k-1)//2 for k in range(5,35,2))
    print('VERIFIED',core,edge,port,access,trail)
    print('PROJECTED',results,limits,flush=True)
    done5('ledger',dict(first5_T=paid,old_rows_T=early,measured_inner_T=core,
           projection_cases=sorted(int(k) for k in gates['cases']),
           scope='Comparison of separate gate programs and exact arithmetic. Only the first two joins are connected.'),
        dict(edge_T=edge,reference_front_terms_replaced=reference,fixed_with_edge_T=base,
            missing=parts,word_terms=oracle,port_terms=port,access_sensitivity=access,
            remask_sensitivity=remask,scenarios=results,limits=limits,
            naive_recovery_component_M_each=trail,naive_recovery_component_only=screen(base+84*trail),
            caveat='A rank deficit is NOT a circuit cost. Neither price of access is implemented. No allowance proved for selector, gaps, full S3 interface or terminal conversion.',
            full_T=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
