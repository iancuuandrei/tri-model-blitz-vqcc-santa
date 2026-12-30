# SPDX-License-Identifier: Apache-2.0
"""Compare equal ports. Replace only the blocks that are actually changed."""
from local7 import *
def member(tag):return read(HERE7/tag/'receipt.json')
def main():
    check6()
    prior=rec6('budget')
    q0=prior['VERIFIED']['prefixes']['astra_seven']['both']
    cut=prior['VERIFIED']['sites']['7']
    inside=cut['middle']+cut['pivots']
    assert inside==5784 and q0==14226
    rank=cut['rank_charge_min_separate'];bound=member('astra_bound')['VERIFIED']
    audit=bound['ledger']['site7'];assert inside+rank==audit['inherited_rank_floor']==6120
    assert audit['separate']==inside+4*audit['strengthened_chart']==6188
    test=bound['trajectories']['sha256']
    old9=rec6('ladder')['VERIFIED']['prefix_9']
    def parse(r,fixed):
        f=r['forward_T']-(69 if fixed else 0)
        b=r['return_T']-(39 if fixed else 0)
        assert r['peak_Q']==889 and r['rows']==103078 and r['active']==102209
        assert r['control_sha']==test['control'] and r['output_sha']==test['out_DQ']
        assert r['input_sha']==(test['in_ABT'] if fixed else old9['input_sha'])
        assert not any(r[k] for k in ('failed_phases','failed_values','unclean_scratch'))
        if 'counted_both_T' in r:assert r['counted_both_T']==f+b
        return dict(fwd_T=f,back_T=b,total_T=f+b,over_T=f+b-(6120 if fixed else 20346))
    local={k:rec7(k)['VERIFIED'] for k in ('fixed','order','causal','combined','short')}
    p={'round06':parse(old9,False)}
    for k in ('fixed','order','combined'):p[k]=parse(local[k]['prefix'],False)
    for k in ('astra_nine','astra_look'):p[k]=parse(member(k)['VERIFIED']['measured'],False)
    j={k:parse(local[k]['measured' if k=='causal' else 'fixed'],True)
           for k in ('fixed','order','causal','combined')}
    a=min(p,key=lambda k:p[k]['total_T']);b=min(j,key=lambda k:j[k]['total_T'])
    assert a==b=='combined'
    best=p[a]['total_T'];live=j[b]['total_T']
    assert best==23434 and live==32036
    seven=local['short']['closed_T']
    assert seven==q0-2*sum(max(0,17*n-34) for n in range(1,7))
    assert local['short']['common']['output_sha']==test['in_ABT']
    assert best+2*(sum(max(0,17*n-34) for n in range(1,9))-17)==p['astra_nine']['total_T']
    prior_T=prior['PROJECTED']['regular_core_subtotal_T']
    assert prior_T==145434
    # From the 14 independent joins remove 7 once and put in the
    # closed 9 prefix. The synthetic 108 T harness is never credited twice.
    rest=prior_T-q0-inside
    assert rest==sum(z['middle']+z['pivots'] for m,z in prior['VERIFIED']['sites'].items() if int(m)>7)
    rest_rank=prior['VERIFIED']['separate_fixed_boundary_multiplicative_bits']-rank
    assert rest_rank==sum(4*12*i for i in range(9,35,2))
    def assess(pre,other_rank):
        core=rest+pre
        limits={}
        for g in (300,290,285,280):
            total=room6(g)+S3
            limits[g]=dict(total_beyond_Chien=total,
                missing_including_S3=total-core,
                after_separate_chart_floor=total-core-other_rank,
                keeping_S3_after_floor=room6(g)-core-other_rank,
                keeping_S3_norm_separate_min=room6(g)-core-other_rank-6084-654)
        return dict(regular_core_T=core,rank_if_separate=other_rank,limits=limits,
            optimistic_separate_B=score6(core+other_rank+6084+654))
    scenarios=dict(connected=assess(best,rest_rank),
        explicit_join=assess(seven+live,rest_rank),
        short_and_separate=assess(seven+inside,rest_rank+rank),
        short_and_stronger_assumptions=assess(seven+inside,rest_rank+4*101))
    assert scenarios['connected']['regular_core_T']==148858
    assert abs(scenarios['connected']['limits'][285]['after_separate_chart_floor']-96788.4250819399)<1e-8
    screens=member('astra_nine')['VERIFIED']['scalar_screen']
    separate=screens['restricted_model_T']
    # Best possible using only the two output tariffs in this particular
    # screen. Even allow the partially dependent pair at m=2 to be grouped.
    cut_by_polar=2*sum(max(0,17*n-34) for n in screens['pairs_per_row'])
    assert separate-cut_by_polar==20394
    info=dict(prefix=p,live_cut=j,old_controlled_7_T=q0,improved_7_T=seven,
       best_prefix=best,best_join=live,actual_repeat_cost_T=seven+live,
       reduction_vs_previous_prefix=p['round06']['total_T']-best,
       reduction_vs_explicit=seven+live-best,
       A7_zero=len(bound['trajectories']['A7_zero']),
       inconsistent_flags=bound['trajectories']['short_after_7'],
       comparators=dict(inside_T=inside,rank_if_separate=rank,inherited=6120,
            original_prefix=20346,updated_with_new_7=seven+6120,
            prefix_if_stronger_assumptions=seven+6188),
       exact_missing_to_strict_target=best-20346+1,missing_to_repriced_strict=best-seven-6120+1,
       fixed_missing_to_strict_target=live-6120+1,
       unchanged_13_port_and_pivot_costs=rest,conditional_chart_rank_13=rest_rank)
    pr=dict(scenarios=scenarios,
       restricted_screen=dict(assumption='Keep the old basic H pivot tariffs and individual direct terms. Omit all couplings and pivot overhead. Choose the better of 84n and 67n+34 per row.',
           simple_T=separate,optimistic_pair_reduction_T=cut_by_polar,restricted_result_T=separate-cut_by_polar),
       remaining=['13 interfaces B to recent moments','production and reversal of controls','stops and jumps','terminal, masks, Chien interface','width and full phase ledger'],
       scope='Only the connected prefix and fixed join are measured as complete controlled gate programs. Floors are not implementation costs. Conditional limits include all missing work. No official or global improvement inferred.',
       full_T=None,complete_Q=None,new_score=None,net_saving=None,build=False)
    print('VERIFIED',info,flush=True)
    print('PROJECTED',scenarios['connected'],flush=True)
    done7('budget',info,pr)
if __name__=='__main__':main()
