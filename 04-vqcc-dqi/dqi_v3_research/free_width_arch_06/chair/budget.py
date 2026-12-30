# SPDX-License-Identifier: Apache-2.0
"""Conditional budgets from mutually exclusive paths. A rank witness
never constitutes a physical implementation. The decimal unit B is 1e9."""
from local6 import *
goals=(300,290,285,280)
def assess(t):
    return dict(front_equivalent_T=t,conditional_B=score6(t),
        margin_exclusive_T={g:room6(g)-t for g in goals})
def member(name):
    return read(HERE6/name/'receipt.json')
def main():
    old=rec5('stress')
    old7=rec5('seven_rows')['VERIFIED']['measured']
    charge0=old7['forward_T']+old7['return_T']
    assert charge0==19854
    versions={'old':old7,'hybrid':rec6('hybrid')['VERIFIED']['measured'],
      'streamed':rec6('ladder')['VERIFIED']['prefix_7'],
      'astra_phase':member('astra_phase')['VERIFIED']['measured'],
      'astra_seven':member('astra_seven')['VERIFIED']['measured']}
    tables={}
    for name,r in versions.items():
        for key in ('input_sha','output_sha','control_sha','active','off','peak_Q'):
            assert r[key]==old7[key]
        cost=r['forward_T']+r['return_T']
        tables[name]=dict(fwd=r['forward_T'],back=r['return_T'],both=cost,reduction=charge0-cost)
    winner=min(tables,key=lambda k:tables[k]['both'])
    assert winner=='astra_seven'
    base=tables[winner]['both']
    assert base==14226 and tables[winner]['reduction']==5628
    prior=old['PROJECTED']['scenarios']['with_access_proxy']['front_T']
    prior_new=prior-(charge0-base)
    assert prior_new==member(winner)['PROJECTED']['front_T']==174954
    fixed=member('astra_exit')['PROJECTED']
    prior_normal=fixed['old_normalization_T']
    sep=fixed['separate_any_scale_bound']['exit_both_T']
    assert (prior_normal,sep)==(6084,654)
    recent=rec6('recent')['VERIFIED']['sites']
    ex=rec6('exchange')['VERIFIED']
    witness=ex['extra_multiplicative_bits_if_separate']
    assert witness==4*sum(12*m for m in range(7,35,2))==13440
    orows=rec5('absorbing')['VERIFIED']['segments']
    per={};totals=collections.Counter()
    for m in range(7,35,2):
        t=recent[str(m)]
        v=ex['sites'][str(m)]
        x,y=t['port'],t['rows_E']
        q=orows[str(m)]
        ref=q['inner_fwd']+q['inner_return']-(108 if m==33 else 0)
        assert ref==2*(84*m+1065)
        for part in (x,y):
            assert part['inside_fwd']+69==part['forward_T']
            assert part['inside_back']+39==part['return_T']
        prior_port=2*(84*(m+5)+222)
        mid=x['inside_fwd']+x['inside_back']
        piv=y['inside_fwd']+y['inside_back']
        assert mid==2*(54*m+612) and piv==2*(84*m+1314)
        lower=2*sum(w['delta'] for w in v['rank'].values())
        assert lower==48*m
        per[m]=dict(old_rows=ref,old_port=prior_port,middle=mid,pivots=piv,
             rank_charge_min_separate=lower,conditional_decrease_before_access=ref+prior_port-mid-piv)
        totals.update(per[m])
    assert totals['old_port']==65016 and totals['old_rows']+base+prior_normal+65016+12768==prior_new
    assert totals['rank_charge_min_separate']==witness
    # Charge the single opening and closing of the carried packet once.
    # Including them in the closed 7-prefix numerically moves the 108 T
    # from the 35th boundary. The 28 local harnesses' own 108 T are gone.
    core=base+totals['middle']+totals['pivots']
    assert core==145434 and totals['conditional_decrease_before_access']==10668
    norms=core+prior_normal
    ranked=core+witness
    limits={}
    for target in goals:
        budget=room6(target)
        limits[target]=dict(max_front_T=budget,all_missing_including_replacement_S3_T=budget+S3-core,
             fused_remaining_if_separate_charts_T=budget+S3-ranked,
             all_missing_with_fixed_S3_T=budget-core,
             beyond_rank_legacy_normalization_and_min_interface_T=budget-ranked-prior_normal-sep)
    # A deliberately cheap tariff on just one strand of the explicit
    # recovery algorithm. Not a lower bound on other implementations.
    strand=sum(m*(m-1)//2 for m in range(7,35,2))
    # Each separate exchange calls one reversal of the continuant. In a
    # scalar-by-scalar descent just M*b[1:] costs this many products.
    repeated=4*42*strand
    scenarios=dict(inherited=assess(prior),best_prefix_inherited_unpriced_exit=assess(prior_new),
        previous_with_min_separate_exit=assess(prior_new+sep),
        no_chart_cost_no_exit_beyond_normalization=assess(norms),
        rank_floor_with_old_normalization_and_separate_exit=assess(ranked+prior_normal+sep),
        one_strand_explicit_chart_tariff_no_exit=assess(core+repeated),
        fused_if_exit_cost_is_99960_plus_rank=assess(ranked+99960-S3))
    ver=dict(prefixes=tables,chosen_prefix=winner,sites=per,totals=dict(totals),
         active_chart_hits=sum(r['units'] for r in ex['sites'].values()),
         active_chart_defective=sum(r['defects'] for r in ex['sites'].values()),
         active_ports=sum(r['active'] for r in recent.values()),
         active_port_defects=sum(r['defective'] for r in recent.values()),
         separate_fixed_boundary_multiplicative_bits=witness,
         scope='Static costs for separate gate programs. The rank count assumes clean auxiliary boundaries and fixed HMR outcomes in the XOR, CCX, HMR model.')
    projected=dict(regular_core_subtotal_T=core,normalization_T=prior_normal,
         separate_exit_min_T=sep,legacy_S3_T=S3,legacy_Chien_T=COST,
         old_direct_cost_rank_proxy_T=12768,one_scalar_strand_each_pass_M=strand,
         four_scalar_strands_T=repeated,scenarios=scenarios,limits=limits,
         missing=['physical chart exchange or fusion','stops and jumps','production of controls','complete terminal and mask transform','global width and phase'],
         scope='No full circuit. No candidate score. Rank floors are not realizable tariffs. Fused budgets replace the old S3 and normalization in full.',
         complete_Q=None,complete_T=None,new_score=None,net_saving=None,build=False)
    print('VERIFIED',tables,totals,flush=True)
    print('PROJECTED',scenarios,limits,flush=True)
    done6('budget',ver,projected)
if __name__=='__main__':main()
