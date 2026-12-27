"""Reconcile evidence, test a 28-angle sieve survivor independently,
and compute precise stop/go contracts. Prices outside verified kernels
are labeled as projections or illustrative budgets."""
from r2_env import *
from r2_angles import lattice,nearest
def rank_slope():
    # A witness subset of legal x=s^2 suffices for a lower bound.
    s=np.arange(1024,math.isqrt(N)+1,dtype=I)
    den=s*s*s;e=np.where(den<=1<<30,32,np.where(den<=1<<31,31,np.where(den<=1<<32,30,29)))
    lg=e-14
    b=(np.left_shift(1,62-lg)+(den>>1))//den
    B={}
    for z in [(1<<len(s))-1]+words(s,11):rankput(B,z)
    init=len(B)
    for z in words(b,15):rankput(B,z)
    return dict(initial=init,final=len(B),extra=len(B)-init,num=len(s),s_min=s[0],s_max=s[-1])
def main():
    neon=PEER/'scripts_neon'
    docs={}
    paths=[neon/(s+'_results.json') for s in ('m2_exp1','m2_exp2','m4_exp1b','m4_exp2','m8_exp4')]
    m2,c2,m4,c4,m8=map(load,paths)
    one=next(z for z in m2['all_3m_exact'] if 'Cayley' in z['label'])
    t=next(z for z in m2['truncation_sweep'] if z['label'].startswith('m=5 CP odd-D k=13b'))
    w=next(z for z in c2['m2_end_to_end_pricing'] if z['name'].startswith('M2-D'))
    assert w['Score_fused']==w['Q_fused']*(w['T_total_fused']+w['C_rot_est'])==126490
    assert not t['pass'] and not one['pass']
    assert all(z['total_T_per_bit']==4*z['k']-4 for z in c2['fused_var_D'])
    docs['m2']=dict(projected_only=w,exact=one,truncated=t)
    p=c4['m4_architecture_pricing']
    assert not any(z['pass_3m'] for z in p)
    r=next(z for z in p if '5x10b HYBRID' in z['label'])
    u=next(z for z in m4['results'] if '5x10b HYBRID' in z['label'] and z['pass'])
    docs['m4']=dict(rows=len(p),projected=r,different_accurate=u,
        hypothetical_combination=r['Q_min_honest']*(r['T_total_opt']+u['C_rot_Teq']))
    m=load(HERE/'r2_mac.json')
    b=rank_slope()
    v=load(HERE/'r2_care.json')['phase']
    # Charged once BEFORE the separate MAC begins. These are formal
    # numbers for Fable's NORM+ROOT+phase model and a fixed layout.
    docs['m3']=dict(B15_rank=b,
        fixed_full_bank_cost=80*(130+94.25+m['15']['round_trip']+v['M3_35']['charge']+b['extra']),
        fixed_full_bank_free_phase=80*(130+94.25+m['15']['round_trip']+b['extra']),
        hybrid_fantasy_no_interface=m['A']['replace_two_divisions_free_slope_and_folds'])
    row=m8['verified_3m'][0]
    assert row['meta']['N']==407
    fam=lattice(row['alphas'],row['f'],row['delta'],row['y0'])
    out={}
    for x in chunks(24576):
        y=reference(x)
        check(out,'N407',x,nearest(y[0],fam),y)
    docs['m8']=dict(peer_fails=row['n_fail'],our_test=out)
    study=load(ZERO/'RESULTS.json')
    core=[*study['paradigm1_emitted'].values(),study['paradigm3_emitted']]
    for r in core:
        assert sum(r['stages'].values())==r['core_toffoli'] and r['all_inputs']==N
        assert abs(r['Q']*(r['core_toffoli']+209.78+r['c_rot'])-r['score'])<1e-6
    f=study['paradigm1_frontier']['configs']
    docs['zero']=dict(cores=core,best_ledger=min(f.values(),key=lambda z:z['score_honest']))
    nat=load(HERE/'r2_native.json')
    old=load(HERE/'r2_meter_lane.json')
    paid=nat['expected']
    ary=load(HERE/'r2_angles.json')['phase']
    charges={'lane':ary['calibrated']['T_eq'],'m3_35':v['M3_35']['charge'],'m3_36':v['M3_36']['charge']}
    for k in ('L2_31','L3_30','L5_29_offsetless'):charges[k]=ary[k+'_ideal']['T_eq']
    assert paid==1470.75
    docs['charges']=charges
    docs['baseline']=dict(lane=36*(old['cost']['products']+charges['lane']),cut=36*(1476.25+charges['lane']),
        native_expected=nat['expected_score'],native_one_draw=nat['sampled_score'])
    docs['charge_only_hypotheses']={a:dict(max_allowance=charges['lane']-b,
            Q35=35*(paid+b),Q36=36*(paid+b)) for a,b in charges.items()}
    dd=load(HERE/'r2_dd6.json')['RT'];h35=load(HERE/'r2_combine35.json')['expected']
    v30=58583.97
    goals=[v30,58000,56500,56000,55000,54000,52000,45000]
    docs['targets']={v:{q:dict(max_exclusive=v/q-charges['lane'],save_over_fused=paid+charges['lane']-v/q,
                ideal_l5_save_excluding_encoding=paid+charges['L5_29_offsetless']-v/q) for q in (35,36)} for v in goals}
    docs['dd6']={v:dict(max_whole_HO=v/35-1255.25-227.448881,left_after_K=v/35-1255.25-227.448881-dd) for v in goals}
    docs['Q35_cr7_hypotheses']=dict(just_ho=35*(paid+charges['lane']+h35-134.25),
            ho_div2_4rows=35*(paid+charges['lane']+h35-134.25+6.5+36.5))
    # Explicit stage contracts. No claim budget feasibility.
    # NORM, ROOT+C, DIV1, FOLD, DIV2, HO, MAIN, END.
    plans={
        'baseline':[97,88,327.5,13,243.5,134.25,428,139.5],
        'V30':[84,88,312,0,241,120,397,126],
        '58k':[84,88,303,0,238,118,390,124],
        '56k':[82,88,289,0,228,108,375,119],
        '55k':[80,88,282,0,223,105,367,116],
        '54k':[78,88,275,0,218,101,360,114]}
    assert sum(plans['baseline'])==paid
    docs['illustrations']={k:dict(stages=x,T=sum(x),Q36=36*(sum(x)+charges['lane']),
          Q35_assuming_all_fit=35*(sum(x)+charges['lane'])) for k,x in plans.items()}
    for key in ('m3','m8','baseline','charges','targets','dd6','illustrations','Q35_cr7_hypotheses','charge_only_hypotheses'):
        print(key,docs[key])
    print('M4',docs['m4']['hypothetical_combination'],'best #52',docs['zero']['best_ledger'])
    report('cross',docs,paths+[ZERO/'RESULTS.json',ZERO/'REINVENTION_DOSSIER.md',
        PEER/'ROUND1_ASTRA.md',PEER/'ROUND1_FABLE.md',PEER/'ROUND1_NEON.md',HERE/'r2_angles.py']+
        [HERE/('r2_'+key+'.json') for key in ('mac','care','native','meter_lane','angles','dd6','combine35')])
if __name__=='__main__':main()
