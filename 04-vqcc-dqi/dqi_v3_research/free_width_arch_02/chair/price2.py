# SPDX-License-Identifier: Apache-2.0
"""Family-specific screens. Use disjoint scopes. Never count the old E -> F
twice. The exit of a D,Q method is valued optimistically as if N were free."""
from base import *
from price import merge,refresh
def audit():
    f=read(OLD/'receipts'/'council.json')['PROJECTED']['forced_18_with_M1_children']
    a=read(ROUND/'receipts'/'unit.json')
    mp=merge(18,17)*84;re=refresh(18)*84;raw=(18+34-1)*84
    assert (mp,re,raw)==(11340,28392,4284) and mp+re+raw==44016
    assert f['front_T']==222892 and f['EF_both_T']==60324
    entry=entry_budget()
    assert entry['left_T']==62220 and entry['right_T']==56332
    assert f['front_T']==f['EF_both_T']+entry['left_T']+entry['right_T']+44016
    # Screen A: fixed gate ledger on a complete ordinary 18..34 trajectory.
    # No extra cost is counted for the cofactor chart between successive steps.
    one=sum(x['forward_T']+x['return_T'] for x in a['VERIFIED']['synthetic'][1:])
    assert one==a['PROJECTED']['cost_regular_path_separate_T']==305848
    # Screen B: explicit separated full-products tariff on the normal trajectory.
    # Current polynomial and preceding cofactor are read at every step.
    taps=sum(2*t+2 if t else 1 for t in range(17))
    fused=sum(2*(18+t) for t in range(17))
    # Screen C: two separate full convolution products for A, then u*A.
    # A[0]=1 is free. Ignore all costs for extracting 1/A^2 and the
    # length-t dot products, even though these are not free operations.
    A=sum(2*(min(18,2*t)+t-1) for t in range(1,17))
    frac=sum(3*t for t in range(1,17))
    assert (taps,fused,A,frac)==(305,884,672,408)
    b=(taps+fused)*84;c=(A+frac)*84
    grid=[]
    for q in range(889,1151):
        m=entry_budget(q)
        rem=m['DN_exclusive_T']-m['left_T']-re-raw
        fixed=m['left_T']+re+raw+COST+S3
        grid.append(dict(Q=q,left=m['left_T'],DQ_allowance_exclusive=round(rem,6),
           right_only_allowance_exclusive=round(rem-mp,6),A_B=round(score(q,fixed+one),9),
           B_counterfactual_B=round(score(q,fixed+b),9),C_B=round(score(q,fixed+c+mp),9)))
    # The simultaneous affine readout in the window implementation exceeds
    # all widths in grid. The counterfactual column deliberately ignores that.
    w=read(ROUND/'receipts'/'window.json')['VERIFIED']['rank_witnesses']
    assert w[-1]['step']==16 and w[-1]['triple_rank']==1224 and w[-1]['truncated_current_rank']==1200
    assert all(x['A_B']>300 and x['C_B']>300 for x in grid)
    h=max(grid,key=lambda x:x['right_only_allowance_exclusive'])
    assert h['Q']==889
    def best(k):
        x=min(grid,key=lambda a:a[k])
        return dict(Q=x['Q'],B=x[k])
    z=io.StringIO();ww=csv.DictWriter(z,fieldnames=grid[0],lineterminator='\n');ww.writeheader();ww.writerows(grid)
    target=ROUND/'receipts'/'width.csv'
    if '--replay' in sys.argv:assert target.read_text()==z.getvalue()
    else:target.write_text(z.getvalue(),encoding='utf-8')
    return dict(widths=len(grid),sheet_hash=digest(target),m18=dict(left=62220,refresh=re,make_E=raw,merge=mp,
              right_regular=56332,old_tail=60324,prior_front=f['front_T'])),dict(
            projective_root_assumptions='S3+scan retained, M1 left solver, one Q refresh, one charge for E formation. D,Q to D,N treated as free on A,B. All costs symmetric on ordinary paths. No binding global bound.',
            best_allowance=h,entry_290=entry_budget(goal=290),entry_300=entry_budget(),
            A=dict(T_full_ordinary_update=one,best=best('A_B')),
            B=dict(T_separate=b,coefficient_products=taps,cofactor_and_denominator=fused,
                minimum_Q_for_simultaneous_affine_triple=w[-1]['triple_rank'],counterfactual_only=best('B_counterfactual_B')),
            C=dict(T_partial=c,make_A_products=A,product_UA_products=frac,remaining_T=h['right_only_allowance_exclusive']-c,
                best=best('C_B'),omitted=['inverse series','cofactor regeneration','dot products','updates','controls','temporary storage','terminal cleanup']),
            net_saving=None,new_score=None,build=False)
if __name__=='__main__':
    a,b=audit()
    print('PROJECTED',b['best_allowance'],b['C'],flush=True)
    write('price',a,b)
