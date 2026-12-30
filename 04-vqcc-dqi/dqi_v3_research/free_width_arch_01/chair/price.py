# SPDX-License-Identifier: Apache-2.0
"""Optimistic tariff of specified separated programs, never a global bound or measured score.
Check all ordered binary split trees by DP for each width from 889 to 1150.
An alternate cost-free storage counterfactual exists only to identify the bottleneck."""
from core import *
from functools import cache
@cache
def tri(n):
    if n==1:return 0
    return n-1+min(tri(j)+tri(n-j) for j in range(1,n))
def merge(m,r):
    n=m+r
    # Products N1*d2, d1*d2, Q1*N2, P1*N2. D_i=1+z*d_i.
    return 3*(n-1)+(n-2 if m>=2 else 0)
def refresh(m):
    # Euclidean recomputation of Q from monic D and numerator N, all ordinary degree steps.
    # m-1 remainder updates, one multiplication on each constant quotient coefficient,
    # then all continuants after the first. Ignore actual inversion and renormalisation.
    if m==1:return 0
    return sum(range(1,m))+(m-1)+sum(j+1 for j in range(2,m))
def middle(m,r,slots):
    L=2*r
    # First form E on the high moments. Then apply the lower Toeplitz division by C.
    # Grant unmodified controls, all child subblocks of C and each measurement cleanup for free.
    assert slots>0
    n=L-1
    k=(n+slots-1)//slots
    return dict(merge=merge(m,r),E=m+L-1,C=n+k*(m-1),triangular=tri(L))
def r7tree(n):
    if n==1:return collections.Counter()
    m=(n+1)//2;r=n-m;L=2*r
    t=r7tree(m)+r7tree(r)
    t.update(dict(merge=merge(m,r),prediction=m+2*r-1,D_squared=2*max(0,2*r-3),
                  A_H=max(0,2*(L-2)-1),final_product=max(0,2*(L-2)-1)))
    return t
def old_terms(n):
    # Nonconstant part of D^-1 multiplied by Q mod z^(2r-2).
    # Bypass special cases explicitly to avoid assigning a cost to a zero-length product.
    if n==1:return 0
    m=(n+1)//2;r=n-m;l=max(0,2*r-3)
    return old_terms(m)+old_terms(r)+(l+min(m,l)-1 if l else 0)
def old_cost():
    u=r7tree(35)
    u['coefficient_A']=old_terms(35)
    assert sum(u.values())==1473
    return dict(u)
@cache
def dp(n,b,mode,min_words=1):
    if n==1:return 1,0,'leaf'
    vals=[]
    for m in range(1,n):
        r=n-m
        lhs=dp(m,b,mode,min_words)[0]
        if mode=='free':
            vals.append((lhs+dp(r,b,mode,min_words)[0]+sum(middle(m,r,b).values()),m,'gift'))
            continue
        if mode=='overlap':
            penalty=refresh(m) if m>b else 0
            vals.append((lhs+dp(r,b,mode,min_words)[0]+sum(middle(m,r,b).values())+penalty,m,'overlap'))
            continue
        assert mode=='actual'
        # An m-word cofactor retained during the right recursion cannot be used for C panels.
        if b>=m+min_words:vals.append((lhs+dp(r,b-m,mode,min_words)[0]+sum(middle(m,r,b-m).values()),m,'hold'))
        # Even here we GIVE the newly computed cofactor storage at no cost and charge one refresh.
        vals.append((lhs+dp(r,b,mode,min_words)[0]+sum(middle(m,r,b).values())+refresh(m),m,'refresh'))
    return min(vals)
def breakdown(n,b,min_words=1):
    v,m,k=dp(n,b,'actual',min_words)
    if n==1:return collections.Counter(leaf=1),'1'
    r=n-m;sp=b-m if k=='hold' else b
    l1,p1=breakdown(m,b,min_words);l2,p2=breakdown(r,sp,min_words)
    t=l1+l2;t.update(middle(m,r,sp))
    if k=='refresh':t['refresh']+=refresh(m)
    assert sum(t.values())==v
    return t,('H' if k=='hold' else 'R')+f'{m}({p1},{p2})'
def scalar_trace():
    # Normal quotients in the two 17-wide solves. Explicit separately priced program.
    n=17
    em=2*sum(range(2,n+1))
    u=dict(moments_against_columns=em,expansion=em,block_diagonal=2*n,
           build_continuants=sum(j+2 for j in range(1,n-1)),
           extract_remainders=sum(range(n)),restore_remainders=sum(range(n)),
           quotient_top=2*n+n-1)
    price=read(ROOT/'receipts'/'chart.json')['VERIFIED']['chart']['chart_T']
    assert price==31584 and sum(u.values())==1114
    return dict(separate_products_one_way=u,chart_both_ways=price,whole_both_ways=price+84*sum(u.values()))
def broad():
    m=scalar_trace();middle_T=m['whole_both_ways']
    # Unsplit first route gives all other control operations for free.
    n=35
    separate_long=dict(residual_tail=sum(2*i for i in range(n)),build_D=sum(j+2 for j in range(1,n)))
    longT=84*sum(separate_long.values())+middle_T
    leaf=read(ROOT/'receipts'/'leaf.json')['VERIFIED']['ledger']
    extra=35*(leaf['forward']+leaf['reverse']-84)
    assert extra==6160
    rows=[]
    for q in range(889,1151):
        b=(q-840)//12
        residue=(q-840)%12
        req=math.ceil((leaf['aux']-residue)/12)
        val,m0,kind=dp(35,b,'actual',req)
        opt_unpriced=dp(35,b,'actual')[0]*84
        gift=dp(35,b,'overlap')[0]
        free=dp(35,b,'free')[0]
        t=val*84+extra
        rows.append(dict(Q=q,words=b,leaf_words_reserved=req,top=m0,decision=kind,
            without_leaf_and_occupancy_T=opt_unpriced,without_leaf_and_occupancy_DN=round(score(q,opt_unpriced+COST+S3),9),
            add_leaf_only_DN=round(score(q,opt_unpriced+extra+COST+S3),9),DN=round(score(q,t+COST+S3),9),
            DK=round(score(q,t+middle_T+COST),9),front_T=t,alt_free_overlap_T=gift*84,
            impossible_overlap_DN=round(score(q,gift*84+COST+S3),9),
            all_cofactors_granted_DK=round(score(q,free*84+middle_T+COST),9),
            DN_budget=round(limits(q)['DN'],6),DK_budget=round(limits(q)['DK'],6)))
    def best(name,lo=889):return min((w for w in rows if w['Q']>=lo),key=lambda w:w[name])
    lead=best('DN')
    ledger,tree=breakdown(35,lead['words'],lead['leaf_words_reserved'])
    print('DP selection',lead,ledger,flush=True)
    assert sum(ledger.values())*84+extra==lead['front_T']
    print('920+ and DK',best('DN',920),best('DK'))
    oldpath=old_cost()
    path=ROOT/'receipts'/'screen.csv';body=io.StringIO()
    wr=csv.DictWriter(body,list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
    if '--replay' in sys.argv:assert path.read_text()==body.getvalue()
    else:path.write_text(body.getvalue(),encoding='utf-8')
    facts=dict(scope="Exact optima of a specified counterfactual price table only. All circuits with unpriced subcalls are disqualified.",
        widths=len(rows),tree_shapes=math.comb(68,34)//35,field_product_tariff=42,reverse="Same scalar transforms charged twice",
        normal_splits_n35=34,triangular_counts={n:tri(n) for n in (16,18,34,35)},
        roots_tested=34,table_sha256=digest(path))
    projections=dict(reference_R7_separate_products=oldpath,old_round_amount_T=46200,
        R7_separate_subtotal_one_way=sum(oldpath.values())*42,
        R7_separate_if_mirrored=sum(oldpath.values())*84,R7_full_A_Q=840+12*32,
        R7_full_C_Q=840+12*33,R7_Q1_column_if_kept_at_top_Q=840+12*18,
        original_projection_optimistic=best('without_leaf_and_occupancy_DN'),leaf_price_only=best('add_leaf_only_DN'),
        extra_leaf_T=extra,DN_best=lead,DK_best=best('DK'),DK_best_ge_932=best('DK',932),DN_best_ge_920=best('DN',920),
        best_front_ledger_one_way=ledger,tree_at_best=tree,
        excess_over_DN_mean_T=lead['front_T']-limits(lead['Q'])['DN'],
        DN_unphysical_free_overlap=best('impossible_overlap_DN'),
        DK_if_even_cofactor_construction_is_free=best('all_cofactors_granted_DK'),
        direct_middle=m,sequential_extraction=separate_long,sequential_DK_subtotal=longT,
        sequential_DK_score_at_920=score(920,longT+COST),
        missing="coherent cut changes, basis retention and conversion, input reconstruction, quantum inverse and mask cleanup, all lowerings",
        build=False,net_saving=None,complete_Q=None,new_score=None)
    assert all(w['DN']>300 and w['DK']>300 for w in rows)
    print("VERIFIED tariff table",facts)
    print("PROJECTED best charged envelopes",lead,best('DK'),ledger)
    store('screen',dict(VERIFIED=facts,PROJECTED=projections))
if __name__=='__main__':broad()
