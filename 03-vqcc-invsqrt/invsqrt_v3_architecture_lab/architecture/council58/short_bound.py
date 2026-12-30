# SPDX-License-Identifier: Apache-2.0
"""A 49-input rank certificate for the clean m=6 cut. The first six
square outputs plus T, v, k are the only live data at the first cut.
At the second cut only U, v, k remain. Classical measurements can be
fixed before applying a GF(2) dimension bound to each branch.
"""
from short_audit import *
def rank_and_basis(rows):
    basis={};keep=[]
    for i,x in enumerate(rows):
        x=int(x)
        while x:
            b=x.bit_length()-1
            if b not in basis:
                basis[b]=x;keep.append(i);break
            x^=basis[b]
    return len(basis),keep

def words(xs):
    k,n,q,dr=FD.norm_root_full_m(xs,6,small_n=SPECS[0]['small_n'])
    s,_,wa=VFC.div1_a1_m6_exact_ext(q,dr,m=6,F1=5)
    div=E.div2_dividend_m(s,18)
    z,_,wb=A0.tapered_odd_div(q,div,6,K=11,rows=19,F=1)
    assert wa==wb==0
    p=-(z[1]<<19)
    for i in range(2,21):p+=((1-z[i])<<(20-i))
    p^=np.where(k<=7,0,k-7)
    t=p>>6
    sq=TB.ho_folded_square_precise(t,14,15,frac_bits=1)
    cube=np.minimum(binom_cubic_a1_m6_7bit(t,6),60)
    low=(p+((sq+1)>>1))&63
    u=2*p+(((sq+cube+1)&~1)+(t&1))
    # Row bits 0..9 shared by both cuts: constant, 6 v, 3 scale.
    common=1+2*(q-64)+(np.minimum(k,7)<<7)
    a=common+((((p&((1<<20)-1))&~63)+low)<<10)
    b=common+((u&((1<<21)-1))<<10)
    return a,b,a+((b>>10)<<30)
def check(use_u5=False):
    ids=np.unique(np.r_[np.arange(1,256),np.arange(1,N+1,N//256)]).astype(np.int64)
    ids=ids[rank_and_basis(words(ids)[2])[1]]
    a,b,union=words(ids)
    ra,rb,ru=[rank_and_basis(x)[0]for x in (a,b,union)]
    assert len(ids)==ru==49 and ra==30 and rb==31
    doc=json.loads((HERE/('m6_0/u5_bridge.json' if use_u5 else 'm6_0/clean_bridge.json')).read_text())
    sq=json.loads((HERE/'m6_0/compress6.json').read_text())
    assert sq['checked']==1<<20 and sq['products']==77.75
    frontback=doc['arithmetic_two_blocks']+doc['phase']
    deficit=sq['products']+(ru-ra)+(ru-rb)-doc['strict_budget_remaining']
    result=dict(x=ids.tolist(),ranks=[ra,rb,ru],forward_min=ru-ra,reverse_min=ru-rb,
      balance_after_low=doc['strict_budget_remaining']-sq['products'],
      minimum_total_if_separate=sq['products']+2*ru-ra-rb,shortfall_products=deficit,
      score_floor_for_fixed_stages=35*(frontback+sq['products']+2*ru-ra-rb),
      scope='Only the two clean cuts with this low-square circuit, this frontend, backend, basis and phase charge. No cross-cut nonlinear storage, no fusion.')
    print(result,flush=True)
    save('m6_0/u5_bound.json' if use_u5 else 'm6_0/cut_bound.json',result)
if __name__=='__main__':check('--u5' in sys.argv)
