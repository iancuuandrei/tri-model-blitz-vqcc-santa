# SPDX-License-Identifier: Apache-2.0
"""A regular-case tariff study combining max_panel with the measured R33 cuts.
This does not emit a circuit. No phase or occupancy claim for a panel.
"""
from pathlib import Path
import sys,json,hashlib
from functools import cache
from fractions import Fraction
from itertools import product
from budget33 import ROOT,read
path=ROOT/'max_panel/receipt.json'
assert hashlib.sha256(path.read_bytes()).hexdigest()=='af41fcfc1f1c30be749b465ea4bfe34c6093cc489a1393e85d4291f823cec9aa'
source=read(path);evidence=source['VERIFIED']['binary_control_rank']['windows']
def charge(n,k,mode):
    if k<3 or mode=='free_controls':return 0
    d=evidence[f'{n}/{k}']
    bit=max(0,d['total_bits']-24);den=max(0,d['den_bits']-24)
    return dict(two_primal_bit_rank=2*bit,two_primal_word_rank=84*((bit+11)//12),
         four_den_two_rhs_word_rank=84*((bit+11)//12+(den+11)//12))[mode]
def strips(n,k):
    for i in range(1,k+1):
        m=n-i;h=k-i
        for direction,b in enumerate((2*h,k-1)):
            ell=min(m,b)
            yield m,h,ell,direction
def price(n,k,features):
    # features: 0 baseline, 1 use only the proved full high products,
    # 2 share also the high prefix in the non-transposed visits.
    m=n-k
    if k==1:
        return 4*126*m-2*(max(0,31*m-120) if features else 0)
    # Per source: for k=2, two denominator sweeps plus paired rows.
    low=2*m+7*(m//2)+4*(m%2) if k==2 else 7*m
    t=4*42*low
    for M,h,L,direction in strips(n,k):
        # Among the two visits for this strip, one has a transposed RHS.
        den=L+int(L>0 and M>1)
        if features and L==M and M>1:den-=1
        direct=42*(den+2*h)
        joint=direct
        if features==2 and h>=4:
            assert h<=L and h<M
            gap=L-h
            # First h terms see a zero at g[h]. The retained lower group
            # contributes q1*g[h] to the boundary even when L=h.
            products=gap+1 if L==M else (1 if gap==0 else gap+2)
            joint=min(joint,95*h+120+42*products)
        t+=direct+joint
    return t
def best(mode,features):
    @cache
    def opt(n):
        if n==1:return 0,(1,)
        return min((price(n,k,features)+charge(n,k,mode)+opt(n-k)[0],(k,)+opt(n-k)[1])
                   for k in range(1,n))
    return opt(17)
def proof():
    # Entire bilinear maps, tested once for every independent q,g selector.
    # Enumerate high-to-low basis vectors with no data-dependent arithmetic.
    count=0;shapes=set()
    for n in range(3,18):
        for k in range(2,n):
            for m,h,l,d in strips(n,k):
                if not h:continue
                assert h<=l<=m
                shapes.add((m,h,l))
    for m,h,l in sorted(shapes):
        for q,j in product(range(2),range(m)):
            original=[int(j==i+q) for i in range(l)]
            front=[int(j==i+q and j<h) for i in range(h)]
            front[-1]^=int(q==1 and j==h)
            reconstructed=front+[int(j==i+q and j>=h) for i in range(h,l)]
            assert reconstructed==original
            count+=1
    return len(shapes),count
def main():
    raw=read(ROOT/'receipts/delay.json')['VERIFIED']
    edge=read(ROOT/'receipts/edge.json')['VERIFIED']
    old=read(ROOT.parent/'s3_scalar_01/RESULTS.json')
    for key,v in source['VERIFIED']['groups'].items():
        assert v['digests']==old['VERIFIED']['cohorts'][key]['digests']
    compact=sum(sum(edge[direction][k] for k in ('primal','dual','scale')) for direction in ('forward','backward'))
    ordinary=sum(sum(raw[direction][k] for k in ('inlet','triangle','scale')) for direction in ('forward','backward'))
    assert ordinary==35592 and compact==34764 and ordinary-compact==edge['relative_to_delay_T']
    caps=read(ROOT/'receipts/budget.json')['PROJECTED']['targets_T']
    model={}
    for mode,c in source['PROJECTED']['models'].items():
        original,partition=best(mode,0)
        assert original+ordinary==c['cost_T']
        v1,p1=best(mode,1);v2,p2=best(mode,2)
        assert v2<=v1<=original
        low=v2+compact
        # The price of two independent output rows at each of the 17
        # known regular clocks in BOTH directions, excluding all controls.
        center=2*2*17*42
        score=old['CERTIFIED']['official_score']/10**9
        def b(total):return score*(1+(total-old['VERIFIED']['original_S3_mean_T'])/old['CERTIFIED']['charged_T'])
        model[mode]=dict(prior=original+ordinary,base_partition=partition,
          full_only=v1+compact,full_partition=p1,with_prefix=low,prefix_partition=p2,
          edge_saving=ordinary-compact,transfer_saving=original-v2,
          headroom_to_300_exclusive=caps['300']-low,if_free_excluded_B=b(low),simple_center_T=center,
          total_with_simple_center=low+center,if_only_center_added_B=b(low+center),
          excess_with_center_T=low+center-caps['300'],with_same_four_R32_categories_T=low+49796)
        assert low+center>caps['300']
    n,p=proof()
    item=dict(VERIFIED=dict(previous_tariffs_recomputed=len(model),prefix_shapes=n,checked_coeff_pairs=p,
        audited_border_T=compact,old_border_T=ordinary,source_profiles=3),
        PROJECTED=dict(build=False,net_saving=None,new_score=None,official_run=False,upload=False,
            models=model,scope='Price model on regular panels only. Overlap of the forward short rows is granted. Selection, storage, phase correction and most or all of the center remain unpriced. Not a lower bound beyond these schedules.'))
    dest=ROOT/'receipts/combined.json'
    b=json.dumps(item,ensure_ascii=False,indent=2,allow_nan=False)
    if '--replay' in sys.argv:assert read(dest)==json.loads(b)
    else:dest.write_text(b+'\n',encoding='utf-8')
    print('VERIFIED',item['VERIFIED'])
    for k,row in model.items():print('PROJECTED',k,row['prior'],row['full_only'],row['with_prefix'],row['total_with_simple_center'])
if __name__=='__main__':main()
