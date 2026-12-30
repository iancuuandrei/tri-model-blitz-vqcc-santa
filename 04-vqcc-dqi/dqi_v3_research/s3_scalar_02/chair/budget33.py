# SPDX-License-Identifier: Apache-2.0
"""Explicit transfer grammar. No claim for representations outside it."""
from pathlib import Path
from functools import cache
from fractions import Fraction
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def price(with_spill=True,with_selector=True):
    @cache
    def best(n):
        if n<2:return 0,()
        h=(n-2)//2
        if not h:return 0,()
        save=42*h-int(with_selector)*(26*h+22)-42*int(with_spill)
        other,groups=best(n-2)
        return max(best(n-1),(other+save,groups+((n-1,n),)))
    return best(16)
def budget():
    data=read(ROOT/'receipts/delay.json')['VERIFIED']
    v={k:data['forward'][k]+data['backward'][k] for k in data['forward']}
    a=2*sum(min(126*m,95*m+120) for m in range(1,17))
    d=2*sum(126*m for m in range(1,17))
    hi=4*42*16
    tri=v['triangle']
    opt,groups=price()
    assert a+d-2*opt==v['row_products']+v['joint']+v['den_products']
    assert v['scale']-hi==4*4*17*42
    table={}
    original=read(ROOT.parent/'s3_scalar_01/RESULTS.json')
    cert=original['CERTIFIED']
    base=Fraction(99921998959,307200)
    score=Fraction(str(cert['official_score']))/10**9
    old=Fraction(str(original['VERIFIED']['original_S3_mean_T']))
    cap={target:old+base*(target/score-1) for target in [280,285,290,300]}
    for tag,spill,select in [('fixed',True,True),('free_alignment',False,True),('free_alignment_and_selection',False,False)]:
        save,chosen=price(spill,select)
        rest=a+d-2*save+hi+tri
        table[tag]=dict(hypothetical_remaining_T=rest,paired_credit_per_transposed_sweep=save,
           paired_ranges=chosen,gap_to_300_T=float(rest-cap[300]),gap_to_290_T=float(rest-cap[290]),
           score_if_all_other_S3_free_B=float(score*(base-old+rest)/base))
    assert table['fixed']['hypothetical_remaining_T']==82432
    assert table['fixed']['hypothetical_remaining_T']+v['inlet']==87580
    assert table['free_alignment_and_selection']['hypothetical_remaining_T']>cap[290]
    doc=dict(VERIFIED=dict(recount=data['total_T'],three_row_updates=a,transposed_before_grouping=d,
        retained_high_products_T=hi,triangle_T=tri,stages=v,paired_savings_T=2*opt,pairs=groups),
        PROJECTED=dict(build=False,net_saving=None,new_score=None,official_run=False,upload=False,
            targets_T={str(k):float(x) for k,x in cap.items()},models=table,
            scope='Zero tariffs outside the retained kernels. The fixed case keeps all costs inside each selected transfer. The last case removes the selector and extra high product fee for adjacent grouping. No bound on a different representation.'))
    return doc
if __name__=='__main__':
    dest=ROOT/'receipts/budget.json';doc=budget()
    b=json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)
    if '--replay' in sys.argv:assert read(dest)==json.loads(b)
    else:dest.write_text(b+'\n',encoding='utf-8')
    print('VERIFIED',doc['VERIFIED'])
    print('PROJECTED',doc['PROJECTED']['models'])
