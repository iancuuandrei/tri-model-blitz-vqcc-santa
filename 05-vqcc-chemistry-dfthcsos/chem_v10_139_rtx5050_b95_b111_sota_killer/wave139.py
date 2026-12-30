# SPDX-License-Identifier: Apache-2.0
"""Promote only a raw-verified endpoint. Preserve all earlier transition words."""
import ladder135 as ladder
from ladder135 import *
from replay135 import check
def wave(p,source,layout,j,m,L,prefix,order=False):
    name=prefix+'_b%d_m%d_l%d'%(j,m,L)
    plan=dict(layout)
    plan[j]=(m,L)
    target=ROOT/'receipts'/(name+'.fit.json')
    if not target.exists():
        trial(p,name,source,plan,layout,order)
        flush()
    candidates=[ROOT/'exports'/v['file'] for v in json.loads(target.read_text())['events'] if 'file' in v]
    if any(not (ROOT/'receipts'/(x.stem+'.raw.json')).exists() for x in candidates):
        check(candidates)
    results=[json.loads((ROOT/'receipts'/(x.stem+'.raw.json')).read_text()) for x in candidates]
    good=[r for r in results if r['chemistry_pass']]
    if good:
        best=min(good,key=lambda r:r['e2_mHa']+.5*max(0,r['e1_mHa']-19.85))
        log('promotion',name=best['name'],layout=plan,source=source)
        return best['name'],plan
    log('rejected',name=name,source=source)
    return source,layout
def ladder139(p,src,tag,layout=None):
    if layout is None:layout={}
    for j in (14,12,10,8,7,5,4,13,11,9):
        if j in layout:continue
        if Path('halt').exists():break
        if columns(layout)[j*5-5] and columns(layout)[j*5]:continue
        for m,L in ([(16,12),(20,15),(22,15)] if j>=10 and j%2==0 else [(20,15),(22,15)]):
            candidate,b=wave(p,src,layout,j,m,L,tag,not layout)
            if candidate!=src:
                src,layout=candidate,b
                break
        if j not in layout:break
    return src,layout
if __name__=='__main__':
    p=Problem()
    for arg in sys.argv[1:]:
        if arg=='margin':ladder139(p,'margin_fit1','margin')
        elif arg=='three':ladder139(p,'three_fit2','three',{10:(20,0),12:(20,0),14:(18,0)})
        else:
            seed,known=ladder139(p,arg,arg)
            if len(known)<5:
                import trellis139
                trellis139.run(p,seed,'flex_'+arg,{j:m for j,(m,L) in known.items()})
    del p
    guard135.release135('waves')


