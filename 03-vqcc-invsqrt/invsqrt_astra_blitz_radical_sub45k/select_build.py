# SPDX-License-Identifier: Apache-2.0
"""Select by expected cost and export a branch-proof witness and routing control."""
from pathlib import Path
import json
from decimal import Decimal,getcontext
from build import reflect
getcontext().prec=100
def values(path):
    fit=json.loads(Path(path).read_text())
    assert fit['margin']>0 and fit['failed']==0
    return fit
def price(c,fit):
    d=c.stats()
    d['expected_score']=d['Q']*(d['toffoli']+fit['charge'])
    d['margin']=fit['margin']
    d['rotation_charge']=fit['charge']
    return d
def angles(aa):
    def fmt(a):
        s=format(Decimal(a)/Decimal(1<<63),'f')
        return s if '.' in s else s+'.0'
    return ''.join(f'{i} '+fmt(a)+'\n' for i,a in enumerate(aa))
def main():
    variants={}
    for name,h in [('dither25',25),('dither26',26),('dither24',24)]:
        if not Path(name+'_fit.json').exists():continue
        if json.loads(Path(name+'_fit.json').read_text())['margin']<=0:continue
        fit=values(name+'_fit.json')
        for q in range(50,56):
            kw=dict(h=h,g=29-h,Q=q,fold=True,smart=True)
            try:c=reflect(**kw)
            except AssertionError as e:
                if not str(e).startswith("('"):raise
                continue
            d=price(c,fit)
            variants[f'{name}_{q}']=dict(kw=kw,fit=name,**d)
    Path('price.json').write_text(json.dumps(variants,indent=2))
    winner=min(variants,key=lambda key:variants[key]['expected_score'])
    best=variants[winner]
    print(winner,best,flush=True)
    fit=values(best['fit']+'_fit.json')
    c=reflect(**best['kw'])
    c.dump('invsqrt.kmx',fit['angles'])
    (Path('invsqrt.tsv')).write_text(angles(fit['angles']))
    ref=reflect(**best['kw'],reference=True)
    ref.dump('route_control.kmx',fit['angles'])
    Path('selected.json').write_text(json.dumps(dict(**best,control=price(ref,fit)),indent=2))
if __name__=='__main__':main()
