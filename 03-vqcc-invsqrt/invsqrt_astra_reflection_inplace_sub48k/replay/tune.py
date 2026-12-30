# SPDX-License-Identifier: Apache-2.0
from fuse import *
def tune():
    best=None
    variants=[]
    for h,g,mode in [(26,1,18),(25,2,18),(26,1,25)]:
        path=Path(f'n9_6_{h}_{g}_25_{mode}_-1_0_0_0_33.json')
        fit=json.loads(path.read_text())
        spec=fit['spec']
        for Q in (46,47,48):
            for undo in (2,3,4):
                for end in (max(1,48-Q),3):
                    c=make(Q,spec,3,undo,end)
                    tag=price(c,fit)
                    tag.update(**c.layout,spec=spec)
                    variants.append(tag)
                    print(Q,undo,end,h,mode,tag['toffoli'],round(tag['expected_score'],3),flush=True)
                    if best==None or tag['expected_score']<best[0]:best=tag['expected_score'],c,fit
    Path('final_prices.json').write_text(json.dumps(variants,indent=2))
    _,c,fit=best
    export(c,fit)
if __name__=='__main__':tune()
