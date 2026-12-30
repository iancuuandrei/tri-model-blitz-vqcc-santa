# SPDX-License-Identifier: Apache-2.0
"""Discard low residues by rounding the first omitted divisor digit."""
import json
from screen import Chart,BASE,brief
from affine import from_config
from refit import filler
from model import front,fold
import numpy as np
from core import Tape
from nrc import emit_nrc
import divider
def run():
    doc=[]
    config=json.loads((BASE/'analysis/solution.json').read_text())['config']
    ht=from_config(config)[1]
    for code,mid in [(2,0),(2,1),(1,1)]:
        rule={1:'ref',2:'round'}[code]
        c=Tape(36)
        F,R,v=emit_nrc(c)
        divider.emit(c,R,v,rule,mid)
        cost=sum(a+b for _,_,_,a,b in c.summary()[1:])
        grid=Chart((code,mid))
        grid.prepare(ht)
        k,q,d,p=front(np.arange(1,256),rule,mid)
        p=fold(p,q,k)
        uniq=len(np.unique((p<<7)+q))
        record={'rule':rule,'mid':mid,'distinct_high_scale_codes':uniq,'divider_isolated':cost,'wraps':grid.wrap}
        if grid.wrap==0:
            res=filler(grid,ht,6)
            record.update(brief(res))
        doc.append(record)
        print(record,flush=True)
        del grid
    (BASE/'analysis/alternatives.json').write_text(json.dumps(doc,indent=2))
if __name__=='__main__':run()
