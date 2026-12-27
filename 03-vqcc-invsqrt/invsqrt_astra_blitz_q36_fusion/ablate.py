# SPDX-License-Identifier: Apache-2.0
"""Screen the least significant rotation deletion and the four-lane router."""
import json
from pathlib import Path
import numpy as np
from affine import from_config
from screen import Chart,brief,ROOT
from h1 import correction
from oracle import config
from lanes import check as check_lanes

def run():
    check_lanes()
    tests=[]
    tag='root'
    for tag in ('root','511','411'):
        c=Chart(tag)
        base=config('root' if tag=='root' else 'delta')
        h=correction() if tag=='root' else from_config(base['config'])[1]
        for mode,drop in [(2,1),(1,1),(1,0)]+([(2,0)] if tag=='411' else []):
            c.prepare(h,base['codes'],mode)
            r=c.fit(drop) if not c.wrap else dict(rejected=True)
            row=dict(model=tag,router='ring' if mode==2 else 'four-lane',drop_lsb=drop,
                     overflow=c.wrap,report=brief(r))
            tests.append(row)
            print(row,flush=True)
            (ROOT/'analysis/ablation.json').write_text(json.dumps(tests,indent=2)+'\n')
        del c
if __name__=='__main__':run()
