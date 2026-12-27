# SPDX-License-Identifier: Apache-2.0
from test_lp import *
t=Chart('root')
for h in [4,5]:
    T,z,p,w,l,f,cb=pieces(h)
    for o in [-1,0,-2,1,-3]:
        H=(w-339+((5+2*(cb+o))>>2))*2+(T&1)
        for sel in ['early','post']:
            if not prep(t,H,sel): continue
            sol=t.fit()
            print(h,o,sel,brief(sol),flush=True)
            if sol.get('margin',-1)>0:
                (ROOT/'tmp'/f'fit12_{h}_{o}_{sel}.json').write_text(json.dumps(sol,indent=2))

