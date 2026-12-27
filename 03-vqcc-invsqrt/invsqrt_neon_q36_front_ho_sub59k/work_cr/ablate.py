# SPDX-License-Identifier: Apache-2.0
from explore import *
from itertools import permutations
def run():
    t=init()
    for b in (-3,-2,-4,-1,-5,0,-6):
        h=spec(8,13,4,b,0)
        for c in permutations([1,2,3]):
            setword(t,h=h,codes=(0,)+c)
            if t.wrap:
                print(b,c,'wrap',t.wrap,flush=True)
                continue
            for drop in (0,1):
                f,ix=t.lp(drop,seed=np.array(WITNESS)-1,stop=False)
                print(b,c,drop,'free',json.dumps(brief(f)),flush=True)
                if not f['rejected']:
                    g,_=t.lp(drop,mask=0,seed=ix)
                    print(b,c,drop,'matched',json.dumps(brief(g)),flush=True)
    for mode in [1,2]:
        setword(t,mode=mode)
        for drop in (0,1):
            f,ix=t.lp(drop,seed=np.array(WITNESS)-1,stop=False)
            print('Routing',mode,drop,brief(f),flush=True)
            g,_=t.lp(drop,mask=0,seed=ix,stop=False)
            print('Fixed',mode,drop,brief(g),flush=True)
if __name__=='__main__':run()
