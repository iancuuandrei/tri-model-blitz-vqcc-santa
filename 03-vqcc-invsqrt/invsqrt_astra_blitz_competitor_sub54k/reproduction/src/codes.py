# SPDX-License-Identifier: Apache-2.0
from model import *
from curve import correction
from itertools import permutations
import json
def screen():
    x=np.arange(1,256,dtype=np.int32)
    k,q,r,b,p,*rest=front(x,5)
    coeff=json.loads((ROOT.parent/'work/angles33.json').read_text())
    tar,tol=target(x)
    for code in permutations(range(4)):
        P=p^np.array(code)[k-7]
        u=2*P+correction()[(P>>7)+2048]
        y,v=main(q,u)
        w=y.astype(np.int64)<<k
        phase=((w.astype(np.uint64)>>33)<<61)+np.uint64(1<<61)
        for j,ang in enumerate(coeff['angles']):
            phase+=((~w>>j)&1).astype(np.uint64)*np.uint64(ang%(1<<64))
        gap=tol-np.abs((phase-tar).view(np.int64))
        print(code,'min gap',gap.min(),(gap<48661761).sum(),'over',y.max(),flush=True)
if __name__=='__main__':screen()

