# SPDX-License-Identifier: Apache-2.0
import itertools,json
from curve import *
from model import *
def check():
    x=np.arange(1,256,dtype=np.int32)
    k,q,r,b,p,*rest=front(x,5)
    coeff=json.loads((ROOT.parent/'work/angles33.json').read_text())
    tar,tol=target(x)
    for cls in range(7,11):
        m=k==cls
        ok=[]
        for mask in range(16):
            P=p^mask
            u=2*P+correction()[(P>>7)+2048]
            y,v=main(q,u)
            w=y.astype(np.int64)<<k
            phase=((w.astype(np.uint64)>>33)<<61)+np.uint64(1<<61)
            for j,ang in enumerate(coeff['angles']):
                phase+=((~w>>j)&1).astype(np.uint64)*np.uint64(ang%(1<<64))
            gap=tol-np.abs((phase-tar).view(np.int64))
            if min(gap[m])>=48661761 and max(y[m])<1<<26 and max(u[m])<524288:ok.append(mask)
            if mask<4:
                print(cls,mask,int(min(gap[m])),int(max(u[m])),int(max(y[m])),flush=True)
        print(cls,ok,flush=True)
if __name__=='__main__':check()

