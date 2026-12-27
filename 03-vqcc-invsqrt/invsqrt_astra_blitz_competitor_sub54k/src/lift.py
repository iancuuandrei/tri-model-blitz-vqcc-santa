# SPDX-License-Identifier: Apache-2.0
from curve import *
from net import *
@lru_cache(None)
def lift_inputs():
    C=correction()
    cases=[]
    for i,c in enumerate(C):
        t=i-2048;c=int(c)
        for k in range(c>>8,((c+254)>>8)+1):
            if t+k>=2048:continue
            for b in range(max(c-256*k,0)>>7,(min(c+254-256*k,255)>>7)+1):
                for v in (t,t+k):
                    h=(v^(v>>12))>>5
                    cases.append((h,b,k))
    return np.unique(cases,axis=0).T

def table(lo):
    h,b,k=lift_inputs()
    inputs=bits(k,lo)+([b] if lo==1 else [])+bits(h>>(0 if lo==1 else 2),6 if lo==1 else 4)
    return inputs,k

def study():
    from prefix import anf
    for low in (2,1):
        inputs,k=table(low)
        for j in range(low,4):
            t=anf(inputs,k>>j&1,dmax=8)
            print('series',low,j,len(t),max(map(len,t)),flush=True)
            if low==2:
                p=spec(inputs,k>>j&1)
                print(p,cost(p),flush=True)
        if low==1:
            h,b,k=lift_inputs()
            for a in range(2):
                for p in range(2):
                    print(a,p,' '.join('?' if len(y:=k[(b==a)&(k%2==p)&(h==i)])==0 else str(y[0]//2) for i in range(64)),flush=True)
if __name__=='__main__':study()

