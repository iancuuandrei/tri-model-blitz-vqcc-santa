# SPDX-License-Identifier: Apache-2.0
"""Retarget the p=2 terminal product already present in lane 3."""
from common import *
sys.path.insert(0,str(BASE/'work/key12'))
from oracle import words
from folded import correction
from exception import offset
from router import observable
from idle import adjusted
from numeric import reference,M
from angles import fit
from time_span import Lin,pack
def rows():
    x=np.arange(1,256,dtype=I)
    k,q,p,u,y,r=words(x,'root');q[3]=128;p[3]=261119
    h=correction();u=2*p+h[(p>>7)+2048];y,r=adjusted(q,u,k)
    octant=offset(x);octant[3]=0
    return x,k,q,p,u,y,r,octant
def slack(x,w,o):
    h=fit()['delta'];V,E=reference(x)
    w=w.astype(U)
    rr=(w<<28)+(o.astype(U)<<61)-V
    for j,m in enumerate(h):rr+=(((w>>j)&1).astype(I)*m).astype(U)
    return E-np.abs(rr.view(I)),rr.view(I)
def solve(X,y,c):
    a=Lin(int(c.sum()),True)
    for j,b in enumerate(X):a.add(pack(b[c]),j)
    return a.answer(pack(y[c]))
def init():
    x,k,q,p,u,y,r,o=rows()
    w=observable(y,k);b0,e0=slack(x,w,o)
    g=fit()['margin'];report={}
    print('k9 x y[4] errors[U] allowance',flush=True)
    for i in range(3,15):print(i+1,int(y[i]&15),round(e0[i]/2**37,2),round((abs(e0[i])+b0[i])/2**37,2))
    for j in (7,11,15,19,23,27,31,10,9,8):
        ht=(k>=(5+(j%4)));b1,_=slack(x,w^(ht.astype(I)<<j),o)
        # f0=a, f1=b, f2=l, f3=h. At the lane for r=3 use the
        # low two bits of v and the frame with the first permutation.
        xs=[x*0+1,k&1,(k>>1)&1,(k>>2)&1]+[y>>a&1 for a in range(25)]+[q>>a&1 for a in range(3)]+[r>>a&1 for a in range(2)]
        if j%4==3:
            a,b=k&1,(k>>1)&1
            for i in range(0,24,4):
                t,m,u0,v=xs[4+i:8+i];u0=u0^t;v=v^m
                t=t^((b^1)&u0);m=m^((b^1^a)&v)
                xs[4+i:8+i]=[t^(a&(t^m)),m^(a&(t^m)),u0,v]
        sol=solve(xs,b0<g,ht&(np.minimum(b0,b1)<g))
        print(j,'bothbad',int(np.sum(ht&(np.maximum(b0,b1)<g))),'zero',int(np.sum(ht&(b1<g))),'free',int(np.sum(ht&(np.minimum(b0,b1)>=g))),'L',sol,'a risk',x[ht&(b1<g)&(k==9)].tolist())
        report[j]={'ht':int(ht.sum()),'solve':sol,'both_bad':x[ht&(np.maximum(b0,b1)<g)].tolist(),'forced':x[ht&(np.minimum(b0,b1)<g)].tolist()}
    write('aliasterm',dict(rows=len(x),trials=report))
if __name__=='__main__':init()
