# SPDX-License-Identifier: Apache-2.0
"""All two-feature quotient witnesses, followed by symplectic reduction and sign test."""
from prefix65 import *
from logic import factors
from collections import Counter
def lin(X,m):
    r=0
    for i,x in enumerate(X):
        if m>>i&1:r^=x
    return r
def space(V,one):
    L=Lin(len(V),True);ker=[];terms=[]
    for d in range(3):
        for t in combinations(range(len(V)),d):
            v=one
            for j in t:v&=V[j]
            s=L.add(v,len(terms))
            if s is not None:ker.append((1<<len(terms))^sum(1<<L.columns[k]for k in range(s.bit_length()) if s>>k&1))
            terms.append(t)
    def opt(t,first=False):
        a=L.answer(t)
        if a is None:return
        m=sum(1<<i for i in a)
        for j in range(1 if first else (1<<len(ker))):
            if j:m^=ker[(j&-j).bit_length()-1]
            form=[t for k,t in enumerate(terms)if m>>k&1]
            yield factors(form)
    return opt
def go():
    data=list(struct.iter_unpack('<QQ',(BASE/'scratch/prefix65.bin').read_bytes()))
    hist=Counter();hit=[]
    for l in (BASE/'scratch/xags65.txt').read_text().splitlines():
        task,p,q,u,v=map(int,l.split())
        mask,Y=data[task];X=[sum((i>>j&1)<<i for i in range(64))&mask for j in range(6)]
        A=lin(X,p)&lin(X,q);B=lin(X+[A],u)&lin(X+[A],v)
        j=3 if not task else 2
        for s in range(4):
            W=X[:j]+X[j+1:]+[A^(X[j] if s&1 else 0),B^(X[j] if s&2 else 0)]
            T=space(W,mask)
            for overwrite in range(2):
                req=Y^(X[j] if overwrite else 0)
                val=next((x for x in T(req)if len(x[1])<=2),None)
                if val is None:continue
                hist[task,overwrite]+=1
                # Measured product combination may be paid with new coordinate, or original later.
                V=W[:-2]+[Y]
                L=space(V,mask)
                for mode in [1,2,3]:
                    last=lin(W[-2:],mode)
                    mlast=next(L(last),None)
                    for first in [i for i in (1,2,3)if i!=mode]:
                        earlier=lin(W[-2:],first)
                        mearly=next(space(V+[last],mask)(earlier,True),None)
                        ok=(mearly is not None and mlast is not None)
                        hit.append(dict(task=task,input=l,s=s,overwrite=overwrite,final=val,last=mode,first=first,early=mearly,late=mlast,immediate=ok))
    good=[s for s in hit if s['immediate']]
    print('hist',hist,'n',len(hit),'good',len(good),'example',str((good or hit)[:1])[:450])
    write('switch65',dict(projected_count=260,total=3047982,cases=hit,immediate=len(good)))
if __name__=='__main__':go()
