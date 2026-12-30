# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import numpy as np
from itertools import combinations_with_replacement
from collections import Counter
import json,sys
def mul(x,y,d):
    v=0
    while y:
        if y&1:v^=x
        x<<=1;y>>=1
        if x>>d:x^={2:7,3:11,4:19}[d]
    return v
def inv(x,d):
    if not x:return 0
    return next(y for y in range(1,1<<d)if mul(x,y,d)==1)
def rank(vs):
    p={}
    for v in vs:
        v=int(v)
        while v:
            if v.bit_length()not in p:p[v.bit_length()]=v;break
            v^=p[v.bit_length()]
    return len(p)
def profile(d,r,copies=2):
    n=2**d;H=n//2
    P=np.array([[((x&i).bit_count()&1)for i in range(n)]for x in range(n)],dtype=np.int16)
    W=1-2*P
    req=np.array([0]+[d*copies]*(n-1),dtype=np.int16)
    st=Counter();examples=[];hist=Counter()
    for par in (0,1):
        m=1 if par==0 else n-1
        w=req+((req^P[par])&1)
        left=(H*r-int(w.sum()))
        if left<0 or left%2:continue
        from itertools import islice
        it=combinations_with_replacement(range(1,n),left//2)
        while True:
            batch=list(islice(it,8000))
            if not batch:break
            st['total']+=len(batch)*m
            a=np.repeat(w[None,:],len(batch),axis=0)
            for i in range(left//2):a[np.arange(len(batch)),[b[i] for b in batch]]+=2
            f=a@W
            ok=((f[:,1:]<=0)&(f[:,1:]%H==0)).all(axis=1)
            for v,wv in zip((-f[ok]//H),a[ok]):
                st['Walsh']+=m
                tight=[x for x in range(1,n)if wv[x]==d*copies]
                # For each scalar atom, a trace equation on the field inner product.
                allowed=[];bad=False
                for u in range(1,n):
                    if v[u]==0:continue
                    rows=[inv(x,d) for x in tight if P[u,x]]
                    if rank(rows)!=rank([x|n for x in rows]):bad=True;break
                    allowed.append((int(v[u]),len(rows),rank(rows)))
                if bad:continue
                st['tight']+=m;hist[par,len(tight),tuple(sorted(map(int,v[1:])))]+=m
                if len(examples)<3:examples.append([list(map(int,v[1:])),list(map(int,wv[1:])),allowed])
    doc=dict(d=d,r=r,copies=copies,counts=st,histogram=hist.most_common(),examples=examples)
    print(d,r,st,'patterns',len(hist),hist.most_common(3),examples[:1],flush=True)
    return doc
if __name__=='__main__':
    data=[profile(d,r)for d,r in [(3,11),(4,15),(4,16),(4,17)]]
    Path('../results/paired40.json').write_text(json.dumps(data,indent=2)+'\n')
