# SPDX-License-Identifier: Apache-2.0
"""Check all choices of retained three-dimensional binary input projection after one half scale."""
from itertools import combinations
from collections import Counter
import json
def mul(x,y):
 s=0
 while y:
    if y&1:s^=x
    x<<=1;y>>=1
    if x&8:x^=11
 return s
def inv(x):
 return mul(mul(x,x),mul(mul(x,x),mul(x,x)))
def pack(b):
 q=[]
 for x in range(64):
    a=x&7;d=x>>3
    h=inv(mul(a,a)^mul(a,d)^mul(5,mul(d,d)))
    q.append([x,h,mul(a,h),mul(d,h)])
 return [sum((int(v[b]>>j)&1)<<i for i,v in enumerate(q)) for j in range(6 if b==0 else 3)]
def lin(v,k):
 w=0
 for i,a in enumerate(v):
    if k>>i&1:w^=a
 return w
def rref(x):
 b={}
 for v in x:
    for j in sorted(b,reverse=True):
        if v>>j&1:v^=b[j]
    if v:
        t=v.bit_length()-1
        for j,z in list(b.items()):
            if z>>t&1:b[j]^=v
        b[t]=v
 return tuple(b[j] for j in sorted(b))
def rowrep(tgt,c):
 b={};null=[]
 for j,w in enumerate(c):
    m=1<<j
    while w:
        i=w.bit_length()-1
        if i not in b:
            b[i]=(w,m);break
        x,y=b[i];w^=x;m^=y
    if not w:null.append(m)
 z=0
 while tgt:
    i=tgt.bit_length()-1
    if not i in b:return None
    x,y=b[i];tgt^=x;z^=y
 return z,null
def hessian(m,n):
 row=[0]*n
 for k,(i,j) in enumerate(combinations(range(n),2)):
    if (m>>(k+n))&1:row[i]^=1<<j;row[j]^=1<<i
 return len(rref(row))//2
if __name__=='__main__':
 x,h,c,d=[pack(i) for i in range(4)]
 cnt=Counter()
 for l in set(rref(t) for t in combinations(range(1,64),3)):
    if len(l)!=3:continue
    cnt['all']+=1
    w=[lin(x,i) for i in l]+h+c
    if len({sum(((a>>j)&1)<<i for i,a in enumerate(w)) for j in range(64)})<64:continue
    cnt['injective']+=1
    p=w+[a&b for a,b in combinations(w,2)]
    o=[rowrep(e,p) for e in d]
    if None in o:continue
    cnt['quadratic']+=1
    sol=[t[0] for t in o]
    null=o[0][1]
    ranks=[min(hessian(lin(sol,t)^lin(null,u),9) for u in range(1<<len(null))) for t in range(1,8)]
    if sum(ranks)>20:
        cnt['excluded_by_polar_rank']+=1
        continue
    cnt['possible']+=1
    print(l,sol,null,ranks)
 print(json.dumps(cnt))
