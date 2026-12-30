# SPDX-License-Identifier: Apache-2.0
from parities import *
def simple(b):
    queries={}
    for j,u in enumerate(b):
        if not u:continue
        i=u.bit_length()-1
        for a in b[:j]:
            if a and a.bit_length()==i:break
        else:queries[i]=u
    return queries
def slices(p,z):
    a=tuple(zip(*p));x,y=a[(z+1)%3],a[(z+2)%3]
    for m in span(row(a[z]))[1:]:
        rr=[reduce(xor,(v for j,v in enumerate(y) if m&(u>>i&1)<<j),0)for i,u in []]
        rr=[reduce(xor,(v for j,v in enumerate(y) if m&u&(1<<j)),0) for u in row(x)]
        if el(rr)[0]!=1:continue
        c=next(v for v in rr if v)
        b=reduce(xor,(u for j,u in enumerate(x) if (m>>j&1) and y[j]&(c&-c)),0)
        yield ((z+1)%3,b),((z+2)%3,c)
def drop(p,i,v):
    ans=[]
    for a in p:
        u=list(a)
        if u[i]&(v&-v):u[i]^=v
        if u[i]:ans.append(tuple(u))
    return ans
def pruned(p,r):
    for i in range(3):
        q=profile(p,i)
        if sum(q)>(r*len(q)//2) or not parity(q,r+1):return True
        if len(q)==16 and min(q[1:])==4 and r<9:return True
    return False
def subst(p,r):
    for z in range(3):
        for dirs in slices(p,z):
            for i,v in dirs:
                if pruned(drop(p,i,v),r-1):return True
    return False
if __name__=='__main__':
    c=collections.Counter();details=set()
    for name in ('sameB_38100','sameB_38601'):
        for typ,x,t in windows(name):
            p=peel(t);dims=tuple(sorted(el(q)[0]for q in zip(*p)))
            if pruned(p,len(p)-1):continue
            if subst(p,len(p)-1):continue
            c[len(p),dims]+=1
            if dims not in details:
                details.add(dims)
                print(dims,len(p),[parity(profile(p,z),len(p))[:2]for z in range(3)])
    print(c,sum(c.values()))
