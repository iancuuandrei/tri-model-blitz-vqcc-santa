# SPDX-License-Identifier: Apache-2.0
from lifts36 import *
def vector_rank(cols):
    d={}
    for v in cols:
        while v:
            k=v.bit_length()-1
            if k not in d:d[k]=v;break
            v^=d[k]
    return len(d)
@lru_cache(None)
def diffrows(a,v):
    out=[]
    base=cross(a,v,0,0)
    for x in bases_of(a):out.append(base^cross(a,v,x,0))
    return out
def go_test():
    h=Counter();s=Counter()
    for a,k,m,l,z in configs(39):
        if k!=6:continue
        for v in top_solutions(a):
            q,cols=cross_solutions(a,v)
            if not q:continue
            u=[x for j in range(len(a))for x in diffrows(a[j],v[j])]
            delta=len(u)-vector_rank(u)
            h[k,l,m,z,delta]+=1
            s[k,l,m,z,delta]+=1<<(delta+len(q[1]))
    for key in sorted(h):print('PROBE',key,h[key],s[key])
    print('SUM',sum(h.values()),sum(s.values()))
if __name__=='__main__':go_test()
