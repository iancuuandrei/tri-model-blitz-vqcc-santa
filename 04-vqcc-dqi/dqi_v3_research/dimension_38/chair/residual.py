# SPDX-License-Identifier: Apache-2.0
from unknowns import *
def shape(t):
    m=[]
    for z in range(3):
        q=tuple(zip(*t))[z]; a=row(q)
        d=len(a);iso=(el(q)[1]).bit_count();n=len(set(q));f=el(q)[2]
        weights=collections.Counter(w.bit_count()for w in span(a))
        m.append((d,n,iso,min(x.bit_count()for x in span(f)if x) if f else 99,tuple(sorted(weights.items()))))
    return sorted(m)
if __name__=='__main__':
    ct=collections.Counter();freq=collections.Counter()
    for name in ('sameB_38100','sameB_38601'):
        for typ,x,t in windows(name):
            p=peel(t); m=shape(p); dim=tuple(z[0]for z in m)
            stat=stats(p)
            a=tuple(z[:4] for z in m)
            k=(typ,len(p),a,stat)
            if not ct[k]and dim in ((7,7,7),(4,5,5),(7,7,8),(3,6,8),(6,6,6),(4,4,4),(8,8,9)):
                if not freq[dim]:
                    print(name,typ,x['i'],'ab',x['ab'],'before',x['before'],'core',len(p),a,stat,flush=True)
                    print('columns',[[hex(v)for v in row(z)]for z in zip(*p)])
                freq[dim]+=1
            ct[k]+=1
    print('distinct',len(ct),freq)
