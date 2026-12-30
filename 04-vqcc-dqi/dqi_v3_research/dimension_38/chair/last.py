# SPDX-License-Identifier: Apache-2.0
from project import *
for name in ('sameB_38100','sameB_38601'):
    ids={int(x['i'])for x in csv.DictReader((res/('extra_'+name+'.tsv')).open(),delimiter=' ') if int(x['result'])==-1}
    for typ,x,t in windows(name):
        if int(x['i'])not in ids:continue
        p=peel(t);dims=tuple(el(q)[0]for q in zip(*p))
        print(typ,x['i'],x['before'],len(p),dims)
        z=dims.index(min(dims))
        q=profile(p,z); r=len(p)-1; half=len(q)//2
        if typ=='wr12':
            print(q,parity(q,len(p)))
        else:
            for z in range(3):
                q=profile(p,z)
                for v,s,ml,mh in parity(q,len(p)):
                    low=[w+((w^(v&i).bit_count())&1)for i,w in enumerate(q)]
                    ww=W(low);allowed=[(u,w,(s-w)//half)for u,w in enumerate(ww)if u and s-w>=half]
                    print(z,v,s,ml,mh,collections.Counter(ww[1:]), [u for u,w,h in allowed])
