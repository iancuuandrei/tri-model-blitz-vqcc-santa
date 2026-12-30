# SPDX-License-Identifier: Apache-2.0
from project import *
def shapeproj(p):
    for z in range(3):
        q=profile(p,z); u=len(q)//2
        cans=parity(q,len(p))
        if not cans: continue
        p0,sl,lo,hi=min(cans,key=lambda t:t[3]-t[2])
        low=[w+((w^(p0&i).bit_count())&1)for i,w in enumerate(q)]
        spec=W(low)[1:]; marg=collections.Counter()
        for v in spec:
            a=max(0,(-v-sl+u-1)//u);b=(-v+sl)//u
            if b:marg[a,b]+=1
        print('  ',z,len(q),len(cans),p0,'slack',sl,'range',lo,hi,'n',sorted(marg.items()), 'r',sorted(collections.Counter(q).items()))
if __name__=='__main__':
    details=set()
    for name in ('sameB_38100','sameB_38601'):
        for typ,x,t in windows(name):
            p=peel(t);dims=tuple(sorted(el(q)[0]for q in zip(*p)))
            if pruned(p,len(p)-1)or subst(p,len(p)-1):continue
            if (dims,len(p)) not in details:
                details.add((dims,len(p)));print(dims,len(p),typ,x['i']);shapeproj(p)
