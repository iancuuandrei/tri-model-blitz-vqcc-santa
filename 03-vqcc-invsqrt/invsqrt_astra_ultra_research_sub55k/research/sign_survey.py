# SPDX-License-Identifier: Apache-2.0
from words import *
import core
def inventory():
    print('games')
    for l in range(3,10):
        print(l,*[str(core.NW.plan(l,c)[0]) for c in range(2,7)])
    w=get()
    y=w['Y'].astype(I);v=w['q'].astype(I)&127
    a=w['U'].astype(I);p=w['P'].astype(I)
    print('ranks and overlaps')
    for b in [1,2,3,4]:
        code=((a&0xfffff)>>b)|(v<<(20-b))
        order=np.argsort(code,kind='quicksort')
        t=code[order];o=a[order]
        idx=np.flatnonzero((t[:-1]==t[1:])&(o[:-1]!=o[1:]))
        print(b,len(idx),len(np.unique(t[idx])),len(np.unique(t)),[(int(order[i]+1),int(order[i+1]+1),int(o[i]),int(o[i+1])) for i in idx[:5]])
        del code,t,o,order
    old=p>>7;r=(a>>8)-old
    print('lift',r.min(),r.max(),np.array_equal((r^a)&1,(a>>8)&1))
    print('v bits needed for sign',np.bincount((y>>19)&7))
    print('tail carry',set(w['end']))
    for s in range(17,22):
        for j in [1,2,3,4,5]:
            key=v|(128*((y>>(s-j))&((1<<j)-1)))
            lo=np.ones(128<<j,I);hi=lo*0
            np.minimum.at(lo,key,(y>>s)&1);np.maximum.at(hi,key,(y>>s)&1)
            print(s,j,int((hi>=lo).sum()),int((hi>lo).sum()))
            if not (hi>lo).any():break
    print(peak())
if __name__=='__main__':inventory()
