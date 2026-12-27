# SPDX-License-Identifier: Apache-2.0
"""Exhaustive schedule preflight on the GL(2,4)-transformed pair leaves."""
from plan import rank,parity
from itertools import product
from functools import cache
from pathlib import Path
from collections import Counter
import json
root=Path(__file__).resolve().parents[1]
def f(a,b):
    v=(a if b&1 else 0)^((a<<1) if b&2 else 0)
    return v^7 if v&4 else v
def apply(a,b,c,d,x,y):
    return f(a,x)^f(b,y),f(c,x)^f(d,y)
def wedge(a,b):
    return sum((parity(a&(1<<i))&parity(b&(1<<j))^parity(b&(1<<i))&parity(a&(1<<j)))<<(i*(i-1)//2+j) for i in range(6) for j in range(i))
def test():
    # Build a dictionary of alternating forms available from each 6-gate norm.
    available=Counter()
    for line in (root/'receipts/norm-planes.txt').read_text().splitlines():
        p=[0]
        for a in map(int,line.split()):p+=[a^v for v in p]
        available.update(p)
    def place(x):return parity(x&5)|(parity(x&6)<<1)
    def rep(y):return [0,6,7,1][y]
    stats=Counter()
    for a,b,c,d in product(range(4),repeat=4):
        det=f(a,d)^f(b,c)
        if not det:continue
        def pull(j):
            return sum((((xx|(yy<<2))>>j)&1)<<i for i in range(6) for xx,yy in [apply(a,b,c,d,place(1<<i),place((1<<i)>>3))])
        A,B,C,D=map(pull,range(4));E=A^B;F=C^D
        def out(x,y):
            l,r=apply(d,b,c,a,x,y)
            return rep(f(l,f(det,det)))^(rep(f(r,f(det,det)))<<3)
        w=out(3,1)
        raw=wedge(A,D)^wedge(B,C)
        good=available[raw]
        group=[(A^F,B^C,out(0,3)),(A^D,B^F,out(2,3)),(E^C,A^D,out(1,2)),(E^D,A^F,out(2,2)),(B^C,E^D,out(1,0))]
        for i,k in zip([1,7,4],[2,5,4]):
            for h in [0,3]:group.append((i<<h,0,k<<h))
        @cache
        def future(s):return rank([z for j,(x,y,_) in enumerate(group) if not s>>j&1 for z in (x,y)])
        @cache
        def past(s):return rank([w]+[z for j,(x,y,z) in enumerate(group) if s>>j&1])
        @cache
        def run(s):
            if s==2047:return []
            for j in range(11):
                t=s|(1<<j)
                if s!=t and past(t)+future(s)<=9:
                    tail=run(t)
                    if tail is not None:return [j]+tail
            return None
        order=run(0)
        stats[good>0,order is not None]+=1
        if good and order is not None:print('possible',a,b,c,d,w,good,order)
    print(stats)
    return {str(k):v for k,v in stats.items()}
if __name__=='__main__':(root/'receipts/local-pair.json').write_text(json.dumps(test(),indent=2)+'\n')