# SPDX-License-Identifier: Apache-2.0
"""Partial truth sets lifted to products of affine terms on selector cosets."""
from synthesis import *
from hsearch import spec
from functools import reduce
from operator import xor
def carries():
 P=np.arange(-262144,262144)
 T=P>>7
 u=2*P+spec(8,13,4,-4,0)[T+2048]
 keep=(u<524288)&(u>=-524288)
 U=u[keep];T=T[keep];B=U>>8
 C=B-T
 return {name:chart([(C>>i)&1 for i in range(low)]+[(U>>7)&1]*(low==1)+[((A^(A>>15))>>(10-i))&1 for i in range(5 if low==1 else 3)],y) for name,low,A,y in [
 ('c1',1,B,(C>>1)&1),('lift2',2,T,(C>>2)&1),('lift3',2,T,(C>>3)&1),('lift2b',2,B,(C>>2)&1),('lift3b',2,B,(C>>3)&1)]}
def quad(problem,tries=96,rank=None):
 w,z,one=problem
 keys=products(w)
 cols=mat(w,one);rng=random.Random(274)
 best=99
 win=None
 for it in range(tries):
    ids=list(range(len(cols)))
    if it:
        i=len(w)+1
        tail=ids[i:];rng.shuffle(tail);ids[i:]=tail
    v=solve([cols[j] for j in ids],z)
    if v is None:return
    q=sorted([keys[ids[i]] for i in bits(v)])
    L,R=factors(q)
    if len(R)<best:best=len(R);win=q
    if best<=(1 if rank is None else rank):break
 return win
def quotient(problem):
 w,z,one=problem
 ss=allxor(w)
 cols=mat(w,one)
 n=len(w)
 for i in range(1,len(ss)):
    for j in range(1,i):
        if i^j<i:continue
        ok=True
        for a,b in [(0,0),(0,1),(1,0),(1,1)]:
            k=(ss[i]^(one*a))&(ss[j]^(one*b))
            if solve([c&k for c in cols],z&k) is None:
                ok=False;break
        if ok:yield i,j
def test():
 s=patterns()
 for name,ns,y,budget,zero,start in work():
    if name not in ['y6','y5','v3']:continue
    pr=chart([s[o] for o in ns],y)
    print(name,list(itertools.islice(quotient(pr),10)),flush=True)
 for name,pr in carries().items():
    print(name,pr[2].bit_count(),quad(pr),flush=True)
    if name=='c1':print(name,list(itertools.islice(quotient(pr),10)),flush=True)
if __name__=='__main__':test()

