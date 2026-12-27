# SPDX-License-Identifier: Apache-2.0
"""Search for restricted quadratic classifiers using a deterministic random projection."""
from exception import *
from scale import projection,cols
from prefix import solve
from itertools import combinations
import random,json
def rank2(s,d):
    a=[0]*d
    for j,(u,v) in enumerate(combinations(range(d),2)):
        if s>>j&1:a[u]|=1<<v;a[v]|=1<<u
    lead={}
    for v in a:
        while v:
            k=v.bit_length()
            if k not in lead:lead[k]=v;break
            v^=lead[k]
    return len(lead)//2
def search(bits,f,nm,seed,steps=25000):
    rng=random.Random(seed)
    pack=lambda a:int.from_bytes(np.packbits(a.astype(np.uint8),bitorder='little'),'little')
    b=list(map(pack,bits));y=pack(f);N=len(b);one=(1<<len(f))-1
    base=[one]+b
    test=solve(base+[v&w for v,w in combinations(b,2)],y)
    print(nm,'base',N,test is not None,flush=True)
    if test is None:return
    top=999
    for i in range(steps):
        masks=[rng.getrandbits(N) for _ in range(22)]
        proj=[]
        for m in masks:
            a=0
            while m:
                j=(m&-m).bit_length()-1;a^=b[j];m^=1<<j
            proj.append(a)
        r=solve(base+[v&w for v,w in combinations(proj,2)],y)
        if r is None:continue
        count=rank2(r>>len(base),22)
        if count<top:
            print(nm,i,count,masks,flush=True)
            top=count
            if count<=8:return masks
def signals():
    x=np.arange(1,256,dtype=np.int64)
    k,q,p=adjust(x,*frontend(x))
    u=2*p+spec(8,13,4,-3,0)[(p>>7)+2048]; y,r=main(q,u)
    return k,cols(p,19)+cols(q,7),cols(y,25)+cols(q,3)+cols(r,2)
if __name__=='__main__':
    k,pre,post=signals()
    from class_opt import one_product
    from scale import PRE,POST
    aux=one_product([w[:63] for w in pre],np.arange(1,64)>3)
    assert tuple(search(pre+[projection(pre,aux)],k>=8,'PRE',999))==PRE
    assert tuple(search(post,k>=8,'POST',882))==POST
