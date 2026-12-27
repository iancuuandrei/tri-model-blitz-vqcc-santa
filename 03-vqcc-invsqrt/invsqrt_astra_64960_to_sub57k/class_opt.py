# SPDX-License-Identifier: Apache-2.0
"""Search for single-product classifiers by fixing only one affine factor."""
from oracle import words
from rare import cols
from logic import factors
from prefix import compact,solve
from core import *
import random,json

def one_product(columns,target,seed=575,steps=80000):
    xx,z,one=compact(columns,target)
    n=len(xx);rng=random.Random(seed)
    top=(1<<n)-1
    for trial in range(steps):
        w=rng.getrandbits(n)
        if not w:continue
        L=0
        for i,v in enumerate(xx):
            if w>>i&1:L^=v
        # The two affine branches must separately interpolate.
        if (L&one).bit_count()<20 or (one^L).bit_count()<20:continue
        b0=solve([one^L]+[v&(one^L) for v in xx],z&(one^L))
        if b0 is None:continue
        b1=solve([L]+[v&L for v in xx],z&L)
        if b1 is None:continue
        out=set()
        for i in range(n+1):
            if b0>>i&1:out.add(() if not i else (i-1,))
        for i in range(n):
            if not w>>i&1:continue
            for j in range(n+1):
                if (b0^b1)>>j&1:
                    out^={(i,) if not j else tuple(sorted({i,j-1}))}
        terms=sorted(out)
        assert len(factors(terms)[1])<=1
        print('one product after',trial+1,'trials',flush=True)
        return [[],terms]
    raise ValueError('single product not found')
def run():
    k,q,P,u,y,r=words(np.arange(1,64,dtype=np.int64),'root')
    post=cols(y,25)+cols(q-128,3)+cols(r,2)
    result=[]
    for f in [k!=9,k!=10]:
        result.append(one_product(post,f.astype(int)))
    (ROOT/'tmp/oneclass.json').write_text(json.dumps(result)+'\n')
if __name__=='__main__':run()
