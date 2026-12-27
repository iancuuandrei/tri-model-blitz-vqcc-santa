# SPDX-License-Identifier: Apache-2.0
"""Exact quadratic interpolation. Search bases and retain lower binary ranks."""
from pathlib import Path
import random,itertools,json
from prefix import compact,solve
from logic import factors
from scale import specs,cols
from oracle import words
import numpy as np
ROOT=Path(__file__).resolve().parent

def equations(inputs,goal):
    xs,target,one=compact(inputs,goal)
    keys=[()]+[(i,) for i in range(len(xs))]+list(itertools.combinations(range(len(xs)),2))
    vectors=[one]+xs+[xs[i]&xs[j] for i,j in keys[len(xs)+1:]]
    base={}
    null=[]
    for i,x in enumerate(vectors):
        c=1<<i
        while x:
            k=x.bit_length()-1
            if k not in base:
                base[k]=(x,c)
                break
            a,b=base[k];x^=a;c^=b
        if not x:null.append(c)
    ans=0
    while target:
        a,b=base[target.bit_length()-1]
        target^=a
        ans^=b
    return keys,ans,null

def optimize(inputs,goal,n=8000):
    keys,ans,null=equations(inputs,goal)
    rng=random.Random(741)
    count=len(inputs)
    lin=count+1
    def coeff(mask):
        return [v for i,v in enumerate(keys) if mask>>i&1]
    def matrix(mask):
        m=[0]*count
        mask>>=lin
        while mask:
            lb=mask&-mask
            a,b=keys[lin+lb.bit_length()-1]
            m[a]|=1<<b;m[b]|=1<<a
            mask-=lb
        return m
    def rank(m):
        basis={}
        for x in m:
            while x:
                k=x.bit_length()-1
                if k not in basis:
                    basis[k]=x;break
                x^=basis[k]
        return len(basis)//2
    table=[(x,matrix(x)) for x in null]
    best=cur=rank(matrix(ans));opt=state=ans
    z=matrix(ans)
    for it in range(n):
        if not table:break
        x,w=rng.choice(table)
        new=[u^v for u,v in zip(z,w)]
        k=rank(new)
        if k<=cur or rng.random()<.003:
            state^=x;cur=k;z=new
            if (k,state.bit_count())<(best,opt.bit_count()):
                best=k;opt=state
        if it%1000==999:state=opt;cur=best;z=matrix(opt)
    assert len(factors(coeff(opt))[1])==best
    return [[],coeff(opt)]

def make(variant):
    k,q,p,u,y,r=words(np.arange(1,256,dtype=np.int64),variant)
    us=[((k>=8)&(k!=9)).astype(int),((k>=8)&(k!=10)).astype(int)]
    pre=cols(p,19)+cols(q-128,7)
    post=cols(y,25)+cols(q-128,3)+cols(r,2)
    a=[optimize(pre,t) for t in us]
    b=optimize(post,(k>=8).astype(int))
    c=[optimize([w[:63] for w in post],t[:63],3000) for t in us]
    print(variant,[len(factors(p[1])[1]) for p in a+[b]+c],flush=True)
    (ROOT/f'analysis/{variant}_classes.json').write_text(json.dumps([a,b,c])+'\n')

if __name__=='__main__':
    for t in ('root','delta'):make(t)
