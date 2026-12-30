# SPDX-License-Identifier: Apache-2.0
"""Sparse one-unit corrections to the folded Walsh polynomial.
Each is the indicator of an affine subspace, computed and erased locally.
"""
from round_poly import *
from synth import pack
import random,itertools
def align(l,u, pred):
    x=np.arange(len(l))
    n=int(x.max()).bit_length()
    pos=set(np.flatnonzero(l>pred).tolist())
    neg=set(np.flatnonzero(u<pred).tolist())
    qr=random.Random(384)
    output=[]
    mapping=[pack(np.bitwise_xor.reduce([(x>>j)&1 for j in range(n)if m>>j&1])) if m else 0 for m in range(1<<n)]
    bits=(1<<len(x))-1
    covered=0
    for target,exclude,d in [(pos,set(np.flatnonzero(u<=pred).tolist()),1),(neg,set(np.flatnonzero(l>=pred).tolist()),-1)]:
        rest=sum(1<<i for i in target)
        ban=covered|sum(1<<i for i in exclude)
        layer=[]
        while rest:
            best=0;bestpairs=None
            hit_ids=[j for j in target if (rest>>j)&1]
            for _ in range(6000):
                origin=qr.choice(hit_ids)
                keep=bits;pairs=[]
                for depth in range(1,7):
                    opts=qr.sample(range(1,256),13)
                    def candidate(m):
                        fill=mapping[m] if (mapping[m]>>origin)&1 else bits^mapping[m]
                        return keep&fill
                    def rank(m):
                        v=candidate(m);a=(v&rest).bit_count();b=(v&ban).bit_count()
                        return 2.3*a-max(0.7,depth-1)*b+qr.random()*3 if b else 200+a*10
                    arg=max(opts,key=rank)
                    keep=candidate(arg);pairs.append([arg,1^((mapping[arg]>>origin)&1)])
                    if not keep&ban:
                        score=(keep&rest).bit_count()/(depth**1.25)
                        if score>best:
                            best=score;bestpairs=pairs.copy();besthit=keep
                        break
            if bestpairs is None:
                origin=hit_ids[0];bestpairs=[[1<<i,1^((origin>>i)&1)]for i in range(8)]
                besthit=1<<origin
            layer.append(bestpairs)
            rest&=~besthit;ban|=besthit;covered|=besthit
        output.append(layer)
    return output
def evaluate_curve(doc):
    arr=np.arange(256)
    value=matrix(arr,doc['terms'])@doc['weights']
    for sign,patches in zip([1,-1],doc['patch']):
        for group in patches:
            gate=np.ones(256,np.int64)
            for m,inv in group:gate&=np.array([(int(i&m).bit_count()&1)^inv for i in arr])
            value+=sign*gate
    return value
def fit():
    doc=read(ROOT/'round_unfrozen.json')
    l,u=bounds(8,'unfrozen')
    pred=matrix(np.arange(256),doc['terms'])@doc['weights']
    doc['patch']=align(l,u,pred)
    new=evaluate_curve(doc)
    print([[(len(x))for x in q] for q in doc['patch']],flush=True)
    assert np.all(new>=l) and np.all(new<=u)
    save('disjoint.json',doc)
if __name__=='__main__':fit()
