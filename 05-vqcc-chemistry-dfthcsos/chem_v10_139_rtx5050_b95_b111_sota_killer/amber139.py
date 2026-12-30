# SPDX-License-Identifier: Apache-2.0
"""Search with coupled updates, constrained annealing, and rank checks."""
from codec import *
from v9_lock import Lock
from onebody_residue import evaluate as ev1
from orientation import frame
import codec
def mask(layout):
    v=np.zeros(75,bool)
    for j in layout:v[(j-1)*5:j*5+5]=True
    return v
def anneal(q,e,H,locked,seed=111,n=100):
    def run(q,temp,rounds,moves,seed):
        a=np.ascontiguousarray((q.astype(int)+64)%128-64,'i4')
        b=np.ascontiguousarray(e,'i4')
        d=np.ascontiguousarray(-locked.astype(int),'i4')
        old,ev,_=ev1(q,e,H)
        V=np.ascontiguousarray(ev,'f8');HH=np.ascontiguousarray(H,'f8')
        LOCAL.anneal(ptr(a),ptr(b),ptr(d),ptr(V),ptr(HH),rounds,moves,ct.c_double(temp),ct.c_double(temp*.008),ct.c_uint64(seed),7)
        z=(a%128).astype('u1')
        assert np.array_equal(q[:,locked],z[:,locked])
        loss=ev1(z,e,H)[0]
        if not temp and loss>old:return q,old
        return z,loss
    y,best=run(q,0.,20,150,seed)
    if n:
        for i,temp in enumerate((2.2e-7,5.e-8)):
            z,_=run(y,temp,n,70,seed+i)
            z,v=run(z,0.,32,160,seed+i+23)
            if v<best:y,best=z,v
    return y,best

