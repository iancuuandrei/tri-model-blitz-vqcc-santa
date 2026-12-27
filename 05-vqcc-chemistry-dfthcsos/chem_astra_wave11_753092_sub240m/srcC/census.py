# SPDX-License-Identifier: Apache-2.0
"""Characterize the exact incoming invariants and run an independent projector check."""
from pathlib import Path
import numpy as np
from proof import decode,table
import sys,json,hashlib
def rank(xs):
    piv={}
    for x in xs:
        while x:
            t=x.bit_length()-1
            if t not in piv:piv[t]=x;break
            x^=piv[t]
    return len(piv)
def mixed(t):
    m=len(t);x=t[:m//16*16].reshape(m//16,16,-1)
    return (x[:,1:]^x[:,:1]^x[:1,1:]^x[:1,:1]).reshape(-1,t.shape[1])
def support(z,b):
    w=z['angle_words'];alive=np.zeros((len(w),76),bool);alive[:,0]=True
    dead=np.empty_like(w,bool)
    for k,(p,c)in enumerate(z['tree_edges']):
        dead[:,k]=~alive[:,p]
        alive[:,c]=alive[:,p]&(w[:,k]%(1<<(b-1))!=0)
        alive[:,p]&=w[:,k]%(1<<(b-1))!=(1<<(b-2))
    return dead
def report(z,b,J):
    w=z['angle_words']
    arr=np.pad(w,((0,0),(0,(-w.shape[1])%J))).reshape(len(w),-1,J).transpose(1,0,2)
    prev=np.zeros_like(arr[0]);rows=[]
    for k,current in enumerate(arr):
        d=current^prev
        s=(d>>(b-1))^((d>>(b-2))&1)
        low=d&1; X=mixed(d)
        rows.append(dict(k=k,full_rank=rank(table(d,b)),lsb_changes=low.sum(0).tolist(),
                         gauge_changes=s.sum(0).tolist(),mixed_rank=rank(table(X,b)),
                         mixed_lsb_rank=rank(table(X&1,1)),mixed_low_two_rank=rank(table(X&3,2))))
        prev=current
    return rows
def main(name):
    z=dict(np.load(name+'.npz'));test=dict(np.load('best/submission.npz'))
    b=int(z.get('brot',7));J=b-2
    before=decode(z);after=decode(test)
    dot=np.einsum('ij,ij->i',before,after)
    d=np.where(dot<0,-1.,1.)[:,None]
    pure=np.einsum('ij,ij->i',before,before)
    dx=np.max(abs(before-d*after),axis=1)
    P=0.
    for p,q in zip(before,after):
        P=max(P,float(np.max(abs(np.outer(p,p)-np.outer(q,q)))))
    original=z['angle_words'];dead=support(z,b)
    # A single local pi shift serves as a counterexample to treating every
    # angle as an independent gauge. This is diagnostic only.
    word=original.copy();word[:,1]^=1<<(b-1)
    u=decode({**z,'angle_words':word})
    mismatch=np.minimum(abs(u-before).max(1),abs(u+before).max(1))
    w=test['angle_words']
    data=dict(input_batch=report(z,b,J),output_batch=report(test,b,J),
        dead=int(dead.sum()),changed=int((w!=original).sum()),changed_dead=int(np.sum((w!=original)&dead)),
        unchanged_lsb=bool(np.all((w&1)==(original&1))),same_support=bool(np.array_equal(dead,support(test,b))),
        negative_vectors=int(np.sum(dot<0)),max_projector_component=P,max_signed_vector_component=float(dx.max()),
        naive_nonroot_flip_failed=int(np.sum(mismatch>1.e-12)),naive_worst_delta=float(mismatch.max()))
    assert P<1.e-13 and data['same_support'] and data['unchanged_lsb']
    Path('census.json').write_text(json.dumps(data,indent=2))
    print({k:v for k,v in data.items() if not k.endswith('batch')})
if __name__=='__main__':main(*sys.argv[1:])
