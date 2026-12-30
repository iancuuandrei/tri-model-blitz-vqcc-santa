# SPDX-License-Identifier: Apache-2.0
"""Small, integer-checkable separating witnesses for the rounding and phase experiment."""
from round_lp import *
from fractions import Fraction
from math import lcm,gcd
from functools import reduce
from angles import solve as exact

def profile(part,delta,drop):
    word,e=columns(part,delta)
    if drop is not None:
        trimmed=word&~(1<<drop)
        e=e+S*(trimmed-word);word=trimmed
    return word,e
def features(word,drop):
    mat=(word[:,None]>>np.arange(33))&1
    if drop is not None:mat[:,drop]=1
    else:mat=np.c_[mat,np.ones(len(word),np.int64)]
    return mat

def relation(mat,slopes):
    A=mat*slopes[:,None]
    # Null vector of A transpose. Drop dependent coordinates exactly.
    n=len(mat)
    B=[[Fraction(int(x)) for x in z]for z in A.T]
    pivots=[]
    for i in range(n):
        pos=next((k for k in range(len(pivots),len(B)) if B[k][i]),None)
        if pos is None:continue
        j=len(pivots);pivots.append(i)
        B[pos],B[j]=B[j],B[pos]
        t=B[j][i];B[j]=[x/t for x in B[j]]
        for k,r in enumerate(B):
            if k!=j and r[i]:B[k]=[x-r[i]*y for x,y in zip(r,B[j])]
    missing=list(set(range(n))-set(pivots));assert len(missing)==1,len(missing)
    f=missing[0]
    v=[Fraction(0)]*n;v[f]=Fraction(1)
    for k,i in enumerate(pivots):v[i]=-B[k][f]
    assert min(v)>0
    m=lcm(*(x.denominator for x in v))
    return [int(x*m) for x in v]
def verify(doc):
    from exception import adjust_pre_div2
    inputs=np.array(doc['x'],dtype=np.int64)
    part=cache()[inputs-1]
    k,q,p,_,_=adjust_pre_div2(inputs)
    u=2*p+correction()[(p>>7)+2048]
    ref,tol=reference(inputs)
    assert np.array_equal(part['tol'],tol)
    assert np.array_equal(part['ref'],ref-(offset(inputs).astype(np.uint64)<<61))
    assert np.array_equal(part['u'],u) and np.array_equal(part['k'],k) and np.array_equal(part['q'],q)
    assert np.array_equal(part['f'],folded_bit(q,u,k))
    drop=doc['drop']
    word,e=profile(part,0,drop)
    word1,e1=profile(part,1,drop)
    assert np.array_equal(word,word1) and np.array_equal(e,e1)
    A=features(word,drop)
    coeff=doc['signed_weights']
    assert min(abs(v)for v in coeff)>0
    assert all(sum(x*int(y)for x,y in zip(coeff,col))==0 for col in A.T)
    # Arbitrary per-row windings also cancel modulo a full turn. Measure
    # distance on the circle after removing all the fixed coarse phases.
    residual=sum(t*int(y)for t,y in zip(coeff,e))
    mod=doc.get('period',1<<64)
    distance=abs((residual+mod//2)%mod-mod//2)
    num=sum(abs(t)*int(s) for t,s in zip(coeff,tol))-distance
    den=sum(map(abs,coeff))
    assert num==doc['numerator'] and den==doc['denominator']
    return num/den

def separate(drop):
    db=cache()
    slack=np.load(HERE/'slack.npy',mmap_mode='r')
    ix=np.flatnonzero((slack[:2].min(axis=0)<350000000)|(db['k']>4))
    part=db[ix]
    w,e=profile(part,0,drop);w1,e1=profile(part,1,drop)
    fixed=(w==w1)&(e==e1)
    ix=ix[fixed];w=w[fixed];e=e[fixed]
    A=features(w,drop)
    t=db['tol'][ix]
    mat=np.c_[np.r_[A,-A],np.ones(2*len(w))]
    lp=linprog([0]*A.shape[1]+[-1],A_ub=mat,b_ub=np.r_[t-e,t+e]/S,bounds=(None,None),options=dict(threads=1))
    assert lp.success
    ids=np.flatnonzero(abs(lp.ineqlin.marginals)>1e-10)
    sgn=1-2*(ids>=len(w)).astype(np.int64)
    ids=ids%len(w)
    weights=relation(A[ids],sgn)
    signed=[x*int(y) for x,y in zip(weights,sgn)]
    doc=dict(drop=drop,x=(ix[ids]+1).tolist(),signed_weights=signed,
        numerator=sum(abs(r)*int(t[j])-r*int(e[j])for j,r in zip(ids,signed)),denominator=sum(weights))
    doc['upper_margin']=verify(doc)
    print(drop,len(ids),doc['upper_margin'],flush=True)
    return doc
def run():
    doc=[separate(j)for j in (0,1,None)]
    save('dual.json',doc)
    print('charge ceiling gain',config('root')['charge']+.25-objective(doc[-1]['upper_margin']),flush=True)
if __name__=='__main__':run()
