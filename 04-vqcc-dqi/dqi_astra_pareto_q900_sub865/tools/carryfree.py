# SPDX-License-Identifier: Apache-2.0
"""Exact bounded-distance DQI reference and arithmetic accounting, without the QV2 carry.
S is in descending order, other polynomials in ascending order.
No quantum resource or admission claim is inferred from classical round trips.
"""
from pathlib import Path
from collections import Counter
import json, random, math
import numpy as np

def tables():
    e, l = [], [0]*4096
    v=1
    for i in range(4095):
        e.append(v)
        l[v]=i
        v<<=1
        if v & 4096: v ^= 0x1053
    assert len(set(e))==4095 and v==1
    return e+e, l
E,L=tables()
def mul(a,b):return E[L[a]+L[b]] if a and b else 0
def inv(a):
    assert a
    return E[4095-L[a]]
def powk(x,k):return E[L[x]*k%4095] if x else int(k==0)
def trim(p):
    while p and not p[-1]:p.pop()
    return p
def addmul(a,b,c):
    out=a+[0]*max(0,len(b)+len(c)-1-len(a))
    for j,u in enumerate(b):
        for k,v in enumerate(c):out[j+k]^=mul(u,v)
    return trim(out)
def val(p,x):
    r=0
    for u in reversed(p):r=mul(r,x)^u
    return r
def synd(e):
    s=[0]*70
    for j,v in e.items():
        w=v
        for i in range(70):
            w=mul(w,E[j])
            s[i]^=w
    return s
def bm(s):
    # Independent reference, C(z)=prod(1+az). Reversal gives a monic locator.
    c=[1]+[0]*70
    b=c.copy()
    d=0; span=1; last=1
    counts=Counter()
    for k,y in enumerate(s):
        for j in range(1,d+1):y^=mul(c[j],s[k-j])
        counts['discrepancies']+=d
        if not y:
            span+=1
            continue
        prev=c.copy()
        q=mul(y,inv(last))
        counts['scale']+=1
        stop=max(i for i,v in enumerate(b) if v)+1
        for i in range(stop):c[i+span]^=mul(q,b[i])
        counts['updates']+=max(0,stop-1)
        if 2*d<=k:
            b=prev;last=y;span=1;d=k+1-d
        else:span+=1
    return c[:d+1][::-1],counts

def euclid(s):
    a,b=[0]*70+[1],trim(s[::-1])
    u,v=[],[1]; cost=Counter();qdegrees=[]
    while len(b)>35:
        d=len(a)-len(b)
        assert d>=1
        q=[0]*(d+1); z=inv(b[-1])
        qdegrees.append(d)
        # One inverse per quotient, coefficients normalized once. Count
        # only lanes of the explicit long division and Bezout update.
        # The top cancellation needs no target multiplication.
        for j in range(d,-1,-1):
            t=mul(a[j+len(b)-1],z)
            q[j]=t
            for k,x in enumerate(b[:-1]):a[j+k]^=mul(t,x)
            a[j+len(b)-1]=0
        cost['inversions']+=1
        cost['quotient']+=d+1
        cost['remainder']+=(d+1)*(len(b)-1)
        cost['bezout']+=(d+1)*len(v)
        # Alternate full convolution using fixed public evaluation points.
        # A product with the constant 1 needs no charged multiplications.
        cost['eval']+=len(b)+d+(len(v)+d if len(v)>1 else 0)
        a,b=b,trim(a)
        u,v=v,addmul(u,q,v)
        assert len(a)+len(v)==72
    z=inv(v[-1])
    return [mul(y,z) for y in v],[mul(y,z) for y in b],qdegrees,cost

def recover(loc,omega):
    # loc * S = omega mod x^70. Formal division at 0 restores the 70 words.
    x=[]; c=inv(loc[0])
    for j in range(70):
        z=omega[j] if j<len(omega) else 0
        for k in range(1,min(len(loc),j+1)):z^=mul(loc[k],x[j-k])
        x.append(mul(z,c))
    return x[::-1]

ep=np.asarray(E,dtype=np.int32);lp=np.asarray(L,dtype=np.int32)
def decode(loc,omega):
    y=np.zeros(4095,dtype=np.int32)
    logs=np.arange(4095,dtype=np.int32)
    for a in loc[::-1]:y=np.where(y!=0,ep[lp[y]+logs],0)^a
    roots=np.flatnonzero(y==0).tolist()
    assert len(roots)==len(loc)-1
    deriv=[v if i%2 else 0 for i,v in enumerate(loc) if i]
    return {j:mul(val(omega,E[j]),inv(mul(powk(E[j],71),val(deriv,E[j])))) for j in roots}

def main():
    rng=random.Random(938811)
    h=Counter();mp=Counter();rows=[]
    for w in range(36):
        total=Counter()
        for trial in range(16):
            e={j:rng.randrange(1,4096) for j in rng.sample(range(4095),w)}
            if trial==0 and w>=2:
                # Deliberately zero the first discrepancy in characteristic two.
                j,k=list(e)[-2:]
                t=synd(e)[0]
                if e[k]==mul(t,inv(E[k])):
                    e[j]=2 if e[j]==1 else 1
                    t=synd(e)[0]
                e[k]^=mul(t,inv(E[k]))
                assert e[k]!=0 and synd(e)[0]==0
            s=synd(e)
            loc,om,qs,cost=euclid(s)
            h.update(qs)
            assert sum(qs)==w
            b,c=bm(s)
            assert loc==b and len(loc)==w+1 and len(om)<=w
            assert recover(loc,om)==s
            got=decode(loc,om)
            assert got==e and synd(got)==s
            mask=[rng.getrandbits(12) for _ in range(4095)]
            def parity(data):return sum((v&mask[j]).bit_count() for j,v in data.items())%2
            assert parity(got)==parity(e)
            mp['parity_one']+=parity(got)
            total.update(cost)
            total.update({'bm_'+k:v for k,v in c.items()})
            mp['trials']+=1
            mp['initial_discrepancy_zero_nonempty']+=int(w>0 and s[0]==0)
            mp['positions']+=4095
        rows.append(dict(weight=w,**{k:total[k]/16 for k in ['inversions','remainder','quotient','bezout','eval','bm_discrepancies','bm_updates','bm_scale']}))
    diag=np.arange(36)*64/math.sqrt(2016*2080)
    offdiag=np.sqrt(np.arange(1,36)*(4096-np.arange(1,36)))
    probs=np.linalg.eigh(np.diag(diag)+np.diag(offdiag,1)+np.diag(offdiag,-1))[1][:,-1]**2
    means={k:float(sum(v*row[k] for v,row in zip(probs,rows))) for k in rows[0] if k!='weight'}
    out={'modulus':'0x1053','seed':938811,'counts':mp,'quotient_degrees':h,
         'by_weight':rows,'weighted_by_official_law_including_stress_strata':means,
         'regular_degree_one_35':{'remainders_plus_bezout_eval_mul':sum((71-j+1)+(j+1 if j>1 else 0) for j in range(1,36)),
         'inverse_count':35,'head_coefficient_products':70},
         'width_witness':{'generic_second_division':{'degrees':[69,68],'live_dense_words_no_bezout':139,'bits':1668},
                          'generic_BM_before_last_discrepancy':{'past_syndromes':35,'locator_nonconstant':35,'previous_nonconstant':34,'bits_excluding_scale':1248}},
         'interpretation':'Dense Euclid and streaming BM as implemented here only. No lower bound for compressed, truncated or reversible alternatives.'}
    out['regular_degree_one_35']['eval_forward_42_59']=42*(out['regular_degree_one_35']['remainders_plus_bezout_eval_mul']+70)+59*35
    Path('evidence/carryfree.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='by_weight'},indent=2))
if __name__=='__main__':main()
