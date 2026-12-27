# SPDX-License-Identifier: Apache-2.0
"""Search two controlled product shears on the exact eight-bit decoder keys.
The second derivative, taken in the direction discarded after both shears,
is affine. The first shear has a two-coordinate restricted ANF as below.
Only distinct independent shear directions are considered here.
"""
from itertools import product,permutations
from functools import lru_cache
from prefix import solve
from signsearch import capacity,sample
import json
@lru_cache(None)
def forms(n):
    v=[0]
    for j in range(n):
        bit=sum(((i>>j)&1)<<i for i in range(1<<n))
        v+=[q^bit for q in v]
    mask=(1<<(1<<n))-1
    return v+[mask^q for q in v]
def reps(dirs):
    span=[0]
    for d in dirs:span+=[u^d for u in span]
    assert len(set(span))==len(span)
    r=[x for x in range(256) if all(x<=x^d for d in span)]
    basis=[v for i,v in enumerate(r) if i.bit_count()==1]
    assert all(x==__import__('functools').reduce(int.__xor__,[u for i,u in enumerate(basis) if j>>i&1],0)
               for j,x in enumerate(r))
    return r
def incompatible(t,x,y):
    return x in t and y in t and t[x]!=t[y]
def internal(t,a,b):
    # The first update is along a, and the second along b.
    r=reps((a,b));m=(1<<64)-1
    bad={}
    for d in (a,b,a^b):
        bad[d]=sum(1<<i for i,x in enumerate(r)
                   if any(incompatible(t,x^u,x^u^d) for u in (0,a,b,a^b)))
    for B in forms(6):
        # If the outer dropped direction is b, the inner shift is b+B*a.
        if not (bad[b]&(m^B) or bad[a^b]&B):return ['b',B]
        # Otherwise the inner shift is a + D*(b+B*a).
        for D in forms(6):
            if bad[a]&(m^D):continue
            if (bad[a^b]&D&(m^B))|(bad[b]&D&B):continue
            return ['a',B,D]
def split_anf(B,D,n):
    # Possible homogeneous parts of the beta and delta derivatives
    # when the quadratic has no beta*delta term.
    return B in (0,n) or D in (0,n) or B^D in (0,n)
@lru_cache(None)
def degree2_basis():
    cols=forms(5)
    v=[cols[i] for i in (1,2,4,8,16,32)]
    return v
def complete_H(B,D,E,F,force,need):
    # H=affine + F*C. For E=1 the first AND is
    # (beta+D)*(delta+B) up to an affine difference, hence C=B*D.
    # Otherwise its beta and delta derivatives share one affine factor.
    v=degree2_basis();mask=(1<<32)-1
    def linear(extra=(),base=0):
        match=solve([u&force for u in v+list(extra)],need^(base&force))
        if match is None:return
        z=base
        for i,col in enumerate(v+list(extra)):
            if match>>i&1:z^=col
        return z
    if not F:return linear()
    if E:return linear(base=B&D)
    if not split_anf(B,D,mask):return
    if B not in (0,mask) or D not in (0,mask):
        h=B if B not in (0,mask) else D
        return linear([h&u for u in v])
    for h in forms(5)[:32]:
        z=linear([h&u for u in v])
        if z is not None:return z
def external(t,a,b,d):
    # Write x = r + alpha*a + beta*b + delta*d.
    # Update alpha by C(r)+beta*B(r)+delta*D(r)+beta*delta*E.
    # Crossing d after the second shear then changes beta by
    # H(r)+F*(alpha+beta*B). The consequent alpha change is
    # D + delta_beta*B + (beta+delta_beta)*E.
    r=reps((a,b,d));m=(1<<32)-1
    for E,F in product((0,1),repeat=2):
        bad=[0]*8
        for B,D,H in product((0,1),repeat=3):
            idx=4*B+2*D+H
            for alpha,beta in product((0,1),repeat=2):
                db=H^(F&(alpha^(beta&B)))
                da=D^(db&B)^((beta^db)&E)
                u=(alpha*a)^(beta*b);v=u^d^(a*da)^(b*db)
                bad[idx]|=sum(1<<i for i,x in enumerate(r) if incompatible(t,x^u,x^v))
        if bad[0]&bad[1]&bad[2]&bad[3]&bad[4]&bad[5]&bad[6]&bad[7]:continue
        for B in forms(5):
            mix=[lo^((lo^hi)&B) for lo,hi in zip(bad,bad[4:])]
            if mix[0]&mix[1]&mix[2]&mix[3]:continue
            for D in forms(5):
                if not E and not split_anf(B,D,m):continue
                zero=mix[0]^((mix[0]^mix[2])&D)
                one=mix[1]^((mix[1]^mix[3])&D)
                if zero&one:continue
                H=complete_H(B,D,E,F,zero|one,zero)
                if H is not None:
                    assert not (zero&(m^H) or one&H)
                    return [E,F,B,D,H]
def controls(count=128):
    # Positive controls. Recover known valid projections drawn from
    # randomly generated shears, including discarded directions shifted
    # by an arbitrary component in the update plane.
    import random
    rnd=random.Random(286)
    def pair(a):
        pool=[v for v in range(1,256) if not (v&a).bit_count()%2]
        return rnd.sample(pool,2)
    for it in range(count):
        a,b=rnd.sample(range(1,256),2)
        plane=[0,a,b,a^b]
        if it%2:d=rnd.choice(plane[1:])
        else:d=rnd.choice([v for v in range(1,256) if v not in plane])
        p=pair(a);q=pair(b)
        table=[rnd.randrange(2) for _ in range(256)]
        t={}
        for x in range(256):
            v=x
            for h,f in ((a,p),(b,q)):
                if all((v&n).bit_count()%2 for n in f):v^=h
            t[x]=table[min(v,v^d)]
        if it%2:assert internal(t,a,b) is not None
        else:assert external(t,a,b,min(u^d for u in plane)) is not None
    return count
def main():
    keys=sample()
    t={int((z&127)|((z>>10&1)<<7)):int(z>>11&1) for z in keys}
    assert len(t)==191 and all(t[(z&127)|((z>>10&1)<<7)]==z>>11&1 for z in keys)
    cases=[]
    info=capacity(t,cases)
    found=[]
    for a,b,d in cases:
        for i,j in permutations((a,b,a^b),2):
            h=external(t,i,j,d) if d else internal(t,i,j)
            if h is not None:found.append([i,j,d,h])
    print(json.dumps(dict(keys=len(t),filtered=info,trials=len(cases)*6,positive_controls=controls(),
                inside=sum(v[2]==0 for v in found),external=sum(v[2]!=0 for v in found),first=found[:10]),indent=2))
if __name__=='__main__':main()
