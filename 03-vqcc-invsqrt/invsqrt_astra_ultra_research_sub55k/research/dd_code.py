# SPDX-License-Identifier: Apache-2.0
"""Synthesize reversible classes for DD. Involutory translations are controlled
by projections invariant along their own update, so the inverse is charged too."""
from marks64 import *
from kernel64 import import_kernels,emit
from post import pack,make_post,solve,cols,projection,factors
from time_span import Lin
from class_opt import one_product
from core import Tape,K,ONE
from scale import quadratic_min,_fi_from_masks,_solve_post_q2
import random
def affine(X,y,keep=0):
    # Constant in bit zero. Also enforce mask·keep = 0.
    m=[(1<<len(X))-1]+[pack((X>>i)&1)|(((int(keep)>>i)&1)<<len(X)) for i in range(26)]
    t=pack(y)
    return solve(m,t)
def dot(X,m):
    return np.bitwise_count((X&(m>>1)).astype(U)).astype(I)%2^(m&1)
def singleton(X,good,keep,rng):
    for _ in range(500):
        a=rng.getrandbits(27)
        if ((a>>1)&keep).bit_count()%2:continue
        hi=dot(X,a).astype(bool)
        if not np.all(hi[good]):a^=1;hi=~hi
        b=affine(X[hi],good[hi].astype(I),keep)
        if b is not None:
            assert np.array_equal(dot(X,a)&dot(X,b),good)
            return [a,b]
    raise ValueError('no stable projection')
def vectors(D,q):
    return D&((1<<19)-1)|((q&127)<<19)
def mark(h,desc):
    x=np.arange(1,256,dtype=I)
    q,k,D=rawsmall(x);X=vectors(D,q);t=desc['fit']['min_margin']
    ops=[]
    def op(flag,change,keys):
        select=(k==flag)
        for mask in keys:
            assert not (((mask>>1)&change).bit_count()&1)
            select&=dot(X,mask).astype(bool)
        X[select]^=change
        ops.append((flag,change,keys))
    # Mark 8 with odd masks and 9 with even masks. Each preserved scale
    # class uses a different word in every overlapping dyadic orbit.
    dif=[]
    for delta in [1,3]:
        z=checklow(q,k,D^delta,x,h,desc,True)[0]
        dif.append(z>=t)
    a,b=dif
    use=(k==8)&(~a|~b)
    assert np.all((a|b|(x==16))[k==8]),x[(k==8)&~a&~b]
    op(8,1,[])
    v=affine(X[use],((~a)&(x!=16))[use],2)
    assert v is not None
    op(8,2,[v])
    op(8,510,singleton(X[k==8],x[k==8]==16,510,random.Random(625)))
    op(9,2,[])
    for y,d in [(4,508),(5,252),(7,4)]:
        v=affine(X[k==9],x[k==9]==y,d)
        assert v is not None
        op(9,d,[v])
    rec=M._wrap(X,19)
    z,p,u,y,r=checklow(q,k,rec,x,h,desc,True)
    assert z.min()>=t,(x[z<t],z[z<t])
    assert len(set(map(int,X)))==255 and len(set(map(int,vectors(p,q))))==255
    return dict(code=ops,minimum=int(z.min()),minimum_x=int(x[z.argmin()]),digest=digest(rec.tobytes())),(q,k,rec,p,u,y,r)
def quad(outputs,target):
    # Aggregate quadratic rank bound. Any full-rank projection yields
    # a verified expansion. The optimizer will reduce this cost later.
    from itertools import combinations
    V=[pack(x) for x in outputs]
    L=[(1<<len(target))-1]+V+[a&b for a,b in combinations(V,2)]
    keys=[()]+[(i,)for i in range(len(V))]+list(combinations(range(len(V)),2))
    ans=solve(L,pack(target));assert ans is not None
    return [],[k for i,k in enumerate(keys) if ans>>i&1]
def interpolate(q,k,D,y,r):
    F=cols(D&((1<<19)-1),19)+cols(q-128,7)
    G=cols(y,25)+cols(q-128,3)+cols(r,2)
    pre_i=one_product([v[:63]for v in F],(k[:63]==8).astype(I),steps=500000)
    assert np.all(projection(F,pre_i)[:63]==(k[:63]==8))
    hyp=quad(F,(k>=8).astype(I))
    assert np.array_equal(projection(F,hyp),k>=8)
    post_i=one_product([v[:63]for v in G],(k[:63]==8).astype(I),steps=60000)
    assert np.all(projection(G,post_i)[:63]==(k[:63]==8))
    a,b,_,_=make_post(q,y,r,log=True)
    return dict(pre_i=pre_i,pre_g=hyp,pre_products=len(factors(hyp[1])[1]),post_i=post_i,post=(a,b))
def design(name='dd7code'):
    desc=info('G14_6_-5_1_1_0')
    h=golden(14,6,-5,1)
    data,(q,k,D,p,u,y,r)=mark(h,desc)
    print(data,flush=True)
    interp=interpolate(q,k,D,y,r)
    print('pre_g price',interp['pre_products'],flush=True)
    full=test(name,h,st=1,fifth=0,lower=1,z=(D[:63],q[:63],np.array([7,4,3]+[0]*60,I)))
    assert not full['fit']['failures'] and not sum(full['stats'].values()),full['stats']
    write(name,dict(translation=data,selectors=interp,numeric=full,addresses='DD7 19-bit real marks before DIV2, all x including 1..4. Original scale-8 constants.'))
if __name__=='__main__':design()
