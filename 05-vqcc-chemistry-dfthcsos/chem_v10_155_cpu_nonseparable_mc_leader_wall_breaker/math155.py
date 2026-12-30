# SPDX-License-Identifier: Apache-2.0
from guard import *
import random,itertools
def null(rows,n):
    d=linear(rows)
    out=[]
    for i in range(n):
        if i not in d:
            w=1<<i
            for j in sorted(d):
                if (d[j][0]&w).bit_count()&1:w|=1<<j
            out.append(w)
    return out
def mul(s,x):
    return sum(s<<(30*i) for i in each(x))
def plane(mix,L,seed,ds):
    # Find planes in D^perp. Each contributes a pair of linearly independent columns.
    ker=null(mix,L*30)
    rng=random.Random(seed)
    for d in ds:
        if d>len(ker):continue
        for trial in range(45):
            D=[dot(rng.getrandbits(len(ker)),ker) for j in range(d)]
            if rank(D)!=d:continue
            checks=[[dot(mask,[(v>>(30*i))&((1<<30)-1) for i in range(L)]) for v in D] for mask in range(1<<L)]
            pool=[]
            for a in range(1,1<<L):
                for b in range(a+1,1<<L):
                    if a^b<b:continue
                    N=null(checks[a]+checks[b],30)
                    if len(N)>6:
                        N=[dot(rng.getrandbits(len(N)),N) for _ in range(6)]
                    for subset in range(1,1<<len(N)):
                        s=dot(subset,N)
                        if s:pool.append((s,a,b,mul(s,a),mul(s,b)))
            goal=(30*L-d)//2
            if len(pool)<goal:continue
            for ntry in range(8):
                rng.shuffle(pool);basis={};pairs=[]
                for s,a,b,x,y in pool:
                    added=[]
                    for v in (x,y):
                        while v and (z:=v.bit_length()-1) in basis:v^=basis[z]
                        if v:added.append(z);basis[z]=v
                        else:break
                    if len(added)==2:
                        pairs.append((s,a,b))
                        if len(pairs)==goal:break
                    elif added:del basis[added[0]]
                if len(pairs)<goal:continue
                B=linear([mul(s,l) for s,a,b in pairs for l in (a,b)])
                g=[reduce_vec(row,B) for row in mix]
                assert None not in g
                result=[]
                for i,(s,a,b) in enumerate(pairs):
                    f,t=[sum(((v>>(2*i+j))&1)<<h for h,v in enumerate(g)) for j in (0,1)]
                    result.append((s,a,b,f,t))
                for h,row in enumerate(mix):
                    check=0
                    for s,a,b,f,t in result:
                        if f>>h&1: check^=mul(s,a)
                        if t>>h&1: check^=mul(s,b)
                    assert check==row
                return result,dict(kernel=len(ker),d=d,pool=len(pool),trials=trial+1,price=len(result))
    raise ArithmeticError('No paired basis')
def target(k,A):
    x,y=endpoints(k,A)
    assert np.array_equal(((x^y)>>6)^(((x^y)>>5)&1),np.zeros_like(x))
    return np.bitwise_or.reduce(((x^y)&63).astype('int64')<<(np.arange(5)*6),axis=1)
def anf(v,b):
    v=v.copy()
    for i in range(b):
        a=np.arange(1<<b);a=a[a>>i&1==1]
        v[:,a]^=v[:,a^(1<<i)]
    return v
def mixed(k,A,b):
    B=1<<b
    g=anf(target(k,A)[:A//B*B].reshape(-1,B),b)
    g^=g[0:1].copy()
    return g.tolist()
def rows(g,cols):return [sum(r[j]<<(30*i) for i,j in enumerate(cols)) for r in g]
def base(k,A,b):
    x,_=endpoints(k,A)
    c=((x>>6)^((x>>5)&1))
    use=(b<=4)
    if use:assert np.array_equal(c,c[np.arange(A)//(1<<b)*(1<<b)])
    a=np.arange(0,A,1<<b)
    return {128:(1<<len(a))-1,**{i:pack((a>>i)&1) for i in range(b,11)},**({17+7*i:pack(c[::1<<b,i]) for i in range(5)} if use else {})}
def price_groups(k,A,groups,seed):
    g=mixed(k,A,4)
    res=[]
    for i,G in enumerate(groups):
        X=rows(g,G)
        if len(G)==3:
            # Three planes span the 3 x 2 subspace for each disjoint pair of output coordinates.
            pp=[(s<<j,a,b) for j in range(0,30,2) for s,a,b in ((1,1,2),(2,2,4),(3,1,4))]
            B=linear([mul(s,l) for s,a,b in pp for l in (a,b)])
            co=[reduce_vec(x,B) for x in X]
            p=[(s,a,b,*[sum(((x>>(2*n+j))&1)<<h for h,x in enumerate(co)) for j in (0,1)]) for n,(s,a,b) in enumerate(pp)]
            stats=dict(d=0,kernel=90-rank(X),price=len(p))
        else:
            p,stats=plane(X,len(G),seed+i,[16,14,12,10,8,6,4,2,0])
        res.append((G,p,stats))
    return res
groups=[[1,3,12,15],[2,5,7,13],[4,10,11,14],[8,9,6]]
if __name__=='__main__':
    for A in [1473,1408]:
        rr=price_groups(1,A,groups,155)
        print(A,[t[2] for t in rr],flush=True)
        save(f'g{A}.json',rr)
