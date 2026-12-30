# SPDX-License-Identifier: Apache-2.0
"""Extending a projected GF(64) product to a symmetric DQI multiplier.
The output weights, as well as the masks, are tied by fourth powers."""
from subfield36 import *
from functools import lru_cache as memo
from itertools import product as iprod,combinations_with_replacement
L=[linear(i) for i in range(64)]
F=[fp(i) for i in range(64)]
delta=next(x for x in range(64) if tr(x))
tau=delta^mul(delta,delta)
eta0=next(x for x in range(64) if fp(x)^x==tau^1)
sub=[i for i in range(64)if F[i]==i];assert sub==[0,1,58,59]
bases=(1,2,4,8,16,32)
expd=lambda x,d:sum(1<<(d*j)for j in range(6)if x>>j&1)
spread=[expd(x,36)for x in range(64)]
pairs=[[expd(L[x],6)*L[y]for y in range(64)]for x in range(64)]
def T(x,y,z):return pairs[x][y]*spread[z]
def target(c):
    return sum(expd(mul(c,mul(1<<i,1<<j)),36)<<(6*i+j)for i in range(6)for j in range(6))
top=target(1);bottom=target(delta)
def solve(vs,y):
    d={};null=[]
    for i,x in enumerate(vs):
        tag=1<<i
        while x:
            k=x.bit_length()-1
            if k not in d:
                d[k]=x,tag;break
            t,v=d[k];x^=t;tag^=v
        if not x:null.append(tag)
    tag=0
    while y:
        k=y.bit_length()-1
        if k not in d:return None
        t,v=d[k];y^=t;tag^=v
    return tag,null
def values(q):
    v,null=q
    yield v
    for j in range(1,1<<len(null)):
        v^=null[(j&-j).bit_length()-1]
        yield v
def shortrep(a):return a<64 and F[a]==a
def bases_of(a):return (1,58) if shortrep(a) else bases
def walk(a,v,b,u):
    short=shortrep(a);a&=63
    if short:b^=mul(eta0,a);u^=mul(eta0,v)
    for _ in range(1 if short else 3):
        yield a,v,b,u
        a,v=F[a],F[v];b=F[b]^mul(tau,a);u=F[u]^mul(tau,v)
@memo(None)
def one(a,v):
    z=0
    for g,t,b,u in walk(a,v,0,0):z^=T(g,g,t)
    return z
def cross(a,v,b0,u0):
    z=0
    for x,w,b,u in walk(a,v,b0,u0):z^=T(x,b,w)^T(x,x,u)
    return z
def tail(a,v,b0,u0):
    z=0
    for x,w,b,u in walk(a,v,b0,u0):
        z^=T(b,b,w)^T(x,b,u)^T(b,x,u)^T(x,x,u)
    return z
def bitfields(a):
    field=bases_of(a)
    for x in field:
        if x!=(1 if shortrep(a) and a&1 else 58 if shortrep(a) else a&-a):yield x,0
    for x in field:yield 0,x
@memo(None)
def row(a,v):
    g=cross(a,v,0,0)
    return g,[(b,u,g^cross(a,v,b,u)) for b,u in bitfields(a)]
def top_solutions(reps):
    cols=[(i,u,one(a,u))for i,a in enumerate(reps)for u in bases_of(a)]
    q=solve([x[2]for x in cols],top)
    if q is None:return
    for z in values(q):
        v=[0]*len(reps)
        for k,(i,u,_)in enumerate(cols):
            if z>>k&1:v[i]^=u
        yield v
def cross_solutions(reps,v):
    rhs=0;cols=[]
    for i,(a,w) in enumerate(zip(reps,v)):
        g,t=row(a,w);rhs^=g
        cols.extend((i,b,u,x)for b,u,x in t)
    return solve([t[3]for t in cols],rhs),cols
def decode(z,cols,num):
    B=[0]*num;U=[0]*num
    while z:
        j=(z&-z).bit_length()-1
        i,b,u,_=cols[j];B[i]^=b;U[i]^=u;z^=1<<j
    return B,U
@memo(None)
def addends(limit):
    short_table={0:[]}
    for t in sub[1:]:
        g=short_table.copy()
        for x,w in g.items():
            for u in sub[1:]:
                v=x^one(t,u)
                if v not in short_table or len(short_table[v])>len(w)+1:short_table[v]=w+[(t,u)]
    out={x:w for x,w in short_table.items() if len(w)<=limit}
    if limit>=3:
        for i in range(1,64):
            r=orbit(i)
            if len(r)!=3 or min(r)!=i:continue
            for b in range(1,64):
                for x,w in short_table.items():
                    if len(w)+3>limit:continue
                    y=x^one(i,b)
                    if y not in out or len(out[y])>len(w)+1:out[y]=w+[(i,b)]
    return out
def fulls(reps,counters,limit):
    bank=addends(limit)
    for v in top_solutions(reps):
        q,cols=cross_solutions(reps,v)
        counters['upper']+=1
        if not q:continue
        counters['mixed']+=1
        for z in values(q):
            b,u=decode(z,cols,len(reps))
            counters['tested']+=1
            r=bottom
            for i,a in enumerate(reps):
                r^=tail(a,v[i],b[i],u[i])
            if r in bank:
                counters['hit']+=1
                yield [list(x)for x in zip(reps,v,b,u)],bank[r]
def towercheck():
    from archive36 import ROOT,mul as mul12,read
    def powK(x,e):
        y=1
        for _ in range(e):y=mul12(y,x)
        return y
    root=next(x for x in range(2,4096)if powK(x,6)^x==1)
    def xor(it):
        x=0
        for j in it:x^=int(j)
        return x
    em=[xor(powK(root,i)for i in range(6)if x>>i&1)for x in range(64)]
    assert len(set(em))==64 and all(em[mul(x,y)]==mul12(em[x],em[y])for x in range(64)for y in range(64))
    eta=next(h for h in range(4096)if mul12(h,h)^h==em[delta])
    assert powK(eta,64)==eta^1 and powK(eta,4)==eta^em[tau]
    chart={em[x]^mul12(eta,em[y]):(x,y)for x in range(64)for y in range(64)}
    assert len(chart)==4096
    from frob36 import mask
    inv={mask(x):x for x in range(4096)}
    cert=read(ROOT/'receipts/frobdetail36.json')['VERIFIED']['witness']
    s={inv[a]:w for a,b,w in cert}
    assert len(s)==45 and all(s[powK(x,4)]==powK(w,4)for x,w in s.items())
    T0=T1=T2=T3=0
    all_pairs=0;single=0
    for A,w in s.items():
        h,a=chart[A];b=h^a
        j,v=chart[w];u=j^v
        # First reproduce all terms directly in tower coordinates.
        T0^=T(a,a,j);T1^=T(a,b,j);T2^=T(b,b,j);T3^=T(b,b,v)
    assert (T0,T1,T2,T3)==(top,0,bottom,top)
    T0=T1=T2=0
    for A,w in s.items():
        h,a=chart[A];b=h^a;j,v=chart[w];u=j^v
        if not a:
            assert v==0
            T2^=T(b,b,u)
            single+=1
        elif A<powK(A,64):
            all_pairs+=1
            T0^=T(a,a,v);T1^=T(a,b,v)^T(a,a,u)
            T2^=T(b,b,v)^T(a,b,u)^T(b,a,u)^T(a,a,u)
    assert (T0,T1,T2)==(top,0,bottom)
    return dict(pairs=all_pairs,fixed=single,base_product_checks=4096,field_root=root,eta=eta,from_witness=len(s))
def quadratics(reps,v,q,cols):
    def val(z):
        b,u=decode(z,cols,len(reps))
        r=bottom
        for i,a in enumerate(reps):r^=tail(a,v[i],b[i],u[i])
        return r
    y0,q0=q
    if len(q0)<6:
        for i in values(q):yield i,val(i)
        return
    r0=val(y0)
    inc=[val(y0^x)^r0 for x in q0]
    db=[[0]*len(q0)for _ in range(len(q0))]
    for j in range(len(q0)):
        for i in range(j):db[i][j]=db[j][i]=val(y0^q0[i]^q0[j])^r0^inc[i]^inc[j]
    yield y0,r0
    for j in range(1,1<<len(q0)):
        k=(j&-j).bit_length()-1
        y0^=q0[k];r0^=inc[k]
        for i,t in enumerate(db[k]):inc[i]^=t
        if not j%8192 or j+1==1<<len(q0):assert r0==val(y0)
        yield y0,r0
def configs(cap):
    rows,_,_=check()
    for a,f,rnk in rows:
        # Distinct projected long classes a, and projected singleton labels f.
        # A long orbit may project to a singleton, or repeat another class.
        for k in range(len(a),7):
            for m in range(0,min(2*len(f),(cap-6*k)//2)+1):
                for b in combinations_with_replacement(a+[x+64 for x in f],k-len(a)):
                    for t in combinations_with_replacement(f,m):
                        if any(t.count(i)>2 or (i not in t and i+64 not in b)for i in f):continue
                        yield a+list(b)+list(t),k,m,len(a),len(f)
def profile():
    counts=Counter()
    for a,k,m,l,h in configs(39):
        if k==l==6:continue
        n=6*k+2*m
        totals=Counter();long=max(0,k-l)
        for v in top_solutions(a):
            totals['nv']+=1
            q,col=cross_solutions(a,v)
            if q:totals['m']+=1;totals['cases']+=1<<len(q[1]);totals['peak']=max(totals['peak'],len(q[1]))
        counts[k,m,l,h,'shapes']+=1
        counts[k,m,l,h,'systems']+=totals['nv']
        counts[k,m,l,h,'mixed']+=totals['cases']
        counts[k,m,l,h,'peak']=max(counts[k,m,l,h,'peak'],totals['peak'])
    for k,m,l,h in sorted(set(row[:4] for row in counts)):
        print(k,m,l,h,*[counts[k,m,l,h,t] for t in ('shapes','systems','mixed','peak')])
if __name__=='__main__':profile()
