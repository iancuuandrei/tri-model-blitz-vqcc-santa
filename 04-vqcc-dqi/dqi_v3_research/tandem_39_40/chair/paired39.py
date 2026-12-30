# SPDX-License-Identifier: Apache-2.0
from condition import *
def product(x,y,n):
    return sum(y<<(n*i)for i in range(n)if (x>>i)&1)
def match(fixed,opt):
    order=sorted(fixed,key=lambda x:(len(opt[x]),x));p={}
    def rec(j):
        if j==len(order):yield p.copy();return
        v=order[j]
        for u in sorted(opt[v]-set(p.values())):
            p[v]=u
            yield from rec(j+1)
            del p[v]
    yield from rec(0)
def reduce_mat(q,piv):
    tag=0
    while q and (i:=q.bit_length())in piv:
        v,c=piv[i];q^=v;tag^=c
    return q,tag
def pivots(us):
    piv={}
    for i,u in enumerate(us):
        v,c=reduce_mat(u,piv)
        if v:piv[v.bit_length()]=(v,c^(1<<i))
    return piv
def analyze(i,a,b,c,pr):
    U=sorted(set.intersection(*map(set,pr)));tail=set.union(*map(set,pr))-set(U)
    assert a==b and len(set(a))==len(a)
    n=el(a)[0]
    assert set(a)<=set(U)|tail and len(U)==len(a)-9 and len(U)+8==len(pr[0])
    D=el_basis(sorted(tail)); assert len(D)==4 and set(span(D))==tail|{0}
    assert all(len(rec)==len(set(rec))for rec in pr)
    body=[(x,z)for x,z in zip(a,c)if x in tail]; assert len(body)==9
    assert el([z for x,z in body])[0]==4
    # In the compressed 4x4x4 part all nonzero contractions are invertible.
    keep=list(zip(*body));right=row(keep[1]);assert len(right)==4
    tests=[]
    for mask in span(right)[1:]:
        sl=[reduce(xor,(v for j,v in enumerate(keep[0]) if u&mask&(1<<j)),0) for u in row(keep[0])]
        tests.append(el(sl)[0])
    assert tests==[4]*15
    orig=dict(zip(a,c));allcols=set(U)|tail
    null=[x for x in range(1,1<<n)if all((x&u).bit_count()%2==0 for u in D)]
    opt={u:allcols.copy()for u in U}
    for x in null:
        vs={u for u in U if (x&u).bit_count()%2}
        if len(vs)!=el(list(vs))[0]or len(vs)!=el([orig[v]for v in vs])[0]:continue
        L=set(span(vs))
        for u in vs:opt[u]&=L
    assert all(not(v&tail)for v in opt.values())
    # Eliminate all possible tail contributions simultaneously in the quotient.
    free=[product(x,y,n)for x in D for y in D]
    columns=[product(x,x,n) for x in U]
    r=el(c)[0];ys=[reduce(xor,(m for m,x in zip(columns,U) if orig[x]>>j&1),0)for j in range(r)]
    st=Counter();audit=[]
    for perm in match(U,opt):
        st['trial']+=1
        mat=[product(u,perm[u],n)for u in U];P=pivots(mat+free)
        codes=[reduce_mat(y,P)for y in ys]
        if any(v!=0 for v,w in codes):st['inconsistent']+=1;continue
        st['survive']+=1
        exact=(len(P)==len(U)+16)
        st['defect']+=int(not exact)
        same=all(u==perm[u]for u in U)
        st['changed']+=int(not same)
        out=[sum(((w>>e)&1)<<j for j,(v,w) in enumerate(codes))for e in range(len(U))]
        audit.append([list(perm[u]for u in U),out,len(P)])
        if same and exact:assert out==[orig[u]for u in U]
    print(i,st,audit[:1],flush=True)
    return dict(forced=U,tail=D,permitted={u:sorted(v)for u,v in opt.items()},verdicts=st,survive=audit)
if __name__=='__main__':save(res/'paired39.json',{str(i):analyze(i,*tensor(i),pr)for i,pr in profiles.items()})
