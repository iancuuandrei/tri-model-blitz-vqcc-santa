# SPDX-License-Identifier: Apache-2.0
from geometry import *
def candidatesB(i):
    a,b,c=tensor(i);pr=profiles[i];fixed=set.intersection(*map(set,pr));tail=set.union(*map(set,pr))-fixed
    orig=dict(zip(a,c));assert len(orig)==len(a)
    F=span(list(el_basis(fixed)))
    T=span(list(el_basis(tail)))
    allcols=fixed|tail
    null=[x for x in range(1,1<<el(a)[0])if all((x&u).bit_count()%2==0 for u in tail)]
    cand={u:allcols.copy()for u in fixed}
    sig={u:{x for x in null if (x&u).bit_count()%2} for u in fixed}
    for x in null:
        vs={u for u in fixed if x in sig[u]}
        selectC=[orig[v]for v in vs]
        if len(vs)!=el(list(vs))[0]or len(vs)!=el(selectC)[0]:continue
        L=set(span(vs))
        for u in vs:cand[u]&=L
    print(i,'fixed',len(fixed),'groups',sorted(Counter(map(frozenset,sig.values())).values()),'options',sorted(len(v)for v in cand.values()),'can mix',sum(bool(v&tail)for v in cand.values()),'unique',sum(x=={u}for u,x in cand.items()))
def el_basis(us):
    L=[]
    for u in us:
        if el(L+[u])[0]>len(L):L.append(u)
    return L
if __name__=='__main__':
    for i in profiles:candidatesB(i)
