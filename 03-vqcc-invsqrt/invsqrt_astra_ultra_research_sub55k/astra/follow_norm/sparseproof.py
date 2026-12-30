from compressed import *
from random import Random
from itertools import product
def bitflag(j):return P[j]^(P[3] if j%2 and j>=3 else 0)
def fl(j):return {str(i):bitflag(i)for i in range(2,j) if i!=3}
def sparse(test,F,A,target,lane=None,extra=0,loops=4,limit=0):
    Flag={'c':1023,'1':P[1],**F}
    V=[k for k in test.w if (k in A or k.startswith('x')) and (lane is None or k in test.v[lane])]
    terms={k:cf(v)for k,v in Flag.items()}
    for (z,v),(y,w) in combinations(Flag.items(),2):
        if z!='c':terms[z+'*'+y]=cf(v&w)
    for z,v in Flag.items():
        for x in V:
            terms[(z+'*'if z!='c' else '')+x]=sum(w for k,w in enumerate(test.w[x])if (v>>k)&1)
    if lane is None:
        for (a,b),m in test.q.items():
            if a in V and b in V and (not a.startswith('x') or not b.startswith('x')):terms[a+'*'+b]=sum(m)
    row=sum(test.w[target]) if isinstance(target,str)else cf(target)
    extra_terms={}
    if extra:
        for x in V:
            if x.startswith('x') and int(x[1:])<16:
                extra_terms['3*'+x]=sum(w for k,w in enumerate(test.w[x])if k>=3)
    r=Random(712)
    best=None
    for _ in range(loops):
        u=sorted(terms,key=lambda x:(int(x.startswith('x')and '*'in x) if limit else 0, r.random()+(-.7 if '*' not in x else 0)))+list(extra_terms)
        _,fn=system([terms.get(x,extra_terms.get(x)) for x in u])
        sol=fn(row)
        if sol is None:return
        z=[u[j] for j in sol]
        if best is None or len(z)<len(best):best=z
    return sorted(best)
def score(test,dbg=False):
    a=set(test.aid)-{'a2'}
    out={}
    for i in [9,8,7]:
        F=fl(i)
        z=sparse(test,F,a,bitflag(i),extra=1,loops=25 if dbg else 1,limit=1)
        if not z:return
        out['p'+str(i)]=z
        for p in (0,1):
            t='ab'[p]+str(i-1);a.remove(t)
            q=sparse(test,F,a,t,p,extra=1,loops=15 if dbg else 1)
            if not q:return
            out[t]=q
        a.add('a2')
    return out
def main():
    data=json.load(open('pair4x.json'))
    test=Search(data)
    for k,s in score(test,True).items():
        print(k,[q for q in s if q.startswith('3*')],len(s),s)
if __name__=='__main__':main()
