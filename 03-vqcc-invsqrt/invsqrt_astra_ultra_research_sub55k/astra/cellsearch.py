"""Exact cell search on the small reachable carry alphabets. Affine maps are free."""
from common import *
def canonical(seq):
    p={}
    for v in seq:
        while v:
            k=v.bit_length()
            if k not in p:p[k]=v;break
            v^=p[k]
    keys=sorted(p)
    for i,k in enumerate(keys):
        for j in keys[i+1:]:
            if p[j]>>(k-1)&1:p[j]^=p[k]
    return tuple(p[k] for k in keys)
def combos(seq):
    out=[0]
    for v in seq:out.extend([q^v for q in out])
    return out
def edges(basis):
    # A product move fixes the kernel of a nonzero linear functional on
    # the current space. Include the branch wire in that kernel.
    n=len(basis)
    for t in range(1,1<<(n-1)):
        j=t.bit_length()-1
        stable=[v^((t>>i&1)*basis[j]) for i,v in enumerate(basis) if i!=j]
        xs=combos(stable)
        seen=set()
        for i in range(1,len(xs)):
            for h in range(i+1,len(xs)):
                if h>(i^h):continue
                q=canonical(stable+[basis[j]^(xs[i]&xs[h])])
                if q==tuple(basis) or q in seen:continue
                seen.add(q)
                yield q,(xs[i],xs[h],basis[j],stable)
def boundary(ks):
    pts=[(s,k,b,c)for s,k in enumerate(ks)for b in (0,1) for c in range(k)]
    n=max(ks).bit_length()+1
    a=[sum(((s<<n|2*c|b)>>j&1)<<i for i,(s,k,b,c) in enumerate(pts))for j in range(n+1)]
    t=[sum(((s<<n|(k*b+c))>>j&1)<<i for i,(s,k,b,c) in enumerate(pts)) for j in range(n+1)]
    return a,t
def fix(seq,s):
    if s==0:return canonical(seq)+(0,)
    return canonical([x if x.bit_length()<s.bit_length() else x^s for x in seq])+(s,)
def find(ks,limit):
    a,t=boundary(ks);s=a[-1];d={}
    root=fix(a,s);goal=fix(t,s)
    def visit(u,n):
        if u==goal:return []
        if n==0 or d.get(u,0)>=n:return
        d[u]=n
        for v,edge in edges(u):
            if len(canonical(v+goal))-len(canonical(goal))>=n:continue
            nextv=fix(v,s)
            path=visit(nextv,n-1)
            if path is not None:return [edge]+path
    low=len(canonical(a+t))-len(canonical(a))
    for n in range(low,limit+1):
        m=visit(root,n)
        print(ks,n,len(d),m,flush=True)
        if m is not None:return m
if __name__=='__main__':
    found={}
    for ks,limit in [((3,),4),((5,),5),((3,5),4)]:
        found[str(ks)]=find(ks,limit)
    save('cells',found,['cellsearch.py','common.py'])
