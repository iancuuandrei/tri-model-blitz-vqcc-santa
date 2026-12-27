"""Universal necessary conditions on a replacement, using the arithmetic
relations that exist among the reference values. No randomness assumption."""
from core import *
from fractions import Fraction
from itertools import combinations
def relations(g):
    v=list(dict.fromkeys(g.v)); s=g.s; ix={a:i for i,a in enumerate(v)}
    # Addition/multiplication classes also cover the inverse operation.
    def key(u):
        z=ix[g.v[u]];a,b=[ix[g.v[x]] for x in g.parents[u]]
        if g.op[u]=='/':
            if v[z]==1:return (z,-1,-1,'1')
            z,a=a,z
        elif g.op[u]=='-':z,a=a,z
        return (z,min(a,b),max(a,b),'+' if g.op[u] in '+-' else '*')
    base=[key(u) for u in range(s,g.n) if g.first[g.v[u]]==u]
    edges=set()
    if 1 in ix and ix[1]>=s:edges.add((ix[1],-1,-1,'1'))
    for i,x in enumerate(v):
        for j in range(i+1):
            y=v[j]
            if x+y in ix and max(i,ix[x+y])>=s:edges.add((ix[x+y],j,i,'+'))
            if min(x,y)>1 and x*y in ix and max(i,ix[x*y])>=s:edges.add((ix[x*y],j,i,'*'))
    assert set(base)<=edges and len(set(base))==len(v)-s
    def coeff(e):
        z,a,b,o=e
        co=Counter({z:1})
        if o=='+': co[a]-=1;co[b]-=1
        if o=='*': co[a]-=v[b];co[b]-=v[a]
        return {k:c for k,c in co.items() if k>=s and c}
    basis=[{} for _ in range(s)]+[coeff(e) for e in base]
    extra=sorted(edges-set(base))
    supports=[]
    # Exact rational elimination, no field characteristic choice.
    for e in extra:
        row=coeff(e);sup=[]
        while row:
            largest=max(row);sup.append(largest)
            scale=Fraction(row[largest],basis[largest][largest])
            for i,c in basis[largest].items():
                row[i]=row.get(i,0)-c*scale
                if not row[i]:del row[i]
        supports.append(sup)
    core=set(z for sup in supports for z in sup)
    pa=[()] * s+[tuple(ix[g.v[x]] for x in g.parents[u]) for u in range(s,g.n) if g.first[g.v[u]]==u]
    return v,s,base,extra,supports,core,pa

def calc(g):
    v,s,base,extra,supports,core,pa=relations(g)
    n=len(v);T={u for u in range(s,n) if v[u] in g.p.targets}
    def active(grant):
        seen=set(T)
        for i in range(n-1,s-1,-1):
            if i in seen and i not in grant and i not in core: seen.update(pa[i])
        return {i for i in seen if i>=s}
    seen=active(set())
    b=n-s-len(seen)
    savings={u:len(seen-active({u})) for u in seen-core}
    return dict(id=g.p.id,n=n-s,extra=len(extra),core=len(core),removed_free=b,exposure1=max(savings.values(),default=0),core_vals=[v[u] for u in sorted(core)],erased=[v[u] for u in range(s,n) if u not in seen])
if __name__=='__main__':
    P=load();A=programs()
    out=[]
    for i in IDS:
        z=calc(Graph(P[i],A[i]))
        print(i,*(z[a] for a in ('n','extra','core','removed_free','exposure1')),z['core_vals'][:15],z['erased'][:12],flush=True);out.append(z)
    save('results/incidence.json',out)

