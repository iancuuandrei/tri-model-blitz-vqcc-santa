from core import *
def catalogue(g):
    V=sorted(set(g.v))
    pair=defaultdict(list)
    for i,x in enumerate(V):
        for y in V[:i+1]:
            if x+y<=g.p.limit: pair[x+y].append((x,'+',y))
            if x>y: pair[x-y].append((x,'-',y))
            if x*y<=g.p.limit and y!=1:pair[x*y].append((x,'*',y))
            if y>1 and x%y==0 and x!=y:pair[x//y].append((x,'/',y))
    if 1 in V: pair[1]=[(y,'/',y) for y in V if y>1]
    return pair
def all_exchanges(g,verbose=True):
    P=catalogue(g);V=set(g.v)
    s=set(g.p.starts); t=set(g.p.targets)
    hs=V-s-t
    base={z:P[z] for z in V}
    extensions={z:pairs for z,pairs in P.items() if z not in V and len(pairs)>=2}
    def reach(drop=None,add=None):
        known=set(s); rem=V-known
        if drop:rem.remove(drop)
        if add:rem.add(add)
        while rem:
            new={v for v in rem if any(x in known and y in known for x,o,y in base[v])}
            if not new:break
            known|=new;rem-=new
        return known
    assert reach()==V
    blocked={d:V-reach(d) for d in hs}
    eject=[d for d in hs if not t&blocked[d]]
    if verbose: print('deletable',eject,'alternatives',len(extensions),'all',len(P))
    inv={'+':('-','-'),'-':('+','-'),'*':('/','/'),'/':('*','/')}
    out=[]
    for z,es in extensions.items():
        base[z]=es
        for x,o,y in es:
            a,b=inv[o]
            base[x].append((z,a,y));base[y].append((z,b,x))
        for d in hs:
            if d in eject:continue
            R=blocked[d]
            if not any(x not in R and y not in R for x,o,y in es):continue
            if not any((x in R and x!=d and y not in R) or (y in R and y!=d and x not in R) for x,o,y in es): continue
            if t<=reach(d,z):
                out.append((d,z))
                if verbose:print('switch',g.first[d],d,'->',z,[(g.first[x],o,g.first[y]) for x,o,y in es])
        for x,o,y in es:base[x].pop();base[y].pop()
        del base[z]
    return out,blocked
if __name__=='__main__':
    P=load();A=programs()
    i='scored_0051'
    g=Graph(P[i],A[i])
    ex,blocked=all_exchanges(g)
    print('exchanges',len(ex))
