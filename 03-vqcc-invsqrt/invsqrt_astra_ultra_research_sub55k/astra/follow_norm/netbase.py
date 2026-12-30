from env_local import *
use_src()
from core import norm_root as nr
def nm(n=11):
    v=nr._butterfly_net(n,9)
    return [(a,b,sum((sum(k>=x for x in t)&1)<<k for k in range(10))) for j,a,b,t in v]
def care(net,n=11):
    c=[0]*len(net)
    for k in range(10):
        st=list(range(n-k))+[-1]*k
        for i,(a,b,q) in enumerate(net):
            c[i]|=int(st[a]!=-1 or st[b]!=-1)<<k
            if (q>>k)&1:st[a],st[b]=st[b],st[a]
        assert st==[-1]*k+list(range(n-k))
    return [(a,b,q&v,v) for (a,b,q),v in zip(net,c)]
def span(b):
    h=[0]
    for v in b:h+=[v^x for x in h]
    return frozenset(h)
F=[sum((k>>i&1)<<k for k in range(10)) for i in range(4)]
P=[sum(1<<k for k in range(i,10)) for i in range(10)]
if __name__=='__main__':
    basis=span(F+[1023])
    print('F',F,'P',P)
    for a,b,q,c in care(nm()):
        free=[t for t in range(1024) if (t&c)==q]
        costs=sorted((min(t^s for s in basis),t) for t in free)
        print('%2d %2d'%(a,b),''.join(str(t>>k&1) if c>>k&1 else '.' for k in range(10) for t in [q]),min(costs),len(free))
    print('maxdim',len(span(F+[q for a,b,q in nm()])).bit_length()-1)

