"""Two-clean-slot converter with no promises of low cost. Preserve all index and injection inputs."""
from r2_bound import *
def eval_bit(y,Q,n):
    size=1<<n
    best=float('inf')
    # L3 has five unused truth rows; L4 uses fixed zero extension as baseline.
    for polarity in range(size):
        for free in range((1<<(size-len(y))) if n<=5 else 1):
            t=y+[(free>>i)&1 for i in range(size-len(y))]
            mon=anf([int(t[i^polarity]) for i in range(size)])
            cost=sum(term(i.bit_count(),Q) for i in mon)
            if cost<best:
                best=cost;expr=(polarity,mon)
    return best,expr
def bit(expr,q):
    p,mon=expr
    return sum(int((q^p)&u==u) for u in mon)%2
def calc(L):
    n=(3**L-1).bit_length()
    tr=[modes(q,L) for q in range(3**L)]
    ops=[]
    for l in range(L):
        Z=eval_bit([int(a[l]==0) for a in tr],34,n)
        t,expr,d=min((*eval_bit([int(a[l]==sgn) for a in tr],34,n),sgn) for sgn in (-1,1))
        ops.append((Z[1],expr,d,Z[0]+t+1))
    for q in range(len(tr)):
        for sub in range(1<<L):
            for j,(A,B,s,cost) in enumerate(ops):
                z=bit(A,q);b=bit(B,q);u=(sub>>(L-1-j))&1
                t=b^(z&u)
                assert [t,t^1^z][::-s]==[int(tr[q][j]==i)^(int(tr[q][j]==0)&u) for i in (-1,1)]
                assert t^bit(B,q)^(z&u)==0 and z^bit(A,q)==0
    return dict(level=L,products=sum(op[-1] for op in ops),states=len(tr)*(1<<L),plan=ops)
if __name__=='__main__':
    out={i:calc(i) for i in (3,4)}
    print([(k,v['products']) for k,v in out.items()])
    Path('r2_lowbank.json').write_text(json.dumps(out,indent=2)+'\n')