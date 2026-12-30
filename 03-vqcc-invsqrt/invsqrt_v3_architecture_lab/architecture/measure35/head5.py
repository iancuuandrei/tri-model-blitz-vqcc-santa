"""Short adders for the four leading decisions and a parity basis for q->Y."""
import itertools
from core import ONE,plus
from functools import lru_cache

def fit(c,x,t,care):
    # Choose the lowest-weight independent XOR/AND monomials in every
    # polarity, with free affine changes of basis. Unseen rows are unconstrained.
    n=len(x);points=sorted(care)
    goal=sum(int(care[p])<<i for i,p in enumerate(points))
    one=(1<<len(points))-1
    cols=[sum(((p>>j)&1)<<i for i,p in enumerate(points)) for j in range(n)]
    order=sorted(range(1<<n),key=int.bit_count)
    best=None
    for flip in range(1<<n):
        lut=[one]
        for j in range(n):
            col=cols[j]^(one if flip>>j&1 else 0)
            lut.extend([v&col for v in lut])
        piv={}
        def reduce(v,mask):
            while v and v.bit_length()in piv:
                a,b=piv[v.bit_length()];v^=a;mask^=b
            return v,mask
        for m in order:
            v,mask=reduce(lut[m],1<<m)
            if v:piv[v.bit_length()]=v,mask
        v,mask=reduce(goal,0)
        assert not v
        terms=[m for m in order if mask>>m&1]
        price=sum(max(0,m.bit_count()-1)for m in terms)
        cand=price,len(terms),flip,terms
        if best is None or cand<best:best=cand
    _,_,flip,terms=best
    neg=[w for i,w in enumerate(x)if flip>>i&1]
    c.flip(neg)
    def multiproduct(controls):
        if not controls:c.x(t);return
        if len(controls)==1:c.cx(controls[0],t);return
        if len(controls)==2:c.ccx(*controls,t);return
        if c.free:
            tmp=c.and_compute(*controls[:2])
            multiproduct([tmp]+controls[2:])
            c.and_erase(*controls[:2],tmp)
        else:
            # One borrowed wire, echoed. Exclude all controls and the target.
            d=next(i for i in range(35)if i not in controls and i!=t)
            assert len(controls)==3
            for _ in range(2):
                c.ccx(controls[0],controls[1],d)
                c.ccx(d,controls[2],t)
    for m in terms:multiproduct([w for i,w in enumerate(x)if m>>i&1])
    c.flip(neg)

@lru_cache(None)
def tables():
    g={i:{}for i in range(15,19)}
    for v in range(32):
        d=65+2*v
        for j in range(-128,128):
            r=(1<<27)+(j<<14)-3*d*(1<<19)
            prev=0
            for t in range(18,14,-1):
                y=int(r>=0)
                k=5 if t==15 else 4
                a=(v>>(5-k))|(((r>>23)&1)<<k)
                assert g[t].setdefault(a,y^prev)==y^prev
                r-=(2*y-1)*(d<<t)
                prev=y
    return g
def direct(c,U,v):
    reg=U+c.alloc(2)
    assert len(c.free)==2
    c.free_([U[0]])
    # R18 = 2^27 + 2P - 3d*2^19, modulo 2^24.
    c.cx(reg[21],reg[22]);c.cx(reg[21],reg[23])
    src=[ONE]+v+[ONE]
    for j in (19,20):
        c.flip(reg[j:]);plus(c,src,reg[j:]);c.flip(reg[j:])
    for t in range(18,14,-1):
        key=(v if t==15 else v[1:])+[reg[23]]
        pivot=reg[14]
        for w in reg[15:23]:c.cx(pivot,w)
        fit(c,key,pivot,tables()[t])
        for w in reg[15:23]:c.cx(pivot,w)
        plus(c,src,reg[t:(23 if t==15 else 24)])
    for w in reg[14:23]:c.xor(w,ONE,reg[23])
    return reg
def endpoint(c,reg,V,mapping):
    # Replace three divisor digits by three high bits of Y. Each line is
    # overwritten by XORing a function of six *other* live bits.
    c.flip(reg[2:])
    v=V[2:]
    c.cx(v[0],v[1]);c.cx(v[1],v[2])
    def parity(z):return z.bit_count()&1
    rows=[(key,[parity(a&n)for a in [1,3,7]],[parity(b&w)for b in [7,3,1]])
          for key,labels in mapping.items()for n,w in labels.items()]
    for i in range(3):
        choice=[j for j in range(3)if j!=i]
        care={}
        for key,p,q in rows:
            a=key+(p[choice[0]]<<4)+(p[choice[1]]<<5)
            assert care.setdefault(a,p[i]^q[i])==p[i]^q[i]
            p[i]=q[i]
        fit(c,V[:2]+reg[22:24]+[v[j]for j in choice],v[i],care)
    c.cx(v[1],v[0]);c.cx(v[2],v[1])
    return reg[2:]+v[::-1]

