# SPDX-License-Identifier: Apache-2.0
"""A compact, unsorted representation of the deformed norms' diagonal terms.
All arithmetic is reference arithmetic. No implicit gate, width or phase claim.
"""
from transfer import (
    ONE,ZERO,ELEM,COORD,mul,inv,power,trim,coef,plus,scale,prod,exact,translate,
    field,project,multiplicities,dual_sum,hasse,
)

def rem(p,q):
    assert q[-1]==1
    a=list(p)
    for i in reversed(range(len(p)-len(q)+1)):
        f=a[i+len(q)-1]
        if f:
            for j,c in enumerate(q):a[i+j]^=mul(f,c)
    return trim(a)
def gcd_monic(a,b):
    while b:
        b=scale(b,inv(b[-1]))
        a,b=b,rem(a,b)
    return scale(a,inv(a[-1]))
def derivative(p):
    return trim([p[i] if i&1 else 0 for i in range(1,len(p))])
def reciprocal(p,g,q):
    # g divides Y^q+Y, so every component is in the subfield.
    z=ONE
    for bit in bin(q-2)[2:]:
        z=rem(prod(z,z),g)
        if bit=='1':z=rem(prod(z,p),g)
    assert rem(prod(z,p),g)==ONE
    return z
def filtration(f,q):
    out=[]
    van=(0,1)+(0,)*(q-2)+(1,)
    while f!=ONE:
        g=gcd_monic(f,van)
        assert len(g)>1 and gcd_monic(g,derivative(g))==ONE
        if out:assert rem(out[-1][1],g)==ZERO
        f=exact(f,g)
        out.append((f,g))
    return out
def substitute(cols,j,g):
    # [t^j] J((1+g*t)Y,t), where the Y-position is i.
    z=ZERO
    for k in range(j+1):
        col=cols[j-k]
        z=plus(z,scale(trim([c if i&k==k else 0 for i,c in enumerate(col)]),power(g,k)))
    return z
def pad(p,k):
    assert len(p)<=k
    return p+(0,)*(k-len(p))
def to_group(u,m,blocks):
    assert m<=len(blocks)
    d=[1];n=[]
    for a,b in blocks[:m]:
        d.append(hasse(a,u,0));n.append(hasse(b,u,0))
    return tuple(reversed(d)),trim(n[::-1])

def compress(d,n,q,log):
    """Output three r-word arrays of bit widths log2(q), log2(q), 12, respectively."""
    r=len(d)-1
    g,_=field(q)
    f=project(d,None,q,0)[0][0]
    ladder=filtration(f,q)
    assert sum(len(t)-1 for _,t in ladder)==r
    h=sum(len(t)>2 for _,t in ladder) # second largest multiplicity
    assert 2*h<=r
    log.append((q,r,h,len(ladder[0][1])-1,True))
    a,b=project(d,n,q,h) if h else ([f],[])
    blocks=[]
    c=ONE
    for j,(fj,gj) in enumerate(ladder[:h],1):
        c=rem(prod(c,derivative(gj)),gj)
        w=reciprocal(c,gj,q)
        def reduce_column(p):
            x=rem(exact(p,fj),gj)
            return rem(prod(w,x),gj)
        v=reduce_column(substitute(a,j,g))
        z=reduce_column(substitute(b,j-1,g))
        assert all(COORD[y]<q for y in v)
        blocks.append((v,z))
    if h<len(ladder):
        # The unique largest group has one known high coordinate mu.
        mu=ladder[h][1][0]
        assert all(gj==(mu,1) for fj,gj in ladder[h:])
        den,num=ONE,ZERO
        for u,m in multiplicities(f,q,log):
            if u==mu:continue
            u0=mul(g,u)
            dl,nl=to_group(u,m,blocks)
            den,num=dual_sum(den,num,translate(dl,u0),translate(nl,u0))
        left=exact(d,den)
        val=exact(plus(n,prod(left,num)),den)
        m=len(ladder)
        dl,nl=translate(left,mul(g,mu)),translate(val,mul(g,mu))
        assert len(dl)==m+1 and len(nl)<=m
        for j in range(h+1,m+1):
            blocks.append((trim((coef(dl,m-j),)),trim((coef(nl,m-j),))))
        assert to_group(mu,m,blocks)==(dl,nl)
    v=[];z=[]
    for (_,gj),(a0,b0) in zip(ladder,blocks,strict=True):
        k=len(gj)-1
        v.extend(pad(a0,k));z.extend(pad(b0,k))
    assert len(v)==len(z)==r and all(COORD[w]<q for w in (*f,*v))
    # Exactly r words in each segment. No degree or label fields.
    return tuple(COORD[w] for w in (*f[:-1],*v,*z))

def expand_compact(words,q,log):
    r=len(words)//3
    assert len(words)==3*r and all(x<q for x in words[:2*r])
    w=[ELEM[x] for x in words]
    f=tuple(w[:r])+(1,)
    i=r;blocks=[]
    for fj,gj in filtration(f,q):
        k=len(gj)-1
        blocks.append((trim(w[i:i+k]),trim(w[r+i:r+i+k])))
        i+=k
    assert i==2*r
    return [(u,*to_group(u,m,blocks)) for u,m in multiplicities(f,q,log)]

def send6(d,n,log):
    w=compress(d,n,64,log)
    assert len(w)*8==840
    # Bit-level boundary, exactly 105 bytes. No side channels for group sizes.
    k=sum(t<<(6*i if i<70 else 420+12*(i-70)) for i,t in enumerate(w))
    packet=k.to_bytes(105,'little')
    u=int.from_bytes(packet,'little')
    wire=tuple((u>>(6*i))&63 for i in range(70))+tuple((u>>(420+12*i))&4095 for i in range(35))
    assert wire==w
    return [(COORD[u]<<6,l,b) for u,l,b in expand_compact(wire,64,log)],packet
def send9(groups,log):
    out=[]
    for p,d,n in groups:
        w=compress(d,n,8,log)
        for u,l,b in expand_compact(w,8,log):
            out.append((p^(COORD[u]<<3),l,b))
    return out
