# SPDX-License-Identifier: Apache-2.0
"""A word-level construction starting from 70 input moments. Only scalar field arithmetic.
No root list, degree vector, or staircase is supplied by a caller.
"""
def pmul(x,y):
    t=0
    while y:
        if y&1:t^=x
        x=(x<<1) ^ (0x1053 if x&2048 else 0)
        y>>=1
    return t
E=[1]
for _ in range(4094):E.append(pmul(E[-1],2))
assert len(set(E))==4095 and pmul(E[-1],2)==1
L=[8190]*4096
for i,x in enumerate(E):L[x]=i
E=E*2+[0]*8191
def mul(x,y):return E[L[x]+L[y]]
def inv(x):
    assert x
    return E[4095-L[x]]
def pw(x,n):return E[(L[x]*n)%4095] if x or n==0 else 0
def root(x):return pw(x,2048)
def psi(x):return pw(x,8)^x
def dot(x,y):
    u=0
    for a,b in zip(x,y,strict=True):u^=mul(a,b)
    return u

EL=[0]
for b in (1,937,1198,70,196,1441,12,959,1853,808,1328,2937):
    EL += [x^b for x in EL]
assert len(set(EL))==4096
CO=[0]*4096
for i,v in enumerate(EL):CO[v]=i

def trim(x):
    while x and x[-1]==0:x.pop()
    return x
def val(p,i):return p[i] if 0<=i<len(p) else 0
def add(a,b):
    v=[val(a,i)^val(b,i) for i in range(max(len(a),len(b)))]
    return trim(v)
def times(a,b):
    if not a or not b:return []
    v=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        if x:
            for j,y in enumerate(b):v[i+j]^=mul(x,y)
    return trim(v)
def scale(a,c):return trim([mul(x,c) for x in a])
def diff(a):return trim([a[i] if i&1 else 0 for i in range(1,len(a))])
def ev(a,x):
    r=0
    for t in reversed(a):r=mul(r,x)^t
    return r
def shift(a,b):
    v=list(a);h=1
    while h<len(v):
        for i in range(len(v)):
            if i&h:v[i^h]^=mul(b,v[i])
        b=mul(b,b);h*=2
    return v
def divmodp(a,b):
    assert b and b[-1]
    a=list(a)
    out=[0]*(len(a)-len(b)+1)
    t=inv(b[-1])
    for i in range(len(out)-1,-1,-1):
        x=out[i]=mul(t,a[i+len(b)-1])
        for j,y in enumerate(b):a[i+j]^=mul(x,y)
    return trim(out),trim(a)
def mod(a,b):return divmodp(a,b)[1]
def exact(a,b):
    q,r=divmodp(a,b);assert not r
    return q
def gcd(a,b):
    while b:a,b=b,mod(a,b)
    return scale(a,inv(a[-1]))
def recip(a,b):
    h,g=mod(a,b),b
    u,v=[1],[]
    while g:
        q,r=divmodp(h,g)
        h,g=g,r;u,v=v,add(u,times(q,v))
    assert len(h)==1
    return mod(scale(u,inv(h[0])),b)
def prod(xs):
    a=[1]
    for x in xs:a=times(a,[x,1])
    return a
def mr(a,b,g):return mod(times(a,b),g)
def tr(a,g):return val(mr(a,diff(g),g),len(g)-2)
def vax(a,b,f):
    if f:
        for i,z in enumerate(b):a[i]^=mul(z,f)
def rank(s,n=35):
    a=[s[i:i+n] for i in range(n)]
    for i in range(n):
        t=next((j for j in range(i,n) if a[j][i]),None)
        if t is None:return i
        a[t],a[i]=a[i],a[t]
        f=inv(a[i][i])
        for j in range(i+1,n):vax(a[j],a[i],mul(f,a[j][i]))
    return n
def inverse_h(s,k):
    a=[s[i:i+k]+[int(j==i) for j in range(k)] for i in range(k)]
    for i in range(k):
        j=next(j for j in range(i,k) if a[j][i])
        a[j],a[i]=a[i],a[j]
        f=inv(a[i][i]);a[i]=[mul(f,v) for v in a[i]]
        for j in range(k):
            if i!=j:vax(a[j],a[i],a[j][i])
    return [v[k:] for v in a]

def monic(s):
    k=rank(s)
    rhs=[root(s[2*i])^s[i+35] for i in range(k)]
    return [dot(row,rhs) for row in inverse_h(s,k)]+[0]*(35-k)+[1]
def grow(weighted,u):
    """35 weighted low moments and U determine all 62. No tags."""
    assert len(weighted)==35 and len(u)==36 and u[35]==1
    t=weighted.copy()
    for j in range(27):
        t.append(root(t[2*j+8]^t[2*j+1]^mul(3331,t[2*j]))^dot(u[:35],t[j:j+35]))
    return t

def stairs(s):
    """Find d_1...d_8 and triangular relations by at most k+8 column tests.
    Each r(a,b)=lambda(X^(a+i) Y^b), i<k. Uses the moment shift on Hankel coordinates.
    """
    assert len(s)==70
    k=rank(s)
    if not k:return 0,[],[],0
    h=inverse_h(s,k)
    n=max(8,k)
    def advance(v):
        c=[dot(row,v) for row in h]
        return v[1:]+[dot(c,s[k:2*k])]
    def full(v):
        w=v.copy()
        for i in range(n-k):v=advance(v);w.append(v[-1])
        return w
    def step(v):
        z=v[:k];one=advance(z);p=one
        for _ in range(7):p=advance(p)
        return full([a^b for a,b in zip(p,one)])
    piv={}
    def insert(v,key):
        row=v.copy()
        q={key:1}
        for j,x in enumerate(row):
            if not x:continue
            if j not in piv:
                y=inv(x)
                piv[j]=([mul(y,t) for t in row],{p:mul(y,t) for p,t in q.items()})
                return None
            vec,rem=piv[j];vax(row,vec,x)
            for p,f in rem.items():q[p]=q.get(p,0)^mul(x,f)
        return {p:f for p,f in q.items() if f}
    w=[s[:n]]
    scalar=[];rel=[];count=0
    for a in range(8):
        cur=[]
        for b in range(k+1):
            if a==0 and b>=len(w):w.append(step(w[-1]))
            v=[]
            for i in range(a,k+a):
                if i<n:v.append(w[b][i])
                else:v.append(w[b+1][i-8]^w[b][i-7])
            q=insert(v,(a,b))
            count+=1
            if q is not None:
                assert q[a,b]==1
                rel.append(q);scalar.append(cur)
                if a==0:
                    # In case the next leading degree equals d_1.
                    col=[0]*n
                    for (_,j),c in q.items():
                        if j<b:vax(col,w[j+1],c)
                    w.append(col)
                break
            cur.append(v[0])
        else:raise AssertionError
        if not cur:break
    assert len(piv)==sum(map(len,scalar))==k
    assert count<=k+8
    return k,rel,scalar,count

def stratify(rel,scalar):
    """Only relation polynomials and the k scalar staircase entries go beyond this cut."""
    if not rel:return {}
    g=[]
    for a,q in enumerate(rel):
        n=len(scalar[a])
        g.append([q.get((a,b),0) for b in range(n+1)])
    if len(g)==8 and g[-1]!=[1]:
        g.append([1])
        rel=rel+[{(8,0):1,(1,0):1,(0,1):1}]
    assert g[-1]==[1]
    layers={}
    for m in range(1,len(g)):
        c=exact(g[m-1],g[m])
        if c==[1]:continue
        a=recip(g[m],c)
        d=[]
        for j in range(m):
            row=[rel[m].get((j,i),0) for i in range(len(g[0]))]
            d.append(mr(trim(row),a,c))
        layers[m]=(c,d,[])
    # r[a] are raw (not centered) moments over the exact-multiplicity strata.
    for a,w in enumerate(scalar):
        if not w:break
        v=w.copy()
        for m,(c,d,r) in layers.items():
            if m>a:continue
            p=[]
            for j in range(m):p=add(p,mr(d[j],r[a-m+j],c))
            r.append(p)
            for j in range(len(v)):
                v[j]^=tr(p,c)
                p=mod([0]+p,c)
        e=g[a];ne=len(e)-1
        assert ne==len(v)
        numerator=[dot(e[i+1:],v[:ne-i]) for i in range(ne)]
        h=mr(trim(numerator),recip(diff(e),e),e)
        for m,(c,d,r) in layers.items():
            if m>a:r.append(mod(h,c))
    output={}
    for m,(c,d,r) in layers.items():
        v=[]
        for i in range(m):
            t=r[m-1-i]
            for j in range(i+1,m):t=add(t,mr(d[j],r[j-i-1],c))
            v.append(t)
        output[m]=(c,d,v)
    return output

def recover(layers):
    """Trace recovery with no prefix list, rank input or parent polynomials."""
    s=[0]*70
    for m,(c,d,v) in layers.items():
        r=[]
        for i in range(70):
            z=v[m-1-i] if i<m else []
            for j in range(1,min(i,m)+1):z=add(z,mr(d[m-j],r[i-j],c))
            r.append(z)
            s[i]^=tr(z,c)
    return s


L8=[0,1]+[0]*6+[1]

def pack(v):
    assert len(v)==70 and all(0<=a<4096 for a in v)
    return sum(a<<(12*j) for j,a in enumerate(v)).to_bytes(105,'little')
def unpack(b):
    assert len(b)==105
    data=int.from_bytes(b,'little')
    return [(data>>(12*i))&4095 for i in range(70)]

def center(coeff,cu,h):
    """Translate a polynomial over K[W]/h by cu+beta W."""
    out=[mod(f,h) for f in coeff]
    s=[cu,70]
    n=1
    while n<len(out):
        for i in range(len(out)):
            if i&n:out[i^n]=add(out[i^n],mr(out[i],s,h))
        s=mr(s,s,h);n*=2
    return out

def crt(parts):
    g=[1];a=[];b=[]
    for h,v,z in parts:
        r=recip(g,h)
        a=add(a,times(g,mr(add(v,a),r,h)))
        b=add(b,times(g,mr(add(z,b),r,h)))
        g=times(g,h)
    return g,a,b

def compact(layers):
    """840-bit cut. 64 public outer keys and gcd over W^8+W. No scan of 512 keys."""
    pad=35-sum(m*(len(c)-1) for m,(c,_,_) in layers.items())
    left=[];right=[]
    for u in range(64):
        base=EL[u<<6];b=psi(base)
        parts=[];m0=0
        for m,(c,d,v) in layers.items():
            h=gcd(shift(c,b),L8)
            if h==[1]:continue
            if u==0 and not h[0]:m0=m
            x=center([shift(p,b) for p in d]+[[1]],base,h)
            n=center([shift(p,b) for p in v],base,h)
            parts.append((m,h,x,n))
        mx=max([m for m,_,_,_ in parts]+[m0+pad if u==0 else 0])
        f=[1];P=[];T=[]
        for j in range(1,mx+1):
            pieces=[(h,x[m-j],n[m-j]) for m,h,x,n in parts if m>=j]
            if u==0 and m0<j<=m0+pad:pieces.append(([0,1],[],[]))
            g,a,b=crt(pieces)
            f=times(f,g)
            for i in range(len(g)-1):
                P.append(CO[val(a,i)]);T.append(CO[val(b,i)])
        assert len(P)==len(f)-1 and all(i<8 for i in P) and all(CO[i]<8 for i in f)
        left.extend((u<<6)^(CO[x]<<3)^p for x,p in zip(f[:-1],P,strict=True))
        right.extend(T)
    return pack(left+right)

def read_compact(buf):
    """Read only the 105 bytes. Evaluate 8 public constants per nonempty outer key."""
    data=unpack(buf)
    i=0;left=[];right=[]
    while i<35:
        u=data[i]>>6;j=i+1
        while j<35 and data[j]>>6==u:j+=1
        f=[EL[(a>>3)&7] for a in data[i:j]]+[1]
        z=[0]*8
        for v in range(8):
            while not ev(f,EL[v]):
                f=exact(f,[EL[v],1]);z[v]+=1
        assert f==[1]
        pol=[[] for _ in range(8)];num=[[] for _ in range(8)]
        t=i
        for r in range(1,max(z)+1):
            l=sum(m>=r for m in z)
            a=[EL[data[h]&7] for h in range(t,t+l)]
            b=[EL[data[35+h]] for h in range(t,t+l)]
            t+=l
            for v in range(8):
                if z[v]>=r:
                    pol[v].append(ev(a,EL[v]));num[v].append(ev(b,EL[v]))
        assert t==j
        for v in range(8):
            left.extend((u<<6)^(v<<3)^CO[x] for x in reversed(pol[v]))
            right.extend(CO[x] for x in reversed(num[v]))
        i=j
    return pack(left+right)


def parsed(buf,h):
    words=unpack(buf);start=0;mask=4095^((1<<(12-h))-1)
    while start<35:
        p=words[start]&mask;stop=start+1
        while stop<35 and words[stop]&mask==p:stop+=1
        d=[EL[x^p] for x in words[start:stop]]+[1]
        n=[EL[x] for x in words[35+start:35+stop]]
        yield p,d,n
        start=stop
def merge9(buf):
    parts={}
    for prefix,d,n in parsed(buf,9):
        q=prefix&4032;x=EL[prefix^q]
        b,a=shift(d,x),shift(n,x)
        u,v=parts.get(q,([1],[]))
        parts[q]=times(u,b),add(times(v,b),times(u,a))
    loc=[];num=[]
    for q,(d,n) in parts.items():
        assert all(CO[x]<64 for x in d)
        loc.extend(q^CO[x] for x in d[:-1])
        num.extend(CO[val(n,i)] for i in range(len(d)-1))
    return pack(loc+num)
def moments6(buf):
    s=[0]*70
    for p,d,n in parsed(buf,6):
        # Untranslate the pair before expanding the rational function at infinity.
        d=shift(d,EL[p]);n=shift(n,EL[p]);m=len(n)
        w=[]
        for i in range(70):
            z=val(n,m-1-i)
            for j in range(1,min(m,i)+1):z^=mul(d[m-j],w[i-j])
            s[i]^=z
            w.append(z)
    return s

