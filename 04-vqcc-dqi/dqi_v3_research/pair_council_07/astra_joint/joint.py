# SPDX-License-Identifier: Apache-2.0
"""Word reference for the two-level moment pencil. No locator or numerator at the root.

The only accepted data at the top are 70 field words. At either lower cut
the only accepted data are 105 bytes. No support input or hidden metadata.
"""
import numpy as np

def slow(x,y):
    z=0
    while y:
        if y&1:z^=x
        x=(x<<1)^(0x1053 if x&2048 else 0)
        y>>=1
    return z

EXP=[1]
for _ in range(4094):EXP.append(slow(EXP[-1],2))
assert len(set(EXP))==4095 and slow(EXP[-1],2)==1
LOG=[8190]*4096
for i,x in enumerate(EXP):LOG[x]=i
EXP=EXP*2+[0]*8191
L=np.array(LOG,dtype=np.uint16)
E=np.array(EXP,dtype=np.uint16)

def mul(x,y):return EXP[LOG[x]+LOG[y]]
def inv(x):
    assert x
    return EXP[4095-LOG[x]]
def pw(x,j):return EXP[(j*LOG[x])%4095] if x or j==0 else 0
SQ=[mul(x,x) for x in range(4096)]
RT=[pw(x,2048) for x in range(4096)]
assert all(SQ[RT[x]]==x for x in range(4096))

BASIS=[mul(g,pw(937,j)) for g in (1,70,12,mul(12,70)) for j in range(3)]
EL=[0]
for b in BASIS:EL+=[x^b for x in EL]
assert len(set(EL))==4096
CO=[0]*4096
for i,x in enumerate(EL):CO[x]=i
PAR={64:(12,pw(12,64)^12,6),8:(70,pw(70,8)^70,3)}

def dot(a,b):
    v=0
    for x,y in zip(a,b,strict=True):v^=mul(x,y)
    return v

def prod(a,b):
    c=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        if x:
            for j,y in enumerate(b):c[i+j]^=mul(x,y)
    return c

def shift(poly,b):
    """Polynomial translation P(X+b), in ascending coefficient order."""
    out=list(poly)
    t=1
    while t<len(out):
        for i in range(len(out)):
            if i&t:out[i^t]^=mul(b,out[i])
        b=SQ[b]
        t*=2
    return out

def move(seq,b):
    """Transpose of shift. Translate a list of consecutive moments."""
    out=list(seq)
    t=1
    while t<len(out):
        for i in range(len(out)):
            if i&t:out[i]^=mul(b,out[i^t])
        b=SQ[b]
        t*=2
    return out

def series(d,n,count):
    m=len(n)
    assert len(d)==m+1 and d[m]==1
    out=[]
    for i in range(count):
        v=n[m-1-i] if i<m else 0
        for j in range(1,min(i,m)+1):v^=mul(d[m-j],out[i-j])
        out.append(v)
    return out

def solve(seq,*cols):
    """Nonsingular square Hankel, any number of RHS, no leading-minor assumption."""
    n=len(cols[0])
    assert len(seq)>=2*n-1
    a=[seq[i:i+n]+[c[i] for c in cols] for i in range(n)]
    for j in range(n):
        p=next(i for i in range(j,n) if a[i][j])
        a[j],a[p]=a[p],a[j]
        b=a[j];r=inv(b[j])
        for h in range(j,n+len(cols)):b[h]=mul(b[h],r)
        for i,row in enumerate(a):
            if i!=j and row[j]:
                c=row[j]
                for h in range(j,n+len(cols)):row[h]^=mul(c,b[h])
    return tuple([row[n+i] for row in a] for i in range(len(cols)))

def rank_hankel(seq,n):
    # For rank r the first r columns are independent by Vandermonde.
    a=[seq[i:i+n] for i in range(n)]
    for j in range(n):
        p=next((i for i in range(j,n) if a[i][j]),None)
        if p is None:return j
        a[j],a[p]=a[p],a[j]
        b=a[j];r=inv(b[j])
        for i in range(j+1,n):
            row=a[i]
            if row[j]:
                c=mul(r,row[j])
                for h in range(j+1,n):row[h]^=mul(c,b[h])
    return n

def kernels(seq,k):
    return solve(seq,[RT[v] for v in seq[:2*k:2]],[RT[v] for v in seq[1:2*k:2]])

def extend(seq,k,q):
    # For j >= 2k, floor(j/2)+k-1 < j, including k=1.
    a,b=kernels(seq,k)
    t=seq[:2*k].copy()
    for j in range(2*k,2*k+q-1):
        r=j//2
        t.append(SQ[dot(b if j&1 else a,t[r:r+k])])
    return t,a,b

def pencil(t,k,q):
    """Fixed q pencils. Each has k columns, never the degree-k RHS.

    Return q lists, including None at rank k. For nonempty fibers
    the first dependent column provides the monic annihilator of the complement.
    """
    _,delta,_=PAR[q]
    pairs=np.arange(k)
    pos=pairs[:,None]+pairs[None,:]
    lifted=np.asarray([t[i+q]^t[i+1] for i in range(2*k-1)],np.uint16)
    raw=np.asarray(t[:2*k-1],np.uint16)
    scalars=np.asarray([mul(delta,u) for u in EL[:q]],np.uint16)
    mat=(lifted[None,:]^E[L[scalars][:,None]+L[raw]])[:,pos].copy(order='C')
    rows=np.arange(q)
    ranks=np.full(q,k)
    for j in range(k):
        nz=(mat[:,j:,j]!=0)
        piv=nz.argmax(axis=1)+j
        ii=mat[rows,piv,j]
        ranks=np.where((ii==0)&(ranks==k),j,ranks)
        mat[:,j,:],mat[rows,piv,:]=mat[rows,piv,:],mat[:,j,:].copy()
        vv=mat[:,j,j+1:]
        invs=np.where(ii,4095-L[ii],8190).astype(np.uint16)
        vv[:]=E[invs[:,None]+L[vv]]
        if j+1<k:
            mat[:,j+1:,j+1:]^=E[L[mat[:,j+1:,j,None]]+L[vv[:,None,:]]]
    out=[]
    for i,r in enumerate(ranks.tolist()):
        if r==k:
            out.append(None)
            continue
        c=[0]*r+[1]
        for j in range(r-1,-1,-1):
            c[j]=dot(mat[i,j,j+1:r+1].tolist(),c[j+1:])
        out.append(c)
    assert sum(k+1-len(c) for c in out if c is not None)==k
    return out

def compress(seq,c,m,off):
    """Restrict the pencil to c times polynomials of degree below m.

    C cancels the exterior twice in the form and once in the vector.
    The second right hand side removes it without division by a sum of g's.
    """
    size=len(c)
    h=[dot([SQ[x] for x in c],seq[j:j+2*size:2]) for j in range(2*m)]
    t=[dot(c,seq[j:j+size]) for j in range(2*m-1)]
    h=move(h,off)
    t=move(t,off)
    d,p=solve(h,h[m:2*m],t[:m])
    ell=[dot(p,t[j:j+m]) for j in range(m)]
    d.append(1)
    n=[dot(d[i+1:],ell[:m-i]) for i in range(m)]
    return d,n

def divide(seq,q,stats=None,anchored=None):
    """Return all q slots. Inactive ones are the neutral pair ([1],[ ])."""
    r=len(seq)//2
    assert len(seq)==2*r and 0<r<=35
    k=rank_hankel(seq,r)
    gamma,_,_=PAR[q]
    groups=[([1],[]) for _ in range(q)]
    if k:
        if anchored is None:
            v,_,_=extend(seq,k,q)
        else:
            assert q==64 and len(seq)==70
            v=extend_from_packet(seq,k,anchored)
        comps=pencil(v,k,q)
        for i,c in enumerate(comps):
            if c is None:continue
            m=k-len(c)+1
            d,n=compress(seq,c,m,mul(gamma,EL[i]))
            assert all(CO[x]<q for x in d)
            groups[i]=(d,n)
            if stats is not None:
                stats['real_groups']+=1
                stats['max_real']=max(stats['max_real'],m)
                if n[-1]==0:
                    assert any(n)
                    stats['cancellations']+=1
                    stats['max_cancelled']=max(m,stats['max_cancelled'])
    zeros=[0]*(r-k)
    d,n=groups[0]
    groups[0]=(zeros+d,zeros+n)
    assert sum(len(n) for d,n in groups)==r
    return groups

def packet(groups,h):
    w=12-h
    front=[];back=[];prev=-1
    for base,d,n in groups:
        if not n:continue
        assert base>prev and (base&((1<<w)-1))==0
        assert len(d)==len(n)+1 and d[-1]==1 and all(CO[x]<(1<<w) for x in d)
        prev=base
        front.extend(base^CO[x] for x in d[:-1])
        back.extend(CO[x] for x in n)
    assert len(front)==len(back)==35
    return sum(int(x)<<(12*i) for i,x in enumerate(front+back)).to_bytes(105,'little')

def unpack(data,h):
    assert len(data)==105
    u=int.from_bytes(data,'little')
    words=[(u>>(12*i))&4095 for i in range(70)]
    low=(1<<(12-h))-1
    groups=[]
    for loc,num in zip(words[:35],words[35:],strict=True):
        base=loc&~low
        if not groups or base!=groups[-1][0]:
            assert not groups or groups[-1][0]<base
            groups.append((base,[],[]))
        groups[-1][1].append(EL[loc&low])
        groups[-1][2].append(EL[num])
    for _,d,n in groups:d.append(1)
    return groups

def first(s,stats=None):
    assert len(s)==70
    return packet([(i<<6,d,n) for i,(d,n) in enumerate(divide(s,64,stats))],6)

def second(data,stats=None):
    result=[]
    for base,d,n in unpack(data,6):
        seq=series(d,n,2*len(n))
        children=divide(seq,8,stats)
        result.extend((base^(i<<3),dd,nn) for i,(dd,nn) in enumerate(children))
    return packet(result,9)

def merge(data):
    groups=[]
    for label,d,n in unpack(data,9):
        base=label&~63
        w=EL[label&63]
        a,b=shift(d,w),shift(n,w)
        if not groups or groups[-1][0]!=base:
            groups.append((base,a,b))
        else:
            _,e,f=groups[-1]
            groups[-1]=(base,prod(e,a),[x^y for x,y in zip(prod(e,b),prod(f,a),strict=True)])
    return packet(groups,6)

def restore(data,h=6):
    out=[0]*70
    for base,d,n in unpack(data,h):
        t=move(series(d,n,70),EL[base])
        for j,x in enumerate(t):out[j]^=x
    return out


def chart(s):
    """70 moments -> exactly 105 bytes. No rank or exceptional flag is exported."""
    n=35
    assert len(s)==2*n
    k=rank_hankel(s,n)
    rhs=[RT[v] for v in s[1:2*k:2]]
    if k==n:
        b,=solve(s,rhs)
    elif k:
        tail,=solve(s[1:],[v^s[j] for j,v in enumerate(rhs)])
        b=[1]+tail+[0]*(n-k-1)
    else:
        b=[1]+[0]*(n-1)
    d=next(i for i,v in enumerate(b) if v)
    v=s[:2*d:2]+s[n+d:]
    assert len(b)==len(v)==n
    return sum(int(x)<<(12*i) for i,x in enumerate(b+v)).to_bytes(105,'little')

def unchart(data):
    """Inverse on promised records, including d=34. No call to a rank oracle."""
    assert len(data)==105
    n=35
    u=int.from_bytes(data,'little')
    words=[(u>>(12*i))&4095 for i in range(2*n)]
    b,v=words[:n],words[n:]
    d=next(i for i,x in enumerate(b) if x)
    a=inv(b[d])
    s=[0]*(2*n)
    s[:2*d:2]=v[:d]
    s[n+d:]=v[d:]
    for j in range(n-1,d-1,-1):
        s[j+d]=mul(a,RT[s[2*j+1]]^dot(b[d+1:],s[j+d+1:j+n]))
    if d:
        # The anchor at zero implies that d>0 is only possible at full rank.
        y=n&1
        for i in range(d+1,n):y^=mul(SQ[b[i]],s[2*i-1])
        s[2*d-1]=mul(SQ[a],y)
        for j in range(d-2,-1,-1):s[2*j+1]=SQ[dot(b[d:],s[j+d:j+n])]
    return s

def extend_from_packet(s,k,data):
    # Reuse the odd kernel in the packet, even when k<35 and it has degree k.
    # No odd-kernel solve, no degree-k locator and no numerator.
    goal=2*k+63
    if goal<=70:return s.copy()
    u=int.from_bytes(data,'little')
    words=[(u>>(12*i))&4095 for i in range(70)]
    b,h=words[:35],words[35:]
    a,=solve(s,[RT[v] for v in s[:2*k:2]])
    v=s.copy()
    for j in range(70,goal):
        if j==71:
            v.append(SQ[dot(b,h)])
        else:
            vec=b if j&1 else a
            v.append(SQ[dot(vec,v[j//2:j//2+len(vec)])])
    return v

def first_from_packet(data,stats=None):
    s=unchart(data)
    children=divide(s,64,stats,anchored=data)
    return packet([(i<<6,d,n) for i,(d,n) in enumerate(children)],6)
