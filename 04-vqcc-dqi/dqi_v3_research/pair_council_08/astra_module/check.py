# SPDX-License-Identifier: Apache-2.0
"""Council 8, astra_module. Only the guard runs this script. No external controls."""
from pathlib import Path
from collections import Counter
import json, sys, struct, hashlib
import numpy as np
import psutil

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
R7=BASE/'pair_council_07'
R2=BASE/'pair_council_02'
sys.path[:0]=[str(R7/'synthesis'),str(R2/'chair')]
from algebra import (EL, CO, E, L, mul, inv, pw, psi, ev, mod, times, scale, diff,
                     recip, gcd, exact, shift, prod, trim, add, val, mr, pack, parsed)
from boolean import Circuit, bits

def readj(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))['VERIFIED']
def digest(x):
    return hashlib.sha256(memoryview(x)).hexdigest()

def suite():
    h=readj(R7/'receipts'/'pencil.json')
    out=[]
    for f,key in [('moments','sha_input'),('direct9','sha_h9')]:
        x=np.load(R7/'tmp'/(f+'.npy'),mmap_mode='r',allow_pickle=False)
        assert x.dtype==np.uint16 and x.shape==(116993,70) and digest(x)==h[key]
        out.append(x)
    return out

# A truncated reciprocal needs only previously computed terms because 1/W = W*(1/W)^2.
def reciprocal(a):
    b=[inv(a[0])]
    for i in range(1,len(a)):
        z=0
        for j in range(1+i//2):
            z^=mul(a[i-2*j],mul(b[j],b[j]))
        b.append(z)
    return b

def tape(s):
    """Only moments. Leading zero pairs, then one nonzero marker per quotient."""
    out=[]
    while any(s):
        h=next(i+1 for i,c in enumerate(s) if c)
        assert 2*h<=len(s)
        b=reciprocal(s[h-1:])
        out += [(b[0],b[1])] + [(0,c) for c in b[2:h+1]]
        s=b[h+1:]
    return [(0,0)]*(len(s)//2)+out

def blocks(t):
    q=[]
    for a,b in t:
        if a:q.append([a])
        if q:q[-1].append(b)
        else:assert b==0
    return q

def untape(t):
    q=blocks(t)
    s=[0]*(70-2*sum(len(p)-1 for p in q))
    for p in reversed(q):s=[0]*(len(p)-2)+reciprocal(p+s)
    return s

def site(q,x):
    a,b=1,0
    for p in q:
        u=p[0]
        for c in p[1:]:u=mul(u,x)^c
        a,b=mul(a,u)^b,a
    return a,b

def interpolate(ys,values):
    f=prod(ys)
    acc=[]
    for y,v in zip(ys,values,strict=True):
        if v:
            g=exact(f,[y,1])
            acc=add(acc,scale(g,mul(v,inv(ev(g,y)))))
    return acc

def trace_poly_mod(f):
    # T(Z)=sum_{r=0}^3 Z^(8^r); at most nine modular squarings.
    a=mod([0,1],f);out=a
    for _ in range(3):
        for _ in range(3):a=mr(a,a,f)
        out=add(out,a)
    return out

def first_two(q):
    """A fixed grid, not the roots. Three public interpolations; no global D or N."""
    ys=[];ff=[];uu=[];vv=[]
    for i in range(36):
        y=psi(EL[i<<3])
        f,u,v=1,0,0
        for j in range(8):
            x=EL[(i<<3)+j]
            a,_=site(q,x)
            f,u,v=mul(a,f),mul(a,u)^f,mul(a,v)^mul(x,f)
        ys.append(y);ff.append(f);uu.append(u);vv.append(v)
    f=interpolate(ys,ff)
    k=len(f)-1
    assert k==sum(len(p)-1 for p in q)
    f=scale(f,inv(f[-1]))
    u=interpolate(ys[:30],uu[:30]);v=interpolate(ys[:30],vv[:30])
    assert len(u)-1<=(7*k-7)//8 and len(v)-1<=(7*k-6)//8
    for i in range(30,36):
        assert (ev(u,ys[i]),ev(v,ys[i]))==(uu[i],vv[i])
    G=[]
    while f!=[1]:
        g=gcd(f,trace_poly_mod(f))
        assert len(g)>1 and len(G)<8
        G.append(g);f=exact(f,g)
    G+=[[1]]*(9-len(G))
    h=exact(G[0],G[1])
    assert gcd(u,h)==[1] and not mod(u,G[1]) and not mod(v,G[1])
    p=mr(v,recip(u,h),h) if h!=[1] else []
    c=times(G[1],p)
    assert len(c)<len(G[0])
    return G,c

def trace_bit_mod(g,c):
    a=mod([0,c],g)
    t=a
    for _ in range(11):
        a=mr(a,a,g);t=add(t,a)
    return t

def split_labels(g):
    # At most 12 public binary coordinate tests. Only occupied branches are visited on CPU.
    bag=[g] if len(g)>1 else []
    for bit in range(12):
        if all(len(h)==2 for h in bag):break
        parts=[]
        for h in bag:
            if len(h)==2:parts.append(h);continue
            u=gcd(h,trace_bit_mod(h,1<<bit))
            if len(u)>1:parts.append(u)
            if u!=h:parts.append(exact(h,u))
        bag=parts
    assert all(len(h)==2 for h in bag)
    return [h[0] for h in bag]

# Inverse of Y restricted to the aligned complement of GF(8). Binary linear map.
def make_section():
    table={}
    for i in range(9):
        x=EL[8<<i];y=psi(x);p=8<<i
        while y:
            j=y.bit_length()-1
            if j not in table:table[j]=(y,p);break
            yy,pp=table[j];y^=yy;p^=pp
    assert len(table)==9
    return table
SECTION=make_section()
def aligned(y):
    p=0
    while y:
        yy,pp=SECTION[y.bit_length()-1];y^=yy;p^=pp
    return p

def fiber(q,y):
    # Differentiation commutes with the recurrence, not with reduction mod X^8+X+y.
    t=[y,1,0,0,0,0,0,0,1]
    a,b,da,db=[1],[],[],[]
    for block in q:
        p=block[::-1]
        r,dr=mod(p,t),mod(diff(p),t)
        a,b,da,db=(add(mr(r,a,t),b),a,add(add(mr(dr,a,t),mr(r,da,t)),db),da)
    d=gcd(a,t)
    n=mr(diff(d),recip(mr(b,da,d),d),d)
    assert gcd(d,n)==[1]
    return d,n

def forward(s):
    t=tape(s);assert untape(t)==s
    q=blocks(t)
    G,c=first_two(q)
    k=sum(len(h)-1 for h in G)
    left=[0]*(35-k);right=left.copy()
    profile=[];cancellations=0
    for p,y in sorted((aligned(y),y) for y in split_labels(G[0])):
        d,n=fiber(q,y);m=len(d)-1
        assert m==sum(ev(g,y)==0 for g in G) and 1<=m<=8
        assert not mod([ev(c,y),ev(G[1],y)],d)
        if m==1:assert ev(G[1],y) and ev(c,y)==mul(ev(G[1],y),d[0])
        else:assert not ev(c,y) and not ev(G[1],y)
        cancellations+=int(len(n)<m)
        profile.append(m)
        d=shift(d,EL[p]);n=shift(n,EL[p])
        assert all(CO[x]<8 for x in d)
        left.extend(p|CO[x] for x in d[:-1])
        right.extend(CO[val(n,i)] for i in range(m))
    assert len(left)==len(right)==35
    return left+right, t, G, c, profile, cancellations

def restore(words):
    # Only the 840-bit boundary. Grouping by p=0 includes all padding.
    mixed=[0]*70
    for p,d,n in parsed(pack(words),9):
        m=len(d)-1;a=shift(d,EL[p]);b=shift(n,EL[p])
        raw=[]
        for i in range(8):
            s=val(b,m-1-i)
            for j in range(1,min(m,i)+1):s^=mul(a[m-j],raw[i-j])
            raw.append(s)
        y=psi(EL[p]);r=1
        for i in range(0,70,8):
            for j in range(min(8,70-i)):mixed[i+j]^=mul(raw[j],r)
            r=mul(r,y)
    for i in range(8,70):
        b=i//8
        for j in range(b):
            if (j&b)==j:mixed[i]^=mixed[i-7*(b-j)]
    return mixed

def witnesses():
    # Synthetic, deterministic local fixtures. Their individual x,g never enter forward.
    shapes=[[],[1]*35,[8,8,8,8,3],list(range(1,8))+[7],[2],[3,2],[7],[1,1,1,2,4,5],[1]*33+[2]]
    for i,shape in enumerate(shapes):
        for lagrange in ([False,True] if shape else [False]):
            src=[];expected=[]
            for j,m in enumerate(shape):
                # Include y=0 with nonzero real suffixes when possible.
                p=0 if j==0 and m<=7 else ((j+1)*11)<<3
                xs=[EL[p+(r if p else r+1)] for r in range(m)]
                ds=prod(xs);ns=[]
                for l,x in enumerate(xs):
                    g=1 if l<2 else 1+(l*37+5*j)%4095
                    src.append((x,g))
                expected.append((p,ds))
            if lagrange:
                src=[(x,inv(ev(diff(prod([u for u,_ in src])),x))) for x,_ in src]
            assert len(src)==len(set(x for x,g in src)) and all(x and g for x,g in src)
            s=[0]*70;dct=dict(src)
            for x,g in src:
                for j in range(70):s[j]^=g;g=mul(g,x)
            a=[0]*(35-len(src));b=a.copy()
            for p,d in sorted(expected):
                n=[]
                for x,g in dct.items():
                    if CO[x]&4088==p:n=add(n,scale(exact(d,[x,1]),g))
                a.extend(p|CO[t] for t in shift(d,EL[p])[:-1])
                n=shift(n,EL[p])
                b.extend(CO[val(n,l)] for l in range(len(d)-1))
            yield s,a+b

def small(s,ref):
    idx=sorted(set(list(range(16))+list(range(102400,102446))+[116992-i for i in range(6)]))
    rows=[(s[i].tolist(),ref[i].tolist()) for i in idx]
    news=list(witnesses())
    shape=Counter();ranks=set();first=set();nulls=0;z=0;sha=hashlib.sha256()
    for x,target in rows+news:
        out,t,G,c,ms,zeros=forward(x)
        assert out==target and restore(out)==x
        assert tape(restore(out))==t
        shape[tuple(sorted(ms,reverse=True))]+=1
        ranks.add(sum(ms));nulls+=zeros
        first.add(len(blocks(t)[0])-1 if blocks(t) else 0)
        z+=int(bool(ms) and out[35-sum(ms)]<8)
        sha.update(pack(out));sha.update(pack([a for pair in t for a in pair]))
        sha.update(json.dumps([G,c],separators=(',',':')).encode())
    assert ranks==set(range(36)) and shape[tuple([1]*35)] and shape[(8,8,8,8,3)]
    assert z and nulls and 35 in first
    return dict(local_indices=idx,fixture_count=len(rows),constructed=len(news),total=len(rows+news),
                ranks=sorted(ranks),first_quotient_degrees=sorted(first),group_cancellations=nulls,real_zero_prefix_cases=z,
                k35_distinct=shape[tuple([1]*35)],full_fibers_88883=shape[(8,8,8,8,3)],
                d2_positive=sum(n for a,n in shape.items() if a and a[0]>=2),
                sha_h9_tape_relations=sha.hexdigest(),mismatches=0)

if __name__=="__main__":
    s,ref=suite()
    print(small(s,ref),flush=True)

