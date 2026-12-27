# SPDX-License-Identifier: Apache-2.0
"""Mixed-place multiplication over GF(2^12). No field-table dependency."""
from itertools import combinations
from functools import reduce,cache
from operator import xor
from pathlib import Path
import ast,json
ROOT=Path(__file__).resolve().parent
def add(xs):return reduce(xor,xs,0)
def mul(a,b,k=12,m=0x1053):
    v=0
    while b:
        if b&1:v^=a
        b>>=1; a<<=1
        if a>>k:a^=m
    return v
def pw(a,n,M=mul):
    b=1
    while n:
        if n&1:b=M(b,a)
        n>>=1; a=M(a,a)
    return b
def dot(x,m):return (x&m).bit_count()&1
def act(cols,x):return add(w for i,w in enumerate(cols) if (x>>i)&1)
def rows(cols,h):return [sum(((c>>j)&1)<<i for i,c in enumerate(cols)) for j in range(h)]
def gauss(seq):
    b={}
    for v,w in seq:
        while v:
            k=v.bit_length()-1
            if k not in b:
                b[k]=(v,w);break
            x,y=b[k];v^=x;w^=y
        else:assert not w,('inconsistent',w)
    return b
def red(b,v):
    w=0
    while v:
        k=v.bit_length()-1
        if k not in b:raise ValueError(v)
        x,y=b[k];v^=x;w^=y
    return w
def independent(seq):
    b={}
    for v in seq:
        x=v
        while x:
            k=x.bit_length()-1
            if k not in b:
                b[k]=x;yield v;break
            x^=b[k]
def rank(seq):return len(list(independent(seq)))
def choose_pairs(forms,needs):
    selected=[]; b={}
    for x,y in forms:
        v=wedge(x,y); w=1<<len(selected)
        while v:
            k=v.bit_length()-1
            if k not in b:
                b[k]=v,w;selected.append((x,y));break
            a,c=b[k];v^=a;w^=c
    coef=rows([red(b,s) for s in needs],len(selected))
    return [(x,y,c) for (x,y),c in zip(selected,coef) if c]
def wedge(x,y):
    # full, padded alternating matrix
    return add(((y if (x>>i)&1 else 0)^(x if (y>>i)&1 else 0))<<(24*i) for i in range(max(x.bit_length(),y.bit_length())))
def mat_rank(v,n=12):return rank((v>>(24*i))&((1<<n)-1) for i in range(n))
def coords(theta,w):
    cols=[mul(pw(theta,i),c) for i in range(6) for c in (1,w)]
    b=gauss((v,1<<i) for i,v in enumerate(cols))
    return [red(b,1<<i) for i in range(12)]
M4=lambda a,b:mul(a,b,2,7)
M16=lambda a,b:mul(a,b,4,0x13)
def emb(a):return (a&1)^(6 if a&2 else 0)
@cache
def leaf(k):
    if k==2:
        # (x0+y0)(x1+y1), (x0+y1)(x1+y0+y1) -- use direct search below
        for a,b,c,d in __import__('itertools').product(range(1,4),repeat=4):
            if all(dot(x,a)*dot(y,d)^dot(x,c)*dot(y,b)==(M4(x,y)&1) for x in range(4) for y in range(4)):
                t=[(a,b,c,d,1)];break
        for a,b,c,d in __import__('itertools').product(range(1,4),repeat=4):
            if all(dot(x,a)*dot(y,d)^dot(x,c)*dot(y,b)==(M4(x,y)>>1) for x in range(4) for y in range(4)):
                t.append((a,b,c,d,2));break
    else:
        assert k==4
        # The supplied Apache-2.0 rank-five leaf is tested independently here.
        t=ast.literal_eval(next(e.value for e in ast.parse((ROOT/'polarized_gf16_kernels.py').read_text()).body if isinstance(e,ast.Assign) and getattr(e.targets[0],'id',None)=='CROSS_GF16_5'))
    out=[(a|(b<<k),c|(d<<k),w) for a,b,c,d,w in t]
    for side in range(2):
        terms=[((a>>(k*side))%2**k,(c>>(k*side))%2**k,w) for a,c,w in out[:len(t)]]
        eq=[add(wedge(a,c) for a,c,w in terms if w>>i&1) for i in range(k)]
        # Find a decomposable basis of the unary component span, without a lookup table.
        sp=set(act(eq,x) for x in range(1,1<<k))
        can=choose_pairs(((a,c) for a,c in combinations(range(1,1<<k),2) if wedge(a,c) in sp),eq)
        assert len(can)=={2:1,4:4}[k]
        out.extend((a<<(k*side),c<<(k*side),w) for a,c,w in can)
    for x in range(1<<k):
        for y in range(1<<k):
            z=x|y<<k
            assert act(evaluate(out,2*k),z)^value(out,z)==(M4 if k==2 else M16)(x,y)
    return out
def evaluate(t,n):return [value(t,1<<i) for i in range(n)]
def value(t,z):return add(w for l,r,w in t if dot(l,z) and dot(r,z))
def lift(theta=2,places=(2,4,8)):
    # 5 rational places plus three degree-two places of GF4, total degree 11.
    w=next(i for i in range(2,4096) if mul(i,i)^i==1)
    poly=coords(theta,w)
    assert len(set(z for x in places for z in (x,pw(x,4,M16))))==6
    def at(x,p):
        if p is None:return (x>>10)&3
        M=M4 if p<0 else M16
        s=0
        for j in reversed(range(6)):
            c=(x>>(2*j))&3
            s=M(s,~p if p<0 else p)^(c if p<0 else emb(c))
        return s
    forms=[rows([at(c,p) for c in poly],k) for k,p in [(2,~i) for i in range(4)]+[(2,None)]+[(4,x) for x in places]]
    # Determine the linear output projection by all 144 products of basis vectors.
    def products(i,j):
        o=0;z=0
        for f in forms:
            a=sum(((v>>i)&1)<<u for u,v in enumerate(f))
            b=sum(((v>>j)&1)<<u for u,v in enumerate(f))
            z|=(M4 if len(f)==2 else M16)(a,b)<<o
            o+=len(f)
        return z
    lut=gauss((products(i,j),mul(1<<i,1<<j)) for i in range(12) for j in range(12))
    assert len(lut)==22
    t=[[],[],[]];o=0
    for f in forms:
        k=len(f);a=f+[v<<12 for v in f];nr=2 if k==2 else 5
        for j,(l,r,w) in enumerate(leaf(k)):
            t[0 if j<nr else (1 if j<nr+(1 if k==2 else 4) else 2)].append((act(a,l),act(a,r),red(lut,w<<o)))
        o+=k
    return t,forms
def check(t):
    col=evaluate(t,24)
    assert all(l!=r and l and r and w for l,r,w in t)
    for i,j in combinations(range(24),2):
        assert value(t,1<<i|1<<j)^col[i]^col[j]==(mul(1<<i,1<<(j-12)) if i<12<=j else 0)
    return col
def stats(t):
    eq=[add(wedge(l,r) for l,r,w in t if w>>i&1) for i in range(12)]
    return dict(span=rank(eq),rank_histogram=dict(__import__('collections').Counter(mat_rank(act(eq,j)) for j in range(1,4096))))
def main():
    choices=[]
    for j in range(2,16):
        if pw(j,4,M16)!=j and j not in [pw(x,4,M16) for x in choices]:choices.append(j)
    t,f=lift(2,tuple(choices[:3])); allterms=sum(t,[])
    lin=check(allterms)
    assert list(map(len,t))==[25,17,17]
    a=stats(t[1]);b=stats([(l>>12,r>>12,w) for l,r,w in t[2]])
    doc=dict(theta=2,places=choices[:3],forms=f,cross=t[0],x=t[1],y=t[2],linear=lin,stats_x=a,stats_y=b)
    print('mixed CRT',list(map(len,t)),choices[:3],a,b)
    (ROOT/'mixed.json').write_text(json.dumps(doc,indent=2))
    print('Exact ANF verified over 24 variables + arbitrary dirty XOR accumulator.')
if __name__=='__main__':main()
