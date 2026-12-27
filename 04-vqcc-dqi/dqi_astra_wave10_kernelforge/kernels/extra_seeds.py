# SPDX-License-Identifier: Apache-2.0
"""Independent CRT, quadratic Karatsuba, elliptic and coupled interpolation seeds."""
from pathlib import Path
from seeds import mul,power,twist
from span import xor
from itertools import combinations
from functools import cache
folder=Path(__file__).parent/'extra'
folder.mkdir(exist_ok=True)
def save(name,t):
    pair=name.startswith('wr')
    assert all(a and b and w for a,b,w in t)
    for i in range(12):
        for j in range(12):
            z=mul(1<<i,1<<j)
            if pair:z|=mul(z,1<<j)<<12
            assert xor(w for a,b,w in t if (a>>i)&(b>>j)&1)==z
    print(name,len(t),flush=True)
    (folder/(name+'.dat')).write_bytes(''.join(f'{a} {b} {w}\n' for a,b,w in t).encode())
def inv(mat):
    n=len(mat)
    B=[list(row)+[int(i==j) for j in range(n)] for i,row in enumerate(mat)]
    for j in range(n):
        k=next((k for k in range(j,n) if B[k][j]),None)
        if k is None:raise ValueError
        B[k],B[j]=B[j],B[k]
        w=power(B[j][j],4094)
        B[j]=[mul(w,a) for a in B[j]]
        for k in range(n):
            if k!=j:B[k]=[x^mul(B[k][j],y) for x,y in zip(B[k],B[j])]
    return [v[n:] for v in B]
def dot(a,b):return xor(mul(x,y) for x,y in zip(a,b,strict=True))
def decode(cols):
    D={}
    for i,z in enumerate(cols):
        m=1<<i
        while z:
            p=z.bit_length()
            if p not in D:D[p]=(z,m);break
            x,y=D[p];z^=x;m^=y
        else:raise ValueError
    def apply(z):
        r=0
        while z:
            x,y=D[z.bit_length()];z^=x;r^=y
        return r
    return apply
def table(B,alpha):
    coords=decode([mul(x,y) for x in alpha for y in B])
    def ev(p):
        col=[mul(x,y) for x in p for y in B]
        return [xor(v for j,v in enumerate(col) if coords(1<<i)>>j&1) for i in range(12)]
    return ev
def p1(t,n):return [power(t,j) for j in range(n)] if t is not None else [0]*(n-1)+[1]
def ec(t,n):
    if t is None:return [0]*(n-1)+[1]
    x,y=t
    return [1]+[mul(y,power(x,(i-3)//2)) if i&1 else power(x,i//2) for i in range(2,n+1)]
def weights(phi,pts,out):
    M=inv([phi(u,len(pts)) for u in pts])
    return [dot(row,out) for row in zip(*M)]
F8=[i for i in range(4096) if power(i,8)==i]
F16=[i for i in range(4096) if power(i,16)==i]
u=next(i for i in F8 if mul(i,mul(i,i))==i^1)
v=next(i for i in F16 if mul(i,i)==i^1)
h=next(i for i in F16 if power(i,4)!=i)
B8=[1,u,mul(u,u)]
B16=[1,v,h,mul(v,h)]
@cache
def leaf(B):
    if len(B)==1:return [(1,1)]
    if len(B)==4:
        res=[]
        for m,j in leaf(B[:2]):
            for x,w in ((m,1^h),(m<<2,mul(h,h)^h),(m^(m<<2),h)):
                res.append((x,mul(j,w)))
        return res
    return [(1<<i,mul(x,xor(B))) for i,x in enumerate(B)]+[((1<<i)^(1<<j),mul(B[i],B[j])) for j,i in combinations(range(len(B)),2)]
def ordinary(B,aa,bb,w):
    f=decode(B)
    def m(c,M):return sum(((M&f(x)).bit_count()&1)<<j for j,x in enumerate(c))
    return [(m(aa,a),m(bb,a),mul(z,w)) for a,z in leaf(tuple(B))]
def build16():
    alpha=p1(2,3);ev=table(B16,alpha)
    pts=[None,0,1,v,h];terms=[]
    for p,w in zip(pts,weights(p1,pts,p1(2,5))):
        x=ev(p1(p,3));terms+=ordinary(B16,x,x,w)
    save('gf16crt',terms)
    t=[]
    for j in range(3):
        x=ev([int(j==i) for i in range(3)])
        t+=ordinary(B16,x,x,mul(alpha[j],xor(alpha)))
        for k in range(j):
            x=ev([int(i in (j,k)) for i in range(3)])
            t+=ordinary(B16,x,x,mul(alpha[j],alpha[k]))
    save('kara3x4',t)
def ep(x,y):return mul(y,y)^mul(x,y)==power(x,3)^mul(x,x)^1
def build_ec():
    pts=[None]+[(x,y) for x in F8 for y in F8 if ep(x,y)]
    for x in range(2,4096):
        y=next((i for i in range(4096) if ep(x,i)),None)
        if y is None:continue
        try:ev=table(B8,ec((x,y),4));break
        except ValueError:pass
    for A in combinations(pts,8):
        try:ws=weights(ec,A,ec((x,y),8));break
        except ValueError:pass
    t=[]
    for p,w in zip(A,ws):
        val=ev(ec(p,4));t+=ordinary(B8,val,val,w)
    save('gf8ec',t)
def coupled():
    # The 10th datum is the derivative at 0 of P Q^2.
    ev=table(B8,p1(2,4))
    def jets(p,n):return [int(j==1) for j in range(n)] if p=='jet' else p1(p,n)
    def trace(x):return x^power(x,2)^power(x,4)
    def mask(x,L):return sum(trace(mul(x,c))<<i for i,c in enumerate(L))
    pts=[None]+F8+['jet'];sq=weights(jets,pts,p1(2,10))
    for k in range(6):
        common=([None]+F8)[k:]+([None]+F8)[:k]
        group=common[:7];lo=dict(zip(group,weights(p1,group,p1(2,7))))
        t=[]
        for p,w in zip(pts,sq):
            c=ev(jets(p,4))
            if p in lo:
                for a in F8[1:]:
                    b=power(a,5)
                    t.append((mask(a,c),mask(b,c),mul(lo[p],a)^(mul(w,power(a,3))<<12)))
            else:
                q=c if p!='jet' else ev(p1(0,4))
                t.extend((a,b,z<<12)for a,b,z in ordinary(B8,c,[mul(x,x) for x in q],w))
        save('wr8jet'+str(k),t)
if __name__=='__main__':build16();build_ec();coupled()