# SPDX-License-Identifier: Apache-2.0
"""Exact GF(4) polar lift over 11 projective GF(16) places in the decoder's GF(2^24)."""
from functools import reduce,cache
from operator import xor
from pathlib import Path
import json,random,sys
ROOT=Path(__file__).resolve().parent
JET=ROOT/'vendor/jet'
search=[ROOT/'vendor/acceleratorer-vqcc/src/dqi/qv2_m4/kit/repo/src/dqi_scale',JET/'src/dqi_scale']
sys.path[:0]=[str(p) for p in search]
import gf
def add(xs):return reduce(xor,xs,0)
def apply(rows,x):return sum(((x&r).bit_count()&1)<<j for j,r in enumerate(rows))
def lin(cols,x):return add(v for j,v in enumerate(cols) if x>>j&1)
def invrows(cols):
    n=len(cols)
    rows=[sum(((col>>j)&1)<<i for i,col in enumerate(cols))|1<<(j+n) for j in range(n)]
    for k in range(n):
        i=next((i for i in range(k,n) if rows[i]>>k&1),None)
        if i is None:raise ValueError('dependent columns')
        rows[k],rows[i]=rows[i],rows[k]
        for j in range(n):
            if k!=j and rows[j]>>k&1:rows[j]^=rows[k]
    return [v>>n for v in rows]
def mult(x,y,mod=19):
    top=1<<(mod.bit_length()-1)
    z=0
    while y:
        if y&1:z^=x
        x<<=1;y>>=1
        if x&top:x^=mod
    return z
def powmod(x,n,m=mult):
    z=1
    while n:
        if n&1:z=m(z,x)
        x=m(x,x);n>>=1
    return z
def GF4(x,y):return mult(x,y,7)
# Each pair of polar gates contributes one pure rank-one correction on each side.
LEAF=((3,1,1,3,3),(3,2,1,1,1))
def eval_terms(ts,x):return add(w for a,b,w in ts if (a&x).bit_count()%2 and (b&x).bit_count()%2)
def linear_cross(x,y):
    return add(w for a,b,c,d,w in LEAF if ((a&x).bit_count()^(b&y).bit_count())&1 and ((c&x).bit_count()^(d&y).bit_count())&1)
def norm_form(f):
    lx,ly=f(1),f(2)
    return (lx,ly,f(3)^lx^ly)
@cache
def table():
    qu=norm_form(lambda x:linear_cross(x,0))
    qg=norm_form(lambda y:linear_cross(0,y))
    assert qu[2] and qg[2]
    for x in range(4):
        for y in range(4):assert linear_cross(x,y)^linear_cross(x,0)^linear_cross(0,y)==GF4(x,y)
    # GF16 = GF4[h]/(h^2+h+w) in the public x^4+x+1 coordinates.
    w=next(x for x in range(2,16) if mult(x,x)^x==1)
    h=next(x for x in range(2,16) if mult(x,x)^x==w)
    to4=invrows([1,w,h,mult(w,h)])
    g=next(x for x in range(2,4096) if powmod(x,4,gf.emul)^x^1==0)
    emb=[powmod(g,k,gf.emul) for k in range(4)]
    for t in range(4096,8192):
        ps=[powmod(t,j,gf.emul) for j in range(11)]
        cols=[gf.emul(p,q) for p in ps for q in emb]
        try:to16=invrows(cols[:24]);break
        except ValueError:pass
    else:raise ValueError('no primitive extension')
    pts=list(range(10))+[None]
    def ev(j,k,pt,hi):
        if pt is None:return (1<<k) if j==hi else 0
        return mult(1<<k,powmod(pt,j))
    interp=invrows([sum(ev(j,k,p,10)<<(4*i) for i,p in enumerate(pts)) for j in range(11) for k in range(4)])
    def recover(val):return lin(cols,apply(interp,val))
    cross=[]; left=[];right=[];lx=[0]*24;ly=[0]*24;full=[]
    for i,pt in enumerate(pts):
        rows=[add(to16[4*j+k] for j in range(6) for k in range(4) if ev(j,k,pt,5)>>b&1) for b in range(4)]
        u,v,a,b=[lin(rows,r) for r in to4]
        # Three GF4 products recover (s0+h*s1)(g0+h*g1).
        for pair,out in [((u,v),1^h),((a,b),w),((a^u,b^v),h)]:
            W=tuple(recover(mult(out,l)<<(4*i)) for l in (1,w))
            assert all(W)
            for x,y,z,d,o in LEAF:
                cross.append((lin(pair,x)|(lin(pair,y)<<24),lin(pair,z)|(lin(pair,d)<<24),lin(W,o)))
            for terms,raw,linear in [(left,qu,lx),(right,qg,ly)]:
                terms.append((*pair,lin(W,raw[2])))
                for k,r in enumerate(pair):
                    for j in range(24):
                        if r>>j&1:linear[j]^=lin(W,raw[k])
            for j,o in ((1,3),(2,1),(3,2)):
                full.append((lin(pair,j),lin(pair,j),lin(W,o)))
    assert (len(cross),len(left),len(right),len(full))==(66,33,33,99)
    return cross,left,right,lx,ly,full
def product(x,y):
    c,l,r,lx,ly,_=table()
    return eval_terms(c,x|(y<<24))^eval_terms(l,x)^eval_terms(r,y)^lin(lx,x)^lin(ly,y)
def schedule(m,n):
    assert m>0 and n>0
    prices={'ordinary':99*m*n,'gf4':66*m*n+33*(m+n),'gf16':55*m*n+44*(m+n)}
    return {**prices,'choice':min(prices,key=prices.get)}
def emit(b,xs,ys,targets):
    """XOR the entire rectangular product into disjoint dirty K words."""
    import kickmix as km
    from quantum_reciprocal import xor_linear
    from polarized_gf16_kernels import _emit_same_reg_fanout as fan
    assert len(targets)==len(xs) and all(len(row)==len(ys) for row in targets)
    c,l,r,lx,ly,_=table()
    for x,row in zip(xs,targets):
        for t in row:xor_linear(b,x,t,lx)
        for a,d,w in l:fan(b,x,a,d,row,[w]*len(row))
    for y,col in zip(ys,zip(*targets)):
        for t in col:xor_linear(b,y,t,ly)
        for a,d,w in r:fan(b,y,a,d,col,[w]*len(col))
    for i,x in enumerate(xs):
        for j,y in enumerate(ys):
            both=km.array([*x,*y])
            for a,d,w in c:fan(b,both,a,d,[targets[i][j]],[w])
def test():
    # A Boolean map of degree at most two is determined by all inputs of weight <= 2.
    cases=[0]+[1<<i for i in range(48)]+[(1<<i)|(1<<j) for i in range(48) for j in range(i)]
    rng=random.Random(920716)
    for z in cases+[rng.getrandbits(48) for _ in range(4096)]:
        x,y=z&0xffffff,z>>24
        assert product(x,y)==gf.emul(x,y),(x,y)
        assert add(w for a,b,w in table()[5] if (x&a).bit_count()%2 and (y&b).bit_count()%2)==gf.emul(x,y)
    return dict(complete_quadratic_cases=len(cases),random=4096,
                rectangles={f'{a}x{b}':schedule(a,b) for a,b in [(1,1),(1,2),(1,3),(1,4),(2,2),(2,3),(3,3)]})
if __name__=='__main__':print(json.dumps(test(),indent=2))

