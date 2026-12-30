# SPDX-License-Identifier: Apache-2.0
"""Transpose the #68 GF(8) outer tensor and lift it to the paired
coefficients of a central discrepancy. Only the pinned constant is read,
using literal_eval. All other code is independent of the earlier kernel.
"""
import ast
from functools import cache
from central import *
sys.path.insert(0,str(LAB22/'free_width_arch_01'/'chair'))
from pivot import g, mulTerms
from chart import M,pack
KERNEL=LAB22.parent/'dqi_astra68_kernel_forge_aligned_depth2'/'kernel68.py'
KERNEL_HASH='7d75cea8389d62dc673c943db1ae050550399bf74a25ac6e57918afe5210f88d'

def xorall(it):
    v=0
    for z in it:v^=int(z)
    return v

def act(cols,v):
    return xorall(cols[i] for i in g.bits(v))

def mask(cols,v):
    return sum(((int(y)&int(v)).bit_count()&1)<<i for i,y in enumerate(cols))

def binary(k,terms,x,y):
    return xorall(c for a,b,c in terms if (a&x).bit_count()%2 and (b&y).bit_count()%2)

def f8(x,y):
    v=0
    for i in range(3):
        if y>>i&1:v^=x
        x=(x<<1)^(11 if x&4 else 0)
    return v

def tr(x):
    y=f8(x,x)
    v=x^y^f8(y,y)
    assert 0<=v<=1
    return v

@cache
def transpose8():
    assert digest(KERNEL)==KERNEL_HASH
    doc=ast.parse(KERNEL.read_text(encoding='utf-8-sig'))
    (orig,)=[ast.literal_eval(d.value) for d in doc.body if isinstance(d,ast.Assign)
       and getattr(d.targets[0],'id',None)=='OUT2X2_GF8_23']
    assert len(orig)==23 and all(a<64 and not b&63 for a,b,w in orig)
    leaf=[(a,b>>6,w) for a,b,w in orig]
    for i in range(6):
        for j in range(6):
            assert binary(3,leaf,1<<i,1<<j)==f8(1<<(i%3),1<<(j%3))<<(3*(2*(i//3)+j//3))
    dual={sum(tr(f8(w,1<<k))<<k for k in range(3)):w for w in range(8)}
    assert len(dual)==8
    forward={w:m for m,w in dual.items()}
    def lanes(x,n,lut):return sum(lut[(x>>(3*j))&7]<<(3*j) for j in range(n))
    leaf=[(a,lanes(w,4,forward),lanes(b,2,dual)) for a,b,w in leaf]
    for i in range(6):
        for j in range(12):
            want=0 if i//3!=j//6 else f8(1<<(i%3),1<<(j%3))<<(3*(j//3%2))
            assert binary(3,leaf,1<<i,1<<j)==want
    return leaf

def bigprod(xs):
    p=1
    for x in xs:p=M.mul(p,x)
    return p

@cache
def lift():
    a=next(x for x in range(2,4096) if M.mul(M.mul(x,x),x)==x^1)
    sub=[act([1,a,M.mul(a,a)],v) for v in range(8)]
    assert all(sub[f8(i,j)]==M.mul(sub[i],sub[j]) for i in range(8) for j in range(8))
    root=2
    basis=[M.mul(bigprod([root]*j),sub[1<<k]) for j in range(4) for k in range(3)]
    coords={act(basis,v):v for v in range(4096)}
    assert len(coords)==4096
    pts=range(7)
    out=[]
    for p in pts:
        def evaluate(z):
            v=coords[z];r=0
            for j in (3,2,1,0):r=f8(r,p)^((v>>(3*j))&7)
            return r
        ev=[evaluate(1<<j) for j in range(12)]
        def rows(n):return [z<<(3*j) for j in range(n) for z in ev]
        top=bigprod(root^sub[q] for q in pts if q!=p)
        den=bigprod(sub[p]^sub[q] for q in pts if q!=p)
        scale=M.div(top,den)
        def spread(y):
            return M.mul(scale,sub[y&7])^(M.mul(scale,sub[y>>3])<<12)
        r2,r4=rows(2),rows(4)
        for u,v,w in transpose8():
            out.append((mask(r2,u),mask(r4,v),spread(w)))
    assert len(out)==161
    for i in range(24):
        for j in range(48):
            want=0 if i//12!=j//24 else M.mul(1<<(i%12),1<<(j%12))<<(12*(j//12%2))
            assert binary(12,out,1<<i,1<<j)==want
    return out

@cache
def schedule(pair,fast):
    # right words in order H_v, H_(v-1). b² multiplies
    # (theta+2048) H_v + conjugate(H_(v-1)).
    c=2 if pair else 1
    sqcol=[M.mul(1<<j,1<<j)<<(12*k) for k in range(c) for j in range(12)]
    def pre(x):
        if not pair:return x
        u,v,w,z=[(x>>(12*i))&4095 for i in range(4)]
        lo=M.mul(2048,u^v)^w^z
        hi=u^M.mul(2049,v)^z
        return u^(v<<12)^(lo<<24)^(hi<<36)
    ycol=[pre(1<<j) for j in range(24*c)]
    if fast and pair:t=lift()
    else:t=[(a<<(12*k),b<<(12*(2*k+j)),d<<(12*j)) for k in range(c) for j in (0,1) for a,b,d in mulTerms[12]]
    return [(mask(sqcol,a),mask(ycol,b),w) for a,b,w in t]

def verify():
    counts={}
    for pair in (False,True):
        left,right=(24,48) if pair else (12,24)
        t=schedule(pair,True);base=schedule(pair,False)
        assert all(u and v and w for u,v,w in t)
        for i in range(left):
            for j in range(right):
                assert binary(12,t,1<<i,1<<j)==binary(12,base,1<<i,1<<j)
        counts[str(left)]=dict(columns=left*right,old=len(base),new=len(t))
    print('VERIFIED paired lift',counts,flush=True)
    return counts

if __name__=='__main__':verify()
