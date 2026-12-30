# SPDX-License-Identifier: Apache-2.0
"""Only public constants. A form maps a full word to one binary linear functional.
The two inputs of a quadratic tensor are physical registers. The evaluation code
below also checks the transposed tensor at every order selected by the planner.
"""
from functools import lru_cache as memo
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
R2=ROOT/'pair_council_02'/'chair'
R3=ROOT/'pair_council_03'/'chair'
R5=ROOT/'pair_council_05'
sys.path[:0]=[str(R3),str(R2)]
from dual import inputs
from check import terms, exp
from retain import N,T,Z,W,H,m3,m6,B6,B3,D6,D3,power,mul,verify,split,c,mix
assert Path(sys.modules['check'].__file__).resolve()==R2/'check.py'
E=np.tile(exp[1:],2)
LOG=np.zeros(4096,np.uint16)
LOG[exp[1:]]=np.arange(4095,dtype=np.uint16)
power=memo(None)(power)
EL,LL=E.tolist(),LOG.tolist()
def vm(a,b):
    return E[LOG[a]+LOG[b]]*((a!=0)&(b!=0))
def prod(x,y):
    return EL[LL[x]+LL[y]] if x and y else 0
def inv(x):
    return int(E[4095-int(LOG[x])]) if x else 0
def mprog(dim,base,gen,lookup):
    out=[]
    gen(out,base+[0]*dim,[0]*dim+base,lambda x:lookup[x])
    return tuple(out)
M3=mprog(3,B3,m3,D3)
M6=mprog(6,B6,m6,D6)
M12=tuple((a,a<<12,b) for a,b in terms)
def positions(n):
    return tuple(i for i in range(n.bit_length()) if (n>>i)&1)
@memo(None)
def rows(cols):
    return tuple(tuple(i for i,x in enumerate(cols) if (x>>j)&1) for j in range(len(cols)))
def cols(f,n=12):
    return tuple(f(1<<j) for j in range(n))
def split12(x):
    a,b=split(x,c,64)
    return D6[a] | (D6[b]<<6)
def join12(x):
    return mix(x&63,B6)^mul(c,mix(x>>6,B6))
# Norm is computed in the input basis. Conjugate and split into two subfield words.
TO6=cols(lambda x:split12(power(x,64)))
FROM6=cols(join12)
@memo(None)
def const(a,d=1):
    return cols(lambda x:prod(a,power(x,d)))
@memo(None)
def lagrange(n):
    assert 1<=n<=70
    ls=[]
    for a in range(n):
        co=[1]
        den=1
        for b in range(n):
            if a!=b:
                den=prod(den,a^b)
                co=[prod(b,u)^v for u,v in zip(co+[0],[0]+co)]
        ls.append(tuple(prod(t,inv(den)) for t in co))
    for i in range(n):
        for j in range(n):
            v=0
            for a,l in enumerate(ls):
                v^=prod(l[j],power(a,i))
            assert v==int(i==j)
    return tuple(ls)
@memo(None)
def plan(n,d):
    """Minimum of our fixed public binary splits. For each cross term choose
    diagonal products or a transposed shared set of Lagrange functionals.
    Returns (charged field multiplications, left size, use interpolation).
    """
    if n<=d:return (0,0,False)
    best=None
    R=(n-1)//d
    for m in range(R+1,n):
        per=R+sum(max(0,min(m,n-d*j)-max(0,m-d*j)) for j in range(1,R+1))
        trans=R*(1+min(d,m,n-m))
        option=(plan(m,d)[0]+plan(n-m,d)[0]+min(per,trans),m,trans<per)
        if best is None or option<best:best=option
    return best
@memo(None)
def terms_cross(n,d):
    cost,m,itp=plan(n,d)
    assert cost and m>(n-1)//d
    R=(n-1)//d
    out=[]
    if not itp:
        for j in range(1,R+1):
            pairs=tuple((((l,1),),((l+j*d,1),)) for l in range(max(0,m-j*d),min(m,n-j*d)))
            assert pairs
            out.append((((j,1),),pairs))
    else:
        for a,L in enumerate(lagrange(R)):
            js=tuple((j,w) for j,w in enumerate(L,1) if w)
            pairs=[]
            for r in range(d):
                left=list(range(r,m,d))
                right=[l for l in range(m,n) if l%d==r]
                if not left or not right:continue
                l=tuple((x,power(a,i)) for i,x in enumerate(reversed(left)) if a or i==0)
                h=tuple((x,power(a,i)) for i,x in enumerate(right) if a or i==0)
                pairs.append((l,h))
            out.append((js,tuple(pairs)))
    assert cost==plan(m,d)[0]+plan(n-m,d)[0]+sum(1+len(pairs) for _,pairs in out)
    # Exact tensor equality for every independent pair (C_j^d, C_l).
    coeff={}
    for js,pairs in out:
        for j,w in js:
            for a,b in pairs:
                for l,x in a:
                    for i,y in b:
                        key=(i,j,l)
                        assert j<m and l<m<=i
                        coeff[key]=coeff.get(key,0)^prod(prod(w,x),y)
    assert {k:v for k,v in coeff.items() if v}=={(l+d*j,j,l):1 for l in range(m)
                           for j in range(1,R+1) if m<=l+d*j<n}
    # Frobenius moves through the form, so use inverse Frobenius on weights.
    return tuple((tuple((j,power(w,4096//d)) for j,w in js),pairs) for js,pairs in out)
def primitive_tests():
    assert verify()==[15,6,3,12,30]
    for width,B,dict_,program in ((3,B3,D3,M3),(6,B6,D6,M6),(12,[1<<i for i in range(12)],None,M12)):
        for i,u in enumerate(B):
            for j,v in enumerate(B):
                z=0
                for a,b,y in program:
                    if a>>i&1 and b>>(j+width)&1:z^=y
                assert z==(dict_[mul(u,v)] if dict_ else mul(u,v))
        assert len(program)=={3:6,6:15,12:42}[width]
    for a in range(4096):
        assert join12(split12(a))==a
        assert inv(a)==power(a,4094)
    return {'products':[len(M3),len(M6),len(M12)],'inversion_norm_chain':[15,6,3,12,30],
            'verified_field_elements':4096}


