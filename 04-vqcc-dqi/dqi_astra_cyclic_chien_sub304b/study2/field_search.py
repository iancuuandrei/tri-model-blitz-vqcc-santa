# SPDX-License-Identifier: Apache-2.0
"""Native PySAT/CaDiCaL searches and explicit polarized witnesses. Never count pure corrections as free CCX."""
from functools import reduce,cache
from operator import xor
from itertools import combinations
from math import comb
from pathlib import Path
import json,sys
from pysat.solvers import Cadical195
import pysat

def bits(v):
    while v:
        t=v&-v
        yield t.bit_length()-1
        v-=t

def parity(w):return w.bit_count()&1

class Field:
    def __init__(self,n):
        self.n=n
        self.mod={2:7,3:11,4:19,6:67,12:4179,24:0x100001b}[n]
    def mul(self,x,y):
        z=0
        while y:
            if y&1:z^=x
            y>>=1;x<<=1
            if x>>self.n:x^=self.mod
        return z
    def pow(self,x,e):
        y=1
        while e:
            if e&1:y=self.mul(y,x)
            x=self.mul(x,x);e>>=1
        return y

def solve_binary(pairs):
    piv={}
    for x,y in pairs:
        while x:
            k=x.bit_length()-1
            if k not in piv:
                piv[k]=(x,y)
                break
            u,v=piv[k]
            x^=u;y^=v
        else:
            if y:raise ArithmeticError("contradiction")
    return piv

def eval_cols(cols,v):return reduce(xor,(cols[i] for i in bits(v)),0)
def unique(pairs,n):
    piv=solve_binary(pairs)
    assert len(piv)==n
    vals=[]
    for i in range(n):
        x,y=piv[i]
        vals.append(y^eval_cols(vals,x^(1<<i)))
    return vals

def lower_solver():
    # A parity check matrix for a binary [9,6,>=3] would have 9 distinct
    # nonzero three-bit columns. Encode that necessary condition directly.
    d={}
    for m in (8,9,10):
        u=(1<<(m-6))-1
        with Cadical195() as sat:
            slots=[[i*u+j+1 for j in range(u)] for i in range(m)]
            for row in slots:
                sat.add_clause(row)
                for x,y in combinations(row,2):sat.add_clause([-x,-y])
            for row in zip(*slots):
                for x,y in combinations(row,2):sat.add_clause([-x,-y])
            ok=sat.solve()
            assert ok==(m==10)
            d[m]=dict(status='SAT' if ok else 'UNSAT',stats=sat.accum_stats())
    return d

def leaf_sat(n,r):
    # At n=4 use the five output columns supplied by the Neon GF(16) seed.
    # CaDiCaL synthesizes all four input masks in every product.
    # This restriction is used only for construction.
    f=Field(n)
    out={5:[13,3,11,2,7],4:[1,2,4,7],2:[1,2]}[r]
    assert len(out)==r
    with Cadical195() as sat:
        idx=0
        def var():
            nonlocal idx
            idx+=1
            return idx
        def AND(a,b):
            c=var()
            for t in ([-a,-b,c],[a,-c],[b,-c]):sat.add_clause(t)
            return c
        def XOR(a,b):
            c=var()
            for t in ([-a,-b,-c],[a,b,-c],[-a,b,c],[a,-b,c]):sat.add_clause(t)
            return c
        F=[[[var() for i in range(n)] for j in range(4)] for t in out]
        # GL(2,2) on each pair of factors lets the two x forms be put in row echelon form.
        for a,b,c,d in F:
            sat.add_clause(a);sat.add_clause(c)
            for i in range(n):sat.add_clause([-c[i]]+a[:i])
        for i in range(n):
            for j in range(n):
                e=[XOR(AND(a[i],d[j]),AND(c[i],b[j])) for a,b,c,d in F]
                z=f.mul(1<<i,1<<j)
                for k in range(n):
                    u=reduce(XOR,[e[t] for t,v in enumerate(out) if v>>k&1])
                    sat.add_clause([u if z>>k&1 else -u])
        if not sat.solve():return None
        md=set(sat.get_model())
        return [tuple(sum((v in md)<<i for i,v in enumerate(t)) for t in ff)+(o,) for ff,o in zip(F,out)]

def embed(f,b):
    small=Field(b)
    for t in range(2,100):
        g=f.pow(t,((1<<f.n)-1)//((1<<b)-1))
        if g in (0,1):continue
        for e in range(1,1<<b):
            w=f.pow(g,e)
            if reduce(xor,(f.pow(w,j) for j in bits(small.mod)),0):continue
            base=[f.pow(w,j) for j in range(b)]
            return [eval_cols(base,k) for k in range(1<<b)]
    raise ArithmeticError("subfield embedding missing")

def lift(n,b,leaf,conv=False):
    f=Field(n); s=Field(b); a=n//b
    phi=embed(f,b)
    for t in range(2,100):
        cols=[f.mul(f.pow(t,i),phi[1<<j]) for i in range(a) for j in range(b)]
        if len(solve_binary((x,0) for x in cols))==n:break
    else:raise ArithmeticError("no primitive element found")
    inv=unique([(x,1<<i) for i,x in enumerate(cols)],n)
    places=[*range(2*a-2),None]
    forms=[]
    for p in places:
        def ev(x):
            if p is None:return x>>(n-b)
            return reduce(xor,(s.mul(s.pow(p,i),(x>>(i*b))&((1<<b)-1)) for i in range(a)))
        fs=[sum((ev(x)>>j&1)<<i for i,x in enumerate(inv)) for j in range(b)]
        forms.append(fs)
    coords=[[sum((v>>j&1)<<k for k,v in enumerate(fs)) for j in range(n)] for fs in forms]
    def system():
        for i in range(n):
            for j in range(n):
                ij=sum(s.mul(xx[i],xx[j])<<(u*b) for u,xx in enumerate(coords))
                yield ij,f.mul(1<<i,1<<j)
    weights=unique(system(),len(places)*b)
    terms=[]
    for p,fs in enumerate(forms):
        for l,r,k,h,z in leaf:
            w=eval_cols(weights,z<<(p*b))
            terms.append(tuple(eval_cols(fs,m) for m in (l,r,k,h))+(w,))
    return terms

def wronskian(t):
    f=Field(12)
    def sq(p):return sum(parity(f.mul(1<<j,1<<j)&p)<<j for j in range(12))
    return list(t)+[(a,sq(b),c,sq(d),w<<12) for a,b,c,d,w in t]

def cross(T,x,y):
    return reduce(xor,(w for a,b,c,d,w in T if (parity(a&x)&parity(d&y))^(parity(b&y)&parity(c&x))),0)

def full(T,x,y):
    return reduce(xor,(w for a,b,c,d,w in T if (parity(a&x)^parity(b&y))&(parity(c&x)^parity(d&y))),0)

def pure_dimension(T,n,side):
    return len(solve_binary((reduce(xor,(t[4] for t in T if
         ((t[side]>>i&t[side+2]>>j)^(t[side]>>j&t[side+2]>>i))&1),0),0) for i,j in combinations(range(n),2)))

def pruned_sat(T,n,wout,truth):
    # Fix all first-side pairs and all output weights. Solve *every* right
    # side linear form together. Eliminate the linear subsystem over GF(2)
    # before passing the remaining pivot equations and gate activation
    # constraints to CaDiCaL. Each query removes one whole cross term.
    r=len(T)
    E=[]
    for i in range(n):
        for k in range(wout):
            row=0
            for z,(a,b,c,d,w) in enumerate(T):
                if w>>k&1:
                    row|=((a>>i&1)<< (2*z)) | ((c>>i&1)<<(2*z+1))
            rhs=sum(((truth(1<<i,1<<j)>>k)&1)<<j for j in range(n))
            E.append((row,rhs))
    piv=solve_binary(E)
    with Cadical195() as sat:
        counter=2*n*r
        def enc(i,j):return 1+i*n+j
        def XOR(a,b):
            nonlocal counter
            counter+=1;c=counter
            for t in ([-a,-b,-c],[a,b,-c],[-a,b,c],[a,-b,c]):sat.add_clause(t)
            return c
        for i,(row,rhs) in sorted(piv.items()):
            for j in range(n):
                u=reduce(XOR,[enc(k,j) for k in bits(row)])
                sat.add_clause([u if rhs>>j&1 else -u])
        assert sat.solve()
        ok=[]
        for i in range(r):
            args=[-enc(k,j) for k in (2*i,2*i+1) for j in range(n)]
            if sat.solve(assumptions=args):
                md=set(sat.get_model())
                red=[]
                for l,(a,b,c,d,w) in enumerate(T):
                    def proj(k):return sum((enc(k,j) in md)<<j for j in range(n))
                    if l!=i:red.append((a,proj(2*l+1),c,proj(2*l),w))
                assert all(cross(red,1<<x,1<<y)==truth(1<<x,1<<y) for x in range(n) for y in range(n))
                ok.append(dict(drop=i,witness=red))
        return dict(model="fixed x factor planes and weights, both y forms free",matrix_rank=len(piv),
                    unknown_rows=2*r,calls=r,solutions=ok)

def bounds(wout,n):
    d=(n+1)//2
    g=sum((d+(1<<i)-1)>>i for i in range(wout))
    for k in range(g,200):
        if all((1<<wout)*sum(comb(k-p,i) for i in range((d-p-1)//2+1))<=1<<(k-p) for p in range(d)):return k

def main():
    report=dict(pysat=pysat.__version__,solver="cadical195",lower6=lower_solver(),kernels={})
    leaf2=leaf_sat(2,2);leaf4=leaf_sat(4,5)
    print("SAT leaves",leaf2,leaf4,flush=True)
    s12=lift(12,4,leaf4)
    tasks=[("gf64",6,6,lift(6,2,leaf2)),("gf4096",12,12,s12),("gf24",24,24,lift(24,4,leaf4)),("wronskian",12,24,wronskian(s12))]
    with open('receipts/cross_terms.txt','w') as f:
        for name,n,m,T in tasks:
            ff=Field(n)
            def truth(x,y):return ff.mul(x,y)^((ff.mul(x,ff.mul(y,y))<<n) if m>n else 0)
            for i in range(n):
                for j in range(n):
                    x=1<<i;y=1<<j
                    assert cross(T,x,y)==full(T,x,y)^full(T,x,0)^full(T,0,y)==truth(x,y)
            if n==6:
                assert all(full(T,x,y)^full(T,x,0)^full(T,0,y)==truth(x,y) for x in range(64) for y in range(64))
            kernel=dict(rank=len(T),lower=bounds(m,n),basis_pairs=n*n,raw_correction_dimensions=[pure_dimension(T,n,j) for j in [0,1]],
                        restricted_search=pruned_sat(T,n,m,truth),terms=T)
            report['kernels'][name]=kernel
            print(name,{k:v for k,v in kernel.items() if k!='terms'},flush=True)
            print(name,n,m,len(T),file=f)
            for t in T:print(*t,file=f)
    Path('receipts/fields.json').write_text(json.dumps(report,indent=2))
if __name__=="__main__":main()
