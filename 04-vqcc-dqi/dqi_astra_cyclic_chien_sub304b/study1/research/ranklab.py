# SPDX-License-Identifier: Apache-2.0
"""Search for and certify binary rank-at-most-two slices. No Kickmix required."""
from pathlib import Path
from functools import cache,reduce
from operator import xor
from math import comb
from itertools import combinations
import ast, json, os, sys
from pysat.solvers import Cadical195
ROOT=Path(__file__).resolve().parent
DRIVER=ROOT.parent/'04-google-quantum-vqcc/sota_strike/dqi_astra_q900_17k_gap'
def X(items):return reduce(xor,items,0)
def bits(x):
    while x:
        w=x&-x;yield w.bit_length()-1;x^=w
def dot(x,y):return (x&y).bit_count()&1
def linear(cols,x):return X(cols[j] for j in bits(x))
def pull(cols,a):return sum(dot(v,a)<<i for i,v in enumerate(cols))
def rank(xs):
    p={}
    for x in xs:
        while x:
            k=x.bit_length()
            if k not in p:p[k]=x;break
            x^=p[k]
    return len(p)
def inverse(cols):
    p={}
    for j,x in enumerate(cols):
        y=1<<j
        while x:
            k=x.bit_length()
            if k not in p:p[k]=x,y;break
            u,v=p[k];x^=u;y^=v
    assert len(p)==len(cols)
    def solve(x):
        y=0
        while x:
            u,v=p[x.bit_length()];x^=u;y^=v
        return y
    return tuple(solve(1<<j) for j in range(len(cols)))
def mul(n,x,y):
    if n==24:
        a,b=x&4095,x>>12;c,d=y&4095,y>>12
        z=mul(12,b,d)
        return (mul(12,a,c)^mul(12,2048,z))|((mul(12,a,d)^mul(12,b,c)^z)<<12)
    m={2:7,3:11,4:19,6:67,12:0x1053}[n]
    z=0
    while y:
        if y&1:z^=x
        x<<=1
        if x>>n:x^=m
        y>>=1
    return z
def power(n,x,k):
    z=1
    while k:
        if k&1:z=mul(n,z,x)
        x=mul(n,x,x);k>>=1
    return z
def basis(n):return [1<<j for j in range(n)]
def target(n):return [[mul(n,x,y) for y in basis(n)] for x in basis(n)]
def forms(terms,n,m):
    rows=[[0]*m for _ in range(n)]
    for a,b,c,d,w in terms:
        for i in bits(a|c):
            js=(d if a>>i&1 else 0)^(b if c>>i&1 else 0)
            for j in bits(js):rows[i][j]^=w
    return rows
def cross(terms,x,y):
    return X(w for a,b,c,d,w in terms if (dot(x,a)^dot(y,b))&(dot(x,c)^dot(y,d)))
def verify_field(n,terms,exhaustive=True):
    assert forms(terms,n,n)==target(n)
    if exhaustive:
        for x in range(1<<n):
            for y in range(1<<n):
                assert cross(terms,x,y)^cross(terms,x,0)^cross(terms,0,y)==mul(n,x,y)
def selfdims(ts,n,m):
    def dim(terms,k):
        coeffs=forms(terms,k,k)
        return rank([coeffs[i][j] for i,j in combinations(range(k),2)])
    return [dim([(a,a,c,c,w) for a,b,c,d,w in ts],n),
            dim([(b,b,d,d,w) for a,b,c,d,w in ts],m)]
class SAT:
    def __init__(self):self.s=Cadical195();self.num=0
    def var(self):self.num+=1;return self.num
    def AND(self,a,b):
        c=self.var()
        for row in [[-a,-b,c],[a,-c],[b,-c]]: self.s.add_clause(row)
        return c
    def XOR(self,a,b):
        c=self.var()
        for row in [[a,b,-c],[-a,-b,-c],[a,-b,c],[-a,b,c]]:self.s.add_clause(row)
        return c
    def parity(self,xs,goal):
        if not xs: assert not goal;return
        t=reduce(self.XOR,xs)
        self.s.add_clause([t if goal else -t])
    def solve(self,budget=0):
        if budget:self.s.conf_budget(budget);ans=self.s.solve_limited()
        else:ans=self.s.solve()
        self.status='SAT' if ans else 'UNSAT' if ans is False else 'UNKNOWN'
        self.stats=dict(status=self.status,variables=self.num,**self.s.accum_stats())
        if ans:self.model={v for v in self.s.get_model() if v>0}
        self.s.delete()
        return ans
    def value(self,xs):return sum((v in self.model)<<i for i,v in enumerate(xs))
def sat_fixed(n,weights,budget=0):
    # For every input pair the coefficient of x_i y_j must equal M_ij.
    # No coefficient involving x_i x_j or y_i y_j is constrained.
    sat=SAT()
    rows=[[[sat.var() for _ in range(n)] for _ in range(4)] for w in weights]
    for i,line in enumerate(target(n)):
        for j,t in enumerate(line):
            ms=[sat.XOR(sat.AND(a[i],d[j]),sat.AND(c[i],b[j])) for a,b,c,d in rows]
            for k in range(n):sat.parity([v for w,v in zip(weights,ms) if w>>k&1],t>>k&1)
    if not sat.solve(budget):return sat.stats,[]
    terms=[[*map(sat.value,row),w] for row,w in zip(rows,weights)]
    verify_field(n,terms)
    return sat.stats,terms
def distance3(length,k):
    # Normalize a parity check matrix H to [A | I]. All columns must be
    # nonzero and distinct, so each data column chooses a distinct nonunit.
    sat=SAT()
    vals=[a for a in range(1,1<<(length-k)) if a.bit_count()>1]
    xs=[[sat.var() for v in vals] for i in range(k)]
    for row in xs:sat.s.add_clause(row)
    for col in zip(*xs):
        for a,b in combinations(col,2):sat.s.add_clause([-a,-b])
    sat.solve()
    return sat.stats
@cache
def geometry(n,s):
    assert n%s==0
    d=n//s;N=1<<s;t=2 if n!=24 else 4096
    g=next(z for z in range(2,1<<n) if (power(n,z,s)^z^1)==0)
    emb=[power(n,g,j) for j in range(s)]
    for a in range(N):
        for b in range(N):assert linear(emb,mul(s,a,b))==mul(n,linear(emb,a),linear(emb,b))
    while True:
        cols=[mul(n,power(n,t,j),v) for j in range(d) for v in emb]
        if rank(cols)==n:break
        t+=1
    coord=inverse(cols)
    pts=list(range(2*d-1))
    assert pts[-1]<=N
    def ev(z,p):
        if p==N:return (z>>(s*(d-1)))&(N-1)
        return X(mul(s,(z>>(s*j))&(N-1),power(s,p,j)) for j in range(d))
    mat=[sum((power(s,p,j) if p<N else int(j==len(pts)-1))<<(s*i) for i,p in enumerate(pts)) for j in range(len(pts))]
    inv=inverse([sum(mul(s,(z>>(i*s))&(N-1),b)<<(s*i) for i in range(len(pts))) for z in mat for b in basis(s)])
    out=[mul(n,power(n,t,j),v) for j in range(len(pts)) for v in emb]
    return [([ev(z,p) for z in coord],[linear(out,v) for v in inv[i*s:(i+1)*s]]) for i,p in enumerate(pts)]
def lift(n,s,leaf):
    terms=[]
    for E,W in geometry(n,s):
        terms.extend([[pull(E,a),pull(E,b),pull(E,c),pull(E,d),linear(W,w)] for a,b,c,d,w in leaf])
    verify_field(n,terms,n<=6)
    return terms
def tensor(ts,P,Q,R):
    return [[pull(P,a),pull(Q,b),pull(P,c),pull(Q,d),linear(R,w)] for a,b,c,d,w in ts]
def polynomial(ts,k,transposed=False):
    n=24;d=2*k-1
    pts=range(d)
    def evaluation(p,l):
        return [mul(n,x,power(n,p,j)) for j in range(l) for x in basis(n)]
    inv=inverse([sum(mul(n,x,power(n,p,j))<<(n*p) for p in pts) for j in pts for x in basis(n)])
    out=[]
    for p in pts:
        ep=evaluation(p,k)
        w=inv[p*n:(p+1)*n]
        if not transposed:out+=tensor(ts,ep,ep,w)
        else:
            # H(h) v, H_ij = h_(i+j). Use the trace pairing in the field:
            # transpose scalar Vandermonde factors, not packed-bit maps.
            beta=[(t&((1<<n)-1)) for t in (w[0]>>(j*n) for j in pts)]
            hp=[mul(n,x,z) for z in beta for x in basis(n)]
            ew=[sum(mul(n,x,power(n,p,j))<<(n*j) for j in range(k)) for x in basis(n)]
            out+=tensor(ts,hp,ep,ew)
    l=d if transposed else k
    tab=forms(out,n*l,n*k)
    for i in range(n*l):
        for j in range(n*k):
            h=i//n-j//n if transposed else i//n+j//n
            need=0 if h<0 or (transposed and h>=k) else mul(24,1<<(i%n),1<<(j%n))<<(h*n)
            assert tab[i][j]==need,(i,j,h,tab[i][j],need)
    return out
def hamming(k,d):
    for r in range(k,4*k+1):
        if sum(comb(r,j) for j in range((d-1)//2+1))<=(1<<(r-k)):return r
def bounds(k,d):
    from code_bounds import bound
    return bound(k,d)['lower']
def mask_certificate(ts,n,m):
    # Choose the smallest subset of the supplied mixed gates, with arbitrary
    # output maps. If their cross matrices are independent, every nonzero
    # coefficient is forced. Otherwise use linear-system reduction first.
    rows=[sum(((((a>>i)&(d>>j))^((c>>i)&(b>>j)))&1)<<j for j in range(m)) for a,b,c,d,_ in ts for i in range(n)]
    mats=[sum(v<<(j*m) for j,v in enumerate(rows[i:i+n])) for i in range(0,len(rows),n)]
    return dict(cross_matrix_span=rank(mats),terms=len(ts),correction_dimensions=selfdims(ts,n,m))
def main():
    loc=ROOT/'results';loc.mkdir(exist_ok=True)
    rec={};witness={}
    frames=[json.loads(line) for line in (ROOT/'frames.jsonl').read_text(encoding='utf-8-sig').splitlines()]
    for f in frames:
        n=f['n'];ts=f['terms'];verify_field(n,ts)
        stats,u=sat_fixed(n,[r[-1] for r in ts])
        assert u
        rec[str(n)]=dict(lower=bounds(n,(n+1)//2),upper=len(ts),pairs=1<<(2*n),native=f,solver=stats,sat_terms=u,self_dims=selfdims(ts,n,n))
        witness[str(n)]=ts
        print(n,rec[str(n)],flush=True)
    # Independent audit of the Neon example. Only the newly generated SAT
    # result, checked immediately below, is used to emit the full decoder.
    g16=[(15,11,11,15,13),(3,3,9,10,3),(1,13,12,12,11),(5,5,2,7,2),(8,6,14,14,7)]
    tree=ast.parse((DRIVER/'grand_v2_kernels.py').read_text(encoding='utf-8-sig'))
    compiled=ast.literal_eval(next(t.value for t in tree.body if isinstance(t,ast.Assign) and getattr(t.targets[0],'id',None)=='CROSS_GF16_5'))
    assert tuple(map(tuple,rec['4']['sat_terms']))==compiled
    verify_field(4,g16)
    rec['4']['upstream']=dict(pairs=256,terms=g16,dimensions=selfdims(g16,4,4))
    t6=lift(6,2,witness['2'])
    rec['6']=dict(lower=bounds(6,3),upper=len(t6),pairs=4096,check9=distance3(9,6),check10=distance3(10,6),self_dims=selfdims(t6,6,6))
    # Solve all ten cross matrices in the tower chart, with each pair of input
    # forms restricted to its own two GF(4) coordinates.
    stats,u=sat_fixed(2,[1,2])
    t6sat=lift(6,2,u)
    rec['6']['tower_sat']=stats
    assert rec['6']['check9']['status']=='UNSAT'
    witness['6']=t6sat
    print(6,rec['6'],flush=True)
    t12=lift(12,4,witness['4']);t24=lift(24,4,witness['4'])
    w=t12+tensor(t12,basis(12),[mul(12,x,x) for x in basis(12)],[b<<12 for b in basis(12)])
    assert forms(w,12,12)==[[mul(12,x,y)|(mul(12,x,mul(12,y,y))<<12) for y in basis(12)]for x in basis(12)]
    witness.update({'12':t12,'24':t24,'wronskian':w})
    rec['wronskian']=dict(lower=bounds(24,6),pairs=144,**mask_certificate(w,12,12))
    print('wronskian',rec['wronskian'],flush=True)
    for k in (2,3):
        for transpose in (False,True):
            name=('hankel' if transpose else 'convolution')+str(k)
            ts=polynomial(t24,k,transpose)
            left=24*(2*k-1 if transpose else k)
            minimum=bounds(24*k,12*k) if transpose else bounds(24*(2*k-1),12)
            rec[name]=dict(lower=minimum,pairs=left*24*k,**mask_certificate(ts,left,24*k))
            witness[name]=ts
            print(name,rec[name],flush=True)
    for file,obj in [('rank.json',rec),('witnesses.json',witness)]:
        (loc/file).write_text(json.dumps(obj,indent=2)+'\n')
if __name__=='__main__':main()
