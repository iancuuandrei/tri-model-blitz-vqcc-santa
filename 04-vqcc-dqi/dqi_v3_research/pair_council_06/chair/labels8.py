# SPDX-License-Identifier: Apache-2.0
"""A universal reversible map from projected local locator polynomials to sorted suffixes.
There is no input containing the degree, end of group, number of groups or membership mask.
"""
from functools import lru_cache
from contextlib import contextmanager,ExitStack
from itertools import combinations
from tail import Gates,price
from fixtures import HOME,np,pack,sha,load,save,sys,psutil,mul,unpack
from fixtures9 import read9

def p8(v):
    while v>=8:v^=11<<(v.bit_length()-4)
    return v
def m8(a,b):
    assert (a|b)<8
    return p8(mul(a,b))
def raised(x,j):
    t=1
    for _ in range(j%7):t=m8(t,x)
    return t
def anf(t,n):
    t=list(t)
    for i in range(n):
        for j in range(1<<n):
            if (j>>i)&1:t[j]^=t[j^(1<<i)]
    assert not t[0]
    return t
def eval_anf(t,x):
    r=t[0]
    j=x
    while j:
        r^=t[j];j=(j-1)&x
    return r
def table():
    transforms=[];images=set()
    for mask in range(128):
        roots=[i+1 for i in range(7) if (mask>>i)&1]
        q=[1];orig=[1]
        for x in roots:
            q=[a^m8(b,x) for a,b in zip(q+[0],[0]+q)]
            orig=[a^mul(b,x) for a,b in zip(orig+[0],[0]+orig)]
        assert all(v<2048 for v in orig)
        assert [p8(v) for v in orig]==q
        inv=sum(1<<(x-1) for x in range(1,8) if qzero(q,x))
        assert inv==mask
        a=sum(y<<(3*i) for i,y in enumerate(roots[::-1]))
        b=sum(y<<(3*i) for i,y in enumerate(q[1:]))
        assert b not in images;images.add(b)
        transforms.append(a^b)
    t=anf(transforms,7)
    assert all(eval_anf(t,i)==v for i,v in enumerate(transforms))
    return t
def qzero(q,x):
    acc=0
    for c in q:acc=m8(acc,x)^c
    return acc==0
CHANGE=table()
HITS=anf([0]+[1<<i for i in range(7)],3)
@lru_cache(None)
def cxscale(k):
    return [(i,j) for i in range(3) for j in range(3) if (m8(k,1<<i)>>j)&1]

class Labels(Gates):
    def lookup(self,bits,targets,coeffs):
        # A downward-closed subset of the Boolean lattice. Constants are zero.
        n=len(bits);lim=len(targets)
        assert len(coeffs)==1<<n
        need=set()
        for m,c in enumerate(coeffs):
            if (c&((1<<lim)-1))==0:continue
            u=m
            while u:
                need.add(u);u^=1<<(u.bit_length()-1)
        def walk(mask,w,j):
            y=coeffs[mask]&((1<<lim)-1)
            while y:
                bit=y&-y;self.cx(w,targets[bit.bit_length()-1]);y^=bit
            for i in range(j,n):
                s=mask|(1<<i)
                if s in need:
                    with self.and_bit(w,bits[i]) as a:walk(s,a,i+1)
        for i,b in enumerate(bits):
            if 1<<i in need:walk(1<<i,b,i+1)
    def bound(self,i,old=None):
        # Shared adjacent-prefix tests. Occupied until the final use in a seven-slot block.
        if i==34:
            if old is None:
                t=self.alloc();self.x(t);return t
            self.x(old);self.release(old);return
        a,b=self.X[i][3:],self.X[i+1][3:]
        for x,y in zip(a,b,strict=True):self.cx(x,y);self.x(y)
        with ExitStack() as stack:
            t=b[0]
            for u in b[1:-1]:
                t=stack.enter_context(self.and_bit(t,u))
            if old is None:
                f=self.alloc();self.ccx(t,b[-1],f)
            else:
                self.remove_and(old,t,b[-1]);f=None
        for x,y in zip(a,b,strict=True):self.x(y);self.cx(x,y)
        return f
    def from_roots(self,d,ctrl,bits):
        # XOR the membership vector into arbitrary targets. Only positive suffixes contribute.
        with ExitStack() as stack:
            e=ctrl[0]
            for j,root in enumerate(d):
                if j:e=stack.enter_context(self.and_bit(e,ctrl[j]))
                with ExitStack() as tmp:
                    u=[tmp.enter_context(self.and_bit(e,b)) for b in root]
                    self.lookup(u,bits,HITS)
    def from_coeffs(self,d,ctrl,bits):
        # Build masks from left to right then save their products in the opposite order.
        # The overwritten part of a prior node never participates, even at a run of zeros.
        r=len(d);h=[ctrl[0]]
        for j in range(1,r):
            t=self.alloc();self.ccx(h[-1],ctrl[j],t);h.append(t)
        z=[None]*r
        for j in range(r-1,-1,-1):
            z[j]=self.alloc(3)
            for x,y in zip(d[j],z[j]):self.ccx(h[j],x,y)
            if j:self.remove_and(h.pop(),h[j-1],ctrl[j])
        for x in range(1,8):
            # e1 + e2/x + ... + e7/x^6 equals x iff x belongs to the group.
            def form():
                for j,u in enumerate(z[1:],1):
                    for i,k in cxscale(raised(x,-j)):self.cx(u[i],z[0][k])
                for i in range(3):
                    if not (x>>i)&1:self.x(z[0][i])
            form()
            with self.and_bit(z[0][0],z[0][1]) as t:self.ccx(t,z[0][2],bits[x-1])
            form()
        with ExitStack() as stack:
            e=ctrl[0]
            for j in range(r):
                if j:e=stack.enter_context(self.and_bit(e,ctrl[j]))
                for x,y in zip(d[j],z[j]):self.remove_and(y,e,x)
    def labels(self,split):
        # Traversal order can be identical both ways because the active intervals are disjoint.
        eq={}
        for t in range(35):
            eq[t]=self.bound(t)
            r=min(t+1,7)
            d=[self.X[t-j][:3] for j in range(r)]
            h=[eq[t-j] for j in range(r)]
            if t<34:self.x(h[0])
            bits=self.alloc(7)
            first,last=(self.from_coeffs,self.from_roots) if split else (self.from_roots,self.from_coeffs)
            first(d,h,bits)
            self.lookup(bits,[b for v in d for b in v],CHANGE)
            last(d,h,bits)
            for y in bits:self.release(y)
            if t<34:self.x(h[0])
            if t>=6:self.bound(t-6,eq.pop(t-6))
        for i in sorted(eq):self.bound(i,eq[i])
        self.mark("locator8")
    def run(self,split):
        self.labels(split)
        stats=self.stats()
        assert stats["Q"]<=876
        return [[self.v[j] for j in word] for word in self.X+self.G],stats

def main():
    fast="--fast" in sys.argv
    data,a=read9(fast);n=len(data)
    local=pack(a)
    out,down=Labels(local,n).run(True)
    expected=pack(data[:,:35])
    assert out[:35]==expected and out[35:]==local[35:]
    back,up=Labels(out,n).run(False)
    assert back==local
    print('VERIFIED labels',n,down['T'],up['T'],down['Q'],up['Q'],down['ops']['HMR'],flush=True)
    if fast:return
    save("labels8.json",dict(scope="D part of the depth-nine transfer. N is protected unchanged. Reversible direct scan of compressed polynomial coefficients.",
        weighted=102400,directed=n-102400,forward=down,inverse=up,field_polynomial=11,subsets=128,
        degree_bound=10,distinct_projected_words=128,sha_frontier=sha(a),errors=0,unpaid_HMR=0,
        peak_RSS_bytes=psutil.Process().memory_info().peak_wset))
if __name__=="__main__":main()
