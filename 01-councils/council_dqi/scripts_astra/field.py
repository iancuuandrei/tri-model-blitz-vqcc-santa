# SPDX-License-Identifier: Apache-2.0
"""Independent bit-level arithmetic for the pinned RS benchmark. No circuit is emitted."""
from functools import reduce
from operator import xor
from pathlib import Path
import math
BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b")
OUT = Path(__file__).resolve().parent
def total(seq): return reduce(xor,seq,0)
def dot(a,b): return (a&b).bit_count()&1
def mulmod(a,b,poly):
    top=1<<(poly.bit_length()-1)
    z=0
    while b:
        if b&1: z^=a
        a<<=1
        if a&top:a^=poly
        b>>=1
    return z
def tables(n,poly):
    ex=[1]
    for _ in range((1<<n)-2): ex.append(mulmod(2,ex[-1],poly))
    assert len(set(ex))==len(ex) and mulmod(2,ex[-1],poly)==1
    log=[0]*(1<<n)
    for i,x in enumerate(ex):log[x]=i
    return ex+ex,log
ex,lg=tables(12,0x1053)
def f(x,y):return ex[lg[x]+lg[y]] if x and y else 0
def fi(x):return ex[4095-lg[x]] if x else 0
def powf(x,j):return ex[(lg[x]*j)%4095] if x else int(j==0)
def sq(x):return f(x,x)
def root(x):return powf(x,2048)
def ka(t):return 2048^t^sq(t)
def conj(s):return s^(s>>12)
def k(x,y):
    a,b=x&4095,x>>12
    c,d=y&4095,y>>12
    u=f(a,c)
    return (u^f(2048,f(b,d)))|((f(a^b,c^d)^u)<<12)
def ks(x,t):return f(x&4095,t)|(f(x>>12,t)<<12)
def norm(x):return k(x,conj(x))
def ki(x):return ks(conj(x),fi(norm(x)))
def kref(x,y):
    a,b=x&4095,x>>12
    c,d=y&4095,y>>12
    m=lambda m,n:mulmod(m,n,0x1053)
    return (m(a,c)^m(2048,m(b,d)))|((m(a,d)^m(b,c)^m(b,d))<<12)
def kipow(x):
    z=x
    for _ in range(22):z=k(k(z,z),x)
    return k(z,z)
def rowscale(x,c):return ks(x,c)
def peval(p,x,mul=f):
    z=0
    for t in reversed(p):z=t^mul(z,x)
    return z
def padd(a,b):
    v=[0]*max(len(a),len(b))
    for p in (a,b):
        for i,x in enumerate(p):v[i]^=x
    return v
def pmul(a,b):
    v=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):v[i+j]^=f(x,y)
    return v
def interp(xs,ys):
    ans=[0]*len(xs)
    for i,x in enumerate(xs):
        a=[1]
        for j,y in enumerate(xs):
            if j!=i:a=pmul(a,[y,1])
        r=f(ys[i],fi(peval(a,x)))
        ans=padd(ans,[f(r,t) for t in a])
    return ans
def lin(cols,x):return total(v for i,v in enumerate(cols) if (x>>i)&1)
def invcols(cols):
    out={}
    for i,v in enumerate(cols):
        w=1<<i
        while v:
            j=v.bit_length()-1
            if j not in out:out[j]=(v,w);break
            a,b=out[j];v^=a;w^=b
        assert v
    def solve(v):
        w=0
        while v:
            a,b=out[v.bit_length()-1];v^=a;w^=b
        return w
    return [solve(1<<i) for i in range(len(cols))]
gexp,glog=tables(6,0x43)
def g(x,y):return gexp[glog[x]+glog[y]] if x and y else 0
def gi(x):return gexp[63-glog[x]] if x else 0
beta=next(x for x in range(2,4096) if powf(x,6)^x^1==0)
theta=next(x for x in range(2,4096) if powf(x,64)^x==1)
base=[powf(beta,i) for i in range(6)]
cols=base+[f(theta,x) for x in base]
forward=[lin(invcols(cols),1<<j) for j in range(12)]
dec=[lin(forward,x)for x in range(4096)]
enc=[lin(cols,x)for x in range(4096)]
delta=dec[sq(theta)^theta]
assert delta<64 and all(enc[dec[x]]==x for x in range(4096))
def cj6(x):return powf(x,64)
def n6(x):return dec[f(x,cj6(x))]
def quarters(x):return [a for v in (dec[x&4095],dec[x>>12]) for a in (v&63,v>>6)]
def joinq(q):return enc[q[0]|(q[1]<<6)]|(enc[q[2]|(q[3]<<6)]<<12)
def khalf(x):return x&4095,x>>12
def phase_error(a,b):return (a^b).bit_count()
class Check:
    """One exact comparison per independent old-value HMR coefficient."""
    def __init__(self,cap=24):self.cap=cap;self.checked=0;self.neg=0;self.live=0;self.peak=0;self.t=0
    def bill(self,amount,extra=0):
        self.t+=amount
        self.peak=max(self.peak,self.live+extra)
        assert self.peak<=self.cap
    def hold(self,n):
        self.live+=n
        self.bill(0)
        assert self.live>=0
    def pay(self,measured,reconstruction,width,negative=False):
        assert 0<=measured<1<<width and measured==reconstruction,(measured,reconstruction)
        self.checked+=width
        if negative:self.neg+=measured.bit_count()
    def finish(self):
        assert self.live==0
        return self.t,self.peak

