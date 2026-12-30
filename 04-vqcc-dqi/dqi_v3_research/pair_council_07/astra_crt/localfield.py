# SPDX-License-Identifier: Apache-2.0
r"""Deterministic word-level experiments. Run python -I -B ..\guard.py check.py."""
from pathlib import Path
import math,hashlib,time,json,psutil
from collections import Counter
import random

HERE=Path(__file__).resolve().parent
XOR=0x1053
CG=3331
M=[CG,1,0,0,0,0,0,0,1]
CLOSE=[2048,2985,3246,3847]
exp=[1]
for j in range(4094):
    a=exp[-1]
    exp.append((a<<1)^(XOR if a>>11 else 0))
assert sorted(exp)==list(range(1,4096))
log=[0]*4096
for j,x in enumerate(exp):log[x]=j
ex=exp*2
def mul(x,y):
    return ex[log[x]+log[y]] if x and y else 0
def power(x,n):
    if n==0:return 1
    return exp[(log[x]*n)%4095] if x else 0
def inv(x):
    assert x
    return ex[4095-log[x]]
def div(x,y):return mul(x,inv(y))
def trace(x):
    z=x
    for _ in range(11):z=mul(z,z)^x
    return z
def weight(x):return power(x,8)^x^CG
def trim(f):
    while f and not f[-1]:f.pop()
    return f
def add(f,g,c=1):
    a=f[:]+[0]*max(0,len(g)-len(f))
    for j,y in enumerate(g):a[j]^=mul(y,c)
    return trim(a)
def scale(f,c):
    return trim([mul(y,c) for y in f])
def product(f,g):
    v=[0]*(len(f)+len(g)-1)
    for i,x in enumerate(f):
        for j,y in enumerate(g):v[i+j]^=mul(x,y)
    return trim(v)
def qs(b):return [b,1,1]
def divide(f,g):
    assert g and g[-1]==1
    t=f[:];u=[0]*max(0,len(f)-len(g)+1)
    for j in reversed(range(len(u))):
        c=t[j+len(g)-1];u[j]=c
        for i,z in enumerate(g):t[i+j]^=mul(c,z)
    return trim(u),trim(t)
def val(f,x):
    v=0
    for y in f[::-1]:v=mul(v,x)^y
    return v
def moments(xg,n=70):
    out=[0]*n
    for x,g in xg:
        assert x and g
        for j in range(n):
            out[j]^=g
            g=mul(g,x)
    return out
def expand(f,g,n):
    """Truncated series of f / g given in z order."""
    assert g[0]
    k=inv(g[0]);y=[]
    for j in range(n):
        v=f[j] if j<len(f) else 0
        for i in range(1,min(j+1,len(g))):v^=mul(g[i],y[j-i])
        y.append(mul(v,k))
    return y
def split(s):
    e=s[7::-1];e[0]^=s[0]
    return [s[i+8]^s[i+1]^mul(CG,s[i]) for i in range(62)],e
def packet(t,start=0,a0=0):
    """Scalar branch of the projective program, no row vectors."""
    C=t[:];h=[];a=a0
    for j in range(start,start+len(t)):
        v=C[0];h.append(v)
        if v and 2*a<=j:
            C=expand([mul(v,v)],C,len(C))
            a=j+1-a
        C=C[1:]
    return h,a
def unpack_h(h):
    a=0
    flags=[]
    for j,v in enumerate(h):
        switch=bool(v and 2*a<=j)
        flags.append(switch)
        if switch:a=j+1-a
    z=[]
    for v,sw in reversed(list(zip(h,flags))):
        z=[v]+z
        if sw:z=expand([mul(v,v)],z,len(z))
    return z
def route(h,a=0,back=False):
    data=h[:]
    for j in (reversed(range(len(h))) if back else range(len(h))):
        def front():
            if 2*a<j:
                data[2*a]^=data[j]
            elif 2*a>j+1:
                i=2*(j-a)+1
                data[i],data[j]=data[j],data[i]
        def rear():
            i=2*(j+1-a)
            if i<j:data[j]^=data[i]
        (rear if back else front)()
        if data[j]:a=j+1-a
        (front if back else rear)()
    return data,a

def padet(t):
    """Value, update, inverse from close.cpp, computed independently."""
    n=len(t)
    ad=[1];an=[];bd=[];bn=[1];a,b=0,1
    rec=[];h=[]
    def discrepancy(d,num,s,i):
        acc=num[i] if i<len(num) else 0
        for j,v in enumerate(d[:i+1]):acc^=mul(v,s[i-j])
        return acc
    for i in range(n):
        x=discrepancy(ad,an,t,i)
        assert discrepancy(bd,bn,t,i)==1
        assert ad[0]==1 and (not bd or bd[0]==0) and a+b==i+1
        h.append(x)
        rec.append(0);rec[i]=x^discrepancy(ad,an,rec,i)
        nd,nn=add(ad,bd,x),add(an,bn,x)
        if x and a<b:
            bd,bn=trim([0]+scale(ad,inv(x))),trim([0]+scale(an,inv(x)))
            a,b=b,a+1
        else:
            bd,bn=trim([0]+bd),trim([0]+bn)
            b+=1
        ad,an=nd,nn
    assert add(product(ad,bn),product(an,bd))==[0]*n+[1]
    assert rec==t
    return h,a,b

