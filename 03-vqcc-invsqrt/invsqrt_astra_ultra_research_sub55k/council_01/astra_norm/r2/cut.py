# SPDX-License-Identifier: Apache-2.0
from limited import *
import numpy as np
from itertools import combinations
import ast,functools,operator
def parity(items):return functools.reduce(operator.xor,items,0)
def indices(m):
    while m:
        i=(m&-m).bit_length()-1
        yield i
        m^=1<<i
def span(items):
    a=[0]
    for x in items:a += [i^x for i in a]
    return a
def packed(a):return int.from_bytes(np.packbits(a,bitorder='little'),'little')
def sample(d=2):
    # Each class fixes the top two bits. Restricting the free low bits to wt<=d 
    # certifies degree<=d polynomials on that class, including the truncated top interval.
    out=[1,2,3]
    for t in range(2,21,2):
        for v in (1,2,3):
            for j in range(d+1):
                for b in combinations(range(t),j):
                    y=(v<<t)+sum(1<<p for p in b)
                    if y<=N:out.append(y)
    return np.array(sorted(out),np.int64)
class Basis:
    def __init__(self):self.p={}
    def red(self,v,s=0):
        while v and (r:=self.p.get(v.bit_length())):
            v^=r[0];s^=r[1]
        return v,s
    def add(self,v,s=0):
        v,s=self.red(v,s)
        if v:
            self.p[v.bit_length()]=v,s
            return None
        return s
    def solve(self,v):
        v,s=self.red(v)
        if v==0:return s
def basis(v):
    B=Basis()
    for i,x in enumerate(v):B.add(x,1<<i)
    return B
F=[sum((k>>i&1)<<k for k in range(10)) for i in range(4)]
P=[sum(1<<k for k in range(i,10)) for i in range(10)]
U=F+[F[0]&F[1],F[0]&F[2],F[1]&F[2]]
def routes():
    r=ast.literal_eval(next(t.value for t in ast.walk(ast.parse((KEY/'vendor/norm_root.py').read_text())) if isinstance(t,ast.Assign) and isinstance(t.targets[0],ast.Name) and t.targets[0].id=='routes'))
    return [[(a,b,parity(U[i] for i in bits)) for (a,b,bits,_)in lane]for lane in r]
def bank(fn='nets.txt'):
    with open(BANK/fn) as f:
        for line in f:yield [(v>>14,v>>10&15,v&1023) for v in map(int,line.split())]
class Space:
    def __init__(self,d=2):
        self.x=x=sample(d)
        self.all=(1<<len(x))-1
        self.k=k=np.minimum(9,10-((np.array([int(a).bit_length() for a in x],np.int64)-1)//2))
        self.C=[packed(k==j) for j in range(10)]
        self.X=[packed(x>>j&1) for j in range(22)]
        self.prefix=[self.cf(v) for v in P]
        self.XD={f'x{i}':z for i,z in enumerate(self.X)}
        self.flags={f'p{j}':self.prefix[j] for j in range(2,10)}
        self.Us={f'u{j}':self.cf(z) for j,z in enumerate(U)}
    @functools.lru_cache(None)
    def cf(self,w):return parity(self.C[i] for i in indices(w))

