# SPDX-License-Identifier: Apache-2.0
"""Bit-sliced, pure CPU interpreter of the source emitter operations used by S1."""
from functools import cache
from collections import Counter
import random,sys
def peak_mb():
    import ctypes as c,os
    if os.name=='nt':
        arr=(c.c_size_t*12)()
        fn=c.windll.psapi.GetProcessMemoryInfo
        assert fn(c.c_void_p(-1),c.byref(arr),c.sizeof(arr))
        return round(arr[1]/1e6,3)
    import resource
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024/1e6,3)
@cache
def table(d,m):
    r=(1<<d)-1
    log=[0]*(r+1);exp=[0]*(2*r+1)
    x=1
    for i in range(r):
        log[x]=i;exp[i]=exp[i+r]=x
        x<<=1
        if x>r:x^=m
    assert x==1 and len(set(exp[:r]))==r
    return log,exp
class GF2Field:
    def __init__(self,d,modulus=None):
        self.degree=d
        self.modulus=modulus or {2:7,3:11,4:19,6:67,8:285,12:0x1053}[d]
        self.primitive_element=2
        self.log,self.exp=table(d,self.modulus)
        self.r=(1<<d)-1
    def mul(self,a,b):return self.exp[self.log[a]+self.log[b]] if a and b else 0
    def pow(self,x,e):return self.exp[(self.log[x]*e)%self.r] if x else int(e==0)
    def square(self,a):return self.mul(a,a)
    def invert(self,a):
        if not a:raise ZeroDivisionError()
        return self.exp[self.r-self.log[a]]
    def div(self,a,b):return self.mul(a,self.invert(b))
class q:
    __slots__=('id','v')
    def __init__(self,i):self.id=i;self.v=0
    def __repr__(self):return f'{type(self).__name__}{self.id}'
class b(q):pass
array=list
class Builder:
    def __init__(self,n=0,seed=66):
        self.n=n;self.rng=random.Random(seed)
        self.full=(1<<n)-1
        self.active=self.full;self.stack=[]
        self.freeq=[];self.nextq=0
        self.peak=self.T=self.num_allocated_qubits=self.cb=self.nextb=self.phase=0
        self.errors=0;self.conditional=Counter();self.charged=0
        self.on_t=None;self.windows=[]
    def alloc_qubits(self,n):
        ret=[]
        for i in range(n):
            if self.freeq:ret.append(self.freeq.pop())
            else:ret.append(q(self.nextq));self.nextq+=1
        self.num_allocated_qubits+=n
        self.peak=max(self.peak,self.num_allocated_qubits)
        for w in self.windows:w['peak']=max(w['peak'],self.num_allocated_qubits)
        assert self.peak<=889,self.peak
        return ret
    def alloc_bits(self,n):
        self.cb+=n;self.nextb+=n
        return [b(i) for i in range(self.nextb-n,self.nextb)]
    def free(self,w):
        if isinstance(w,q):w=[w]
        for x in w:
            if type(x) is b:self.cb-=1
            else:
                self.errors|=x.v
                x.v=0
                self.num_allocated_qubits-=1
                self.freeq.append(x)
    def push_condition(self,x):
        self.stack.append(self.active);self.active&=x.v
    def pop_condition(self):self.active=self.stack.pop()
    def Tgate(self,kind,x,y,z):
        if type(x) is q and type(y) is q and type(z) is q:
            self.T+=1
            if self.n:self.charged+=self.active.bit_count() if self.stack else self.n
            if self.stack:self.conditional[len(self.stack)]+=1
            if self.on_t:self.on_t(self,kind,x,y,z)
    def x(self,w):
        if isinstance(w,q):w.v^=self.active
        else:
            for x in w:x.v^=self.active
    def z(self,w):
        if isinstance(w,q):self.phase^=w.v&self.active
        else:
            for x in w:self.phase^=x.v&self.active
    def neg(self):self.phase^=self.active
    def cx(self,x,y):
        if isinstance(x,q) and isinstance(y,q):
            if self.n:y.v^=(x.v&self.active if self.stack else x.v)
        else:
            for a,c in pairs(x,y):self.cx(a,c)
    def cz(self,x,y):
        if x is True:return self.z(y)
        if y is True:return self.z(x)
        if isinstance(x,q) and isinstance(y,q):
            if self.n:self.phase^=x.v&y.v&self.active
        else:
            for a,c in pairs(x,y):self.cz(a,c)
    def swap(self,x,y):
        for a,c in pairs(x,y):
            t=(a.v^c.v)&self.active;a.v^=t;c.v^=t
    def cswap(self,p,x,y):
        for a,c in pairs(x,y):
            self.Tgate('cswap',p,a,c)
            t=(a.v^c.v)&p.v&self.active;a.v^=t;c.v^=t
    def ccx(self,x,y,z):
        self.Tgate('ccx',x,y,z)
        if self.n:z.v^=x.v&y.v&self.active
    def ccz(self,x,y,z):
        self.Tgate('ccz',x,y,z)
        if self.n:self.phase^=x.v&y.v&z.v&self.active
    def init_and(self,x,y,z):
        self.Tgate('init_and',x,y,z)
        self.errors|=z.v&self.active
        z.v^=x.v&y.v&self.active
    def del_and(self,x,y,z):
        z.v^=x.v&y.v&self.active
        self.errors|=z.v&self.active
    def hmr(self,x,m):
        for a,c in pairs(x,m):
            t=self.rng.getrandbits(self.n)&self.active
            c.v=(c.v&~self.active)|t
            self.phase^=t&a.v
            a.v&=~self.active
    def bit_store(self,w,v,control=None):
        if control is not None:
            for a,c in pairs(w,control):
                mask=self.active&c.v
                if v:a.v|=mask
                else:a.v&=~mask
        else:
            for a in ([w] if isinstance(w,q) else w):
                if v:a.v|=self.active
                else:a.v&=~self.active
def pairs(x,y):
    if isinstance(x,q):
        if isinstance(y,q):return ((x,y),)
        return ((x,t) for t in y)
    if isinstance(y,q):return ((t,y) for t in x)
    return zip(x,y,strict=True)
