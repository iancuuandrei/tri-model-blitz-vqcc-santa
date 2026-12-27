"""Quantum dependency projection only. No circuit serialization, no simulator.
PyCircuitBuilder alloc/free stacks as in source.zip. Clock counts projection events,
including scope and lifetime markers. Classical-only events have no dependencies here.
"""
from safety import check
from array import array as vector
from collections import Counter
import zlib
class q(int):
    @property
    def id(self):return int(self)
class b(int):
    @property
    def id(self):return int(self)-1048576
class array(tuple):
    def __getitem__(self,key):
        x=tuple.__getitem__(self,key)
        return array(x) if type(key) is slice else x
class GF2Field:
    def __init__(self,degree,modulus=None):
        self.degree=degree
        self.modulus=modulus or {1:3,2:7,3:11,4:19,6:67,12:4179}[degree]
        self.primitive_element=2
        n=2**degree-1
        self.n=n
        r=1
        log=[0]*(n+1)
        exp=[]
        for i in range(n):
            exp.append(r);log[r]=i
            r*=2
            if r>n:r^=self.modulus
        assert r==1 and len(set(exp))==n
        self.exp=exp*2
        self.log=log
    def mul(self,x,y):
        if not x or not y:return 0
        return self.exp[self.log[x]+self.log[y]]
    def invert(self,x):
        assert x
        return self.exp[self.n-self.log[x]]
    def pow(self,x,n):
        if not x:return int(not n)
        return self.exp[(self.log[x]*n)%self.n]
    def square(self,x):return self.mul(x,x)
    def sqrt(self,x):return self.pow(x,1<<(self.degree-1))
    def divide(self,x,y):return self.mul(x,self.invert(y))

# Packed dependencies. 3-wire events use top two bits. Other codes use high twelve.
CX,SWAP,X,Z,CZ,HMR,RESET,MX,MCX,MSWAP,ALLOC,FREE,BEGIN,END=range(3072,3086)
def seq(x):return x if isinstance(x,tuple) or type(x) is list else (x,)
def lanes(*args):
    v=[seq(i) for i in args]
    n=max(map(len,v))
    if any(len(i)==0 for i in v):return ()
    assert all(len(i) in (1,n) for i in v)
    return zip(*(i if len(i)==n else i*n for i in v))
class CircuitBuilder:
    def __init__(self):
        self.max_qubits=889
        self.Q=self.B=0
        self.qfree=[];self.bfree=[]
        self.live=set()
        self.cnt=Counter()
        self.step0=0
        self.vec=vector('I');self.add=self.vec.append
        self.tags=[];self.depth=0;self.total=0;self.tcond=0
        self.name=''
        self.minibatch=0
        self.tracing=False
    def begin(self,file):
        self.file=file
        self.compressor=zlib.compressobj(1)
        self.tracing=True
    @property
    def pos(self):return self.step0+len(self.vec)
    def flush(self):
        if not self.tracing:return
        if self.vec:
            self.file.write(self.compressor.compress(self.vec))
            self.step0+=len(self.vec)
            del self.vec[:]
        check()
    def close(self):
        self.flush()
        self.file.write(self.compressor.flush())
        self.file.close()
    def set_max_qubits(self,n):self.max_qubits=n
    @property
    def num_allocated_qubits(self):return len(self.live)
    @property
    def num_free_qubits(self):return self.max_qubits-len(self.live)
    def alloc_qubits(self,n):
        if len(self.vec)>262144:self.flush()
        assert self.num_free_qubits>=n,(self.num_free_qubits,n)
        a=[]
        for _ in range(n):
            if self.qfree:t=self.qfree.pop()
            else:t=q(self.Q);self.Q+=1
            self.live.add(t);a.append(t)
            self.add((ALLOC<<20)|t)
        return array(a)
    def alloc_bits(self,n):
        a=[]
        for _ in range(n):
            if self.bfree:t=self.bfree.pop()
            else:t=b(self.B+1048576);self.B+=1
            a.append(t)
        return array(a)
    def create_quantum_register(self,n,name):return self.alloc_qubits(n)
    def create_classical_register(self,n,name):return self.alloc_bits(n)
    def free(self,reg):
        for t in seq(reg):
            if type(t) is q:self.live.remove(t);self.qfree.append(t);self.add((FREE<<20)|t)
            else:assert type(t) is b;self.bfree.append(t)
    def bit_store(self,*args,**kw):pass
    def push_condition(self,*a):
        self.depth+=1
        self.add(BEGIN<<20)
    def pop_condition(self):
        self.depth-=1;assert self.depth>=0
        self.add(END<<20)
    def info_tag(self,s):
        if s.startswith('hybrid/'):
            self.flush()
            self.name=s[7:]
            self.tags.append(dict(stage=self.name,clock=self.pos,T=self.total,cond=self.tcond,allocated=sorted(self.live),depth=self.depth))
            print('scope',self.name,self.pos,self.total,check(),flush=True)
    def x(self,t,control=None):
        for a in seq(t):
            if type(a) is q:self.add(((X if control is None else MX)<<20)|a)
    def z(self,t,control=None):
        for a in seq(t):
            if type(a) is q:self.add((Z<<20)|a)
    def hmr(self,x,m,*args,**kw):
        for a in seq(x):
            assert type(a) is q
            self.add((HMR<<20)|a);self.cnt['hmr']+=1
    def cx(self,x,y,control=None):
        if type(x) is q and type(y) is q:
            self.add(((CX if control is None else MCX)<<20)|(x<<10)|y)
        elif type(y) is b or (type(y) in (array,list,tuple) and len(y) and type(y[0]) is b):
            assert type(x) is not q
        else:
            for a,c in lanes(x,y):
                if type(c) is not q:assert type(a) is not q;continue
                if type(a) is q:self.add(((CX if control is None else MCX)<<20)|(a<<10)|c)
                elif type(a) is b:self.add((MX<<20)|c)
                elif a:self.add(((X if control is None else MX)<<20)|c)
        if len(self.vec)>524288:self.flush()
    def cz(self,x,y,control=None):
        if type(x) is q and type(y) is q:
            self.add((CZ<<20)|(x<<10)|y)
        else:
            for a,c in lanes(x,y):
                if type(a) is q:
                    if type(c) is q:self.add((CZ<<20)|(a<<10)|c)
                    else:self.add((Z<<20)|a)
                elif type(c) is q:self.add((Z<<20)|c)
    def swap(self,x,y,control=None):
        for a,c in lanes(x,y):
            if type(a) is q:
                assert type(c) is q
                self.add(((SWAP if control is None else MSWAP)<<20)|(a<<10)|c)
            else:assert type(c) is not q
    def _triple(self,k,a,c,d,ctrl):
        if type(a) is q and type(c) is q and type(d) is q:
            if ctrl is not None:self.push_condition(ctrl)
            self.total+=1
            self.tcond+=int(bool(self.depth))
            self.cnt[k]+=1
            self.add((k<<30)|(a<<20)|(c<<10)|d)
            if ctrl is not None:self.pop_condition()
        elif k==0:
            if type(d) is q:
                if type(a) is q:self.cx(a,d,control=c)
                elif type(c) is q:self.cx(c,d,control=a)
                else:self.add((MX<<20)|d)
            else:assert type(a) is not q and type(c) is not q
        elif k==1:
            qs=[x for x in (a,c,d) if type(x) is q]
            if len(qs)==2:self.cz(*qs)
            if len(qs)==1:self.z(*qs)
        else:assert type(a) is not q;self.swap(c,d,control=a)
    def ccx(self,x,y,z,control=None):
        if type(x) is q and type(y) is q and type(z) is q:self._triple(0,x,y,z,control)
        elif type(z) is b:return
        else:
            for a,c,d in lanes(x,y,z):self._triple(0,a,c,d,control)
    def ccz(self,x,y,z,control=None):
        for a,c,d in lanes(x,y,z):self._triple(1,a,c,d,control)
    def cswap(self,x,y,z,control=None):
        for a,c,d in lanes(x,y,z):self._triple(2,a,c,d,control)
    def init_and(self,x,y,z,control=None):
        for a,c,d in lanes(x,y,z):
            if type(d) is q:self.add((RESET<<20)|d)
            self._triple(0,a,c,d,control)
    def del_and(self,x,y,z,control=None):
        for a,c,d in lanes(x,y,z):
            if type(d) is q:self.hmr(d,None);self.cz(a,c)
