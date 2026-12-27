# SPDX-License-Identifier: Apache-2.0
# Adapted gates and phase repair from island_astra_real_femoco_freeangle/oracle.py.
# Branch layout, truncated interpolation and common-product circuit are in compiler.py.
from collections import Counter
import numpy as np

def ones(mask):
    while mask:
        lsb=mask&-mask
        yield lsb.bit_length()-1
        mask^=lsb

def ints(t,b):
    return [sum(int(v)<<(i*b) for i,v in enumerate(row)) for row in t]

def zeta(table):
    a=table.copy()
    d=1
    while d<len(a):
        for r in range(0,len(a),d*2):
            for i in range(r+d,min(r+2*d,len(a))):
                a[i]^=a[i-d]
        d*=2
    return a

class Circuit:
    def __init__(self,n,b,j,save):
        self.n,self.width=n,b*j
        self.temp=n+self.width
        self.cost=Counter()
        self.qubits=self.temp
        self.text=[] if save else None
        if save:
            for r in range(j+1):
                name="selection" if r==0 else f"word_{r-1}"
                self.text.append(f'REGISTER r{r} "{name}"')
                start=0 if r==0 else n+(r-1)*b
                for q in range(start,start+(b if r else n)):
                    self.text.append(f'APPEND_TO_REGISTER q{q} r{r}')

    def add(self,op,*qubits,read=None,write=None):
        self.cost[op]+=1
        if qubits:
            self.qubits=max(self.qubits,1+max(qubits))
        if self.text is not None:
            line=op+"".join(f" q{q}" for q in qubits)
            if read is not None:
                line+=f" if b{read}"
            if write is not None:
                line+=f" b{write}"
            self.text.append(line)

    def put(self,a,b,t):
        self.add("R",t)
        self.add("CCX",a,b,t)

    def erase(self,a,b,t):
        self.add("HMR",t,write=0)
        self.add("CZ",a,b,read=0)

    def fan(self,v,src):
        for k in ones(v):
            if src is None:
                self.add("X",self.n+k)
            else:
                self.add("CX",src,self.n+k)

    def term(self,a,b,v):
        # Linear conjugation adds ab times the entire output vector to an
        # arbitrary dirty target, including any previous contents.
        pivot=(v&-v).bit_length()-1
        rest=v^(1<<pivot)
        d=self.n+pivot
        self.fan(rest,d)
        self.add("CCX",a,b,d)
        self.fan(rest,d)

    def product_tree(self,coeff,axes,rank):
        paths={}
        for mask,val in enumerate(coeff):
            if not val:
                continue
            node=paths
            for i in axes:
                if mask&(1<<i):
                    node=node.setdefault(i,{})
            node[-1]=val
        pool=list(range(127,self.temp+rank-1,-1))
        if len(pool)<4:
            raise ValueError(f"{len(pool)} clean ladder qubits for rank {rank}")
        # A low-degree term is cheaper to stream through a clean AND than
        # through two layers of linear fanout. For deep products, temporarily
        # erase the nearest occupied predecessor below the current prefix.
        stack=[]
        def walk(node,src):
            if -1 in node:
                self.fan(node[-1],src)
            for i,child in node.items():
                if i==-1: continue
                if src is None:
                    walk(child,i)
                    continue
                if not pool and len(child)==1 and -1 in child:
                    self.term(src,i,child[-1])
                    continue
                victim=None
                if not pool:
                    for m in range(len(stack)-2,-1,-1):
                        item=stack[m]
                        if item[3] and (m==0 or stack[m-1][3]):
                            victim=item
                            break
                    if victim is None:
                        if len(child)==1 and -1 in child:
                            self.term(src,i,child[-1])
                            continue
                        raise ValueError("ladder exhausted")
                    victim[3]=False
                    self.erase(*victim[:3])
                    pool.append(victim[2])
                t=pool.pop()
                self.put(src,i,t)
                stack.append([src,i,t,True])
                walk(child,t)
                stack.pop()
                self.erase(src,i,t)
                if victim is not None:
                    self.put(*victim[:3])
                    victim[3]=True
                else:
                    pool.append(t)
        walk(paths,None)

    def phase(self,h,n):
        # Measurement leaves (-1)^(b.h). Keep one bank of low half-products
        # and walk the other bank depth first. Each monomial factors in two.
        half=n//2
        low=(1<<half)-1
        base=self.temp
        refs={0:None,**{1<<i:i for i in range(half)}}
        init=[]
        for m in range(1,low+1):
            if m in refs: continue
            args=(refs[m&-m],refs[m&(m-1)],base+len(init))
            refs[m]=args[2]
            init.append(args)
            self.put(*args)
        def walk(k,mask,control,top):
            for m,q in refs.items():
                b=h[mask|m]
                corr=tuple(i for i in (control,q) if i is not None)
                name=("NEG","Z","CZ")[len(corr)]
                for bit in ones(b):
                    self.add(name,*corr,read=1+bit)
            for i in range(k,n):
                if control is None:
                    walk(i+1,1<<i,i,top)
                else:
                    self.put(control,i,top)
                    walk(i+1,mask|(1<<i),top,top+1)
                    self.erase(control,i,top)
        walk(half,0,None,base+len(init))
        for args in reversed(init):
            self.erase(*args)


# Streaming recursion adapted from island_astra_real_femoco_freeangle/quad_oracle.py.
def stream(circ,coeff,h,base,late=()):
    """Keep only live prefixes, repair their HMR phases in the same banks.

    With ten axes, visiting the largest next axis first guarantees the
    five-wire bound. Every retained non-last ancestor skips a distinct
    axis. In the last child we can immediately measure the parent and
    carry its phase obligation as one additional bit of that monomial.
    """
    pool=list(range(127,circ.temp+base-1,-1))
    serial=base
    def defer(q,mask):
        nonlocal serial
        circ.add("HMR",q,write=1+serial)
        h[mask]|=1<<serial
        serial+=1
        pool.append(q)
    def walk(mask,src):
        circ.fan(coeff[mask],src)
        lo=mask.bit_length()
        dropped=False
        for i in range(9,lo-1,-1):
            child=mask|(1<<i)
            if child>=len(coeff) or child in late:continue
            if src is None:
                walk(child,i)
                continue
            if not pool:
                assert i==9 and coeff[child]
                circ.term(src,i,coeff[child])
                continue
            q=pool.pop()
            circ.put(src,i,q)
            if (i==lo and mask.bit_count()>=2 and i<9 and
                (child|(1<<(i+1)))<len(coeff) and (not late or len(pool)<(9-i)//2)):
                defer(src,mask)
                dropped=True
            done=walk(child,q)
            if not done:
                if dropped:
                    defer(q,child)
                else:
                    circ.erase(src,i,q)
                    pool.append(q)
        return dropped
    walk(0,None)
    assert len(set(pool))==len(pool)==128-circ.temp-base

