# SPDX-License-Identifier: Apache-2.0
"""Fold a binary address hypercube and emit an XOR circuit with a phase repair.

Only kickmix is required for conversion from the generated circuit text to KMB.
The truth-table completion and GF(2) arithmetic use Python integers.
"""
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

def complete(data,care):
    """Interpolate a vector-valued partial truth table in positive polarity.

    The first recursive result describes the derivative on the common care
    set. A high-only constraint then fixes the base at that address.
    """
    if len(data)==1:
        return [data[0]&care[0]]
    m=len(data)//2
    if not any(care):
        return [0]*len(data)
    if all(c==care[0] for c in care):
        return [x&care[0] for x in data]
    d=complete([x^y for x,y in zip(data[:m],data[m:])],
               [x&y for x,y in zip(care[:m],care[m:])])
    g=complete([(data[i]&care[i])|((data[i+m]^d[i])&~care[i]&care[i+m]) for i in range(m)],
               [x|y for x,y in zip(care[:m],care[m:])])
    return g+[x^y for x,y in zip(g,d)]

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

def fold_batch(delta,n,b,j,save=True):
    size=1<<(n-1)
    g=zeta(delta[:size])
    h=zeta([a^d for a,d in zip(delta,delta[size:])])
    h.extend([0]*(size-len(h)))
    mask=0
    for v in h:
        mask|=v
    targets=list(ones(mask))
    rc=len(targets)
    h=[sum(((v>>t)&1)<<i for i,t in enumerate(targets)) for v in h]
    term=[a|(v<<(b*j)) for a,v in zip(g,h)]
    circ=Circuit(n,b,j,save)
    circ.product_tree(term,range(n-1),rc)
    for i,t in enumerate(targets):
        circ.add("CCX",n-1,circ.temp+i,n+t)
    for i in range(rc):
        circ.add("HMR",circ.temp+i,write=1+i)
    if rc: circ.phase(h,n-1)
    assert circ.qubits<=128
    return circ,rc

def plan(z,live,b=12,j=5):
    n=(len(z)-1).bit_length()
    assert n==12 and z.shape[1]%j==0
    half=1<<(n-1)
    prev=[0]*len(z)
    result=[]
    completed=z.copy()
    for k in range(0,z.shape[1],j):
        target=ints(z[:,k:k+j],b)
        masks=ints(live[:,k:k+j].astype(int)*((1<<b)-1),b)
        delta=[a^p for a,p in zip(target,prev)]
        # Free words are filled to reduce the derivative, with the shared
        # LSB constraints retained throughout the stream.
        lo,hi=delta[:half],delta[half:]
        m0,m1=masks[:half],masks[half:]
        mask=(1<<(j*b))-1
        lowbits=ints(np.full((1,j),3),b)[0]
        join=[a&d for a,d in zip(m0,m1)]
        diff=[(a^d)&m for a,d,m in zip(lo,hi,join)]
        diff=complete(diff+[0]*(half-len(diff)),[m|lowbits for m in join]+[0]*(half-len(join)))
        for i in range(len(hi)):
            lo[i]=(lo[i]&m0[i])|((hi[i]^diff[i])&~m0[i]&m1[i])
            hi[i]=lo[i]^diff[i]
        delta=lo+hi
        prev=[p^d for p,d in zip(prev,delta)]
        assert all(((p^v)&m)==0 for p,v,m in zip(prev,target,masks))
        for t in range(j):
            completed[:,k+t]=[(u>>(b*t))&((1<<b)-1) for u in prev]
        result.append(delta)
    return result,completed
