# SPDX-License-Identifier: Apache-2.0
"""A small reversible Boolean compiler. Affine GF(2) forms use bit zero as the constant."""
from collections import Counter,defaultdict
from decimal import Decimal,localcontext
from pathlib import Path
import json
def idx(x):
    assert x>1 and x.bit_count()==1,x
    return x.bit_length()-2
def bits(a):
    while a:
        p=a&-a
        yield p
        a^=p
def bitvec(a,n): return [a>>i&1 for i in range(n)]
class Emit:
    def __init__(self):self.ops=[]
    def gate(self,g,*v,m=None):
        self.ops.append((g,tuple(idx(q) for q in v),m))
    def cx(self,a,t):
        assert not a&t
        for bit in bits(a):
            if bit==1:self.gate('X',t)
            else:self.gate('CX',bit,t)
    def ccx(self,a,b,t):
        assert not (a|b)&t
        if not a or not b:return
        if a==1 or b==1 or a==b:return self.cx(a&b if a==b else a if b==1 else b,t)
        if a==(b^1):return
        # row-reduce the two control forms and unform them after the gate.
        pa=(a&~1)&-(a&~1)
        self.cx(a^pa,pa)
        be=b^(a^pa if b&pa else 0)
        pb=(be&~(1|pa))&-(be&~(1|pa))
        assert pb
        self.cx(be^pb,pb)
        self.gate('CCX',pa,pb,t)
        self.cx(be^pb,pb)
        self.cx(a^pa,pa)
    def z(self,x,m):
        for bit in bits(x):
            if bit==1:self.gate('NEG',m=m)
            else:self.gate('Z',bit,m=m)
    def cz(self,x,y,m):
        for a in bits(x):
            for b in bits(y):
                if a==1 or b==1 or a==b:self.z(b if a==1 else a,m)
                else:self.gate('CZ',a,b,m=m)
    def maj(self,a,b,c,t):
        self.ccx(a^c,b^c,t)
        self.cx(c,t)
    def repair(self,a,b,c,m):
        self.cz(a^c,b^c,m)
        self.z(c,m)
class Circuit:
    def __init__(self,Q,smart=False):
        self.Q=Q
        self.smart=smart
        self.free=[2<<i for i in reversed(range(Q))]
        self.x=self.take(22)
        self.layers=[]
        self.mark='input'
        self.num_m=0
        self.peak=22
        self.live={}
        self.rot=[]
    def take(self,n):
        assert len(self.free)>=n,(self.mark,n,len(self.free))
        u=[self.free.pop() for _ in range(n)]
        self.peak=max(getattr(self,'peak',0),self.Q-len(self.free))
        return u
    def drop(self,u):
        for p in reversed(u):
            assert p not in self.free
            self.free.append(p)
    def hmr(self,ops,q):
        m=self.num_m
        self.num_m+=1
        ops.gate('HMR',q,m=m)
        return m
    def layer(self):
        a,b=Emit(),Emit()
        self.layers.append((self.mark,a,b))
        return a,b
    def mirror(self,fn):
        a,b=self.layer()
        fn(a)
        b.ops=list(reversed(a.ops))
    def xor(self,a,t):self.mirror(lambda w:w.cx(a,t))
    def tmp_and(self,a,b,t):
        f,r=self.layer()
        f.ccx(a,b,t)
        r.cz(a,b,self.hmr(r,t))
    def multi_and(self,expr,t):
        assert len(expr)>1
        s=self.take(len(expr)-2)
        f,r=self.layer()
        stages=list(zip([expr[0]]+s,expr[1:],s+[t]))
        for a,b,c in stages:f.ccx(a,b,c)
        for a,b,c in stages[-2::-1]:
            if c==t:continue
            f.cz(a,b,self.hmr(f,c))
        if self.smart:
            a,b,c=stages[-1]
            check=self.hmr(r,c)
            r.gate('PUSH_CONDITION',m=check)
            for x,y,z in stages[:-1]:r.ccx(x,y,z)
            r.cz(a,b,check)
            for x,y,z in reversed(stages[:-1]):r.cz(x,y,self.hmr(r,z))
            r.gate('POP_CONDITION')
        else:
            for a,b,c in stages[:-1]:r.ccx(a,b,c)
            for a,b,c in reversed(stages):r.cz(a,b,self.hmr(r,c))
        self.drop(s)
    def swap(self,k,a,b):
        self.mirror(lambda w:w.gate('CSWAP',k,a,b))
    def add(self,A,B,cin=0,neg=0):
        """B += (-1)**neg * (A+cin) mod 2**len(B), disjoint A and B."""
        assert len(A)==len(B)
        while B and not A[0] and not cin:A=A[1:];B=B[1:]
        if not B:return
        assert all(not x&sum(B) for x in A+[cin,neg])
        f,r=self.layer()
        # The complement can be treated symbolically in the carry expressions.
        # The carry into the final cell is XORed directly into that cell.
        n=len(B)-2
        if n<0:
            f.cx(A[0]^cin,B[0]);r.cx(A[0]^cin,B[0])
            return
        pool=self.take(min(n,len(self.free)))
        s=len(pool)
        assert s*(s+1)//2>=n,(self.mark,n,s)
        m=[None]*(n+1)
        c=cin
        for i in range(n):
            t=pool[i%s]
            f.maj(A[i],B[i]^neg,c,t)
            f.cx(A[i]^c,B[i])
            if i:m[i]=self.hmr(f,c)
            c=t
        f.maj(A[n],B[n]^neg,c,B[n+1]);f.cx(A[n+1],B[n+1])
        f.cx(A[n]^c,B[n])
        if n:m[n]=self.hmr(f,c)
        def walk(i,c,pool):
            if i==n:
                r.cx(A[n]^c,B[n])
                r.cx(A[n+1],B[n+1]);r.maj(A[n],B[n]^neg,c,B[n+1])
                return
            j=min(len(pool),n-i)
            if self.smart and n-i>j:
                j=min(j,n-i-j+1)
            C=[c]+pool[:j]
            def release(k):
                mm=self.hmr(r,C[k+1])
                r.repair(A[i+k],B[i+k]^neg,C[k],mm)
            for k in range(j):
                z=i+k
                r.cx(A[z]^C[k],B[z])
                r.maj(A[z],B[z]^neg,C[k],C[k+1])
                r.z(C[k+1],m[z+1])
            if n>i+j:
                for k in reversed(range(j-1)):release(k)
                walk(i+j,C[j],pool[:j-1]+pool[j:])
                if self.smart:
                    check=self.hmr(r,C[j])
                    r.gate('PUSH_CONDITION',m=check)
                for k in range(j-1):
                    r.maj(A[i+k],B[i+k]^neg,C[k],C[k+1])
                if self.smart:
                    r.repair(A[i+j-1],B[i+j-1]^neg,C[j-1],check)
                    for k in reversed(range(j-1)):release(k)
                    r.gate('POP_CONDITION')
                    return
            else:walk(i+j,C[j],[])
            for k in reversed(range(j)):release(k)
        walk(0,cin,pool)
        self.drop(pool)
    def angles(self,Y):
        for i,q in enumerate(Y):
            if q==0:continue
            f,r=self.layer()
            f.ops.append(('ROT',(idx(q),),i))
            self.rot.append(i)
    def seq(self):
        for label,f,r in self.layers:
            for op in f.ops:yield label,'forward',op
        for label,f,r in reversed(self.layers):
            for op in r.ops:yield label,'undo',op
    def stats(self):
        c=defaultdict(Counter)
        gates=Counter()
        wires=set()
        weight=1
        for label,side,(g,v,m) in self.seq():
            gates[g]+=1
            wires.update(v)
            if g=='PUSH_CONDITION':weight*=.5
            elif g=='POP_CONDITION':weight*=2
            c[label][side]+=weight*int(g in ('CCX','CCZ','CSWAP'))
        assert weight==1
        total=sum(v['forward']+v['undo'] for v in c.values())
        return dict(Q=max(wires)+1,allocator_peak=self.peak,distinct=len(wires),measures=self.num_m,ops=sum(gates.values()),
                    gates=dict(gates),stages={k:dict(v) for k,v in c.items()},toffoli=total,rot_slots=len(self.rot))
    def dump(self,path,angles):
        with open(path,'w',encoding='ascii',newline='\n') as out:
            print('REGISTER r0 "x"',file=out)
            for q in self.x:print('APPEND_TO_REGISTER q%d r0'%idx(q),file=out)
            for label,side,(g,v,m) in self.seq():
                if g=='ROT':
                    with localcontext() as ctx:
                        ctx.prec=100
                        val=Decimal(int(angles[m]))/Decimal(1<<63)
                        value=format(val,'f')
                        if '.' not in value:value+='.0'
                    print('Z_POW q%d %s'%(v[0],value),file=out)
                else:
                    gate=g+''.join(f' q{i}' for i in v)
                    if m is not None:gate+=(' b' if g=='HMR' else ' if b')+str(m)
                    print(gate,file=out)
