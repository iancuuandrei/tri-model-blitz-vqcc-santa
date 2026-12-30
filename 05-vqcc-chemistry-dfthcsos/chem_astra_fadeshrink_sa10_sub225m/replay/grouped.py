# SPDX-License-Identifier: Apache-2.0
"""Synthesize groups of outputs using at most two nonlinear low wires at once.
The annihilator idea and cross-group cancellations follow the local Apache-2.0
Neon fullxor_compiler.py. Sparse planes, scheduling and implementation are new.
"""
from rom import ROM,km,ones,highpoly,mob,cols,reduce_basis
import random,itertools
PAIRS=[(3,7),(7,15),(5,13),(6,14),(9,11),(10,12)]
class Basis:
    def __init__(self):self.P={}
    def reduce(self,x,v=0):
        while x:
            k=x.bit_length()-1
            if k not in self.P:break
            y,t=self.P[k];x^=y;v^=t
        return x,v
    def add(self,x,v=0):
        x,v=self.reduce(x,v)
        if not x:return False
        self.P[x.bit_length()-1]=x,v
        return True
    def perp(self,size):
        out=[]
        for i in range(size):
            if i in self.P:continue
            u=1<<i
            for j in sorted(self.P):
                if (u&self.P[j][0]).bit_count()%2:u^=1<<j
            out.append(u)
        return out
def feature(y,s,n):
    return sum(y<<(n*i) for i in ones(s))
def xoritems(seq):
    x=0
    for v in seq:x^=v
    return x
def solveblock(tasks,H,active,seed):
    n=len(active); b=len(tasks); width=n*b
    rows=[0]*H
    for j,m in enumerate(tasks):
        for i,k in enumerate(active):
            for h in ones(m[k]):rows[h]|=1<<(i+n*j)
    base=Basis()
    for row in rows:base.add(row)
    dual=base.perp(width)
    spaces=[]
    for pair in PAIRS:
        ids=[j for j,i in enumerate(active) if i in (1,2,4,8,*pair)]
        space=[0]
        for j in ids:space+=[x^(1<<j) for x in space]
        spaces.append(space[1:])
    rng=random.Random(seed)
    best=None
    for dd in range(min(len(dual),max(2,5-(15-n))),-1,-1):
        phi=[]
        used=Basis()
        while len(phi)<dd:
            u=xoritems(dual[j] for j in ones(rng.getrandbits(len(dual))))
            if used.add(u):phi.append(u)
        candidates=[]
        for s in range(1,1<<b):
            checks=[xoritems((a>>(j*n))&((1<<n)-1) for j in ones(s)) for a in phi]
            for k,sp in enumerate(spaces):
                ys=[y for y in sp if all(not ((p&y).bit_count()&1) for p in checks)]
                if ys:
                    rng.shuffle(ys)
                    candidates.append((k,s,ys))
        B=Basis()
        chosen=[]
        rng.shuffle(candidates)
        for doubles in (True,False):
            for k,s,ys in candidates:
                if doubles and len(ys)<2:continue
                pick=[]
                for y in ys:
                    u=feature(y,s,n)
                    x=B.reduce(u)[0]
                    if not x:continue
                    if not pick or B.reduce(u^pick[0][1])[0]:pick.append((y,u,x))
                    if len(pick)==1+int(doubles):break
                if len(pick)<1+int(doubles):continue
                ys2=[p[0] for p in pick]+[0]
                for j,(_,u,_) in enumerate(pick):
                    assert B.add(u,1<<(2*len(chosen)+j))
                chosen.append((k,s,ys2[0],ys2[1]))
                if len(B.P)==width-dd:break
            if len(B.P)==width-dd:break
        if len(B.P)<width-dd:continue
        hi=[0]*(2*len(chosen))
        for h,row in enumerate(rows):
            x,t=B.reduce(row)
            assert not x
            for j in ones(t):hi[j]|=1<<h
        def enc(y):return sum(1<<active[i] for i in ones(y))
        now=[(k,enc(y),enc(z),hi[2*i],hi[2*i+1],s) for i,(k,s,y,z) in enumerate(chosen) if hi[2*i] or hi[2*i+1]]
        if best is None or len(now)<len(best):best=now
        if len(now)<=(width-dd+1)//2:break
        if best and dd<=3:break
    assert best is not None
    return best
def planner(d,b):
    H=(len(d)+15)//16;mask=(1<<H)-1
    tab=[]
    for val in cols(d,b):
        tmp=[sum(((val>>(h*16+l))&1)<<h for h in range(H)) for l in range(16)]
        tab.append(mob(tmp,4))
    hi=[r[0] for r in tab]
    lo=[[int(x&1) if j else 0 for j,x in enumerate(r)] for r in tab]
    mix=[[x^(mask if x&1 else 0) if j else 0 for j,x in enumerate(r)] for r in tab]
    ids,fans=reduce_basis([sum(x<<(H*j) for j,x in enumerate(row)) for row in mix])
    pool=[]
    for first in range(0,len(ids),7):
        group=ids[first:first+7]
        skip=[]
        dirs=[]
        gen=random.Random(384+first)
        for count in (2,1):
            if len(pool)<(H-1)*count:continue
            slots=(1,2)[:count]
            avail=65534^sum(1<<j for j in slots)
            for attempt in range(24):
                dst=[(1<<i) | (gen.getrandbits(16)&avail) for i in slots]
                B=Basis()
                for j,(_,y,z,X,Y,_) in enumerate(pool):
                    v=sum((((X if (y&k).bit_count()%2 else 0)^(Y if (z&k).bit_count()%2 else 0))>>1)<<(i*(H-1)) for i,k in enumerate(dst))
                    B.add(v,1<<j)
                if len(B.P)==count*(H-1):
                    skip=slots;dirs=dst;break
            if skip:break
        tasks=[]
        for j,o in enumerate(group):
            row=mix[o].copy()
            if skip:
                v=sum((xoritems(row[t] for t in ones(m))>>1)<<(i*(H-1)) for i,m in enumerate(dirs))
                x,t=B.reduce(v)
                assert not x
                for item in ones(t):
                    _,y,z,X,Y,_=pool[item]
                    pool[item][5]^=1<<(first+j)
                    for k in ones(y):row[k]^=X
                    for k in ones(z):row[k]^=Y
                assert not any(xoritems(row[k] for k in ones(m)) for m in dirs)
            tasks.append(row)
        active=[k for k in range(1,16) if k not in skip]
        for p,y,z,X,Y,s in solveblock(tasks,H,active,717+first):
            def lift(y):return y|sum(((y&m).bit_count()%2)<<j for j,m in zip(skip,dirs))
            pool.append([p,lift(y),lift(z),X,Y,s<<first])
    work=[[] for _ in PAIRS]
    for slot,y,z,X,Y,s in pool:
        out=xoritems(sum(1<<j for j in fans[i]) for i in ones(s))
        if not out:continue
        fan=list(ones(out))
        for target in fan:
            hi[target]^=X&Y
            for i in ones(y):
                for j in ones(z):lo[target][i|j]^=1
        work[slot].append((y,z,X,Y,fan))
    return hi,lo,work,len(ids)

class Grouped(ROM):
    def product(self,y,z,A,B,fan):
        # If both low factors are present, choose a pivot missing from the
        # second linear form. The other form may feed the first.
        if z and not (y&~z):y,z,A,B=z,y,B,A
        i=next(ones(y&~z))
        x=self.L[i]
        h=list(ones(highpoly(A,self.H)))
        g=list(ones(highpoly(B,self.H)))
        assert 0 not in h and 0 not in g
        if z:
            j=next(ones(z));t=self.L[j]
            right=[self.L[k] for k in ones(z^(1<<j))]
        else:
            assert h and not B
            t=self.G[h.pop(0)]
            right=[]
        left=[self.L[k] for k in ones(y^(1<<i))]+[self.G[k] for k in g]
        right+=[self.G[k] for k in h]
        for k in left:self.op('CX',k,x)
        for k in right:self.op('CX',k,t)
        if len(fan)==1:self.op('CCX',x,t,self.addr+fan[0])
        else:
            self.op('CCX',x,t,self.temp)
            for k in fan:self.op('CX',self.temp,self.addr+k)
            self.unand(self.temp,x,t)
        for k in reversed(right):self.op('CX',k,t)
        for k in reversed(left):self.op('CX',k,x)
    def build(self,d):
        hi,lo,work,rank=planner(d,self.b)
        for k in range(1,self.H):self.add(self.G,k)
        assert len(self.spare)>=2
        for z,t in enumerate(hi):
            for k in ones(highpoly(t,self.H)):
                if k:self.op('CX',self.G[k],self.addr+z)
                else:self.op('X',self.addr+z)
        seen=set()
        for slot,((i,j),terms) in enumerate(zip(PAIRS,work)):
            if slot==1:
                if not self.spare:self.erase(self.L,3)
                self.add(self.L,15)
            else:self.with_low(i,j)
            for k in self.L:
                if k not in seen:
                    for z,row in enumerate(lo):
                        if row[k]:self.op('CX',self.L[k],self.addr+z)
                    seen.add(k)
            for term in terms:self.product(*term)
            if slot:self.clean_low()
        for k in reversed(range(1,self.H)):self.erase(self.G,k)
        assert not self.parents and len(seen)==15
        cb=km.CircuitBuilder()
        cb.create_quantum_register(self.addr,'selection')
        for j in range(5):cb.create_quantum_register(self.b,f'word_{j}')
        width=1+max(int(z[1:]) for line in self.lines for z in line.split() if z.startswith('q'))
        width=max(self.first,width)
        cb.alloc_qubits(width-self.first)
        return km.Circuit(str(cb.finish_circuit()).strip()+'\n'+'\n'.join(self.lines)),rank
