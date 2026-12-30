# SPDX-License-Identifier: Apache-2.0
"""High-coordinate cache with offline replacement and postponed affine writes."""
from native import *
import random, ctypes as C
lib=C.CDLL(str(ROOT/'driver.dll'))
I=C.c_int;P=C.c_void_p
lib.steer.argtypes=[P,I,P,I,P,C.c_uint64,I,P]
lib.cut.argtypes=[P,I,I,P,I,P]
def big(xs):return b''.join(x.to_bytes(16,'little') for x in xs)
def integer(x):return int.from_bytes(x,'little')
def anf(a):
    t=list(a)
    for k in (1,2,4,8,16,32,64):
        if k>=len(a):break
        for i in range(len(a)):
            if i&k:t[i]^=t[i^k]
    return t
def mon(m,n):return sum(1<<j for j in range(n) if j&m==m)
def wires(e,low):
    w={0:ONE,1:1,2:2,4:4,8:8};created=[]
    for m in low:
        pair=next((x,m^x) for x in w if x and x!=m and x&m==x and m^x in w)
        u,v=[w[i] for i in pair]
        t=e.scratch(u,v,'low')
        w[m]=1<<t;created.append((t,u,v))
    return w,created
def close(e,stack):
    for t,u,v in reversed(stack):e.undo(t,u,v)
ALL=[3,12,15,13,14,7,5,6,9,10,11]
def by_degree(ms):return sorted(ms,key=lambda m:(m.bit_count(),m))

class Banks:
    def __init__(self,e,H,seed,static=False):
        self.static=static;self.log=[];self.H=H;self.e=e;self.rng=random.Random(seed)
        self.live={128:(1<<H)-1};self.pure=Lin();self.birth=[];self.prot={0:128}
        self.misses=0;self.steering_calls=0;self.moves=0
        for k in range(7):
            self.live[k+4]=mon(1<<k,H);self.prot[1<<k]=k+4
        for q,x in self.live.items():self.record(q,x)
        self.stack=[]
        for m in by_degree([i for i in range(1,128) if (i<8 or not i&7) and i.bit_count()>1 and i<(64 if static else H)]):
            a=m&-m;b=m^a
            u,v=1<<self.prot[a],1<<self.prot[b]
            t=e.scratch(u,v,'scaffold')
            self.live[t]=mon(m,H);self.record(t,self.live[t])
            self.prot[m]=t;self.stack.append((t,u,v))
        self.fixed=len(self.live)
        self.refresh()
        self.quad=Lin((mon(j,H),1<<j) for j in range(H))
    def record(self,q,x):
        if self.pure.add(x,1<<len(self.birth)):self.birth.append((len(self.e.ops),q))
    def refresh(self):
        self.S=Lin((x,1<<q) for q,x in self.live.items())
        assert len(self.S)==len(self.live)
    def val(self,u):return dot(u,self.live)
    def seek(self,goal=0,more=(),trials=1024,subset=None):
        keys=list(self.live) if subset is None else subset
        data=big(self.live[q] for q in keys);out=C.create_string_buffer(32)
        tries=lib.steer(data,len(keys),big(more),len(more),big([goal]),self.rng.getrandbits(64),trials,out)
        self.steering_calls+=tries or trials
        if not tries:return None
        u,v=(sum(1<<keys[i] for i in each(integer(out.raw[j:j+16]))) for j in (0,16))
        return u,v,self.val(u)&self.val(v)
    def create(self,pair,what='bank'):
        u,v,x=pair
        t=self.e.scratch(u,v,what)
        self.live[t]=x;self.record(t,x);self.log.append((t,u,v))
        assert self.S.add(x,1<<t)
        return t
    def fill(self,size,wants):
        # Constrain the generated products to the earliest independent requests.
        # When the codimension is too large, grow with a free product first.
        size=min(self.H,size)
        B=Lin((x,0) for x in self.live.values());chosen=[]
        for x in wants:
            if len(B)>=size:break
            if B.add(x):chosen.append(x)
        while len(self.live)<size:
            pair=None
            if chosen and self.H-len(B)<len(self.live)+6:
                pair=self.seek(more=chosen,trials=256)
            if pair is None:
                for _ in range(1000):
                    u,v=[sum(1<<q for q in self.live if self.rng.getrandbits(1)) for _ in range(2)]
                    x=self.val(u)&self.val(v)
                    if self.S.reduce(x)[0]:
                        pair=u,v,x;break
                assert pair
                B.add(x)
            self.create(pair,'initial')
            if len(B)==len(self.live):chosen=[]
    def repair(self,t,x):
        # The protected 3+4 bank monomials span all high functions by
        # products of degree <= 2 in protected wires.
        terms=[]
        for j in each(self.quad.solve(x)):
            terms.append(tuple(self.prot[z] for z in (j&7,j&120) if z))
        self.e.measure(t,terms)
    def evict(self,wants):
        d=C.create_string_buffer(16)
        n=lib.cut(big(self.live.values()),len(self.live),self.fixed,big(wants),len(wants),d)
        assert n>=0
        dual=integer(d.raw)
        affected=[q for q,x in self.live.items() if (x&dual).bit_count()%2]
        assert affected and not set(affected).intersection(self.prot.values())
        t=affected[0];x=self.live.pop(t)
        for q in affected[1:]:
            self.live[q]^=x;self.e.ops.append(('CX',t,q))
        self.moves+=len(affected)-1
        self.repair(t,x);self.refresh()
    def demand(self,targets,future,keep=0):
        for x in targets:
            if not self.S.reduce(x)[0]:continue
            if len(self.e.free)<=keep:self.evict(targets+future[:250])
            pair=self.seek(goal=x)
            assert pair is not None, ('steer failed',len(self.live),self.H)
            self.create(pair,'refill');self.misses+=1
        return [self.S.solve(x) for x in targets]
    def finish(self,high):
        # Finish outstanding high-only outputs using any bank feature at its birth.
        for x in high:
            if self.pure.reduce(x)[0]:
                if not self.e.free:self.evict([])
                pair=self.seek(goal=x)
                assert pair
                self.create(pair,'pure')
        additions={}
        for i,x in enumerate(high):
            for j in each(self.pure.solve(x)):
                additions[j]=additions.get(j,0)^(1<<i)
        if self.static:
            assert not self.misses
            close(self.e,self.log)
        else:
            for t in list(self.live)[self.fixed:][::-1]:self.repair(t,self.live.pop(t))
        close(self.e,self.stack)
        for j in sorted(additions,reverse=True):
            i,q=self.birth[j]
            self.e.ops[i:i]=broadcast(1<<q,additions[j])
        assert len(self.e.free)==82

def tensor(delta):
    """Output lanes by 16 low monomials with H-bit bank coefficients."""
    A=len(delta);H=(A+15)//16
    data=np.zeros((H*16,5),np.uint8);data[:A]=delta;data[A:]=data[16*(H-1)]
    planes=np.unpackbits(data.reshape(H,16,5,1),axis=3,bitorder='little')[:,:,:,:7].reshape(H,16,35)
    return [anf([pack(planes[:,k,j]) for k in range(16)]) for j in range(35)]

def factor(rows,dense=False):
    """Choose output basis, allowing dense fanout within its exact rank."""
    F=Lin();modes=[];tags=[]
    for row in rows:
        x=sum(v<<(128*(i-1)) for i,v in enumerate(row) if i)
        if F.add(x,1<<len(modes)):modes.append(row[1:])
        tags.append(F.solve(x))
    masks=[sum(1<<j for j,t in enumerate(tags) if t>>k&1) for k in range(len(modes))]
    if dense and len(modes)>1:
        rng=random.Random(9217)
        for _ in range(len(modes)*5):
            i,j=rng.sample(range(len(modes)),2)
            modes[i]=[x^y for x,y in zip(modes[i],modes[j])]
            masks[j]^=masks[i]
    return [([0]+r,o) for r,o in zip(modes,masks)]
def accumulate(high,x,o):
    for j in each(o):high[j]^=x

def pairs(rows):
    # Three planes span six cells for two odd-length lane lists.
    pending={}
    plan=[]
    for row,out in rows:
        coords=[i for i,x in enumerate(row) if i and x]
        if len(coords)%2 and len(coords)>=3:
            pending.setdefault(tuple(coords[-3:]),[]).append((row,out))
            coords=coords[:-3]
        for j in range(0,len(coords),2):
            a=coords[j];b=coords[j+1] if j+1<len(coords) else 0
            plan.append((row[a],row[b],a,b,out))
    for (a,b,c),group in pending.items():
        while len(group)>1:
            r,o=group.pop();s,p=group.pop()
            plan.extend([(r[a],r[b]^s[b],a,b,o),(s[a],s[c]^r[c],a,c,p),(s[b],r[c],b,c,o^p)])
        if group:
            r,o=group[0];plan.extend([(r[a],r[b],a,b,o),(r[c],0,c,0,o)])
    return plan

def tail(bank,rows,high,w=None,stack=None):
    e=bank.e
    if w is None:
        need={i for r,o in rows for i,x in enumerate(r) if i and x}
        for m in by_degree(need)[::-1]:
            if m.bit_count()>1 and not any(i in need and m^i in need for i in range(1,m) if i&m==i):
                need.add(m^(m&-m))
        w,stack=wires(e,by_degree(i for i in need if i.bit_count()>1))
    plan=pairs(rows)
    wants=[h for x,y,*_ in plan for h in (x,y)]
    bank.fill(len(bank.live)+len(e.free),wants+high)
    for i,(x,y,a,b,out) in enumerate(plan):
        u,v=bank.demand([x,y],wants[2*i+2:2*i+252])
        if b:
            e.gate(u^w[b],v^w[a],out<<11,'writes')
            accumulate(high,x&y,out)
            if a|b in w:e.lin(w[a|b],out)
            else:e.gate(w[a],w[b],out<<11,'low_fix')
        else:e.gate(u,w[a],out<<11,'writes')
    close(e,stack)
    bank.finish(high)
def baseline(delta,seed=108):
    e=Emit();b=Banks(e,(len(delta)+15)//16,seed)
    t=tensor(delta);g=factor(t)
    tail(b,g,[y[0] for y in t])
    return e,dict(mixed_rank=len(g),refills=b.misses)


