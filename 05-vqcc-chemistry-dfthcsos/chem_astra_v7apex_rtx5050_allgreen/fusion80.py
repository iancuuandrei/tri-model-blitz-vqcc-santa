# SPDX-License-Identifier: Apache-2.0
"""Generic reversible compiler for one 11-bit transition on the reachable word subspace.
Combines the #77 two-stage low basis with #79 contraction and virtual banks for exceptions.
The input to compile80 is always the exact previous and desired next physical words.
"""
from synth import *
from beam import _solve_global_L_47

def decompose(delta,K,j):
    # Input is rectangular in virtual high and low coordinates. Compute the mixed unfoldings.
    lo,hi,X,idx,fan=split(delta.ravel(),K,j)
    L=len(basis([packed((X[:,l,None]>>np.arange(len(idx),dtype='u8'))&1) for l in range(1,K)]))
    return lo,hi,X,idx,fan,L

def planes80(X,fan,seed,beam):
    H,K=X.shape;m=len(fan)
    if not m:return [],'zero'
    if m>30:
        # J=6 has 36 payload columns. Solve independent output blocks, preserving all fanout.
        pa,ma=planes80(X&((1<<24)-1),fan[:24],seed,beam)
        pb,mb=planes80(X>>24,fan[24:],seed+31,beam)
        return pa+pb,ma+'/'+mb
    assert m<=30 and H<=127
    base,_=call_planes(X,np.zeros_like(X),m,seed,10)
    method='planes79'
    if beam and K in (8,9) and m>=10 and (K-1)*m>H+1:
        L=K-1
        a=((X[1:,1:,None]>>np.arange(m,dtype='u8'))&1).astype('u1')
        dt0=min(18,m//2+(4 if L==8 else 3),m*L-H+1)
        if (L*m-dt0)%2:dt0-=1
        goals=[d for d in range(dt0,max(0,dt0-7),-2) if 0<(L*m-d)//2<len(base)]
        if goals:
            try:
                ans,d=_solve_global_L_47(a,m,L,goals,seed=seed,beam_w=beam,n_restarts=1,n_threads=1)
                base=[(s,y<<1,z<<1,f,g) for s,y,z,f,g in ans]
                method='beam77-d'+str(d)
            except AssertionError as ex:
                if 'beam solver failed' not in str(ex):raise
    return [(xor(fan,s),y,z,f,g) for s,y,z,f,g in base],method

def two_blocks(X,fan,seed,beam):
    # First half consists of seven nonzero low values and the split bit.
    # After removing those eight columns the second half has the l3*g(l0,l1,l2) form.
    assert X.shape[1]==16
    A=X[:,:9];B=np.zeros_like(X[:,:8])
    B[:,1:]=X[:,9:]^X[:,1:8]^X[:,8:9]
    def lift(x):
        return (x&254)|(((x&254)^(255 if x&256 else 0))<<8)
    pa,ma=planes80(A,fan,seed,beam)
    pb,mb=planes80(B,fan,seed+7,beam)
    return [[(s,lift(y),lift(z),f,g) for s,y,z,f,g in pa],
            [(s,y<<8,z<<8,f,g) for s,y,z,f,g in pb]],ma+'+'+mb

def relabel(prev,post,t,p,exempt,use_gauge):
    # New high coordinate contains h and, only in the first E banks, the low t bits.
    # Missing cells are completed additively. A partial boundary bank retains exact data.
    n,j=prev.shape;F=1<<t;K=1<<p;M=F*K
    H=(n+M-1)//M;E=(76+M-1)//M if exempt and t else 0
    a=np.arange(n);h=a//M;fine=a%F;coarse=a//F%K
    vh=np.where((h<E)&(fine!=0),H+(fine-1)*E+h,h)
    phys=np.r_[np.arange(H),np.tile(np.arange(E),F-1)]
    delta=payload(prev)^payload(post)
    G=(prev>>6)^((prev>>5)&1)
    assert np.array_equal(G,(post>>6)^((post>>5)&1))
    if use_gauge:assert np.array_equal(G,G[::M][h])
    D=np.zeros((len(phys),K),'u8');alive=np.zeros_like(D,bool)
    D[vh,coarse]=delta;alive[vh,coarse]=1
    assert np.array_equal(D[vh,coarse],delta),'Tie violated on a legal two-body row'
    assert alive[:,0].all()
    D=np.where(alive,D,D[:,:1]^D[:1]^D[0,0])
    return D,phys,G[::M][phys],E

class BankBuilder(Builder):
    def __init__(self,n,j,K,G,phys,t,E,seed,use_gauge):
        # Rebuild the public basis with physical high bits and optional repeated gauge.
        self.ops=[];self.n=n;self.J=j;self.M=K;self.H=len(phys)
        self.rng=random.Random(seed);self.hm=0;self.ev=0;self.cc=0
        self.l=K.bit_length()-1;self.pub=11+7*j;self.next=self.pub
        self.out=[11+k*7+b for k in range(j) for b in range(6)]
        self.gw=[17+k*7 for k in range(j)]
        self.gauge()
        self.t=t;self.highs={i:packed((phys>>(i-t-self.l))&1) for i in range(t+self.l,11)}
        if use_gauge:self.highs.update({q:packed(G[:,i]) for i,q in enumerate(self.gw)})
        self.lows={};self.historical=[];self.Lrec=[];self.Hrec=[];self.special=[]
        self.high_cost=0;self.low_cost=0;self.started=False
        if E:
            # F=[h>=E] built by the exact binary threshold recurrence from LSB up.
            # Scratch coordinates are normalized to vanish on the reference bank.
            assert E%2
            start=self.l+t;flag=1<<start
            for i in range(start+1,11):
                x=1<<i
                prod=self.put(flag,x,xor([self.highs.get(k,0) for k in range(128)],flag)&self.highs[i])
                flag=(1<<prod) if E>>(i-start)&1 else flag^x^(1<<prod)
            H0=phys.max()+1
            assert xor([self.highs.get(k,0) for k in range(128)],flag)==packed(phys>=E)
            for i in range(t):
                q=self.alloc();self.multiply(flag,1<<i,q)
                self.ops.append(('CX',i,q));self.high_cost+=1
                val=packed(np.where(np.arange(len(phys))<H0,0,1+(np.arange(len(phys))-H0)//E)>>i&1)
                self.highs[q]=val
                self.special.append((q,flag,i))
        self.anchors=set(self.highs)
        assert len(linear_index(self.highs))==len(self.highs),'dependent high'
        self.base=len(self.highs)
        self.limit=128-self.pub+(11-self.l-t)+(j if use_gauge else 0)
    def alloc(self):
        for q in range(self.pub,128):
            if q not in self.highs and q not in self.lows:
                self.next=max(self.next,q+1);return q
        raise AssertionError('no scratch')
    def start_high(self,wanted):
        if self.started:return
        self.started=True
        cap=self.cap
        # The second phase may need more low products.
        if self.H-1<=cap and self.H-1>self.min_cap:
            self.cap=self.min_cap
        super().start_high(wanted)
        self.cap=cap
        if not self.static:
            while len(self.highs)<min(cap,self.H-1):self.put(*self.random_product())
            self.hb=linear_index(self.highs)
    def open_low(self,mons,vec,lo_anf):
        self.lows={self.t+i:packed((np.arange(self.M)>>i)&1) for i in range(self.l)}
        wires={1<<i:self.t+i for i in range(self.l)}
        for e in mons:
            if e not in wires:
                k=e&-e
                a,b=wires[k],wires[e^k]
                q=self.alloc();self.multiply(1<<a,1<<b,q)
                self.lows[q]=self.lows[a]&self.lows[b];wires[e]=q
                self.Lrec.append((q,a,b));self.low_cost+=1
            for i,x in enumerate(lo_anf):
                if (x>>e)&1:self.ops.append(('CX',wires[e],self.out[i]))
        self.lb=linear_index(self.lows)
    def close_low(self):
        for q,a,b in reversed(self.Lrec):
            self.ops.extend([('HMR',q,self.hm),('CZ',a,b,self.hm)]);self.hm+=1
        self.lows={};self.Lrec=[]
    def transition(self,ps,cap):
        if self.static:return
        need=basis([self.highs[q] for q in self.anchors])
        for item in ps:
            trial=need.copy()
            for v in item[3:]:add(trial,v)
            if len(trial)>cap:break
            need=trial
        want=[v for v,_ in need.values()]
        while len(self.highs)>cap:
            work={k:(x,0) for k,(x,_) in self.hb.items()};protect=[];miss=[]
            for x in want:
                m=solve(work,x)
                if m is None:add(work,x,1<<len(miss));miss.append(x)
                else:protect.append(x^xor(miss,m))
            self.evict(protect);self.hb=linear_index(self.highs)
    def compile(self,groups,lo,hi):
        M=self.M
        maps=[list(range(1,M))] if len(groups)==1 else [list(range(1,9)),list(range(9,16))]
        anf=basis([packed((np.arange(M)&k)==k) for k in range(M)])
        z=[solve(anf,v) for v in lo]
        for j,x in enumerate(z):
            if x&1:self.ops.append(('X',self.out[j]))
        caps=[self.limit-sum(k.bit_count()>=2 for k in m) for m in maps]
        self.min_cap=min(caps)
        for stage,(mons,ps,cap) in enumerate(zip(maps,groups,caps)):
            self.cap=cap
            if stage:self.transition(ps,cap)
            self.open_low(mons,ps,z)
            self.emit(ps)
            self.close_low()
        b=basis(x for pos,q,x in self.historical);ins={}
        for i,v in enumerate(hi):
            mask=solve(b,v)
            assert mask is not None,('high history',len(b),self.H)
            for k in bits(mask):
                pos,q,x=self.historical[k];ins.setdefault(pos,[]).append(('CX',q,self.out[i]))
        for pos,x in sorted(ins.items(),reverse=True):self.ops[pos:pos]=x
        if not self.static:
            for q in list(self.highs):
                if q not in self.anchors:self.measure(q)
        for q,a,b in reversed(self.Hrec):
            if not self.static and q not in self.anchors:continue
            if self.special and q<self.special[0][0]:self.dispose_special()
            self.ops.append(('HMR',q,self.hm));self.multiply(a,b,self.hm,'CZ');self.hm+=1
        self.dispose_special()
        self.gauge()
    def dispose_special(self):
        for q,flag,i in self.special:
            self.ops.append(('HMR',q,self.hm));self.multiply(flag,1<<i,self.hm,'CZ')
            self.ops.append(('Z',i,self.hm));self.hm+=1
        self.special=[]

def compile80(prev,post,t=0,p=4,exempt=False,use_gauge=True,beam=0,seed=80,two=True):
    n,j=prev.shape;D,phys,G,E=relabel(prev,post,t,p,exempt,use_gauge)
    K=1<<p;lo,hi,X,idx,fan,L=decompose(D,K,j)
    if two and p==4:
        groups,method=two_blocks(X,fan,seed,beam)
    else:
        pairs,method=planes80(X,fan,seed,beam);groups=[pairs]
    pairs=sum(groups,[])
    lo,hi=bilinear(lo,hi,pairs,j)
    cb=BankBuilder(n,j,K,G,phys,t,E,seed,use_gauge)
    cb.compile(groups,lo,hi)
    return cb.ops,dict(A=n,J=j,m=len(idx),L=L,H=len(phys),low=cb.low_cost,high=cb.high_cost,
        writes=len(pairs),ccx=cb.cc,solver=method,phase_writes='+'.join(str(len(s)) for s in groups),
        virtual_low=K,exempt_banks=E,evictions=cb.ev,gauge_controls=j if use_gauge else 0,seed=seed)


