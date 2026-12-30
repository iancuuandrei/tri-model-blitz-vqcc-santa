# SPDX-License-Identifier: Apache-2.0
# Local copy of #79 synth.py
"""Reversible #79 compiler. All traces are local gate lists, not submission binaries."""
from common import *
import random, gzip
def bits(x):
    while x:
        k=x&-x;yield k.bit_length()-1;x^=k
def xor(cols,sel):
    y=0
    for i in bits(sel):y^=cols[i]
    return y
def add(b,x,m=0):
    while x:
        j=x.bit_length()-1
        if j not in b:b[j]=(x,m);return True
        a,i=b[j];x^=a;m^=i
    return False
def solve(b,x):
    r=0
    while x:
        j=x.bit_length()-1
        if j not in b:return None
        a,i=b[j];x^=a;r^=i
    return r
def basis(v):
    b={}
    for i,x in enumerate(v):add(b,x,1<<i)
    return b
def packed(v):
    return int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little')
def unpacked(x,n):
    return np.unpackbits(np.frombuffer(x.to_bytes((n+7)//8,'little'),np.uint8),bitorder='little')[:n]
def high_label(n,J,seed=6174):
    rng=np.random.default_rng(seed)
    v=np.r_[0,rng.integers(1,1<<J,n-1)]
    return ((v[:,None]>>np.arange(J))&1).astype('u1')
def plant(q,e,g):
    # Reverse propagation of #61. Input may also contain arbitrary dead angles.
    w=q.astype('i8').copy(); s=np.zeros((len(w),76),'i8')
    for k in range(74,-1,-1):
        p,c=e[k]
        t=w[:,k]*(1-2*(s[:,p]^s[:,c]))%128
        flip=(t>>6)^((t>>5)&1)^g[:,k%g.shape[1]]
        w[:,k]=t^(flip<<6)
        s[:,p]^=flip
    assert np.array_equal((w>>6)^((w>>5)&1),g[:,np.arange(75)%g.shape[1]])
    assert np.max(abs(decode(w,e)-(1-2*s[:,:1])*decode(q,e)))<1.e-13
    return w.astype('u1')
def dead(q,e):
    live=np.zeros((len(q),76),bool);live[:,0]=1;de=np.empty_like(q,dtype=bool)
    for k,(a,b) in enumerate(e):
        de[:,k]=~live[:,a]
        live[:,b]=live[:,a]&(q[:,k]%64!=0)
        live[:,a]&=q[:,k]%64!=32
    return de
def payload(q):
    return (((q.astype(np.uint64)&63)<<(6*np.arange(q.shape[1],dtype=np.uint64))).sum(1)).astype(np.uint64)
def words(x,J,g):
    v=((x[:,None]>>(6*np.arange(J,dtype=np.uint64)))&63).astype('u1')
    return v|(((v>>5)^g)<<6)
def split(delta,M,J):
    A=len(delta);H=(A+M-1)//M
    low=delta[:M];high=delta[::M]^delta[0]
    mix=np.zeros((H,M),np.uint64)
    mix.ravel()[:A]=delta^np.tile(low,H)[:A]^np.repeat(high,M)[:A]
    x={};idx=[];fan=[]
    for j in range(6*J):
        val=packed((mix>>j)&1)
        m=solve(x,val)
        if m is None:
            m=1<<len(idx);add(x,val,m);idx.append(j);fan.append(0)
        for k in bits(m):fan[k]|=1<<j
    compact=np.zeros((H,M),np.uint64)
    for j,b in enumerate(idx):compact|=((mix>>b)&1)<<j
    return low,high,compact,idx,fan
def rank(delta,M=16,J=5):
    return len(split(delta,M,J)[3])
def fixture(n,J,m,M,case=None,k=None,order=None):
    if case is None:case='B28_ref' if n==1840 else 'R11B_ref'
    z=np.load('inputs/'+case+'.npz');e=z['tree_edges'];q=z['angle_words']
    if order is not None:q=q[order]
    q=q[:n]
    if k is None:k=13 if J==5 else 11
    H=(n+M-1)//M;G=high_label(H,J)
    g=G[np.arange(n)//M]
    w=plant(q,e,g)
    d=dead(w,e)[:,J*k:J*(k+1)]
    prev=w[:,J*(k-1):J*k].copy();cur=w[:,J*k:J*(k+1)].copy()
    D=payload(prev)^payload(cur)
    if m is not None:
        # Keep actual delta in the first m raw bits, freeze the rest.
        D&=np.uint64((1<<m)-1);cur=words(D^payload(prev),J,g)
    w[:,J*k:J*(k+1)]=cur
    d=dead(w,e)[:,J*k:J*(k+1)]
    return prev,cur,G,d
def call_planes(mix,holes,m,seed=79,tries=24):
    lib=ct.CDLL(str(HERE/('planes.dll' if os.name=='nt' else 'libplanes.so')))
    f=lib.planes;f.argtypes=[ct.c_int]*5+[ct.c_void_p]*4;f.restype=ct.c_int
    H,M=mix.shape
    x=np.ascontiguousarray(mix,dtype='u4');free=np.ascontiguousarray(holes,dtype='u4')
    edits=np.zeros_like(x);out=np.zeros((1024,7),'u8')
    n=f(H,M-1,m,seed,tries,x.ctypes.data,free.ctypes.data,edits.ctypes.data,out.ctypes.data)
    assert 0<=n<=1024,n
    pairs=[]
    for v in out[:n]:
        mask,y,z,f0,f1,g0,g1=map(int,v)
        pairs.append((mask,y<<1,z<<1,f0|(f1<<64),g0|(g1<<64)))
    return pairs,edits
def active_input(prev,cur,G,d,M,use_dead=True,seed=79,tries=24):
    n,J=prev.shape;D=payload(prev)^payload(cur)
    low,high,mixed,idx,fan=split(D,M,J)
    m=len(idx);H=len(high)
    if m>30:
        # Split an unrestricted 36-bit J=6 leader into two C++ output blocks.
        # All cross terms remain charged. No dead edits are assumed.
        assert not use_dead and m<=36
        pairs=[]
        for off in range(0,m,30):
            size=min(30,m-off)
            ps,_=call_planes((mixed>>off)&((1<<size)-1),np.zeros_like(mixed),size,seed,tries)
            pairs.extend((xor(fan,s<<off),y,z,f,g) for s,y,z,f,g in ps)
        return low,high,pairs,cur.copy(),m,0,m
    assert 0<m<=30
    holes=np.zeros((H,M),np.uint32)
    for j,mask in enumerate(fan):
        # Dead edits permitted only when the entire fan is on dead rotation(s).
        sel=np.all(d[:,list(set(k//6 for k in bits(mask)))],axis=1)
        if use_dead:holes.ravel()[:n]|=sel.astype('u4')<<j
    holes.ravel()[n:]=(1<<m)-1
    pairs,edits=call_planes(mixed,holes,m,seed,tries)
    edits=edits.ravel()[:n]
    corrected=D.copy()
    for j,t in enumerate(fan):corrected^=((edits.astype('u8')>>j)&1)*np.uint64(t)
    post=words(payload(prev)^corrected,J,(cur>>6)^((cur>>5)&1))
    assert np.all((cur==post)|d)
    return low,high,[(xor(fan,s),y,z,f,g) for s,y,z,f,g in pairs],post,m,int(np.count_nonzero(edits)),rank(corrected,M,J)
def bilinear(low,high,pairs,J):
    M=len(low);H=len(high)
    lo=[packed((low>>j)&1) for j in range(6*J)]
    hi=[packed((high>>j)&1) for j in range(6*J)]
    for s,y,z,f,g in pairs:
        for j in bits(s):
            lo[j]^=y&z
            hi[j]^=f&g
    return lo,hi
def linear_index(v):
    b={}
    for i,x in v.items():add(b,x,1<<i)
    return b
def prod_basis(v,N):
    b={}; terms=[]
    for i,x in v.items():
        for j,y in v.items():
            if j>i:continue
            t=x&y
            if add(b,t,1<<len(terms)):terms.append((i,j))
            if len(b)==N:return b,terms
    return b,terms
class Builder:
    def __init__(self,n,J,M,G,seed,toggle=()):
        self.ops=[];self.n=n;self.J=J;self.M=M;self.H=len(G)
        self.rng=random.Random(seed);self.hm=0;self.ev=0;self.cc=0
        self.l=M.bit_length()-1;self.pub=11+7*J;self.next=self.pub
        self.out=[11+j*7+b for j in range(J) for b in range(6)]
        self.gw=[17+j*7 for j in range(J)]
        self.gauge()
        self.lows={i:packed((np.arange(M)>>i)&1) for i in range(self.l)}
        self.highs={i:packed((np.arange(self.H)>>(i-self.l))&1) for i in range(self.l,11)}
        self.highs.update({q:packed(G[:,i]) for i,q in enumerate(self.gw) if i not in toggle})
        self.out.extend(self.gw[i] for i in toggle)
        self.anchors=set(self.highs)
        assert len(linear_index(self.highs))==len(self.highs)
        self.Lrec=[];self.Hrec=[];self.historical=[]
        self.high_cost=0
    def gauge(self):
        for q in self.gw:self.ops.append(('CX',q-1,q))
    def cx(self,m,q):
        assert not(m>>q&1)
        for j in bits(m):self.ops.append(('CX',j,q))
    def multiply(self,a,b,t,op='CCX'):
        # bitmask of linear wires; zero or identical controls are simplified.
        assert a and b and a!=b
        if not (a&~b): a,b=b,a
        u=next(bits(a&~b));v=next(bits(b))
        self.cx(a^(1<<u),u);self.cx(b^(1<<v),v)
        self.ops.append((op,u,v,t))
        if op=='CCX':self.cc+=1
        self.cx(b^(1<<v),v);self.cx(a^(1<<u),u)
    def alloc(self):
        q=self.next;self.next+=1
        assert q<128
        return q
    def low_setup(self):
        M=self.M
        mp={1<<i:i for i in range(self.l)}
        for e in range(1,M):
            if e in mp:continue
            k=e&-e;a,b=mp[e^k],mp[k];q=self.alloc();mp[e]=q
            self.multiply(1<<a,1<<b,q)
            self.lows[q]=self.lows[a]&self.lows[b]
            self.Lrec.append((q,a,b))
        self.lb=linear_index(self.lows)
        self.low_cost=self.cc
        self.cap=128-self.next+len(self.highs)
    def remember(self,q,x):
        self.highs[q]=x; self.historical.append((len(self.ops),q,x))
    def put(self,a,b,z,q=None):
        if q is None:q=self.alloc()
        self.multiply(a,b,q)
        self.remember(q,z)
        self.high_cost+=1
        self.Hrec.append((q,a,b))
        return q
    def random_product(self,sub=None):
        live=list(self.highs.values());keys=list(self.highs)
        l=linear_index(self.highs)
        for _ in range(1000):
            a=self.rng.getrandbits(len(live));f=xor(live,a)
            if not f:continue
            if sub is None:b=self.rng.getrandbits(len(live))
            else:
                rem=sub.copy();null=[]
                for i,y in enumerate(live):
                    val=solve(rem,f&y)
                    if val is not None:null.append(val^(1<<i))
                    else:add(rem,f&y,1<<i)
                b=xor(null,self.rng.getrandbits(len(null)))
            p=f&xor(live,b)
            if solve(l,p) is None:
                return sum(1<<keys[i] for i in bits(a)),sum(1<<keys[i] for i in bits(b)),p
        raise RuntimeError('No product')
    def start_high(self,wanted):
        D=self.H-1
        self.historical.extend((len(self.ops),q,x) for q,x in self.highs.items())
        if self.cap>=D:
            # Truly permanent basis, reverse recipes need no dynamic steering.
            while len(self.highs)<D:self.put(*self.random_product())
            self.static=True;self.hb=linear_index(self.highs);return
        self.static=False
        while True:
            self.quad,self.qt=prod_basis(self.highs,D)
            if len(self.quad)==D:break
            q=self.put(*self.random_product());self.anchors.add(q)
        self.block=(self.cap-len(self.anchors))//2
        # Bias initial live span toward the first write block. To keep
        # product generation well-conditioned, grow to codimension+6 first.
        while len(self.highs)<max(D-self.cap+6,len(self.anchors)):
            self.put(*self.random_product())
        sub=basis(self.highs.values())
        for x in wanted:
            if len(sub)==self.cap:break
            add(sub,x)
        while len(sub)<self.cap:add(sub,self.rng.getrandbits(D)<<1)
        # discard coefficient tags, keeping only membership equations.
        sub={k:(x,0) for k,(x,_) in sub.items()}
        while len(self.highs)<self.cap:
            try: self.put(*self.random_product(sub))
            except RuntimeError:self.put(*self.random_product())
        self.hb=linear_index(self.highs)
    def evict(self,protect):
        # Pick an annihilator of the currently required subspace. Move its
        # quotient coordinate onto a single scratch wire before measuring.
        p=basis([self.highs[q] for q in self.anchors]+protect)
        for v in self.highs.values():
            if solve(p,v) is None:break
        else: raise RuntimeError('All protected')
        # Functional on full high domain, via echelon completion.
        p={k:(x,0) for k,(x,_) in p.items()}; add(p,v,1)
        for j in range(1,self.H):add(p,1<<j,0)
        hits=[q for q,x in self.highs.items() if solve(p,x)]
        t=hits[0];assert min(hits)>=self.pub
        for q in hits[1:]:
            self.ops.append(('CX',t,q));self.highs[q]^=self.highs[t]
        self.measure(t)
        self.ev+=1;return t
    def measure(self,q):
        v=self.highs.pop(q)
        self.ops.append(('HMR',q,self.hm))
        for j in bits(solve(self.quad,v)):
            a,b=self.qt[j]
            if a==b:self.ops.append(('Z',a,self.hm))
            else:self.ops.append(('CZ',a,b,self.hm))
        self.hm+=1
    def steer(self,v,q):
        live=list(self.highs.values());keys=list(self.highs)
        b0=linear_index(self.highs)
        a0=solve(b0,v)
        if a0 is not None:
            # Removing a direction already made v expressible; refill freely.
            self.put(*self.random_product(),q=q);return
        for _ in range(1600):
            sel=self.rng.getrandbits(len(live));f=xor(live,sel)
            b={k:(x,0) for k,(x,_) in b0.items()}
            for i,y in enumerate(live):
                add(b,f&y,1<<i)
            t=solve(b,v)
            if t:
                a=sum(1<<keys[i] for i in bits(sel));g=xor(live,t)
                c=sum(1<<keys[i] for i in bits(t))
                self.put(a,c,f&g,q=q);return
        raise RuntimeError('steering failed')
    def write(self,s,y,z,f,g):
        # (f XOR z)(g XOR y) writes fy XOR gz plus fg XOR yz.
        a=solve(self.hb,f)^solve(self.lb,z);b=solve(self.hb,g)^solve(self.lb,y)
        t,*extra=[self.out[i] for i in bits(s)]
        assert not any(((a|b)>>j)&1 for j in [t]+extra)
        for x in extra:self.ops.append(('CX',t,x))
        self.multiply(a,b,t)
        for x in extra:self.ops.append(('CX',t,x))
    def emit(self,pairs):
        self.start_high([v for p in pairs for v in p[3:]])
        if self.static:
            for p in pairs:self.write(*p)
            return
        i=0
        while i<len(pairs):
            want=[];b=basis(self.highs[q] for q in self.anchors)
            j=i
            while j<len(pairs):
                trial=b.copy()
                for x in pairs[j][3:]:add(trial,x)
                if len(trial)>self.cap:break
                b=trial;want.extend(pairs[j][3:]);j+=1
            assert j>i
            # Keep all combinations common to the cache and the requested span.
            while True:
                dest=[self.highs[q] for q in self.anchors]+want
                work={k:(x,0) for k,(x,_) in self.hb.items()};protect=[];missing=[]
                for x in dest:
                    tag=solve(work,x)
                    if tag is not None:protect.append(x^xor(missing,tag))
                    else:add(work,x,1<<len(missing));missing.append(x)
                if not missing:break
                q=self.evict(protect);self.steer(missing[0],q)
                self.hb=linear_index(self.highs)
            for p in pairs[i:j]:self.write(*p)
            i=j
    def finish(self,lo,hi):
        # Correct arbitrary pure high components at gate positions where
        # the historical spanning set was actually live.
        b=basis(x for pos,q,x in self.historical);ins={}
        for i,v in enumerate(hi):
            mask=solve(b,v);assert mask is not None
            for k in bits(mask):
                pos,q,x=self.historical[k]
                ins.setdefault(pos,[]).append(('CX',q,self.out[i]))
        for pos,x in sorted(ins.items(),reverse=True):self.ops[pos:pos]=x
        for i,v in enumerate(lo):
            if v&1:self.ops.append(('X',self.out[i]));v^=(1<<self.M)-1
            self.cx(solve(self.lb,v),self.out[i])
        if self.static:
            for q,a,b in reversed(self.Hrec):
                self.ops.append(('HMR',q,self.hm));self.multiply(a,b,self.hm,'CZ');self.hm+=1
        else:
            for q in list(self.highs):
                if q not in self.anchors:self.measure(q)
            for q,a,b in reversed(self.Hrec):
                if q in self.anchors:
                    self.ops.append(('HMR',q,self.hm));self.multiply(a,b,self.hm,'CZ');self.hm+=1
        for q,a,b in reversed(self.Lrec):
            self.ops.extend([('HMR',q,self.hm),('CZ',a,b,self.hm)]);self.hm+=1
        self.gauge()
def verify(ops,prev,post,broken=False):
    # Truth tables over every legal address, independent formal phase
    # coefficient for every measurement bit. Same gates both directions.
    A,J=prev.shape
    mask=(1<<A)-1;pub=11+7*J
    address=[packed((np.arange(A)>>i)&1) for i in range(11)]
    def wordslice(q):return [packed((q[:,j]>>i)&1) for j in range(J) for i in range(7)]
    a,b=wordslice(prev),wordslice(post)
    for x,y in [(a,b),(b,a)]:
        w=address+x+[0]*(128-pub);phase={}
        for gate in ops:
            name,*r=gate
            if name=='HMR':
                t,k=r
                assert pub<=t<128 and k not in phase
                phase[k]=w[t];w[t]=0
            elif name=='CZ':
                i,j,k=r;assert 0<=i<128 and 0<=j<128 and i!=j
                phase[k]^=w[i]&w[j]
            elif name=='Z':
                i,k=r;assert 0<=i<128;phase[k]^=w[i]
            else:
                assert len(set(r))==len(r) and 0<=min(r)<=max(r)<128
                if name=='X':w[r[0]]^=mask
                elif name=='CX':w[r[1]]^=w[r[0]]
                elif name=='CCX':w[r[2]]^=w[r[0]]&w[r[1]]
                else:raise ValueError(name)
        assert w[:11]==address and w[11:pub]==y and not any(w[pub:]) and not any(phase.values())
    return True
def compile_one(data,M,use_dead=True,path=None,seed=79,tries=24):
    prev,cur,G,d=data;n,J=prev.shape
    low,high,pairs,post,m,ned,after=active_input(prev,cur,G,d,M,use_dead,seed,tries)
    lo,hi=bilinear(low,high,pairs,J)
    old=(prev>>6)^((prev>>5)&1);new=(cur>>6)^((cur>>5)&1)
    active=G[np.arange(n)//M];toggle=list(map(int,np.flatnonzero(np.any(old!=new,axis=0))))
    for i in range(J):
        assert np.array_equal((old[:,i]^new[:,i]) if i in toggle else old[:,i],active[:,i])
    hi.extend(packed(G[:,i]) for i in toggle)
    cb=Builder(n,J,M,G,seed,toggle)
    cb.low_setup();cb.emit(pairs);cb.finish(lo,hi)
    assert sum(op[0]=='CCX' for op in cb.ops)==cb.cc==cb.low_cost+cb.high_cost+len(pairs)
    assert verify(cb.ops,prev,post)
    rec=dict(A=n,J=J,m=m,M=M,H=len(G),m_post=after,ccx=cb.cc,low=cb.low_cost,high=cb.high_cost,
        writes=len(pairs),evict=cb.ev,dead_cells=ned,cap=cb.cap+1,nq=cb.next,hmr=cb.hm,ops=len(cb.ops),checked=2*n,proof='FWD+REV+all_HMR+clean')
    if path:
        raw=json.dumps(dict(meta=rec,ops=cb.ops),separators=(',',':')).encode()
        Path(path+'.json.gz').write_bytes(gzip.compress(raw,mtime=0))
        np.savez(path+'.npz',prev=prev,cur=cur,post=post,G=G,holes=d)
        rec['gate_sha256']=hashlib.sha256(raw).hexdigest()
    return rec
if __name__=='__main__':
    for n,J,m in [(1219,5,14),(1473,5,22),(1840,6,30)]:
        for M in [16,32]:
            t=time.perf_counter();print(compile_one(fixture(n,J,m,M),M),time.perf_counter()-t,flush=True)
    check()
