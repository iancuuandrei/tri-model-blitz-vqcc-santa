"""J=5 and J=6. CPU-only Asymmetric two-stage, 3+8 and resident 5+6 loaders."""
from pairs81 import *
import kmb77
from grid import csvsave
from chemistry81 import BUDGETS
import csv
native=ct.CDLL(str(HERE/'steer81.dll')).steer
native.argtypes=[ct.c_int]*3+[ct.c_void_p,ct.c_uint64,ct.c_void_p];native.restype=ct.c_int

fit=ct.CDLL(str(HERE/'steer81.dll')).fit
fit.argtypes=[ct.c_int]*4+[ct.c_void_p,ct.c_uint64,ct.c_void_p];fit.restype=ct.c_int
class Emit(Builder):
    def fit_block(self,target):
        keys=list(self.anchors)+[q for q in self.highs if q not in self.anchors]
        raw=b''.join(z.to_bytes(32,'little') for z in [self.highs[q] for q in keys]+target)
        out=(ct.c_uint64*(16*100))()
        n=fit(len(keys),len(self.anchors),len(target),self.H,raw,self.rng.getrandbits(63),out)
        assert n>=0,(n,len(keys),len(target))
        for off in range(0,n*16,16):
            hits=out[off]|(out[off+1]<<64)
            pos=out[off+2];q=keys[pos];num=out[off+3]
            for i in bits(hits):
                y=keys[i]
                self.ops.append(('CX',q,y));self.highs[y]^=self.highs[q]
            self.measure(q);self.ev+=1
            rest=keys[:pos]+keys[pos+1:];mask=(1<<len(rest))-1
            rawlive=[self.highs[i] for i in rest]
            def unpack(i):
                t=(out[i]|(out[i+1]<<64))&mask
                return sum(1<<rest[l] for l in bits(t)),xor(rawlive,t)
            z=0
            for i in range(off+4,off+4+4*num,4):
                a,f=unpack(i);b,g=unpack(i+2)
                self.multiply(a,b,q);self.high_cost+=1
                z^=f&g
            self.remember(q,z);self.extra+=num-1
        self.hb=linear_index(self.highs)
    def random_product(self,sub=None):
        if sub is not None:return super().random_product(sub)
        keys=list(self.highs);vec=list(self.highs.values())
        if not hasattr(self,'generated'):self.generated=basis(vec)
        for _ in range(1000):
            a=self.rng.getrandbits(len(keys));b=self.rng.getrandbits(len(keys))
            z=xor(vec,a)&xor(vec,b)
            if add(self.generated,z):
                return sum(1<<keys[i] for i in bits(a)),sum(1<<keys[i] for i in bits(b)),z
        raise RuntimeError('product growth failed')

    def begin(self,mode,ps):
        self.mode=mode;self.ev=0;self.extra=0;self.spare=[]
        self.historical.extend((len(self.ops),q,x) for q,x in self.highs.items())
        if mode=='47':
            self.build_low([3,5,6,7])
        else:self.low_setup()
        self.cap=128-self.next+len(self.highs)
        self.initial_cap=self.cap
        self.static=(self.H-1<=self.cap-(3 if mode=='47' else 0))
        if self.static:
            # independent random products with reversible recipes
            while len(self.highs)<self.H-1:self.put(*self.random_product())
        else:
            while True:
                self.quad,self.qt=prod_basis(self.highs,self.H-1)
                if len(self.quad)==self.H-1:break
                q=self.put(*self.random_product());self.anchors.add(q)
            # Fill the first cache inside the span of early writes.
            D=self.H-1
            if D<=self.cap:self.cap=D
            while len(self.highs)<min(self.cap,max(len(self.anchors),D-self.cap+4)):
                self.put(*self.random_product())
            sub=basis(self.highs.values())
            for s,y,z,f,g in ps:
                if len(sub)<self.cap:add(sub,f)
                if len(sub)<self.cap:add(sub,g)
                if len(sub)>=self.cap:break
            while len(sub)<self.cap:add(sub,self.rng.getrandbits(D)<<1)
            sub={k:(x,0) for k,(x,_) in sub.items()}
            while len(self.highs)<self.cap:
                try:a,b,v=self.random_product(sub)
                except RuntimeError:a,b,v=self.random_product()
                self.put(a,b,v)
        self.hb=linear_index(self.highs)
    def build_low(self,list_m):
        mp={1<<i:i for i in range(self.l)}
        for e in list_m:
            k=e&-e;a,b=mp[e^k],mp[k]
            q=self.spare.pop() if self.spare else self.alloc()
            mp[e]=q;self.multiply(1<<a,1<<b,q)
            self.lows[q]=self.lows[a]&self.lows[b];self.Lrec.append((q,a,b))
        self.lb=linear_index(self.lows)
        self.low_cost=getattr(self,'low_cost',0)+len(list_m)
    def release_low(self):
        for q,a,b in reversed(self.Lrec):
            self.ops.extend([('HMR',q,self.hm),('CZ',a,b,self.hm)]);self.hm+=1
            self.spare.append(q);del self.lows[q]
        self.Lrec=[]
    def switch(self,ps):
        self.release_low()
        self.cap=min(self.initial_cap-3,self.H-1)
        mask=basis(self.highs[q] for q in self.anchors);keep=[]
        for s,y,z,f,g in ps:
            for x in (f,g):
                if len(mask)<self.cap and add(mask,x):keep.append(x)
            if len(mask)>=self.cap:break
        while len(self.highs)>self.cap:self.spare.append(self.evict(keep))
        self.build_low([9,10,12,11,13,14,15])
        self.hb=linear_index(self.highs)
    def insert(self,q,targets):
        keys=list(self.highs);vec=list(self.highs.values())
        d=len(keys);ts=[]
        b=self.hb.copy() if len(self.hb)==d else linear_index(self.highs)
        nneed=max(1,self.H+3-2*d)
        for t in targets:
            if add(b,t):ts.append(t)
            if len(ts)>=nneed:break
        assert ts
        raw=b''.join(z.to_bytes(32,'little') for z in vec+ts)
        out=(ct.c_uint64*12)()
        n=native(d,len(ts),self.H,raw,self.rng.getrandbits(63)|1,out)
        assert n in (1,2,3),(n,self.H,d,len(ts))
        def unpack(a):
            k=(out[a]|(out[a+1]<<64))&((1<<d)-1)
            return sum(1<<keys[i] for i in bits(k)),xor(vec,k)
        z=0
        for a in range(0,n*4,4):
            u,f=unpack(a);v,g=unpack(a+2)
            self.multiply(u,v,q);self.high_cost+=1
            z^=f&g
        self.extra+=n-1
        self.remember(q,z)
        self.hb=linear_index(self.highs)
        assert len(self.hb)==d+1
    def products(self,ps):
        if self.static:
            for p in ps:self.write(*p)
            return
        i=0
        while i<len(ps):
            target=[];b=basis(self.highs[q] for q in self.anchors)
            j=i
            while j<len(ps):
                trial=b.copy()
                for v in ps[j][3:]:add(trial,v)
                if len(trial)>self.cap:break
                b=trial;target.extend(ps[j][3:]);j+=1
            assert j>i
            self.fit_block(target)
            for p in ps[i:j]:self.write(*p)
            i=j
    def complete_high(self,hi):
        b=basis(x for pos,q,x in self.historical)
        for v in hi:
            if solve(b,v) is None:
                assert not self.static
                q=self.evict([])
                self.insert(q,[v])
                assert add(b,self.highs[q])
    def correct1(self,lo):
        residues=[]
        for a,t in enumerate(lo):
            if t&1:self.ops.append(('X',self.out[a]));t^=65535
            bits1=t&511
            z=bits1&255
            z|=((z^(255 if bits1&256 else 0))<<8)
            self.cx(solve(self.lb,z),self.out[a]);residues.append(t^z)
        return residues

def build(prev,cur,G32,mode,seed=81):
    n,j=prev.shape; M={'47':16,'56':32,'38':8,'flat':16}[mode]
    G=G32[np.arange((n+M-1)//M)//(32//M)]
    nu=payload(prev)^payload(cur)
    low,high,mix,idx,fan=split(nu,M,j)
    m=len(idx);assert m>0
    pairs=terms(mix,fan,mode,seed)
    flat=sum(pairs,[])
    lo,hi=bilinear(low,high,flat,j)
    old=(prev>>6)^((prev>>5)&1);new=(cur>>6)^((cur>>5)&1)
    toggle=list(map(int,np.flatnonzero(np.any(old!=new,axis=0))))
    for i in range(j):
        assert np.array_equal(old[:,i]^new[:,i] if i in toggle else old[:,i],G[np.arange(n)//M,i])
    hi.extend(packed(G[:,i]) for i in toggle)
    b=Emit(n,j,M,G,seed,toggle)
    b.begin(mode,pairs[0]);b.products(pairs[0])
    if mode=='47':
        lo=b.correct1(lo);b.switch(pairs[1]);b.products(pairs[1])
    b.complete_high(hi);b.finish(lo,hi)
    assert b.cc==b.high_cost+b.low_cost+len(flat)==sum(g[0]=='CCX' for g in b.ops)
    assert b.next<=128
    return dict(A=n,J=j,mode=mode,M=M,m_xor=m,H=len(high),free_g=j-len(toggle),ccx=b.cc,low=b.low_cost,high=b.high_cost,
        writes=len(flat),writes1=len(pairs[0]),writes2=len(flat)-len(pairs[0]),evict=b.ev,extra=b.extra,nq=b.next,
        hmr=b.hm,ops=len(b.ops)),b.ops
def table(n,j,B):
    case='B28' if n==1840 else 'R11B'
    tag='j5' if j==5 else 'tree_max_followers_j6'
    z=np.load(f'chem/{case}_{tag}_{B}.npz')
    q=z['words'][:n]
    q=np.pad(q,((0,0),(0,(-75)%j))).reshape(n,-1,j)
    return q,z['G'][:(n+31)//32],list(map(int,z['widths']))
if __name__=='__main__':
    for n in (1219,1346,1473,1840):
        q,G,width=table(n,6,340)
        for k in (0,10,12):
            p=np.zeros_like(q[:,0]) if not k else q[:,k-1]
            for mode in ('47','56','38','flat'):
                t=time.monotonic();rec,ops=build(p,q[:,k],G,mode)
                assert verify(ops,p,q[:,k])
                print(n,k,mode,rec['ccx'],rec['evict'],rec['extra'],rec['nq'],round(time.monotonic()-t,3),rss(),flush=True)
    check()
