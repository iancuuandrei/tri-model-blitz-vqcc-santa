# SPDX-License-Identifier: Apache-2.0
# #123 GPU procedure with local inputs and imports for #129.
from waves import *
from native import Native
from scipy.optimize import linear_sum_assignment
from onebody_residue import evaluate as ev1
import codes
def field_masks(seed,k):
    if k not in (8,10,12):return codes.masks(k,seed)
    # Pairwise complementary low-weight syndrome subspaces as in #101.
    rng=np.random.default_rng(seed)
    d=k//2
    red={4:19,5:37,6:67}[d]
    def mult(a,b):
        x=0
        while b:
            if b&1:x^=a
            a<<=1;b>>=1
            if a>>d:a^=red
        return x
    def add(span,z):
        x=z
        while x:
            t=x.bit_length()
            if t not in span:span[t]=x;return True
            x^=span[t]
        return False
    rows=[]
    for slope in rng.choice(1<<d,5,replace=False):
        span={};v=[]
        while len(v)<6:
            if len(v)<d:
                x=int(rng.integers(1,1<<d))
                z=x|(mult(x,int(slope))<<d)
            else:z=int(rng.integers(1,1<<k))
            if add(span,z):v.append(z)
        rows.append(v)
    return np.array(rows*2,'u2')
LOCAL=ct.CDLL(str(ROOT/'local111.dll'))
def ptr(a):return ct.c_void_p(a.ctypes.data)
def compiled():
    global lib
    t.empty(1,device='cuda')
    lib=Native(Path('project.cu').read_text(encoding='utf-8-sig'),['pairprice','trellis','minxor','coset','triples'])
def groups(layout):
    out=[]
    for j,m in sorted(layout.items()):
        if j==0:raise ValueError(layout)
        if out and out[-1][1]==j:
            assert m==out[-1][2] and m>=20
            out[-1][1]+=1
        else:out.append([j-1,j+1,m])
    return out
def arrange(q,e,g,h,layout,seed=711,steps=6800,one=.14,term=1.,ex=.69,omit=True):
    spec=np.asarray([[a*5,(b-a)*5,(m-30 if m==16 and omit else 30-m)] for a,b,m in groups(layout)],'i4')
    order=np.arange(75,dtype='i4')
    z=np.ascontiguousarray(np.log2(np.maximum(1e-22,h)),'f8')
    E=np.ascontiguousarray(e,'i4')
    fn=LOCAL.arrange
    fn.restype=ct.c_double
    loss=fn(len(h),len(spec),ptr(spec),ptr(E),ptr(z),ptr(order),seed,steps,ct.c_double(one),ct.c_double(term),ct.c_double(ex))
    assert np.max(abs(co.decode(q,e)-co.decode(q[:,order],e[order])))<2e-12
    log('order',layout=layout,seed=seed,loss=loss,indices=order.tolist())
    return q[:,order].copy(),e[order].copy(),g[:,order],h[:,order]
def i32(x):return gpu(x,t.int32).contiguous()
def rngs(n):return t.arange(n,device='cuda')
def kernel(n):return max(64,min(256,n))
def cost(q,g,h,floor=.08):
    d=((rngs(64)+32)%64-32).float()-gpu((q.astype(int)+64)%128-64,t.float32)[:,:,None]
    a=gpu(h,t.float32)[:,:,None]*d.square()
    z=a+gpu(g,t.float32)[:,:,None]*d
    return t.maximum(z,a*floor) if floor>=0 else z
def lane(p):
    n=len(p)
    v=t.empty((n,5,64),device='cuda',dtype=t.float32)
    root=t.empty_like(v,dtype=t.int32)
    lib('pairprice',(5*n,1),(64,1),p[:,:5].contiguous(),p[:,5:].contiguous(),v,root)
    return v,root
def solve(z,lookup,k,tag=None):
    n,S=len(z),1<<k
    x=t.full((n,S),1e30,device='cuda',dtype=t.float32)
    x[:,0]=0
    z=z.contiguous()
    back=[]
    for i in range(5):
        val=t.empty_like(x)
        W=t.empty_like(x,dtype=t.uint8) if tag is not None else t.empty(0,device='cuda',dtype=t.uint8)
        lib('trellis',(max(1,S//kernel(S)),n),(kernel(S),1),x,z,lookup,val,W,S,i)
        x=val
        if tag is not None:back.append(W)
    if tag is None:return x
    r=rngs(n)
    out=t.empty((n,5),device='cuda',dtype=t.long)
    total=x[r,tag]
    for i in range(4,-1,-1):
        a=back[i][r,tag].long()
        out[:,i]=a
        tag=tag^lookup[i,a]
    assert not bool(tag.any())
    return out,total
def product(a,b):
    n,S=a.shape
    out=t.empty_like(a)
    lib('minxor',(max(1,S//kernel(S)),n),(kernel(S),1),a.contiguous(),b.contiguous(),out,S)
    return out
def eliminate(P):
    # Right inverse and independent kernel generators in the 30-bit lane basis.
    lut=P.ravel().tolist()
    basis={};ker=[]
    for i,u in enumerate(lut):
        mask=1<<i
        while u:
            k=u.bit_length()-1
            if k not in basis:basis[k]=u,mask;break
            y,t0=basis[k];u^=y;mask^=t0
        if not u:ker.append(mask)
    inv=[]
    for i in range(len(basis)):
        x=1<<i;v=0
        while x:
            y,b=basis[x.bit_length()-1];x^=y;v^=b
        inv.append(v)
    def span(K):
        z=np.array([0],'i4')
        for a in K:z=np.r_[z,z^np.int32(a)]
        return i32(z)
    assert len(ker)==16
    return span(inv),span(ker)
def quads(n):
    return np.array([[a,a+1,a+8,a+9] for v in range(0,n,16) for a in [v,v+2,v+4] if a+9<n],int)
def terminal(z,tag,P,K=32):
    n=len(z)
    inv,code=eliminate(P)
    raw=inv[tag]
    costs=t.empty((n,65536),device='cuda',dtype=t.float32)
    lib('coset',(256,n),(256,1),z.contiguous(),code,raw,costs)
    top=costs.topk(K,largest=False).indices.int().contiguous()
    lead=top[:,0].clone()
    Q=quads(n)
    # Store only a small tile of meet-in-the-middle trials.
    for a in range(0,len(Q),32):
        ids=i32(Q[a:a+32])
        scores=t.empty((len(ids),K**3),device='cuda',dtype=t.float32)
        pick=t.empty_like(scores,dtype=t.int32)
        lib('triples',((K**3+255)//256,len(ids)),(256,1),top,costs,ids,scores,pick,K)
        arg=scores.argmin(1)
        ix=(pick[rngs(len(ids)),arg].long()[:,None]+rngs(4))%4
        rows=ids.gather(1,ix).long()
        vals=top[rows[:,:3],t.stack([arg%K,arg//K%K,arg//(K*K)],1)]
        lead[rows[:,:3]]=vals
        lead[rows[:,3]]=vals[:,0]^vals[:,1]^vals[:,2]
        del scores,pick
    d=raw^code[lead]
    a=d[gpu(Q,t.long)]
    assert not bool((a[:,0]^a[:,1]^a[:,2]^a[:,3]).any())
    return (d[:,None]>>(6*rngs(5)))&63,costs[rngs(n),lead]
def check(q,layout,omit=True):
    assert np.all(q>>6==(q>>5)&1)
    rank=audit(q)
    for j,m in layout.items():
        assert rank['M16'][j]<=m,(j,m,rank)
        if omit and m==16:
            v=q[:,5*j:5*j+5]^q[:,5*j-5:5*j]
            assert not np.bitwise_xor.reduce(v[quads(len(v))],axis=1).any()
    return rank
class Part:
    def __init__(self,a,b,m,seed,C,omit=True):
        self.pair=b-a==2
        self.j=a+1;self.k=k=30-m;self.S=S=1<<k
        self.sl=slice(5*a,5*b)
        self.dim=1 if self.pair else b-a
        self.terminal=omit and m==16
        self.P=field_masks(seed+7*self.j,k)[:5]
        self.look=i32(codes.lookup(self.P))
        self.init(C)
    def init(self,C):
        p=C[:,self.sl]
        self.n=len(p)
        if self.pair:
            self.data,self.root=lane(p)
            self.prices=[solve(self.data,self.look,self.k)]
        else:
            self.data=p
            self.prices=[solve(p[:,j:j+5],self.look,self.k) for j in range(0,p.shape[1],5)]
        self.index=rngs(self.n)
        self.z=rngs(self.S)
    def anchor(self,q):
        s=[gpu(codes.parity(q[:,j:j+5],self.P).astype(np.int32),t.long) for j in range(self.sl.start,self.sl.stop,5)]
        return [s[0]^s[1]] if self.pair else [x^s[0] for x in s]
    def seed(self,q,index,rng):
        val=self.anchor(q)
        self.lo=[]
        self.hi=[]
        for i,v in enumerate(val):
            lo=v[index[:16]] if not self.terminal else t.zeros(16,device='cuda',dtype=t.long)
            hi=v[index[::16]]^lo[0]
            self.lo.append(lo)
            self.hi.append(hi)
        self.update()
    def update(self):
        self.T=[hi[self.index//16]^lo[self.index%16] for lo,hi in zip(self.lo,self.hi)]
    def total(self,ix,exc=-1):
        return sum(x[ix[:,None],self.z^v[:,None]] for i,(x,v) in enumerate(zip(self.prices,self.T)) if i!=exc)
    def retag(self,ix,rng,frozenlo=False):
        S,n=self.S,self.n
        for j in rng.permutation(self.dim):
            p=self.prices[j][ix]
            if not self.pair:p=product(self.total(ix,j),p)
            for cycle in range(2 if not self.terminal else 1):
                # Chunk address gathers to limit the peak device footprint.
                def grouped(key,count,s):
                    mat=p.new_zeros((count,S))
                    for f in range(0,n,256):
                        d=slice(f,f+256)
                        mat.index_add_(0,key[d],p[d].gather(1,self.z^s[d,None]))
                    return mat.argmin(1)
                self.hi[j]=grouped(self.index//16,(n+15)//16,self.lo[j][self.index%16])
                if not (self.terminal or frozenlo):
                    self.lo[j]=grouped(self.index%16,16,self.hi[j][self.index//16])
                else:break
            del p
            self.update()
    def assign(self,src,dst):
        if self.pair:
            v=self.prices[0][src,self.T[0][dst]]
            return v
        out=[]
        for a in range(0,len(src),16384):
            d=slice(a,a+16384)
            z=sum(x[src[d,None],self.z^v[dst[d],None]] for x,v in zip(self.prices,self.T))
            out.append(z.amin(1))
        return t.cat(out)
    def trace(self,ix,K=32):
        if self.pair:
            if self.terminal:delta,val=terminal(self.data[ix],self.T[0],self.P,K)
            else:delta,val=solve(self.data[ix],self.look,self.k,self.T[0])
            first=self.root[ix[:,None],rngs(5),delta].long()
            words=t.cat((first,first^delta),1)
        else:
            cen=self.total(ix).argmin(1)
            blocks=[solve(self.data[ix,j*5:j*5+5],self.look,self.k,cen^tag) for j,tag in enumerate(self.T)]
            words=t.cat([x for x,v in blocks],1)
            val=sum(v for x,v in blocks)
        return cpu(words|((words&32)<<1)).astype('u1'),cpu(val)
def match(parts,q,b,seed,rounds=6,tries=2):
    n=len(q)
    rng=np.random.default_rng(seed)
    sectors=[np.arange(N)]+[np.arange(a,a+b) for a in range(N,n,b)]
    a=np.concatenate([np.repeat(u,len(u)) for u in sectors])
    z=np.concatenate([np.tile(u,len(u)) for u in sectors])
    dst,src=gpu(a,t.long),gpu(z,t.long)
    priority=cpu(sum(x.mean(1) for c in parts for x in c.prices))
    best=1.e30
    for attempt in range(tries):
        order=np.arange(n)
        if attempt:
            for u in sectors:order[u]=rng.permutation(u)
        else:
            for u in sectors:order[u]=u[np.argsort(-priority[u])]
        ix=gpu(order,t.long)
        for c in parts:c.seed(q,ix,rng)
        for it in range(rounds):
            if it:
                for c in parts:c.retag(ix,rng)
            mat=cpu(sum(c.assign(src,dst) for c in parts))
            offset=0;score=0.
            for u in sectors:
                w=mat[offset:offset+len(u)**2].reshape(len(u),-1)
                take=linear_sum_assignment(w)[1]
                order[u]=u[take]
                offset+=len(u)**2
                score+=float(w[np.arange(len(u)),take].sum())
            ix=gpu(order,t.long)
            if score<best:
                best=score; state=ix,[(c.lo.copy(),c.hi.copy()) for c in parts]
    ix,param=state
    for c,(lo,hi) in zip(parts,param):
        c.lo=lo;c.hi=hi;c.update()
    log('assignment',seed=seed,loss=best,**stats())
    return ix
def costs(grid,one,o):
    q,w=grid.q,grid.w
    u=grid.u
    Y=grid.Y
    r,b,c=w.shape
    gp=w@(Y.view(-1,D)@grid.E).view_as(Y)
    gu=2*((gp*grid.p.s).index_select(-1,grid.p.sym.flatten()).view(-1,N,N)@u[:,:,None])
    g=grid.chart.backward(gu.squeeze(-1),grid.aux)
    s=stiffness(q*STEP,w,grid.ed,u,grid.aux[0])
    h=((w@(Y@Y.mT))*w).sum(-1).view(-1,1)*grid.aux[0].square()
    h=.5*h+.125*s
    H=grid.p.chem.base-full(o.ravel()@cpu(Y.view(-1,D)))
    V=co.decode(one,grid.ed)
    err,ev,v,vals,order=co.matched(H,V)
    g1,amp=co.chart_gradient(one,grid.ed,2*vals[:,None]*(V@err))
    h1=(amp*vals[:,None])**2
    return np.vstack([2*g1,cpu(g)])/STEP,np.maximum(np.vstack([2*h1,cpu(h)]),1.e-24)
def anneal(q,e,H,locked,seed=111,n=100):
    def run(q,temp,rounds,moves,seed):
        a=np.ascontiguousarray((q.astype(int)+64)%128-64,'i4')
        b=np.ascontiguousarray(e,'i4')
        d=np.ascontiguousarray(-locked.astype(int),'i4')
        old,ev,_=ev1(q,e,H)
        V=np.ascontiguousarray(ev,'f8');HH=np.ascontiguousarray(H,'f8')
        LOCAL.anneal(ptr(a),ptr(b),ptr(d),ptr(V),ptr(HH),rounds,moves,ct.c_double(temp),ct.c_double(temp*.008),ct.c_uint64(seed),7)
        z=(a%128).astype('u1')
        assert np.array_equal(q[:,locked],z[:,locked])
        loss=ev1(z,e,H)[0]
        if not temp and loss>old:return q,old
        return z,loss
    y,best=run(q,0.,20,150,seed)
    if n:
        for i,temp in enumerate((2.2e-7,5.e-8)):
            z,_=run(y,temp,n,70,seed+i)
            z,v=run(z,0.,32,160,seed+i+23)
            if v<best:y,best=z,v
    return y,best

