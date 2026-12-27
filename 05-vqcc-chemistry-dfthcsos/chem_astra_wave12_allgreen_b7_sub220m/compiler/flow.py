# SPDX-License-Identifier: Apache-2.0
"""Generalized #46 live bank steering for 7-bit words, variable J and selector.
Adapted from #46 stream.py under Apache 2.0. See NOTICE.wave11stream.
"""
from loader import *
from bank import *
from dictionary import check,low3,low4,data,scatter
from rank import cols,reduce_basis
import chainproof,kmb
def signs(z,J,L,seed=7087,lowlabel=True):
    q=z['angle_words'].astype(np.int64)
    A=len(q);H=(A+(1<<L)-1)>>L
    rng=Random(seed)
    G=[rng.getrandbits(H) for _ in range(J)]
    if lowlabel:G[0]=0
    a=np.arange(A)
    v=np.array([[g>>h&1 for g in G] for h in range(H)],np.int64)[a>>L]
    if lowlabel:v[:,0]=(a&3)==3
    return plant(z,J,v),G
def plant(z,J,v):
    z=z.copy()
    q=z['angle_words'].astype(np.int64)
    A=len(q);E=z['tree_edges']; w=q.copy()
    s=np.zeros((A,76),np.int64)
    for k in reversed(range(75)):
        p,c=E[k]
        t=w[:,k]*(1-2*(s[:,p]^s[:,c]))%128
        change=(t>>6)^((t>>5)&1)^v[:,k%J]
        w[:,k]=t^(change<<6)
        s[:,p]^=change
    assert np.array_equal(w&1,q&1)
    assert np.array_equal(w>>6^((w>>5)&1),v[:,np.arange(75)%J])
    u=decode(w,E)
    err=float(np.max(abs(u-(1-2*s[:,:1])*decode(q,E))))
    assert err<1e-13
    z.update(U=u[76:].reshape(z['U'].shape),angle_words=w)
    print('gauge edits',int((w!=q).sum()),'signs',int(s[:,0].sum()),'max err',err,flush=True)
    return z
def packed(d,k,L,G,lowlabel):
    A,J=d.shape; M=1<<L; H=(A+M-1)//M
    vals=cols(d,7)
    live=min(J,75-k*J) if k else 0
    for j in range(J):
        i=7*j+6
        vals[i]^=vals[i-1]
        if j<live:g=0
        elif lowlabel and j==0:g=((1<<(H*M))-1)//15*8
        else:g=((1<<M)-1)*sum(1<<(M*h) for h in bits(G[j]))
        assert vals[i]==g&((1<<A)-1)
        vals[i]=g
    D=np.pad(d,((0,H*M-A),(0,0)))
    D^=(D&32)<<1
    for j in range(J):D[A:,j]=[(vals[j*7+6]>>a&1)*64 for a in range(A,H*M)]
    return D,vals
def schedule(pairs,k,G,H,ns,J,L,seed,effort=8,lowlabel=True,radix=None,budget=300000):
    M=radix or (1<<L); rng=Random(seed); full=(1<<H)-1
    Hi=[sum(((i>>j)&1)<<i for i in range(H))for j in range(ns-L)]
    free={128:full,**dict(enumerate(Hi,L))}
    active=min(J,75-k*J) if k else 0
    free.update({ns+7*j+6:G[j] for j in range(int(bool(lowlabel)),active)})
    first=ns+7*J;pool=list(range(first,128));q=free.copy();events=[]
    low={1<<i:i for i in range(L)}
    drift=[0]*M
    builds=[]
    for i in range(1,M):
        if i in low:continue
        if i==8 and radix:low[i]=ns+6 if lowlabel=='flag' else pool.pop(0)
        elif i==3 and k and lowlabel==True:low[i]=ns+6
        else:
            t=pool.pop(0)
            a=i&-i;b=i^a
            low[i]=t
            builds.append((low[a],low[b],t,i))
    # Leave low monomials used by a higher degree intact.
    used={j for a,b,t,i in builds for j in (a,b)}
    flex=[i for a,b,t,i in builds if t not in used]
    old=span([sum((j&i==i)<<j for j in range(M)) for i in range(1,M)])
    def form(L):return solve(old,L)<<1
    demands=[(h,form(l)) for y,z,a,b,s in pairs for h,l in [(a,y),(b,z)]]
    allh=[h for h,l in demands]
    bias=lambda h,l:h^mul(l,drift)
    def make(x,y):
        c=lookup(q);a=solve(c,x);b=solve(c,y)
        assert a is not None and b is not None and solve(c,x&y)==None
        t=next(i for i in pool if i not in q)
        events.append(('A',t,a,b,x&y));q[t]=x&y
    def grow():
        W=list(q.values());d=len(q)
        S=span(W);need=[]
        for v in allh:
            if add(S,v,0) is None:need.append(v)
            if len(S)==H:break
        if not need:raise ValueError('empty goal')
        for slack in range(effort,-6,-2):
            n=max(1,H-2*d+2-min(d-4,slack))
            ans=steer(H,W,need[:n],rng,(1<<max(3,min(slack+2,16))))
            if ans:return make(*ans[:2])
        raise ValueError('prefix')
    while len(q)<min(H,len(pool)+len(free)):grow()
    init=len(q)-len(free)
    def drop(future):
        live=list(q.values())+[drift[j]^(1<<(H+i))for i,j in enumerate(flex)]
        needs=[h^(sum(((l>>j)&1)<<i for i,j in enumerate(flex))<<H) for h,l in future[:H+len(flex)+9]]
        phi=choose_phi(live,needs,list(free.values()),H+len(flex))
        hits=[j for j,x in q.items()if (x&phi).bit_count()%2]
        if not hits:
            phi=choose_phi(q.values(),[bias(h,l)for h,l in future],list(free.values()),H)
            hits=[j for j,x in q.items()if (x&phi).bit_count()%2]
        t=hits[0];assert t not in free
        for i in hits[1:]:
            q[i]^=q[t];events.append(('C',t,i))
        for i,j in enumerate(flex):
            if ((drift[j]^(1<<(H+i)))&phi).bit_count()%2:
                drift[j]^=q[t];events.append(('C',t,low[j]))
        events.append(measure(q,t,H))
    def request(h,l,future):
        if solve(lookup(q),bias(h,l))!=None:return
        drop(future)
        ans=steer(H,list(q.values()),[bias(h,l)],rng,budget)
        if ans is None:
            ans=steer(H,list(q.values()),[bias(h,l)],rng,budget*4)
        if ans is None:raise ValueError('mid')
        make(*ans[:2])
    def control(h,l):
        a=solve(lookup(q),bias(h,l))
        return a^sum(1<<low[i] for i in bits(l))
    for i,(y,z,u,v,fan) in enumerate(pairs):
        future=demands[2*i:]
        request(u,form(y),future);request(v,form(z),future)
        events.append(('P',control(u,form(y)),control(v,form(z)),fan))
    misses=sum(ev[0]=='A' for ev in events)-init
    quad=[a&b for a,b in combinations(Hi,2)]
    anchors=[]
    for it in range(32):
        if (end:=terminal(free,q,H)) is not None:
            for a,b,t,i in reversed(builds):
                m=measure({**q,t:drift[i]},t,H)
                events.append(('M',t,m[2]+[(a,b)]))
            events.extend(end)
            break
        # A fresh product of two permanent directions already IS a
        # quadratic anchor. Steering it via random controls wastes probes.
        x,y=(mul(rng.getrandbits(len(free)-1)<<1,list(free.values())) for _ in range(2))
        a=x&y
        if solve(lookup(q),a) is None:
            drop(anchors+demands[::-1])
            make(x,y)
        anchors.append((a,0))
    else:raise ValueError('tail')
    n=sum(ev[0]=='A' for ev in events)
    row=dict(k=k,ccx=n+len(builds)+len(pairs),pairs=len(pairs),warmup=init,misses=misses,suffix=n-init-misses,high=n,
             low=len(builds),active=active,seed=seed,effort=effort,cap=len(q),H=H,L=L)
    return row,free,low,builds,events
class FlowWriter(Writer):
    # Reversible partial-domain encoding, (8 x 192) + (1 x 192).
    # Above 1535, q8=0 and q9=q10=1. Clear the latter, then transfer
    # the 8-bit tail into the high register, keeping the top two bits.
    def fred(self,t,x,y):
        self.xor(x,y);self.op('CCX',t,x,y);self.xor(x,y)
    def layout(self):
        for x,y in [(1,6),(2,7)]:
            self.xor(x,y);self.xor(y,x);self.xor(x,y)
    def tail184(self,t):
        self.xor(10,t)
        for i in range(6,9):
            self.xor(i,9);self.xor(i,128)
            self.fred(t,i-6,i)
            self.xor(i,128);self.xor(i,9)
    def encode9(self,t):
        if self.H==184:return self.tail184(t)
        self.layout()
        self.op('CCX',9,10,t)
        self.xor(9,t);self.xor(10,t)
        for x,y in [(0,8),(1,9),(2,10)]:self.fred(t,x,y)
    def decode9(self,t):
        if self.H==184:return self.tail184(t)
        for x,y in [(2,10),(1,9),(0,8)]:self.fred(t,x,y)
        self.xor(10,t);self.xor(9,t)
        self.erase(t,[(9,10)])
        self.layout()
    def conj(self):
        for j in range(self.J):self.xor(self.ns+7*j+6,self.ns+7*j+5)
    def mixed(self,a,b,f):
        t=self.ns+next(bits(f))
        assert not ((a|b)>>t&1)
        mask=f^(1<<(t-self.ns))
        self.fan(t,mask)
        self.product(a,b,None,1<<(t-self.ns))
        self.fan(t,mask)
    def output(self,vals,pairs,free,low,builds,events):
        residual=vals.copy();cache=list(free.values())+[e[4]for e in events if e[0]=='A']
        M=self.M;H=self.H;stamp=span(cache)
        def lift(x):return ((1<<M)-1)*sum(1<<(M*j)for j in bits(x))
        def repeat(x):return x*(((1<<(M*H))-1)//((1<<M)-1))
        old=span([sum((j&i==i)<<j for j in range(M)) for i in range(1,M)])
        for y,z,h,g,f in pairs:
            p=(repeat(y)^lift(h))&(repeat(z)^lift(g))
            for i in bits(f):residual[i]^=p
        high=[0]*len(cache);lo=[0]*M
        for i,r in enumerate(residual):
            h=sum((r>>(j*M)&1)<<j for j in range(H))
            a=r^lift(h)
            assert a==repeat(a&((1<<M)-1))
            for j in bits(solve(old,a&((1<<M)-1))):lo[j+1]|=1<<i
            for j in bits(solve(stamp,h)):high[j]|=1<<i
        self.conj()
        if self.M==9:self.encode9(low[8])
        for i,f in zip(free,high):self.fan(i,f)
        for a,b,t,i in builds:self.op('CCX',a,b,t)
        for i,w in low.items():self.fan(w,lo[i])
        pos=len(free)
        for op,*v in events:
            if op=='P':self.mixed(*v)
            elif op=='A':
                t,a,b,_=v
                self.product(a,b,t);self.fan(t,high[pos]);pos+=1
            elif op=='C':self.op('CX',*v)
            else:assert op=='M';self.erase(*v)
        if self.M==9:self.decode9(low[8])
        self.conj();assert pos==len(cache)
        return kmb.encode(self.lines,self.ns,7,self.J)
def synth_stream(d,k,L,G,lowlabel=True,effort=8):
    A,J=d.shape;ns=(A-1).bit_length()
    D,vals=packed(d,k,L,G,lowlabel);H=len(D)>>L
    pairs,r,vs=plan(D,7,L,717+139*k)
    assert vs==vals
    for rep in range(12):
        try:
            row,*args=schedule(pairs,k,G,H,ns,J,L,50231+100*k+rep,effort,lowlabel)
            writer=FlowWriter(ns,7,L,H,J)
            buf=writer.output(vals,pairs,*args)
            assert writer.ccx==row['ccx']
            row.update(sha256=hashlib.sha256(buf).hexdigest(),rep=rep,rank=r,qubits=int.from_bytes(buf[20:24],'little'))
            return row,buf
        except ValueError as ex:print('retry',k,rep,ex,flush=True)
    raise RuntimeError(k)
if __name__=='__main__':
    A=int(sys.argv[1])
    for J,L in [tuple(map(int,u.split('_'))) for u in sys.argv[2:]]:
        rng=np.random.default_rng(433)
        x=rng.integers(0,64,(A,J))
        x^=(x&32)<<1
        g=[0]+[int.from_bytes(rng.bytes(30),'little')&((1<<((A+(1<<L)-1)>>L))-1) for _ in range(J-1)]
        t=time.monotonic()
        row,buf=synth_stream(x,1,L,g)
        print(J,L,row,time.monotonic()-t,flush=True)

