# SPDX-License-Identifier: Apache-2.0
"""Online mixed-basis exchange for 155 banks and eight low positions."""
from bank import *
from dictionary import low3,scatter
from rank import cols,deltas,reduce_basis
import kmb,hashlib
H=155
M=(1<<H)-1
Hi=[sum(((i>>j)&1)<<i for i in range(H))for j in range(8)]
Low=[170,204,240,136,160,192,128]
LS=span(Low)
parity=[(24,[0,8,16]),(32,[8,16]),(40,[0,16])]
def lift(v):return 255*sum(1<<(j*8) for j in bits(v))
def repeat(v):return v*((1<<(8*H))-1)//255
def stages(z,seed):
    rng=Random(seed); G=[rng.getrandbits(H)for j in range(6)] if seed else [0]*6
    G[0]=0
    w=z['angle_words'].copy()
    s=np.zeros((len(w),76),np.int64)
    index=np.arange(len(w))
    mask=np.array([[g>>h&1 for g in G] for h in range(H)],np.int64)[index//8]
    mask[:,0]=(index&3)==3
    for j in reversed(range(75)):
        p,c=z['tree_edges'][j]
        t=w[:,j]*(1-2*(s[:,p]^s[:,c]))%256
        change=(t>>7)^((t>>6)&1)^mask[:,j%6]
        w[:,j]=t^(change<<7)
        s[:,p]^=change
    assert np.array_equal(w&1,z['angle_words']&1)
    assert np.array_equal(w>>7^((w>>6)&1),np.tile(mask,(1,13))[:,:75])
    return w,G
def packed_table(d,k,G):
    v=cols(d,8)
    for i in range(6):
        j=8*i+7;v[j]^=v[j-1]
        g=G[i] if k==0 or (k==12 and i>=3) else 0
        target=repeat(136) if i==0 and k==0 else lift(g)
        assert v[j]==target&((1<<len(d))-1)
        v[j]=target
    for i,jj in parity:
        for j in jj:v[i]^=v[j]
        assert v[i]==0
    return v
def odd_cover(rows,r,seed):
    # A 251-dimensional cover uses 125 complete planes and one line.
    import subprocess
    from dictionary import check
    rng=Random(seed);K=perp(rows,7*r);sub=[];Q={}
    while len(sub)<56:
        x=mul(rng.getrandbits(len(K)),K)
        if add(Q,x,0) is None:sub.append(x)
    inp=[len(sub),r]+[sum(((x>>(j*7+i))&1)<<j for j in range(r)) for i in range(7) for x in sub]
    payload=(' '.join(map(str,inp))+'\n').encode()
    report=subprocess.check_output([str(Path('planes.exe').resolve()),'3','19','18',str(seed),'22'],input=payload)
    for line in report.decode().splitlines():
        raw=list(map(int,line.split()))[6:]
        options=[(a,b,s,scatter(s,7))for a,b,s in zip(raw[::3],raw[1::3],raw[2::3])]
        if len(span([v*m for a,b,s,m in options for v in (a,b)]))<251:continue
        for rep in range(64):
            rng.shuffle(options);used=[];S={}
            for a,b,s,m in options:
                T=S.copy()
                if add(T,a*m,1<<len(S))!=None or add(T,b*m,2<<len(S))!=None:continue
                S=T;used.append((a,b,s))
                if len(S)==250:break
            if len(S)!=250:continue
            for a,b,s,m in options:
                if add(S,a*m,1<<250) is None:used.append((a,0,s));break
                if add(S,b*m,1<<250) is None:used.append((b,0,s));break
            assert len(S)==251
            h=[0]*252
            for i,x in enumerate(rows):
                for j in bits(solve(S,x)):h[j]|=1<<i
            out=[(y,z,h[2*i],h[2*i+1],s)for i,(y,z,s)in enumerate(used)]
            check(rows,out,7)
            return out
    return low3(rows,r,seed)
def planes(v,k,seed):
    ids=[i for i in range(48)if i%8<7 and i not in (24,32,40)]
    rows=[]
    for h in range(H):
        row=0
        for p,j in enumerate(ids):
            t=(v[j]^(v[j]>>(h*8)))&255
            row|=((t>>1)^(127*(t&1)))<<(p*7)
        rows.append(row)
    P=odd_cover(rows,len(ids),seed)
    assert len(P)<=127,len(P)
    return [(solve(LS,y<<1),solve(LS,z<<1),B,A,mul(s,[1<<i for i in ids]))for y,z,A,B,s in P]
def pick(q,future,rng,effort):
    # At width d a fixed left operand exposes up to d-2 independent
    # right directions. Widen the requested prefix on an unsuccessful probe.
    W=list(q.values());d=len(q)
    S=span(W);need=[]
    for v in future:
        if add(S,v,0) is None:need.append(v)
        if len(S)==H:break
    if not need:raise ValueError('empty goal')
    for slack in range(effort,-6,-2):
        n=max(1,H-2*d+2-min(d-4,slack))
        ans=steer(H,W,need[:n],rng,(1<<max(3,min(slack+2,16))))
        if ans:return ans[:2]
    raise ValueError('prefix')
def schedule(pairs,k,G,seed,effort=10):
    ns=59; rng=Random(seed);free={128:M,**dict(enumerate(Hi,3))}
    active=0 if k==0 else (3 if k==12 else 6)
    if not any(G):active=0
    free.update({18+8*i:G[i] for i in range(1,active)})
    spare=list(range(ns,128))+[35,43,51] 
    lo=([18]+spare[:3]) if k else spare[:4];pool=spare[3 if k else 4:]
    q=free.copy();events=[]; first=len(q)
    cache=list(q.values())
    def make(x,y):
        c=lookup(q);a=solve(c,x);b=solve(c,y)
        assert a is not None and b is not None and solve(c,x&y)==None
        t=next(i for i in pool if i not in q)
        events.append(('A',a,b,t));cache.append(x&y); q[t]=x&y
    # Only three low monomials need drifting offsets. The remaining one
    # stays clean so that the degree-three erasure has a quadratic repair.
    bias=[0]*7
    def adjust(h,l):return h^mul(l,bias)
    demands=[(h,l)for y,z,a,b,s in pairs for h,l in [(a,y),(b,z)]]
    allh=[h for h,l in demands]
    while len(q)<len(pool)+first:
        x,y=pick(q,allh,rng,effort)
        make(x,y)
    initial=len(cache)-first
    def drop(future):
        live=list(q.values())+[bias[j]^(1<<(H+j-4))for j in range(4,7)]
        needs=[h^((l>>4)<<H)for h,l in future]
        phi=choose_phi(live,needs,list(free.values()),H+3)
        hits=[j for j,x in q.items()if (x&phi).bit_count()%2]
        if not hits:
            phi=choose_phi(q.values(),[adjust(h,l)for h,l in future],list(free.values()),H)
            hits=[j for j,x in q.items()if (x&phi).bit_count()%2]
        t=hits[0];assert t not in free
        for i in hits[1:]:
            q[i]^=q[t];events.append(('C',t,i))
        for j in range(4,7):
            if ((bias[j]^(1<<(H+j-4)))&phi).bit_count()%2:
                bias[j]^=q[t];events.append(('C',t,lo[j-3]))
        events.append(measure(q,t,H))
    def request(h,l,future):
        if solve(lookup(q),adjust(h,l))!=None:return
        drop(future)
        ans=steer(H,list(q.values()),[adjust(h,l)],rng,300000)
        if ans is None:raise ValueError('mid')
        make(*ans[:2])
    def form(h,l):
        a=solve(lookup(q),adjust(h,l))
        return a^mul(l,[1<<i for i in [0,1,2,*lo]])
    costs=[]
    for i,(y,z,u,v,fan) in enumerate(pairs):
        n=len(cache);future=demands[2*i:]
        request(u,y,future);request(v,z,future)
        events.append(('P',form(u,y),form(v,z),fan));costs.append(len(cache)-n)
    # Anchor extension is used only if the live quadratics cannot start
    # an elimination tower on the terminal basis.
    quad=[a&b for a,b in combinations(Hi,2)]
    saved=(q.copy(),len(cache),len(events),bias.copy());best=None
    for attempt in range(10):
        q,sz,ec,bias=saved[0].copy(),saved[1],saved[2],saved[3].copy()
        del events[ec:];del cache[sz:]
        anchors=[]
        for i in range(10):
            if i>=1 and best and best[0]<=len(cache):break
            if (i==0 or i>=3 or active) and (end:=terminal(free,q,H)) is not None:
                lowend=[]
                for j,u,v in [(6,lo[0],2),(5,1,2),(4,0,2),(3,0,1)]:
                    t=lo[j-3]
                    if t==18:continue
                    m=measure({**q,t:bias[j]},t,H)
                    lowend.append(('M',t,m[2]+[(u,v)]))
                best=len(cache),events+lowend+end,cache.copy()
                break
            a=mul(rng.getrandbits(len(quad)),quad)
            anchors.append((a,0));request(a,0,anchors+demands[::-1])
        if best and best[0]<=sz+(0 if active else 5):break
    if not best:raise ValueError('tail')
    n,events,cache=best
    row=dict(k=k,cost=n-first+int(k==0)+3+len(pairs),pairs=len(pairs),warmup=initial,misses=sum(costs),suffix=n-sz,drift=sum(t[0]=='C' and t[2] in lo for t in events),active=active,seed=seed,effort=effort)
    return row,free,lo,events,cache
class Emit:
    def __init__(self):
        self.lines=[];self.m=0
    def cx(self,i,j):
        assert i!=j
        self.lines.append(f'CX q{i} q{j}'if i!=128 else f'X q{j}')
    def edge(self):
        for j in range(6):self.cx(17+j*8,18+j*8)
        for i,v in parity:
            for j in v:self.cx(11+j,11+i)
    def fan(self,i,f):
        for j in bits(f):self.cx(i,11+j)
    def erase(self,t,fix):
        self.lines.append(f'HMR q{t} b{self.m}')
        for a in fix:
            op='NEG' if a==(128,)else ('Z' if len(a)==1 else 'CZ')+''.join(f' q{j}'for j in a)
            self.lines.append(f'{op} if b{self.m}')
        self.m+=1
    def prod(self,a,b,t,fan=0):
        # A conjugation on the data fan needs no clean product wire.
        if fan:
            t=11+next(bits(fan));fan^=1<<(t-11)
        if not (a&~b&((1<<128)-1)):a,b=b,a
        x=next(bits(a&~b));y=next(bits(b))
        ops=[(i,x)for i in bits(a^(1<<x))]+[(i,y)for i in bits(b^(1<<y))]
        assert (a|b)>>t&1==0
        for i,j in ops:self.cx(i,j)
        if fan:self.fan(t,fan)
        self.lines.append(f'CCX q{x} q{y} q{t}')
        if fan:self.fan(t,fan)
        for i,j in reversed(ops):self.cx(i,j)
def emit(d,targets,pairs,free,lo,events,cache):
    residual=targets.copy();stamp=span(cache)
    for y,z,h,g,f in pairs:
        p=(repeat(mul(y,Low))^lift(h))&(repeat(mul(z,Low))^lift(g))
        for i in bits(f):residual[i]^=p
    high=[0]*len(cache);low=[0]*7
    for i,r in enumerate(residual):
        h=sum((r>>(j*8)&1)<<j for j in range(H))
        a=r^lift(h)
        assert a==repeat(a&255)
        for j in bits(solve(LS,a&255)):low[j]|=1<<i
        for j in bits(solve(stamp,h)):high[j]|=1<<i
    e=Emit();e.edge()
    for i,f in zip(free,high):e.fan(i,f)
    for a,b,t in [(0,1,lo[0]),(0,2,lo[1]),(1,2,lo[2]),(lo[0],2,lo[3])]:
        if t!=18:e.prod(1<<a,1<<b,t)
    for i,f in zip([0,1,2]+lo,low):e.fan(i,f)
    pos=len(free)
    for op,*v in events:
        if op=='P':e.prod(*v[:2],None,v[-1])
        elif op=='A':
            e.prod(*v);e.fan(v[-1],high[pos]);pos+=1
        elif op=='C':e.cx(*v)
        else:assert op=='M';e.erase(*v)
    e.edge()
    assert pos==len(cache)
    return kmb.encode(e.lines,11,8)
def solve_one(d,G,k,effort=9,minseed=0):
    v=packed_table(d,k,G);p=planes(v,k,717+139*k)
    for rep in range(minseed,minseed+12):
        try:
            row,*args=schedule(p,k,G,50231+100*k+rep,effort)
            b=emit(d,v,p,*args)
            row.update(sha256=hashlib.sha256(b).hexdigest(),rep=rep)
            return row,b
        except ValueError as ex:print('retry',k,rep,ex,flush=True)
    raise RuntimeError(k)
if __name__=='__main__':
    z=dict(np.load('green.npz'));w,G=stages(z,7087)
    for k in map(int,sys.argv[1:]):
        start=time.time()
        row,b=solve_one(deltas(w)[k],G,k)
        print(row,time.time()-start,flush=True)
