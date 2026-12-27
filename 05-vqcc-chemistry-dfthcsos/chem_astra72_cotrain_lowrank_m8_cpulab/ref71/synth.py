"""Streaming transposition compiler, CPU only."""
from tables import *
import ctypes as ct, time, sys, os, struct
from collections import Counter
lib=ct.CDLL(str(Path(__file__).with_name('astra.dll' if os.name=='nt' else 'astra.so').resolve()))
U=ct.c_uint64
def storage(vals):
    return b''.join(x.to_bytes(32,'little') for x in vals)
def grow(q,H,goals,seed,budget):
    ans=(U*4)()
    tr=lib.grow(H,len(q),len(goals),budget,U(seed),storage([*q.values(),*goals]),ans)
    if tr<=0:return None
    keys=list(q)
    def conv(m):
        return sum(1<<keys[i] for i in bits(m))
    return conv(ans[0]+(ans[1]<<64)),conv(ans[2]+(ans[3]<<64)),tr
def measure(q,H,wire):
    x=q.pop(wire)
    ans=(U*256)()
    m=lib.repair(H,len(q),storage([*q.values(),x]),ans)
    if m<0:raise ValueError('unsolved phase repair')
    keys=list(q)
    return ('M',wire,[(keys[i//256],keys[i%256]) for i in ans[:m]])
def lookup(q,mask=-1):
    b={}
    for i,x in q.items():put(b,x&mask,1<<i)
    return b
def choose_planes(g,seed,try_count=8):
    c,fans=select(g);L=g.shape[1]-1;m=len(fans)
    dual=null(c);rng=random.Random(seed)
    if len(dual)>29:
        # sample a 29-dimensional slice
        ws={}
        while len(ws)<29:
            put(ws,xor(dual[i] for i in bits(rng.getrandbits(len(dual)))))
        dual=[t[0] for t in ws.values()]
    d=len(dual)
    phi=np.array([[(v>>(j*m))&((1<<m)-1) for j in range(L)] for v in dual],dtype=np.uint32)
    ans=np.empty((4096,3),np.uint32)
    target=2*(m//4)+4 if L==7 else 20
    if (target-m*L)%2:target-=1
    target=min(target,d)
    for codim in range(target,-1,-2):
        if codim:
            cnt=lib.cover(m,L,d,codim,try_count,U(rng.getrandbits(64)),ct.c_void_p(phi.ctypes.data),ct.c_void_p(ans.ctypes.data))
            if cnt<1:continue
            pool=ans[:cnt].tolist()
        else:
            pool=[(rng.randrange(1,1<<m),rng.randrange(1,1<<L),rng.randrange(1,1<<L)) for _ in range(m*L*2)]
        for trial in range(24):
            rng.shuffle(pool);basis={};pairs=[]
            for s,y,z in pool:
                if y==z:continue
                a=sum(s<<(m*i) for i in bits(y))
                b=sum(s<<(m*i) for i in bits(z))
                z0=basis.copy()
                if put(z0,a,1<<len(basis)) is not None:continue
                if put(z0,b,2<<len(basis)) is not None:continue
                pairs.append((xor(fans[i] for i in bits(s)),y,z))
                basis=z0
                if len(basis)==L*m-codim:break
            if len(basis)==L*m-codim:break
        else:continue
        hi=[0]*len(basis)
        for h in range(1,len(g)):
            row=sum(((v>>h)&1)<<i for i,v in enumerate(c))
            tag=solve(basis,row)
            assert tag is not None
            for i in bits(tag):hi[i]|=1<<h
        return [(*p,hi[2*i],hi[2*i+1]) for i,p in enumerate(pairs)]
    raise ValueError(f'No paired cover {L} x {m}')
def order(pairs,base,nfront,mask,trials,seed):
    N=len(pairs)
    dep=null([x&mask for x in [*base,*(x for p in pairs for x in p[3:])]])
    v=[sum((x>>(j+len(base))&1)<<i for i,x in enumerate(dep)) for j in range(2*N)]
    perm=(ct.c_int*N)()
    assert lib.arrange(N,nfront,len(dep),trials,U(seed),storage(v),perm)>=0
    return [pairs[j] for j in perm]
def complement(q,base,goals,mask):
    # A linear functional that kills all permanent wires and maximizes
    # the protected future prefix. Its kernel is the retained live subspace.
    s=span([x&mask for x in base.values()]);t=lookup(q,mask)
    for x in goals:
        a=x&mask
        if len(t)==len(s)+1 and solve(t,a) is not None:continue
        put(s,a);put(t,a)
        if len(s)+1==mask.bit_count():break
    for v in q.values():
        u=v&mask
        while u:
            r=u.bit_length()-1
            if r not in s:
                phi=1<<r
                for j in sorted(s):
                    if j>r and (s[j][0]&phi).bit_count()%2:phi^=1<<j
                return phi
            u^=s[r][0]
    raise ValueError('no expendable direction')
def terminal(q,base):
    # Synthesize a triangular quadratic expression for the live columns;
    # then erase in reverse dependency order for all measurement outcomes.
    have=dict(base);q=dict(q)
    left=[i for i in q if i not in base]
    idx={};terms=[];links=[];erase=[]
    def extend(i):
        for j in have:
            if j==i and j!=128:continue
            t=have[i]&have[j]
            if put(idx,t,1<<len(terms)) is None:terms.append((i,j))
    for i in have:extend(i)
    while left:
        trial=idx.copy()
        for i in left:
            witness=put(trial,q[i],1<<(256+i))
            if witness is not None:break
        else:return
        for j in bits((witness>>256)^(1<<i)):
            q[i]^=q[j];links.append(('C',j,i))
        erase.append(('M',i,[terms[j] for j in bits(witness&((1<<256)-1))]))
        left.remove(i);have[i]=q[i];extend(i)
    return links+erase[::-1]
if __name__=='__main__':
    for name in ('submission_v3.npz','submission_28_63_24_j5_rank426.npz'):
        t=load(Path('inputs')/name);q=t['angle_words'];L=9 if len(q)==1840 else 7
        if L==7:q,tags=gauge(q,t['tree_edges'])
        for k in range(3):
            start=time.time()
            p=choose_planes(grid(q,k,L),927+k)
            print(name,k,len(p),time.time()-start,flush=True)

SIG=[17,24,31,38,45]
DATA=[11+7*j+i for j in range(5) for i in range(6)]
# For the 10-position geometry h0..h2 are q1..3 and h3..h7 are the
# transformed q6..10. Low coordinates are q0,q4,q5 and the tail flag.
def schedule(g,pairs,tags,k,seed,anchor_n=None,effort=10,nfront=None,verbose=False):
    H=len(g);L=g.shape[1]-1;K=184;mask=(1<<K)-1
    assert H in (184,185)
    gauges=bool(tags) and k>0
    extras=([*SIG] if not gauges else [])+list(range(46,128))
    if L==7:
        highw=list(range(3,11)); loww=[0,1,2]
    else:
        highw=[1,2,3,6,7,8,9,10];loww=[0,4,5,extras.pop()]
    Hlist=np.arange(H)
    base={128:(1<<H)-1,**{j:vec(Hlist>>i&1) for i,j in enumerate(highw)}}
    if gauges:base.update(zip(SIG,tags))
    assert len(lookup(base,mask))==len(base)
    ev=[];q=base.copy();rng=random.Random(seed)
    lowpairs=[(0,1),(0,2),(1,2),(3 if L==7 else 4,2)]
    if L==9:lowpairs.append((0,3))
    # One wire is reserved for a new dimension before projection. A write
    # targets a word directly using a conjugating fan of CX gates.
    lox=extras[-len(lowpairs):];extras=extras[:-len(lowpairs)]
    loww+=lox
    lim=len(base)+len(extras)-1
    anchors=[]
    if anchor_n is None:anchor_n=4 if gauges else 9
    info=Counter()
    def value(m):return xor(q[i] for i in bits(m))
    def push(x,y,kind):
        w=next(i for i in extras if i not in q)
        p=value(x)&value(y)
        ev.append(('A',w,x,y,p))
        q[w]=p
        info[kind]+=1
        return p
    def rand_product(exclude=()):
        z=[i for i in q if i!=128 and i not in exclude]
        u,v=(rng.randrange(1,1<<len(z)) for _ in range(2))
        return [sum(1<<z[i] for i in bits(t)) for t in (u,v)]
    while len(anchors)<anchor_n:
        x,y=rand_product()
        if solve(lookup(q,mask),value(x)&value(y)&mask) is None:
            anchors.append(push(x,y,'anchor'))
    if nfront is None:nfront=14 if L==7 else 29
    pairs=order(pairs,list(q.values()),nfront,mask,180,seed)
    def future():return [v for p in pairs for v in p[3:]]
    def add_target(t,budget,kind):
        got=grow(q,K,t,rng.getrandbits(64),budget)
        if got is None:return False
        x,y,n=got
        info['attempts']+=n
        push(x,y,kind)
        return True
    def release(targets):
        phi=complement(q,base,targets,mask)
        retire=[w for w,a in q.items() if (a&phi).bit_count()%2]
        assert not set(retire)&base.keys()
        t=retire[0]
        for j in retire[1:]:
            q[j]^=q[t];ev.append(('C',t,j))
        ev.append(measure(q,H,t))
    # Intersect the live space with progressively smaller prefixes. Later
    # products inherit earlier linear combinations of many pending controls.
    while len(q)<lim:
        basis=lookup(q,mask);want=[]
        for x in future():
            if put(basis,x&mask) is None:want.append(x)
            if len(basis)==K:break
        d=len(q)
        for slack in (effort,effort-4,2,-1,-5,-12):
            width=max(1,K-2*d+2-min(d-5,slack))
            if add_target(want[:width],1<<min(18,max(5,slack+3)),'prefix'):break
        else:raise ValueError(('prefix stall',d,len(want)))
    low_res=[0]*30;high_res=[0]*30
    def emit():
        basis=lookup(q,mask);stay=[]
        for p in pairs:
            s,y,z,f,h=p
            a=solve(basis,f&mask);b=solve(basis,h&mask)
            if a is None or b is None:
                stay.append(p);continue
            u=value(a);v=value(b)
            for i in bits(s):
                low_res[i]^=(y&z)<<1
                high_res[i]^=u&v
            ev.append(('P',s,y,z,b,a));info['writes']+=1
        pairs[:]=stay
    emit();info['ready']=info['writes']
    if verbose:print('after fill',len(q),lim,info,flush=True)
    while pairs:
        goals=future()
        # At saturation add a genuinely missing coordinate before retiring a
        # direction. This keeps both endpoints of the next plane available.
        basis=lookup(q,mask)
        target=next(t for t in goals if solve(basis,t&mask) is None)
        if not add_target([target],65536,'stream'):raise ValueError('stream stall')
        before=len(pairs)
        emit()
        release(anchors+future())
        if len(pairs)==before:emit()
        if info['stream']>3*info['writes']+40:raise ValueError('nonconvergence')
    if verbose:print('stream done',info,flush=True)
    # After the last mixed write low wires are available to complete a
    # triangular phase-repair tower, even if an anchor was displaced.
    end=terminal(q,base)
    while end is None:
        if len(q)==lim+1:release(anchors)
        chosen=next((x for x in anchors if solve(lookup(q,mask),x&mask) is None),None)
        if chosen is None:
            raise ValueError('terminal anchors insufficient')
        if not add_target([chosen],65536,'terminal'):raise ValueError('missing terminal')
        end=terminal(q,base)
    # Pure high and pure low residuals include cross terms from every AND.
    # Label 128 denotes the affine constant, labels 129+ denote new products.
    nodes=[*base.values(),*(a[4] for a in ev if a[0]=='A')]
    hsys=span(nodes)
    while len(hsys)<H:
        x,y=rand_product()
        if solve(hsys,value(x)&value(y)) is not None:continue
        w=next(i for i in extras if i not in q)
        p=push(x,y,'complete');nodes.append(p)
        ev.append(measure(q,H,w));hsys=span(nodes)
    ev+=end
    highfans=[0]*len(nodes)
    # Initial gauge tags must also be written by the leader.
    for j in range(30):
        lo=vec(g[0,:]>>j&1)^low_res[j]
        hi=vec((g[:,0]^g[0,0])>>j&1)^high_res[j]
        low_res[j]=lo
        for t in bits(solve(hsys,hi)):highfans[t]|=1<<j
    if k==0 and tags:
        for i,col in enumerate(tags):
            for t in bits(solve(hsys,col)):highfans[t]|=1<<(30+i)
    info['high']=len(nodes)-len(base)
    info['low']=len(lowpairs);info['selector']=0 if L==7 else 0
    return dict(info=dict(info),base=list(base),events=ev,loww=loww,lowpairs=lowpairs,
                highfans=highfans,lores=low_res,gauges=gauges,k=k,L=L,tagged=bool(tags))

