# SPDX-License-Identifier: Apache-2.0
"""Streaming high-bank synthesis with a protected quadratic suffix.
Adapted from #28 support38.py. No stored subspace or table."""
from linear import *
from itertools import combinations
from functools import lru_cache

@lru_cache(None)
def kernel_cut():
    fn=CDLL(str(Path('cuts.dll').resolve())).steer
    fn.argtypes=[c_int,c_int,c_int,POINTER(c_uint64),POINTER(c_uint64),c_uint64,c_int,POINTER(c_uint64)]
    return fn
def packed(L):
    return (c_uint64*(len(L)*3))(*(m for x in L for m in (x&((1<<64)-1),(x>>64)&((1<<64)-1),x>>128)))
def steer(H,W,Z,rng,budget):
    out=(c_uint64*4)()
    steps=kernel_cut()(H,len(W),len(Z),packed(W),packed(Z),rng.getrandbits(63),budget,out)
    if steps<0:
        if steps!=-1:raise RuntimeError(('bad steer',steps,H,len(W),len(Z)))
        return None
    a=out[0]|(out[1]<<63);b=out[2]|(out[3]<<64)
    x,y=mul(a,W),mul(b,W)
    assert solve(span(W),x&y) is None and solve(span(W+Z),x&y) is not None
    return (x,y,steps)
def choose_phi(H,fut,free,domain):
    S=span(free);T=span(H)
    for x in fut:
        if len(T)==len(S)+1 and solve(T,x) is not None:
            if solve(S,x) is None:continue
        else:
            add(S,x,0);add(T,x,0)
        if len(S)==domain-1:break
    for x in H:
        while x and x.bit_length()-1 in S:x^=S[x.bit_length()-1][0]
        if x:
            m=x.bit_length()-1
            phi=1<<m
            for j in sorted(S):
                if j>m and (S[j][0]&phi).bit_count()%2:phi^=1<<j
            return phi
    raise ValueError('releasing a live direction')
def extend(S,terms,live,i,domain):
    add(S,live[i],1<<len(terms));terms.append((i,))
    for j in live:
        if i==128 or j==128 or i==j:continue
        if len(S)==domain:break
        add(S,live[i]&live[j],1<<len(terms));terms.append((j,i))
def measure(q,t,H):
    v=q.pop(t);S={};terms=[]
    for i,x in q.items():add(S,x,1<<len(terms));terms.append((i,))
    for j,k in combinations([a for a in q if a!=128],2):
        add(S,q[j]&q[k],1<<len(terms));terms.append((j,k))
        if len(S)==H:break
    fix=solve(S,v)
    assert fix is not None
    return ('M',t,[terms[i] for i in bits(fix)])
def terminal(base,cache,H):
    # Change the high basis by CNOTs until every pivot can be measured
    # with a phase repair in lower live quadratics.
    live=base.copy();q=cache.copy();pending=[i for i in q if i not in base]
    S={}; terms=[];fix=[];events=[]
    for i in live:extend(S,terms,live,i,H)
    shift=8192
    while pending:
        R=S.copy()
        for i in pending:
            w=add(R,q[i],1<<(shift+i))
            if w is not None:break
        else:
            if len(live)>14:print("stalled",len(live),len(S),flush=True)
            return None
        cx=(w>>shift)^(1<<i)
        for j in bits(cx):
            q[i]^=q[j];events.append(('C',j,i))
        live[i]=q[i];pending.remove(i)
        m=w&((1<<shift)-1)
        fix.append(('M',i,[terms[j] for j in bits(m)]))
        extend(S,terms,live,i,H)
    return events+fix[::-1]
def lookup(q):
    S={}
    for i,x in q.items():assert add(S,x,1<<i) is None
    return S
def seed_space(free,H,size,rng):
    W=free.copy();S=span(W);ev=[]
    quad=[]
    for x,y in combinations(free[1:],2):
        if add(S,x&y,0) is None:
            ev.append((x,y));W.append(x&y);quad.append(x&y)
    while len(W)<size:
        x=mul(rng.getrandbits(len(W))&~1,W);y=mul(rng.getrandbits(len(W))&~1,W)
        if add(S,x&y,0) is None:ev.append((x,y));W.append(x&y)
    return W,ev,quad
def prefix(free,H,targets,rng):
    # Fit the first output planes together, allowing an invertible mixture
    # of their bank vectors. High degree, seed size and lookahead trade off.
    if H<=128:size,want=46,40
    elif H<=155:size,want=51,40
    else:size,want=60,32
    W,ev,quad=seed_space(free,H,size,rng)
    desired=targets[:want]
    attempts=0
    S=span(W+desired)
    while len(W)<len(S):
        hit=steer(H,W,desired,rng,1400000)
        if hit is None:raise ValueError(('prefix steering failed',len(W)))
        x,y,c=hit;attempts+=c
        ev.append((x,y));W.append(x&y)
    assert all(solve(span(W),x) is not None for x in desired)
    return ev,quad,want,attempts

def build(H,ns,b,low,terms,seed):
    """Generate an ordered instruction stream. Use spare low wires before
    the first output and a clean product slot for a cache exchange."""
    rng=Random(seed)
    base={128:(1<<H)-1,**{j+low:sum(((i>>j)&1)<<i for i in range(H)) for j in range(ns-low)}}
    free=list(base.values());q=base.copy();events=[]
    first=ns+6*b
    lo_n=(1<<low)-low-1
    cap=128-first-lo_n-1+len(free)
    def create(x,y):
        S=lookup(q);a,b=solve(S,x),solve(S,y)
        if a is None or b is None:raise ValueError(('unavailable control',len(events)))
        assert solve(S,x&y) is None
        t=next(i for i in range(first,128) if i not in q and (not begun or i not in lo))
        events.append(('A',t,a,b,x&y));q[t]=x&y
    def release(ns):
        phi=choose_phi(list(q.values()),ns,free,H)
        hits=[j for j,x in q.items() if (x&phi).bit_count()&1]
        assert hits and min(hits)>=first
        t=hits[0]
        for j in hits[1:]:
            q[j]^=q[t];events.append(('C',t,j))
        events.append(measure(q,t,H))
    targets=[x for _,_,u,v,_ in terms for x in (u,v)]
    begun=False
    if H<=cap:
        ev=[]
        for k in range(1,H):
            if k.bit_count()<2:continue
            u=k&-k; v=k^u
            ev.append(tuple(sum((j&m==m)<<j for j in range(H))for m in (u,v)))
        for x,y in ev:create(x,y)
        want=len(targets);attempts=0;anchors=[]
    else:
        ev,quad,want,attempts=prefix(free,H,targets,rng)
        anchors=[]
        for idx,(x,y) in enumerate(ev):
            if len(q)==cap+lo_n+1:
                future=ev[idx:]
                release([v for p in future for v in p]+[u&v for u,v in future]+targets)
            create(x,y)
        while len(q)>cap:release(targets)
        assert all(solve(span(q.values()),x) is not None for x in targets[:want])
        # Preserve a quadratic bootstrap for the terminal erasure tower.
        S=span(free)
        for _ in range(16):
            u=mul(rng.getrandbits(len(quad)),quad)
            if add(S,u,0) is None:anchors.append(u)
            if len(anchors)==18:break
    if H==155:
        from reorder import concentrate
        terms=terms[:want//2]+concentrate(list(q.values()),terms[want//2:],seed)
        targets=[x for _,_,u,v,_ in terms for x in (u,v)]
    lo=[i for i in range(first,128) if i not in q][:lo_n]
    assert len(lo)==lo_n
    begun=True
    events.append(('L',lo))
    initial=sum(v[0]=='A' for v in events)
    start=time.monotonic()
    def require(x,future):
        nonlocal attempts
        if solve(lookup(q),x) is not None:return
        hit=steer(H,list(q.values()),[x],rng,950000)
        if hit is None:raise ValueError(('missed exact cut',len(events)))
        a,b,steps=hit;attempts+=steps
        create(a,b)
        if len(q)>cap:release(future)
        assert solve(lookup(q),x) is not None
    for j,(y,z,u,v,fan) in enumerate(terms):
        future=targets[2*j:]
        # Protect the prefix until it is consumed; other needs outrank
        # the bootstrap until they are near the end of the stream.
        if j*2>=want:future=future[:2]+anchors[:7]+future[2:]
        require(u,future);require(v,future)
        S=lookup(q);a=solve(S,u);c=solve(S,v)
        assert a is not None and c is not None
        tmp=next(i for i in range(first,128) if i not in q and i not in lo)
        events.append(('P',y,z,a,c,fan,tmp))
    for k,x in enumerate(anchors):
        if terminal(base,q,H) is not None:break
        require(x,anchors[:k+1])
    print('anchors and raw cost',len([x for x in anchors if solve(lookup(q),x) is not None]),sum(v[0]=='A' for v in events),flush=True)
    end=terminal(base,q,H)
    if end is None:raise ValueError(('no terminal tower',len(q),len(anchors)))
    events+=end
    stat=dict(H=H,cap=cap,initial=initial,prefix_values=want,high=sum(v[0]=='A' for v in events),trials=attempts)
    return base,events,stat

if __name__=='__main__':
    from dictionary import plan
    f=np.load(sys.argv[1]+'-measured.npz')
    d=f['angle_words'][:,:6];b=int(f['brot'])
    for low in map(int,sys.argv[2:]):
        p,r,_=plan(d,b,low,717)
        H=(len(d)+(1<<low)-1)>>low
        start=time.monotonic()
        print('plan',H,low,r,len(p),flush=True)
        for seed in range(16):
            try:
                _,_,stats=build(H,(len(d)-1).bit_length(),b,low,p,seed+6411)
                print('ok',seed,stats,time.monotonic()-start,flush=True)
                break
            except ValueError as ex:print('retry',seed,ex,time.monotonic()-start,flush=True)





