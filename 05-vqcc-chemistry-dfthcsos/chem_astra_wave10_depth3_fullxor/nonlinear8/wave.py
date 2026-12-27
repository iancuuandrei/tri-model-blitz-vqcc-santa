# SPDX-License-Identifier: Apache-2.0
"""Dynamic three-way selector network, with exact elimination at every cut."""
from bank import *
from compile import Writer,hashfile,archive
from dictionary import plan
from rank import deltas
from functools import reduce
from itertools import combinations
import shutil
def pattern():
    return sum((((i & (i>>1))^((i>>2)&(i>>3)))&1)<<i for i in range(155))
def layer(H,ns,b,low,terms,seed,size=32,want=64,protect=5,trace=False,twist=0):
    def rebase():
        m=solve(lookup(q),shear)
        assert m is not None
        for ctrl in bits(m):

            for lowwire in bits(twist):events.append(('X',lowwire) if ctrl==128 else ('C',ctrl,lowwire))
    shear=pattern() if twist else 0
    rng=Random(seed)
    base={128:(1<<H)-1,**{j+low:sum(((i>>j)&1)<<i for i in range(H)) for j in range(ns-low)}}
    free=list(base.values());q=base.copy();events=[]
    first=ns+6*b;lo_n=(1<<low)-low-1
    cap=128-first-lo_n-1+len(free)
    def create(x,y):
        S=lookup(q);a,c=solve(S,x),solve(S,y)
        assert a is not None and c is not None and solve(S,x&y) is None
        t=next(i for i in range(first,128) if i not in q and (not begun or i not in lo))
        events.append(('A',t,a,c,x&y));q[t]=x&y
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
    start=time.monotonic();attempts=0
    pre=targets[:want];probes=[]
    if size<10:
        from algebra import initial
        init,ev,attempts=initial(free,H,pre,size,rng,6 if twist else (5 if size>6 else 6),shear)
        cache=len(init)
        for a,c in init:create(a,c)
        if twist:rebase()
        for a,c in ev:create(a,c)
        probes+=[1]*len(ev)
        size=cache+9
    else:
        for start in [0,4]:
            # Indicator algebra on only the labels present, in ANF order.
            for j in range(1,16):
                if j.bit_count()<2:continue
                u=j&-j;v=j^u
                x,y=[sum(((i>>start)&m==m)<<i for i in range(H)) for m in (u,v)]
                if solve(lookup(q),x&y) is None:create(x,y)
        cache=len(q)-len(free)
        while len(q)<size:
            x,y=(mul(rng.getrandbits(len(q))&~1,list(q.values()))for _ in range(2))
            if solve(lookup(q),x&y) is None:create(x,y)
    while True:
        S=lookup(q)
        if all(solve(S,x)is not None for x in pre):break
        if len(q)==cap+lo_n+1:release(targets)
        ans=steer(H,list(q.values()),pre,rng,280000)
        if not ans:raise ValueError(('prefix steering failed',len(q),attempts))
        x,y,c=ans;create(x,y);attempts+=c;probes.append(c)
    while len(q)>cap:release(targets)
    if trace:print('prefix',size,want,cache,attempts,round(time.monotonic()-start,3),flush=True)
    assert all(solve(lookup(q),x) is not None for x in pre)
    lo=[i for i in range(first,128) if i not in q][:lo_n]
    begun=True;events.append(('L',lo))
    initial=sum(v[0]=='A' for v in events)
    quad=[x&y for x,y in combinations(free[1:],2)]
    anchors=[];S=span(free)
    if twist:
        assert add(S,shear,0) is None
        anchors.append(shear)
    while len(anchors)<protect:
        x=mul(rng.getrandbits(len(quad)),quad)
        if add(S,x,0) is None:anchors.append(x)
    def require(x,future):
        nonlocal attempts
        if solve(lookup(q),x) is not None:return
        hit=steer(H,list(q.values()),[x],rng,950000)
        if hit is None:raise ValueError(('missed exact cut',len(events),len(q),len(future)))
        a,c,steps=hit;attempts+=steps
        create(a,c)
        if len(q)>cap:release(future)
        assert solve(lookup(q),x) is not None
    misses=[]
    for j,(y,z,u,v,fan) in enumerate(terms):
        future=targets[2*j:]
        # Tail anchors are demands only when in the look-ahead window.
        e=len(events)
        if 2*j>=want:future+=anchors
        require(u,future);require(v,future)
        misses.append(sum(t[0]=='A'for t in events[e:]))
        S=lookup(q);a=solve(S,u);c=solve(S,v)
        assert a is not None and c is not None
        tmp=next(i for i in range(first,128) if i not in q and i not in lo)
        events.append(('P',y,z,a,c,fan,tmp))
    if trace:print('miss',sum(misses),''.join(map(str,misses)),attempts,time.monotonic()-start,flush=True)
    # Keep the entire front and optimize only the last six generators.
    # An erasure tower may fail even when the data equations have full rank.
    saved=q.copy();mark=len(events);best=None
    for attempt in range(24):
        if attempt:
            q=saved.copy();del events[mark:]
            anchors=[shear] if twist else []
            S=span(free+anchors)
            while len(anchors)<9:
                x=mul(rng.getrandbits(len(quad)),quad)
                if add(S,x,0) is None:anchors.append(x)
        try:
            for k,x in enumerate(anchors):
                if k>=5 and terminal(base,q,H) is not None:break
                require(x,anchors[:k+1]+targets[::-1])
        except ValueError:continue
        end=terminal(base,q,H)
        if end is None:continue
        cost=sum(v[0]=='A' for v in events[mark:])
        if best is None or cost<best[0]:best=(cost,q.copy(),events[mark:],end,attempt)
        if cost<=6:break
    if not best:raise ValueError('no terminal tower')
    cost,q,suffix,end,chosen=best;events[mark:]=suffix
    if twist:
        events.append(('D',))
        rebase()
    events+=end
    stat=dict(H=H,cap=cap,terminal_attempt=chosen,terminal_cost=cost,initial=initial,prefix_values=want,high=sum(v[0]=='A' for v in events),trials=attempts,
              mixed_prefix=len(probes),base_cost=cache,extra_seed=size-len(free)-cache,pool_misses=sum(misses),peak_probe=max(probes))
    return base,events,stat

def solve_one(d,k,seed,size=32,want=64,protect=5,trace=False,twist=0):
    if twist:
        address=np.arange(len(d))
        index=address^(twist*(((address>>3)&(address>>4)&1)^((address>>5)&(address>>6)&1)))
        assert np.array_equal(index[index],address)
        d=d[index]
    terms,r,vals=plan(d,8,3,717+k*139)
    base,events,stats=layer(155,11,8,3,terms,seed,size,want,protect,trace,twist)
    w=Writer(11,8,3,155)
    buf=w.emit(base,events,vals,terms)
    assert w.ccx==len(terms)+stats['high']+4
    row=dict(k=k,selector='5+3+3' if size<10 else '4+4+3',ccx=w.ccx,rank=r,hmr=w.meas,ops=len(w.lines),
             qubits=int.from_bytes(buf[20:24],'little'),pairs=len(terms),seed=seed,twist=twist,
             sha256=hashfile_bytes(buf),**stats)
    return row,buf
def hashfile_bytes(b):
    import hashlib
    return hashlib.sha256(b).hexdigest()
if __name__=='__main__':
    d=deltas(np.load('input.npz')['angle_words'])
    for k in map(int,sys.argv[1:]):
        t0=time.monotonic()
        try:
            row,buf=solve_one(d[k],k,6411+601*k,7,64,9,True)
            print(row,'seconds',time.monotonic()-t0,flush=True)
        except ValueError as ex:print('failed',k,ex,flush=True)



