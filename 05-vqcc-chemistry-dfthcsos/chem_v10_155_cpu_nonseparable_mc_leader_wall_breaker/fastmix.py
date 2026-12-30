# SPDX-License-Identifier: Apache-2.0
# Adapted from the Apache #148 legacy134 council96 cache schedule for H=176.
from mixed import *
def fixed():
    k=1;A=1408;truth=128;H=176
    d=transformed(k,A,truth)
    X=d.reshape(-1,8,30)
    mix=(X[:,1:]^X[:,:1]^X[0,1:]^X[0,:1])
    bas=base(k,A,3);free=list(bas.values())
    fn=Path('short_planes.json')
    if fn.exists():p,dt=json.loads(fn.read_text())
    else:
        p,s=lib.f.solve84(mix,[20,18,16],155,8,2)
        dt=s['codim'];save(fn,[p,dt])
    n=16
    print(len(p),dt,'n',n,flush=True)
    # Replay the winning Gray-code steps. The solver recomputes all products.
    replay={'seed':158,'locks':dict(zip(map(str,range(60,92)),[33759358,17669242,28138106,1120798,20454964,4574916,1625803,69652,141592,656205,33627,30870,858,36583,6236,3323,174,212,634,335,310,1,44,14,7,9,1,4,1,5,6,1]))}
    for seed in [replay['seed']]:
        pp=lib.order_pairs(p,len(bas),free,n,seed)
        try:
            q,ev,anc,locks=prefix176(pp,bas,n,seed,replay)
            # Screen terminal sets for quadratic HMR cleanup before streaming.
            pool=pp[n:];rng=random.Random(155)
            for attempt in range(12000):
                rng.shuffle(pool)
                tail=pool[-38:]
                tmp=dict(bas)
                tmp.update({50+i:v for i,v in enumerate([v for p in tail for v in p[3:]])})
                if rank(tmp.values())<90:continue
                if lead._terminal_185(bas,tmp,176) is not None:break
            else:raise ValueError('no clean terminal')
            print('tail selected',attempt,flush=True)
            events=stream176(q,ev,[],pp[:n]+pool,bas)
            break
        except ValueError as e:print(e,flush=True)
    else:raise ArithmeticError('No valid prefix')
    st=dict(terminal_subset_attempt=attempt,high=sum(t[0]=='new' for t in events),dt=dt,locks=locks,truth=truth,seed=seed)
    ops,s=lib.emit38(k,d,bas,events,st)
    before=next(i for i,t in enumerate(ops) if t[0]=='CCX')
    after=[i for i,t in enumerate(ops) if t[0]=='CCX'][3]+1
    first_clear=next(i for i,t in enumerate(ops) if t[0]=='HMR' and t[1]==49)
    shear=[('CX',49,3)]
    gates=ops[:5]+ops[before:after]+shear+ops[5:before]+ops[after:first_clear]+shear+ops[first_clear:]
    check('nonlinear_fast_B1_1408',gates,k,A,s)
def prefix176(p,bas,n,seed,replay=None):
    free=list(bas.values());rng=np.random.default_rng(seed)
    q=bas.copy();ev=[];locks={}
    init=list(bas)[1:]
    while len(ev)<32:
        u,v=[sum(1<<w for w in init if rng.integers(2)) for _ in range(2)]
        val=dot(u,bas)&dot(v,bas)
        if lead._solve(lead._lookup(q),val) is not None:continue
        t=50+len(ev);q[t]=val;ev.append(('new',t,u,v,val))
    anchors=[]
    allv=[v for r in p for v in r[3:]]
    while len(q)<92:
        d=len(q);st=lead._lookup(q)
        early=d<92-2*n
        need=[v for v in (allv if early else allv[:2*n]) if lead._add(st,v) is None]
        if early:need=need[:max(1,176-2*d-3)]
        if not need:raise ValueError('unused')
        budget=250000 if early else (-replay['locks'][str(d)] if replay else 4000000)
        got=lead._steer_call(176,q,need,rng,budget,1,1)
        if not got:raise ValueError(('miss',seed,d))
        if not early:locks[d]=got[3]
        a,b,v=got[:3];t=50+len(ev);q[t]=v;ev.append(('new',t,a,b,v))
    return q,ev,anchors,locks
def stream176(q,ev,anchors,pending,bas):
    rng=np.random.default_rng(358);free=list(bas.values())
    while pending:
        b=lead._lookup(q);more=[]
        for i,(s,a,c,F,G) in enumerate(pending):
            u,v=lead._solve(b,F),lead._solve(b,G)
            if (len(pending)>38 and i>=len(pending)-38) or u is None or v is None:more.append((s,a,c,F,G))
            else:ev.append(('pair',s,a,c,u,v))
        if not more:break
        pending=more
        targets=[v for r in pending for v in r[3:]]
        live=list(q.values())
        keep=lead._intersect_spans(live,free+targets,176)

        if rank(keep+free+anchors)==len(q):raise ValueError(('stall',len(pending),rank(free+targets),len(keep),rank(live+targets)))
        phi=lead._choose_phi_184(live,anchors+keep,free,176)
        hit=[w for w,v in q.items() if (v&phi).bit_count()%2]
        w=hit[0];assert w>=50
        for z in hit[1:]:
            q[z]^=q[w];ev.append(('C',w,z))
        ev.append(lead._measure_185(q,w,176))
        b=lead._lookup(q)
        need=next(v for v in targets if lead._solve(b,v) is None)
        a,c,v,_=lead._steer_call(176,q,[need],rng,300000,1,1)
        q[w]=v;ev.append(('new',w,a,c,v))
    print('end',len(ev),len(pending),rank(list(q.values())+[v for r in pending for v in r[3:]]),flush=True)
    term=lead._terminal_185(bas,q,176)
    if term is None:raise ValueError('terminal')
    return ev+term
if __name__=='__main__':fixed()
