# SPDX-License-Identifier: Apache-2.0
"""Reschedule a directed high-register basis using exact GF(2) chronology."""
from generate38 import *

def footprint(path):
    terms,ev,meta=json.loads(Path(path).read_text());g=meta['goal'];k=meta['k']
    y=[x for _,_,u,v,f in terms for x in (u,v)]
    q=qbase.copy();events=['s 46 = 0 * 1','s 47 = 0 * 2','s 48 = 1 * 2','s 49 = 46 * 2']
    for i,(a,b) in enumerate(ev):
        if len(q)==86:
            other=[x for p in ev[i:] for x in p]
            future=[u&v for u,v in ev[i:]]
            phi=choose_phi(list(q.values()),other+future+y,[])
            hits=[j for j,x in q.items() if (x&phi).bit_count()%2]
            assert min(hits)>=50
            t=hits[0]
            if len(hits)>1:
                for j in hits[1:]:q[j]^=q[t]
                events.append('c '+str(t)+' > '+' '.join(map(str,hits[1:])))
            events.append(measure(q,t))
        t=next(j for j in range(50,127) if j not in q)
        events.append(fmt(linear_lookup(q,a),linear_lookup(q,b),t));q[t]=a&b
    assert all(linear_lookup(q,x) is not None for x in y[:g*2])
    pp=Path(str(path)+'.prefix');pp.write_text('\n'.join(events)+'\n')
    assert read_prefix(pp)[0]==q
    return pp,terms,q,meta,len(ev)

def chronology(q,H,buf,p,tests,seed,limit):
    fn=CDLL(str(Path('exacttail.so').resolve())).chronology
    out=(c_uint64*(3*245))();hist=(c_int*81)()
    t=fn(array(list(q.values())),len(q),array(H),len(H),array(buf),len(buf),p,tests,seed,limit,out,hist)
    info=dict(step=t,count=tests,hist={j:y for j,y in enumerate(hist) if y},seed=seed,limit=limit)
    if not t:return None,info
    v=[vector(out,i) for i in range(p+hist[80])]
    return (v[:p],v[p:]),info

def schedule(path,root,rounds=2,tests=1400,seed=873,ps=(5,6,4)):
    root=Path(root);root.mkdir(exist_ok=True)
    pp,terms,q,meta,initial=footprint(path);g=meta['goal'];k=meta['k']
    rng=Random(seed+73*k)
    raw=np.load('inherited/guarded.npz')['angle_words']
    free=terms[:g];rest=terms[g:]
    Q=inter([*FREE,*quad],list(q.values()))
    Ta=span(FREE);buf=[]
    for x in Q:
        if add(Ta,x,0)==None:buf.append(x)
    print('start',k,initial,len(q),len(free),len(rest),len(buf),flush=True)
    best=999
    for it in range(rounds):
        rng.shuffle(rest)
        order,features=right_kernel(list(q.values()),rest,rng.getrandbits(30),70000,32+it%3)
        H=[h for _,_,x,y,_ in order for h in (x,y)]
        for p in ps:
            lower=max(features['quotient'],2*len(rest)+p+9-len(q)-6)
            upper=min(best-initial-1,max(features['quotient'],2*len(rest)+p+9-len(q)+2))
            if lower>upper:continue
            hit,info=chronology(q,H,buf,p,tests,rng.getrandbits(29),upper)
            print(k,it,'protect',p,'lim',upper,info,flush=True)
            if hit is None:continue
            choices,traj=hit
            emitter_rng=Random(3119*k+172)
            dest=root/f'angle_k_{k}.plan'
            cost,rep=compile38(k,free+order,raw,root/f'temp{k}.plan',emitter_rng,len(free),0,p,77,pp,choices,iter(traj))
            assert cost and rep['high']==initial+len(traj)
            rep.update(order=features,metadata=meta,trial=it,anchor=info,seed=seed,ps=list(ps),tests=tests)
            if rep['high']<best:
                best=rep['high']
                if not dest.exists() or sum(l.startswith('s ') for l in dest.read_text().splitlines())>cost:
                    dest.write_bytes((root/f'temp{k}.plan').read_bytes())
                    (root/f'report{k}.json').write_text(json.dumps(rep,indent=2)+'\n')
                    (root/f'winner{k}.json').write_text(json.dumps(dict(prefix=Path(path).name,terms=free+order,choices=choices,trajectory=traj,protect=p,stats=rep))+'\n')
                    print('saved',k,cost,rep['high'],flush=True)
        if best<=initial+features['quotient']:break

if __name__=='__main__':
    for s in sys.argv[2:]:schedule(s,sys.argv[1])
