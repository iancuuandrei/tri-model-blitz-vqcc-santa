# SPDX-License-Identifier: Apache-2.0
"""Search the 3|8 tail against the already built first window. Choose a prefix
of later controls with low rank modulo that window. Choose terminal anchors
inside its actual quadratic subspace, without protecting fixed qubit indices."""
from steer import *

def right_kernel(W,terms,seed,trials,n):
    # Optimize the rank mod W by sampling subsets of 32 pairs in the
    # codimension-67 quotient. All powers are ordinary GF(2) vectors.
    H=[h for _,_,x,y,_ in terms for h in (x,y)]
    S=span(W);r=0;rows=[]
    for h in H:
        v=solve(S,h)
        if v is None:
            v=1<<(len(W)+r);add(S,h,v);r+=1
        rows.append(v>>len(W))
    # Work in the quotient of 8 fixed columns to fit native u64.
    B=span(rows[:8]);buf=[]
    for x in rows[8:]:
        v=solve(B,x)
        if v is None:
            v=1<<len(B);add(B,x,v)
        buf.append(v>>8)
    assert max(buf).bit_length()<=64
    dual=(c_uint64*len(buf))(*buf)
    out=(c_int*(len(buf)//2))();hist=(c_int*65)()
    price=lib.order38(len(buf)//2,dual,n-4,trials,seed,out,hist)
    return terms[:4]+[terms[i+4] for i in out],dict(quotient=r,prefix_pairs=n,rank=price+8,trials=trials,seed=seed,hist={j:y for j,y in enumerate(hist) if y})

def best_anchor(Q,H,p,seed,trials):
    def array(a):return (c_uint64*(len(a)*3))(*(m for x in a for m in (x&((1<<64)-1),(x>>64)&((1<<64)-1),x>>128)))
    fn=CDLL(str(Path('tower.dll' if os.name=='nt' else 'tower.so').resolve())).bases
    buf=(c_uint64*(3*p))();h=(c_int*90)()
    step=fn(array(FREE+Q),len(Q),array(H),len(H),p,trials,seed,buf,h)
    B=[sum(int(buf[3*i+j])<<(64*j) for j in range(3)) for i in range(p)]
    return B,dict(step=step,count=trials,hist={j:y for j,y in enumerate(h) if y})

def trial(k,path,root,idx,count=20000,p=5,n=33,tests=0):
    src=Path(path)/f'angle_k_{k}.plan'
    q,E=read_prefix(src)
    w=np.load('guarded.npz')['angle_words']
    terms,_,_=extract(src)
    if k==0:terms=terms[2:]
    S=span(q.values())
    free=[];rest=[]
    for t in terms:
        (free if all(solve(S,x)!=None for x in t[2:4]) else rest).append(t)
    rng=Random(17017+idx+k*97)
    rng.shuffle(rest)
    order,features=right_kernel(list(q.values()),rest,rng.getrandbits(30),count,n)
    Q=inter([*FREE,*quad],list(q.values()))
    Ta=span(FREE);buf=[]
    for x in Q:
        if add(Ta,x,0)==None:buf.append(x)
    choices=[]
    B=span(FREE);H=[h for _,_,x,y,_ in order for h in (x,y)]
    for pool in (inter(buf,FREE+H[12:]),buf):
        for _ in range(25):
            if len(choices)==p:break
            v=mul(rng.getrandbits(len(pool)),pool)
            if add(B,v,1) is None:choices.append(v)
    traj=None
    if tests<0:
        def array(a):return (c_uint64*(len(a)*3))(*(m for x in a for m in (x&((1<<64)-1),(x>>64)&((1<<64)-1),x>>128)))
        fn=CDLL(str(Path('exacttail.dll' if os.name=='nt' else 'exacttail.so').resolve())).chronology
        out=(c_uint64*(3*210))();hist=(c_int*81)()
        limit=max(features['quotient'],2*len(rest)+p+9-len(q)+1)
        t=fn(array(list(q.values())),len(q),array(H),len(H),array(buf),len(buf),p,-tests,k*125+idx,limit,out,hist)
        info=dict(step=t,count=-tests,hist={j:y for j,y in enumerate(hist) if y})
        print('chronology',k,p,info,flush=True)
        features['anchor']=info
        if not t:return dict(k=k,trial=idx,order=features)
        v=[sum(int(out[3*i+j])<<(64*j) for j in range(3)) for i in range(p+hist[80])]
        choices=v[:p];traj=iter(v[p:])
    elif tests:
        tail=H[-(72 if p==4 else 77-p):]
        choices,info=best_anchor(buf,tail,p,k*999+idx,tests)
        print('anchor',k,p,info,flush=True)
        features['anchor']=info
    dest=root/f'angle_k_{k}.plan'
    cost,stat=compile38(k,free+order,w,root/f'temp{k}.plan',rng,len(free),0,p,77,src,choices,traj)
    if traj is not None:assert cost and next(traj,None)==None
    stat.update(order=features,trial=idx,origin=path,anchors=[hex(x) for x in choices])
    if cost and (not dest.exists() or cost<sum(l.startswith('s ') for l in dest.read_text().splitlines())):
        dest.write_bytes((root/f'temp{k}.plan').read_bytes())
    print(k,idx,path,len(free),p,stat['tower'],stat['high'],cost,features['rank'],flush=True)
    return stat
def run(dest,rounds,keys):
    root=Path(dest);root.mkdir(exist_ok=True)
    for it in range(rounds):
        for k in keys:
            rep=trial(k,'run27' if it%3!=2 else 'seed/initial38_27',root,it,50000,(5,4,5,4,5,4)[it%6],32+it%2)
            with (root/f'search{k}.jsonl').open('a') as f:print(json.dumps(rep),file=f)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),list(map(int,sys.argv[3:])))
