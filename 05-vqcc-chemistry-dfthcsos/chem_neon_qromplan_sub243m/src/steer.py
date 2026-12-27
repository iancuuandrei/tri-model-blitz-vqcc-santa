# SPDX-License-Identifier: Apache-2.0
"""Optimize the first cache against the dual of the 3|8 high-control matroid.
A terminal basis is constructed by quadratic closure and installed with CX."""
from window import *
from ctypes import c_int, c_uint64, POINTER, CDLL
if os.name=='nt' and Path('C:/Strawberry/c/bin').exists(): os.add_dll_directory('C:/Strawberry/c/bin')
lib=CDLL(str(Path('cuts.dll' if os.name=='nt' else 'cuts.so').resolve()))
lib.cut.argtypes=[c_int,c_int,POINTER(c_uint64),c_uint64,c_int,POINTER(c_uint64)]
lib.order38.argtypes=[c_int,POINTER(c_uint64),c_int,c_int,c_int,POINTER(c_int),POINTER(c_int)]
def layout(terms,goal,N,seed):
    a=[t for t in terms if t[-1]]
    H=[x for _,_,u,v,_ in a for x in (u,v)]
    ker=kernel(FREE+H)
    assert len(ker)<=64
    dual=(c_uint64*len(H))(*(sum(((v>>(j+9))&1)<<i for i,v in enumerate(ker)) for j in range(len(H))))
    n=len(a)
    out=(c_int*n)();hist=(c_int*65)()
    r=lib.order38(n,dual,goal,N,seed,out,hist)
    return [a[i] for i in out],dict(dual=len(ker),pivot_rank=r,deficiency=goal*2-r,goal=goal,trials=N,seed=seed,hist={j:y for j,y in enumerate(hist) if y})

def steer_once(W,Z,rng,budget):
    # Quotient coordinates via elimination of the original 153 unit vectors.
    d=len(W);S={}
    for x in W:add(S,x,0)
    inv=[]
    for x in Z:
        if add(S,x,1<<len(inv)) is None:inv.append(x)
    u=153-len(S)
    rest=[]
    for i in range(153):
        if add(S,1<<i,1<<(len(inv)+len(rest))) is None:rest.append(i)
    b=(c_uint64*(3*d*d))()
    for i,x in enumerate(W):
        for j in range(1,i):
            h=solve(S,x&W[j]);p=(h>>len(inv))|((h&((1<<len(inv))-1))<<u)
            if p==0:continue
            for k in (3*(i*d+j),3*(j*d+i)):
                b[k]=p&((1<<64)-1);b[k+1]=(p>>64)&((1<<64)-1);b[k+2]=p>>128
    out=(c_uint64*4)()
    steps=lib.cut(d,u,b,rng.getrandbits(63),budget,out)
    if steps<0:return None
    a=out[0]|(out[1]<<63);b=out[2]|(out[3]<<64)
    v=mul(a,W)&mul(b,W)
    assert v and 0<solve(S,v)<(1<<len(inv))
    return a,b,steps

def install(q,events,anchors):
    # Construct linearly independent encoded pivots. A new measurement sign
    # must be in the quadratic span of the previously selected live values.
    live=qbase.copy();pending=[i for i in q if i not in live]
    S={}; terms=[];fix=[]
    def extend(i):
        term=str(i) if i!=128 else '~'
        add(S,live[i],1<<len(terms));terms.append(term)
        for j in live:
            if i==128 or j==128 or i==j:continue
            if len(S)==153:break
            add(S,live[i]&live[j],1<<len(terms));terms.append(f'{j}.{i}')
    for i in live:extend(i)
    shift=5000
    while pending:
        R=S.copy()
        for i in pending:
            w=add(R,q[i],1<<(shift+i))
            if w is not None:break
        else:return None
        cx=(w>>shift)^(1<<i)
        if cx:
            for j in bits(cx):q[i]^=q[j]
            events.append(['l '+str(i)+' = '+' '.join(str(j) for j in bits(cx)),None,None])
        live[i]=q[i];pending.remove(i)
        m=w&((1<<shift)-1)
        fix.append([f'm {i} = '+' '.join(terms[j] for j in bits(m)),None,None])
        extend(i)
    events+=fix[::-1]
    return len(fix)

def compile38(k,terms,words,path,rng,goal,budget=1<<18,protect=5,cap=77,prefix=None,chosen=None,trajectory=None):
    want=wordcols(words[:,k*5:k*5+5]^(words[:,k*5-5:k*5] if k else 0))
    def high_lift(x):return sum(255<<(j*8) for j in bits(x))&ALL
    def low_lift(x):return x*sum(1<<(j*8) for j in range(NB))&ALL
    # Use exactly the 30 independent delta columns. The two cheap columns
    # for k=0 are the address products 9 and 10, fitted as atoms below.
    q=qbase.copy(); events=[];stat=dict(k=k,cuts=0,junk=0,steps=0,planes=len(terms))
    def create(a,b):
        W=list(q.values()); ids=list(q)
        x=mul(a,W)&mul(b,W)
        t=next(i for i in range(50,127) if i not in q)
        assert linear_lookup(q,x) is None
        events.append([fmt(sum(1<<ids[i] for i in bits(a)),sum(1<<ids[i] for i in bits(b)),t),t,x]);q[t]=x
    def release(ns):
        phi=choose_phi(list(q.values()),ns,[]) if trajectory is None else next(trajectory)
        hits=[j for j,x in q.items() if (x&phi).bit_count()&1]
        assert hits and min(hits)>=50
        t=hits[0]
        if len(hits)>1:
            for j in hits[1:]:q[j]^=q[t]
            events.append(['c '+str(t)+' > '+' '.join(map(str,hits[1:])),None,None])
        events.append([measure(q,t),None,None])
    # A full set of free bank quadratics and a few independent extensions.
    for i,j in combinations(range(1,9),2):
        if linear_lookup(q,FREE[i]&FREE[j]) is None:create(1<<i,1<<j)
    Q=list(q.values())[9:];allneeds=[h for y,z,a,b,s in terms for h in (a,b)]
    Z=allneeds[:goal*2]
    # Choose the protected quadratic subspace inside the span of the tail.
    Q0=inter(Q,FREE+allneeds[goal*2+14:]);U=span(FREE);anchors=[]
    for choices in (Q0,Q):
        for j in range(32):
            if len(anchors)>=protect:break
            v=mul(rng.getrandbits(len(choices)),choices)
            if add(U,v,0) is None:anchors.append(v)
    if prefix:
        q,events=read_prefix(prefix);events=events[4:]
        anchors=chosen
    while True:
        S=span(q.values())
        if all(solve(S,x)!=None for x in Z):break
        if len(q)==cap+9:release(anchors+Z+allneeds[goal*2:])
        W=list(q.values())
        p=steer_once(W,Z,rng,budget)
        if p:
            a,b,n=p;stat['steps']+=n;stat['cuts']+=1
        else:
            stat['steps']+=budget;stat['junk']+=1
            if stat['junk']>24:raise ValueError('steering exhausted')
            while True:
                a,b=(rng.getrandbits(len(q))&~1 for j in range(2))
                if solve(span(W+Z),mul(a,W)&mul(b,W)) is None:break
        create(a,b)
    stat.update(initial=sum(t!=None for _,t,v in events),protected=protect)
    # Earlier high atoms remain available at creation even when measured
    # partway through the program. Solve high/low residuals after scheduling.
    ps=[]
    if k==0:
        for i in [0,1]:
            z=FREE[1]
            ps.append((len(events),fmt(1<<i,1<<3,11),high_lift(z)&low_lift(low[i])))
    for ix,(y,z,h,g,f) in enumerate(terms):
        ns=anchors+allneeds[2*ix:]
        for x in (h,g):
            if linear_lookup(q,x)!=None:continue
            if len(q)==cap+9:release(ns)
            elif trajectory is not None:assert next(trajectory)==0
            a,b,prod=new_and(q,x,rng)
            t=next(i for i in range(50,127) if i not in q)
            events.append([fmt(a,b,t),t,prod]);q[t]=prod
            stat['last']=ix
        a=linear_lookup(q,h)^solve(Lspan,y)
        b=linear_lookup(q,g)^solve(Lspan,z)
        val=(high_lift(h)^low_lift(y))&(high_lift(g)^low_lift(z))
        ps.append((len(events),fmt(a,b,11),val))
    stat['high']=sum(t!=None for _,t,v in events)
    stat['tower']=len(chain(list(q.values())))
    if prefix:
        W=span(q.values())
        stat['absent']=[i for i,x in enumerate(reversed(allneeds)) if solve(W,x)==None][:5]
        stat['retained']=[hex(x) for x in q.values()] if os.getenv('DEBUG_TOWER') else []
    if stat['tower']!=len(q)-9:return None,stat
    assert install(q,events,anchors)==stat['tower']
    S={}
    for i,v in qbase.items():add(S,high_lift(v),1<<i)
    for i,v in low.items():add(S,low_lift(v),1<<i)
    for j,(_,t,v) in enumerate(events):
        if t!=None:add(S,high_lift(v),1<<(129+j))
    base=129+len(events)
    for j,(_,_,v) in enumerate(ps):add(S,v,1<<(base+j))
    linear=[];to={}
    for j,w in enumerate(want):
        a=solve(S,w)
        assert a is not None,(k,j)
        for i in bits(a>>129):to.setdefault(i,[]).append(j+11)
        m=a&((1<<128)-1)
        if m or (a>>128)&1:linear.append(f'l {j+11}'+(' ~' if a>>128&1 else '')+' = '+' '.join(map(str,bits(m))))
    products={}
    for j,(at,line,v) in enumerate(ps):
        fan=to.get(len(events)+j,[])
        if fan:
            text=f's {fan[0]} ='+line.split('=',1)[1]+(' > '+' '.join(map(str,fan[1:])) if len(fan)>1 else '')
            products.setdefault(at,[]).append(text)
    lines=['plan 1','sel 11','words 5 7','scratch 81','s 46 = 0 * 1','s 47 = 0 * 2','s 48 = 1 * 2','s 49 = 46 * 2']
    for j,(s,t,v) in enumerate(events):
        lines.extend(products.get(j,[]))
        lines.append(s)
        if j in to:lines.append('c '+str(t)+' > '+' '.join(map(str,to[j])))
    lines+=linear+[f'e {i}' for i in range(49,45,-1)]
    stat['ccx']=sum(s.startswith('s ') for s in lines)
    stat['basis_cx']=sum(len(s.split())-3 for s in lines if s.startswith('l ') and int(s.split()[1])>=50)
    if path:path.write_text('\n'.join(lines)+'\n')
    return stat['ccx'],stat

def search(k,folder,num=1,goal=24,pow2=18,offset=0):
    root=Path(folder);root.mkdir(exist_ok=True)
    stats=[];best=1000
    raw=np.load('guarded.npz')['angle_words']
    candidates=[]
    seedterms=extract(f'seed/initial38_27/angle_k_{k}.plan')[0]
    # Peel the two elementary low x high terms in k=0.
    candidates.append([t for t in seedterms if t[2] not in FREE+[0] or t[3] not in FREE+[0]])
    if Path(f'planes/{k}.jsonl').exists():
        for l in Path(f'planes/{k}.jsonl').read_text().splitlines():
            if l:candidates.append([t for t in json.loads(l)[-1] if t[-1]])
    candidates.sort(key=len)
    for it in range(offset,offset+num):
        seed=9929*k+it+313
        terms=candidates[it%len(candidates)]
        tmpl,info=layout(terms,goal,200000,seed)
        print('order',k,it,info,flush=True)
        for p in map(int,os.getenv('TOWER','6,7,9').split(',')):
            ts=time.time()
            cost,rep=compile38(k,tmpl,raw,root/'temp.plan',Random(seed),goal,1<<pow2,p)
            rep.update(order=info,trial=it,pow2=pow2)
            print('price',k,rep,round(time.time()-ts,2),flush=True)
            stats.append(rep)
            if cost:
                if cost<best:
                    best=cost; (root/f'angle_k_{k}.plan').write_bytes((root/'temp.plan').read_bytes())
                break
        (root/f'report{k}.json').write_text(json.dumps(stats,indent=2)+'\n')

if __name__=='__main__':
    search(int(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
