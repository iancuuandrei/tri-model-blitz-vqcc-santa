# SPDX-License-Identifier: Apache-2.0
# Reduced to the procedures reached by the table-only compiler.
from linear import *
from itertools import combinations
GENERIC=[0,1,5,7,11]
# The shear vanishes on the final bank h=152. Both ends must be
# synthesized from their own independently changing live basis.
SHEAR=(FREE[1]&FREE[2])^(FREE[3]&FREE[4])
def invert_order(w):
    a=np.arange(len(w))
    g=a>>3
    x=a ^ (3*(((g&(g>>1))^((g>>2)&(g>>3)))&1))
    assert np.array_equal(x[x],a)
    return w[x]
def toggle_lines(m):
    assert m is not None
    return ['l '+str(j)+(' ~' if m>>128 else '')+' = '+' '.join(str(i)for i in bits(m)if i!=128) for j in (0,1)]

qbase={128:ALLH,**dict(enumerate(FREE[1:],3))}
low={0:170,1:204,2:240,46:136,47:160,48:192,49:128}
Lspan={}
for j,x in low.items():add(Lspan,x,1<<j)
quad=[x&y for x,y in combinations(FREE[1:],2)]
def closure(X):
    return X+[x&y for x,y in combinations(X[1:],2)]
def inter(X,Y):
    S=span(X);out=[]
    for y in Y:
        z=add(S,y,0)
        if z:out.append(mul(z,X))
    return out
def chain(H):
    L=FREE.copy();S=span(L)
    while len(L)<len(H):
        start=len(L)
        for x in inter(H,closure(L)):
            if add(S,x,1) is None:L.append(x)
        if start==len(L):break
    return L[9:]
def choose_phi(H,fut,priority):
    # Choose the annihilator of the longest possible prefix of future needs.
    # Of the projected quadratics preserve all that fit in that hyperplane.
    S=span(FREE)
    T=span(H)
    for x in fut+priority:
        a=len(S);b=len(T)
        if b==a+1 and solve(T,x) is not None:
            if solve(S,x) is None:continue
        else:
            add(S,x,0);add(T,x,0)
    for x in H:
        if solve(S,x) is None:
            # One linear coordinate of this reduced vector is a dual witness.
            while x.bit_length()-1 in S:x^=S[x.bit_length()-1][0]
            m=x.bit_length()-1
            phi=1<<m
            for j in sorted(S):
                if j>m and (S[j][0]&phi).bit_count()%2:phi^=1<<j
            return phi
    raise ValueError('releasing a live direction')

def read_prefix(path):
    q=qbase.copy(); out=[]
    def hv(a):return reduce(xor,(q[128 if t=='~' else int(t)] for t in a))
    for line in Path(path).read_text().splitlines():
        p=line.split()
        if not p or p[0] not in ('s','c','m'):continue
        op=p[0];t=int(p[1])
        if op=='s':
            if 11<=t<46:
                if len(q)>9:break
                continue
            if t>=50:
                j=p.index('*')
                q[t]=hv(p[3:j])&hv(p[j+1:])
                out.append([line,t,q[t]])
                continue
        elif op=='c':
            qs=[int(x) for x in p[3:] if int(x)>=50]
            if not qs:continue
            for j in qs:q[j]^=q[t]
            line='c '+str(t)+' > '+' '.join(map(str,qs))
        else:q.pop(t)
        out.append([line,None,None])
    return q,out

def fmt(a,b,t,fan=0):
    if not (a&~b&((1<<128)-1)):a,b=b,a
    x=next(bits(a&~b));y=next(bits(b))
    def form(q,m):
        assert q<128
        return ' '.join(map(str,[q,*('~' if i==128 else i for i in bits(m^(1<<q)))]))
    return 's '+str(t)+' = '+form(x,a)+' * '+form(y,b)+(' > '+' '.join(map(str,bits(fan))) if fan else '')
def measure(q,t):
    v=q.pop(t)
    S={}; terms=[]
    for j,x in q.items():
        add(S,x,1<<len(terms));terms.append(str(j) if j!=128 else '~')
    for j,k in combinations([a for a in q if a!=128],2):
        add(S,q[j]&q[k],1<<len(terms));terms.append(f'{j}.{k}')
        if len(S)==153:break
    fix=solve(S,v)
    assert fix!=None
    return 'm '+str(t)+' = '+' '.join(terms[i] for i in bits(fix))

def new_and(q,target,rng):
    W=list(q.values()); sz=len(W)
    S=span(W)
    for i in range(500):
        mask=rng.getrandbits(sz)&~1; x=mul(mask,W)
        T=S.copy()
        for u,w in enumerate(W):
            add(T,x&w,1<<(sz+u))
        c=solve(T,target)
        if c is not None:
            n=c>>sz
            return sum(1<<list(q)[j] for j in bits(mask)), sum(1<<list(q)[j] for j in bits(n)),x&mul(n,W)
    raise RuntimeError('missing high direction')
def linear_lookup(q,x):
    S={}
    for i,v in q.items():add(S,v,1<<i)
    return solve(S,x)
from ctypes import c_int, c_uint64, POINTER, CDLL
lib=CDLL(str(Path('cuts.so').resolve()))
lib.cut.argtypes=[c_int,c_int,POINTER(c_uint64),c_uint64,c_int,POINTER(c_uint64)]
lib.order38.argtypes=[c_int,POINTER(c_uint64),c_int,c_int,c_int,POINTER(c_int),POINTER(c_int)]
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
        if k in (1,5):
            enter=len(events);forward=toggle_lines(linear_lookup(q,SHEAR))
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
    if k in (1,5):
        leave=len(events);reverse=toggle_lines(linear_lookup(q,SHEAR))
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
    done=[f'e {i}' for i in range(49,45,-1)]
    if k in (1,5):
        init=lines[4:];lines=lines[:4]
    for j,(s,t,v) in enumerate(events):
        if k in (1,5) and j==enter:lines+=forward+init+linear
        lines.extend(products.get(j,[]))
        if k in (1,5) and j==leave:lines+=done+reverse
        lines.append(s)
        if j in to:lines.append('c '+str(t)+' > '+' '.join(map(str,to[j])))
    if k not in (1,5):lines+=linear+done
    stat['ccx']=sum(s.startswith('s ') for s in lines)
    stat['basis_cx']=sum(len(s.split())-3 for s in lines if s.startswith('l ') and int(s.split()[1])>=50)
    if path:path.write_text('\n'.join(lines)+'\n')
    return stat['ccx'],stat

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

def setup(small=(0,1,2,3,4)):
    lowpart=[FREE[j+1] for j in small]
    H=FREE.copy()
    initial=[]
    for deg in range(2,6):
        for ix in combinations(range(5),deg):
            left=lowpart[ix[-1]];right=ALLH
            for i in ix[:-1]:right&=lowpart[i]
            initial.append((left,right));H.append(left&right)
    assert len(span(H))==35
    L=[ALLH,*lowpart,*H[9:]]
    O=[x for x in FREE[1:] if x not in lowpart]
    return initial,H,L,O

def array(a):
    return (c_uint64*(len(a)*3))(*(m for x in a for m in (x&((1<<64)-1),(x>>64)&((1<<64)-1),x>>128)))
def vector(a,i):
    return sum(int(a[3*i+j])<<(64*j) for j in range(3))
def build(k,goal,trials,budget,seed):
    t0=time.time();initial,H,L,O=setup()
    terms=json.load(open(f'paired{k}.json'))[0]
    if os.getenv('USE_PAD')=='1':terms=json.load(open(f'pad{k}.json'))[0]
    lib=CDLL(str(Path('subalgebra.so').resolve()))
    fn=lib.buildPrefix
    Z=[x for _,_,u,v,f in terms for x in (u,v)]
    a=(c_uint64*360)(); order=(c_int*128)();hist=(c_int*65)();counts=(c_int*65)()
    res=fn(array(H),array(Z),len(terms),goal,seed,trials,budget,a,order,hist,counts)
    rep=dict(k=k,goal=goal,seed=seed,trial=res,limit=trials,budget=budget,seconds=round(time.time()-t0,3),
        hist={i:h for i,h in enumerate(hist) if h},probes=sum(counts))
    print(rep,flush=True)
    if not res:return
    tt=[terms[j] for j in order[:len(terms)]]
    ev=initial+[(vector(a,i*2),vector(a,i*2+1)) for i in range(2*goal)]
    W=FREE.copy()
    for x,y in ev:
        S=span(W);assert solve(S,x)!=None and solve(S,y)!=None and solve(S,x&y)==None
        W.append(x&y)
    assert all(solve(span(W),x)!=None for y,z,h,g,f in tt[:goal] for x in (h,g))
    name=Path(f'prefix{k}_{goal}_{seed}.json')
    name.write_text(json.dumps([tt,ev,rep])+'\n')
    return name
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

