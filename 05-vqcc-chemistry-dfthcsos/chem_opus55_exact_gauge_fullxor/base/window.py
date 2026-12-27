# SPDX-License-Identifier: Apache-2.0
"""Retiming the 3|8 planes. Keep the surviving quadratic subspace dynamically."""
from banks import *
from itertools import combinations
GENERIC=[0,1,5,7,11]
TABLE=None  # set by pipe.py to the current (dead-word updated) table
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
def build(k,path,dest,rng,limit=77,protect=12):
    outs,_,dummy=extract(path)
    q,events=read_prefix(path)
    prefix=len(events)
    assert len(q)<=9+limit
    maxlive=len(q)-9
    def release(phi):
        hits=[j for j,x in q.items() if (x&phi).bit_count()&1]
        assert hits and min(hits)>=50 and max(hits)<128
        t=hits[0]
        if len(hits)>1:
            for j in hits[1:]:q[j]^=q[t]
            events.append(['c '+str(t)+' > '+' '.join(map(str,hits[1:])),None,None])
        events.append([measure(q,t),None,None])
    def create(a,b,prod):
        t=next(i for i in range(50,127) if i not in q)
        events.append([fmt(a,b,t),t,prod]);q[t]=prod
    Q=inter([*FREE,*quad],list(q.values()))
    S=span(FREE)
    Q=[x for x in Q if add(S,x,0) is None]
    anchors=[]
    S=span(FREE)
    for _ in range(100):
        if len(anchors)>=protect:break
        x=mul(rng.getrandbits(len(Q)),Q)
        if add(S,x,0) is None:anchors.append(x)
    products=[]
    for pos,(y,z,h,g,f) in enumerate(outs):
        ns=[v for _,_,u,vv,_ in outs[pos:] for v in (u,vv)]
        for x in (h,g):
            if linear_lookup(q,x) is not None:continue
            if len(q)>=limit+9:
                release(choose_phi(list(q.values()),anchors+ns,[]))
            create(*new_and(q,x,rng))
            maxlive=max(maxlive,len(q)-9)
        a=linear_lookup(q,h)^solve(Lspan,y)
        b=linear_lookup(q,g)^solve(Lspan,z)
        t=next(bits(f))+11
        events.append([fmt(a,b,t,(f<<11)^(1<<t)),None,None])
        products.append((y,z,h,g,f))
    L=chain(list(q.values()))
    before=len(L)
    if len(L)!=len(q)-9:
        return None,dict(tower=before,end=len(q)-9)
    while L:
        L.pop()
        release(choose_phi(list(q.values()),L,[]))
    assert q==qbase
    # Fit the linear layer afresh against the exact table. Every creation
    # is available to the outputs once, just before a later basis change.
    d=TABLE if TABLE is not None else np.load('guarded.npz')['angle_words']
    want=wordcols(d[:,5*k:5*k+5]^(d[:,5*k-5:5*k] if k else 0))
    def high_lift(x):
        return sum(255<<(j*8) for j in bits(x))&ALL
    def low_lift(x):return x*sum(1<<(j*8) for j in range(NB))&ALL
    for y,z,h,g,f in products:
        val=(high_lift(h)^low_lift(y))&(high_lift(g)^low_lift(z))
        for i in bits(f):want[i]^=val
    S={}
    for i,v in qbase.items():add(S,high_lift(v),1<<i)
    for i,v in low.items():add(S,low_lift(v),1<<i)
    copies={}
    for j,(_,t,v) in enumerate(events):
        if t!=None:add(S,high_lift(v),1<<(129+j))
    linear=[]
    for i,x in enumerate(want):
        a=solve(S,x)
        assert a is not None
        for j in bits(a>>129):copies.setdefault(j,[]).append(i+11)
        m=a&((1<<128)-1)
        if (a>>128)&1 or m:
            linear.append(f'l {i+11}'+(' ~' if a>>128&1 else '')+' = '+' '.join(map(str,bits(m))))
    lines=['plan 1','sel 11','words 5 7','scratch 81']
    for j,(s,t,v) in enumerate(events):
        lines.append(s)
        if j in copies:lines.append('c '+str(t)+' > '+' '.join(map(str,copies[j])))
    lines+=linear+[f'e {i}' for i in range(49,45,-1)]
    cost=sum(s.startswith('s ') for s in lines)
    if dest:dest.write_text('\n'.join(lines)+'\n')
    return cost,dict(tower=before,peak=maxlive,planes=len(products),creations=cost-len(products)-4,protect=protect)
def main(src,dest):
    dest=Path(dest);dest.mkdir(exist_ok=True)
    stats=[]
    for k in GENERIC:
        name=f'angle_k_{k}.plan';path=Path(src)/name
        if not path.exists():continue
        for p in (5,6,7,8,10,12):
            start=time.time()
            result,details=build(k,path,dest/name,Random(235+k),protect=p)
            print(k,result,details,round(time.time()-start,2),flush=True)
            if result:
                stats.append(dict(k=k,ccx=result,**details));break
        (dest/'report.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
