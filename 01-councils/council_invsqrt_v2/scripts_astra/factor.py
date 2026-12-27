"""M7: factor away wide Horner multipliers. Candidate-specific all-x scan.
T=1/2-t, B=d*T, A=d/2-B; n ~= 32*d*B +48*A^2-lambda*t.
Use d=384+sum(2^j*(2*v_j-1)) on all three products."""
from inverse import *
def rounded(x,h):return (x+(1<<h)//2)>>h
def evalword(d,y,g,f,s,lam):
    T=rounded((3<<33)-d*y,34-g)
    B=rounded(d*T,g-f)
    a=rounded((d<<(f-1))-B,f-s)
    # all selected configurations put the first two terms exactly in Qg
    return rounded((d*B<<(g+5-f))+(3*a*a<<(g+4-2*s))+lam*(T-(1<<(g-1))),g)
def compiler(g,f,s,lam):
    z=Graph(37)
    v=z.ins[:7];d=[1]+v+[1];y=z.ins[7:34]
    def dprod(u,w,neg=False,bias=0,extra=[]):
        cols=[[] for _ in range(w)]
        def row(N,k,t):
            nonlocal bias
            # t==1 negates N, t==affine selects +/-N, in the ring mod 2^w.
            for j,b in enumerate(ext(N,w-k)):
                if b^t:cols[j+k].append(b^t)
            if t:cols[k].append(t)
        for k,r in enumerate(v):row(u,k,r^1^int(neg))
        row(u,7,int(neg));row(u,8,int(neg))
        for b,k in extra:row(b,k,0)
        for i,b in enumerate(const(bias,w)):
            if b:cols[i].append(1)
        return z.pile(cols)
    # d*Y mod 2^34. T is positive <1. Absolute step 2^-g.
    T=dprod(y,34,True,(3<<33)+(1<<(33-g)))[34-g:]
    B=dprod(T,g+9,False,1<<(g-f-1))[g-f:]
    # A in Qs rounded from the difference. Discard exact powers of two.
    a=z.add([k^1 for k in B[:f+2]],
            z.add(const(1+(1<<(f-s-1)),f+2),[0]*(f-1)+d[:3]))[f-s:]
    sq=z.mul(a,a,2*s+1,True,True,square=True)
    # d product contributes from bit g+5-f. Multiply shifted operand.
    extra=[(sq,g+4-2*s),(sq,g+5-2*s)]
    for j in range(7):
        if lam>>j&1:extra.append((T,j))
    # k8 and below zero bits in shifted operand have no effect. Multiplication
    # without explicit zero-prefix sign toggles gives a smaller equivalent heap.
    y0=dprod(B,22+f-5)
    cols=[[] for _ in range(22+g)]
    for b0,k in extra+[(y0,g+5-f),(const((1-lam)<<(g-1),22+g),0)]:
        for i,b in enumerate(b0):
            if k+i<len(cols) and b:cols[k+i].append(b)
    ans=z.pile(cols)[g:]
    return z,ans
def tryall():
    # Reject failing schedules on chunks, so every survivor has been
    # tested on the full standard domain, with explicit patch costing next.
    cand=[(g,f,s,l) for g in (26,27,28,30) for f in (18,19,20,21) for s in (10,11,12,13)
            for l in (0,32,48,64) if g>f and g+4>=2*s]
    trace=[];small=None
    for x in chunks(65536):
        n,k=norm(x);kr,d,P,D,u,y,v=cr(x)
        if small is None:small=(d[:4].copy(),y[:4].copy())
        cand=[t for t in cand if np.all((evalword(d,y,*t)==n)|(x<=4))]
        trace.append(len(cand))
        if not cand:break
    print('survivors',trace,flush=True)
    if not cand:return dict(trace=trace)
    # Exact cost comparison among nondominated precisions.
    keep=[t for t in cand if not any(a<=t[0] and b<=t[1] and c<=t[2] and l==t[-1] and (a,b,c,l)!=t for a,b,c,l in cand)]
    def make(t):
        g,out=compiler(*t)
        special=evalword(*small,*t)
        # at k=7 all natural mantissas have 14 trailing zeros, so any
        # shared low bit or OR of bits set on these four works.
        i=next((m for m in range(1,1<<14) if all((int(a)&m).bit_count()%2 for a in special)),None)
        if i is None:return None
        marker=0
        for bit in range(14):
            if (i>>bit)&1:marker^=out[bit]
        a,h=g.ins[2],g.ins[5];k0,k1,k2=g.ins[-3:]
        e=g.prod(g.prod(k0,k1),g.prod(k2,marker))
        ea=g.prod(e,a);eh=g.prod(e,h);eah=g.prod(ea,h)
        for gate,b,r in zip([eah,e^ea^eh^eah,ea^eah,eh^eah],special,[1,2,3,1]):
            for j in range(22):
                if ((int(b)^(r<<20))>>j)&1:out[j]^=gate
        return g,out,special.tolist(),i
    priced=[]
    for t in keep:
        z=make(t)
        if z:
            g,b,sp,bx=z
            priced.append((g.budget(b,22)['CCX'],t,sp,bx))
    print('frontier',sorted(priced)[:4],flush=True)
    if not priced:return dict(trace=trace,frontier=keep)
    c,t,sp,bx=min(priced)
    g,o,_,_=make(t)
    for x in chunks(32768):
        n,k=norm(x);kr,d,P,D,u,y,v=cr(x)
        xi=pack(d>>1,7)+pack(y,27)+pack(np.minimum(kr,7),3)
        bits=g.simulate(xi,o,len(x))
        if bits!=pack(n,22):
            mask=0
            for b0,b1 in zip(bits,pack(n,22)):mask|=b0^b1
            j=(mask&-mask).bit_length()-1
            raise ValueError([int(a[j]) for a in [x,kr,d,y,n,evalword(d,y,*t)]]+[sum((r>>j&1)<<i for i,r in enumerate(bits)),mask.bit_count()])
    return dict(trace=trace,frontier=sorted(priced),selected=t,base_special=sp,marker=bx,gate=g.budget(o,22),replay=N,failures=0)
if __name__=='__main__':
    data=tryall()
    dump('factor',data,[HERE/'inverse.py',HERE/'xag.py'])
