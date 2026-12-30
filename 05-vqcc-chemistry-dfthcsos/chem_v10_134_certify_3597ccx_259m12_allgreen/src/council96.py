# SPDX-License-Identifier: Apache-2.0
# Astra 100 adds an optional complemented cubic low product and its quadratic phase repair.
# Modified by Astra 96. Extracted math and symbolic functions. See NOTICE.
import time,os,json,random,itertools,math
from pathlib import Path
import numpy as np
import leader as l
import cache89, follower93 as f
from gates77 import InvolutionBuilder
from columns93 import pack,unpack,bits,xor,mixes,colbasis,gd,dbits,ends
from leader import _add as add, _solve as solve, _span as span, _lookup as lookup, _gf2_nullspace as null
from itertools import combinations
START=time.monotonic()
A=1473
HOPS={}
aw=None
def order_pairs(pairs,ns,fixed,n,seed):
    import ctypes
    res=(ctypes.c_int*len(pairs))()
    l.lib.order_greedy_suf_192(len(pairs),ns,l._pack192(fixed),l._pack192([v for p in pairs for v in p[3:]]),n,12000,seed,res)
    return [pairs[i] for i in res]
def highbase(w,gauges,H):
    r={128:(1<<(H+1))-1}
    r.update({w+i:pack(np.arange(H+1)>>i&1) for i in range(11-w)})
    r.update(gauges)
    return r
def lift(v,T,H):return v|(((T&v).bit_count()%2)<<H)
def rref_kernel(cols,n,targets):
    """Solve dot(coeff_i, t) = targets[i] on n bits. Return point and basis."""
    B={}
    for v,z in zip(cols,targets):
        r=add(B,v,int(z))
        assert not r
    def complete(m,t):
        for j in sorted(B):
            v,b=B[j]
            if ((m&v).bit_count()^(t*b))&1:m|=1<<j
        return m
    return complete(0,1),[complete(1<<j,0) for j in range(n) if j not in B]
def vals(x):return [pack(w) for w in x.T]
def extension(d,bas,pairs,H,w):
    """Hyperplane on high functions. Solve the induced vector of quadratic equations."""
    mask=(1<<H)-1
    pure=vals(d[::1<<w])
    for s,a,b,F,G in pairs:
        for i in bits(s):pure[i]^=F&G
    # Constraints external to the fanout image are linear.
    lin=list(bas)
    fans=span(p[0] for p in pairs)
    _,kernel=rref_kernel([x[0] for x in fans.values()],len(pure),[0]*len(fans))
    lin.extend(xor(pure,i) for i in kernel)
    pt,basis=rref_kernel([v&mask for v in lin],H,[v>>H for v in lin])
    def form(t):
        result=sum(((z&t).bit_count()%2)<<i for i,z in enumerate(pure))
        for s,a,b,F,G in pairs:
            if (t&F).bit_count()&1 and (t&G).bit_count()&1:result^=s
        return result
    offset=sum((v>>H)<<i for i,v in enumerate(pure))
    # Restrict to at most 36 parameters. Lookup (x,y) with
    # q(x+y) = q(x) + q(y) + polar(x,y), low assignment x enumerated in bitslices.
    n=len(fans)
    assert len(basis)>=n+5
    basis=basis[:n+5]
    c=form(pt)^offset
    L=[form(pt^e)^offset^c for e in basis]
    p=[[0]*len(basis) for i in basis]
    for i,e in enumerate(basis):
        for j in range(i):
            p[i][j]=p[j][i]=form(pt^e^basis[j])^offset^c^L[i]^L[j]
    # Accumulate residues on 2^u inner assignments per step in a binary Gray walk.
    # A toggle changes the vector by an affine function, looked up in small blocks.
    u=min(n,15)
    allx=(1<<(1<<u))-1
    xx=[(allx//((1<< (1<<j))+1))<<(1<<j) for j in range(u)]
    low=[]
    for a0 in range(0,u,8):
        tab=[0]
        for x in xx[a0:a0+8]:tab.extend([y^x for y in tab])
        low.append(tab)
    pos=list(fans)
    def row(j,zs):return sum(((x>>j)&1)<<i for i,x in enumerate(zs))
    base=[]
    for j in pos:
        z=allx*((c>>j)&1)
        for i in range(u):
            if (L[i]>>j)&1:z^=xx[i]
            for k in range(i):
                if (p[i][k]>>j)&1:z^=xx[i]&xx[k]
        base.append(z)
    wts=[]
    for v in p[u:]:
        rr=[]
        for j in pos:
            f0=row(j,v[:u]);value=low[0][f0&255]
            if u>8:value^=low[1][f0>>8]
            rr.append(value)
        wts.append(rr)
    lh=L[u:];q=[v[u:] for v in p[u:]]
    cur=0;z=0
    for step in range(1<<(len(basis)-u)):
        if step:
            k=(step&-step).bit_length()-1
            cur^=lh[k]^xor(q[k],z)
            z^=1<<k
            base=[x^y for x,y in zip(base,wts[k])]
        acc=allx
        for j,v in zip(pos,base):
            if cur>>j&1:acc&=v
            else:acc^=acc&v
            if not acc:break
        if acc:
            z0=((acc&-acc).bit_length()-1)|(z<<u)
            T=pt^xor(basis,z0)
            assert form(T)==offset
            return T,step
    raise ValueError('tail system')
def projected(v,n):
    return v&((1<<n)-1)
def timer(*what):print(round(time.monotonic()-START,2),*what,flush=True)
def prefix(pairs,base,cap,n,seed,cut,pool,n_anchor,slots,debug=False):
    """Prepare a basis of 'cap' columns containing the requested prefix."""
    m=(1<<184)-1
    free=[v&m for v in base.values()]
    rng=np.random.default_rng(seed)
    q=base.copy();events=[]
    def create(a,b,v):
        w=slots[len(events)]
        q[w]=v;events.append(('new',w,a,b,v))
    initial=list(base)[1:];pv=[]
    while len(pv)<pool:
        a,b=[sum(1<<w for w in initial if rng.integers(2)) for _ in range(2)]
        va,vb=[xor([q.get(j,0) for j in range(129)],u) for u in (a,b)]
        v=va&vb
        if solve(lookup(q,m),v&m) is None:
            create(a,b,v);pv.append(v&m)
    anchors=l._intersect_spans(pv,free+[v for p in pairs[cut:] for v in p[3:]],184)[:n_anchor]
    assert len(anchors)==n_anchor
    goals=[v for p in pairs[:n] for v in p[3:]]
    full=[v for p in pairs for v in p[3:]]
    hops={}
    while len(q)<cap:
        d=len(q)
        B=lookup(q,m)
        need=[v for v in goals if add(B,v) is None]
        if d<cap-2*n:
            B=lookup(q,m);targets=[v for v in full if add(B,v) is None]
            nw=max(1,len(B)-2*d-3)
            got=l._steer_call(184,q,targets[:nw],rng,8192,1,1)
            if got is None:got=l._steer_call(184,q,targets,rng,100000,1,1)
        elif need:
            hop=HOPS.get((seed,d))
            got=l._steer_call(184,q,need,rng,-hop if hop else max(120_000_000>>(d-(cap-2*n)),200_000),1,1)
            if not got:
                timer('miss',seed,d);raise ValueError(('prefix',seed,d))
            hops[d]=got[3]
            if debug:timer('hop',seed,d,got[3])
        else:
            raise ValueError('unused prefix room')
        assert got
        create(*got[:3])
    return events,q,anchors,hops
def b1cache(p,base,raw,k,seed,cap,n,debug=False):
    free=[projected(v,184) for v in base.values()]
    slots=list(range(50,128))
    assert cap==len(slots)+len(base)
    ev,q,anchor,hops=prefix(p,base,cap,n,seed,24 if k else 16,36 if k else 27,2 if k else 8,slots,debug)
    if debug:timer('hops',hops)
    if k:
        T,step=extension(raw,q.values(),p,184,3)
        if debug:timer('T',T,step)
    else:T=None;step=None
    rng=np.random.default_rng(358+k)
    pending=list(p)
    fullmask=(1<<184)-1
    space=span(v&fullmask for v in q.values())
    stalls=[];releases=0
    while pending:
        b=lookup(q,fullmask);more=[]
        for r in pending:
            s,a,b2,F,G=r
            u,v=solve(b,F),solve(b,G)
            if u is None or v is None:more.append(r)
            else:ev.append(('pair',s,a,b2,u,v))
        if not more:break
        pending=more
        targets=[v for r in more for v in r[3:]]
        live=[v&fullmask for v in q.values()]
        keep=l._intersect_spans(live,free+targets,184)
        if len(span(keep+free+anchor))==len(q):
            stalls.append(releases)
            if debug:timer('stall',releases,len(q),len(more),len(span(free+targets)))
            if k:raise ValueError('stall')
        phi=l._choose_phi_184(live,anchor+keep,free,184)
        hit=[w for w,v in q.items() if (v&phi).bit_count()%2]
        w=hit[0];assert w in slots
        for z in hit[1:]:
            q[z]^=q[w];ev.append(('C',w,z))
        ev.append(l._measure_185(q,w,185))
        b=lookup(q,fullmask)
        need=[v for v in targets if solve(b,v) is None]
        assert need
        if T:
            got=l._steer_call(185,q,[lift(need[0],T,184)],rng,300000,1,1)
        else:
            got=None
            for r in (1,3,7,12):
                got=l._steer_call(184,q,need[:r],rng,100000,1,1)
                if got:break
        assert got
        a,b,v=got[:3]
        q[w]=v;ev.append(('new',w,a,b,v))
        add(space,v&fullmask)
        releases+=1
    term=l._terminal_185(base,q,185)
    if debug:timer('end',len(space),releases,len(stalls),term is not None)
    if term is None:raise ValueError('terminal')
    return ev+term,dict(stalls=stalls,high=cap-len(base)+releases,tail_functional=T,tail_step=step,locks=hops)
def anf(v,n):
    for j in range(n):
        for i in range(1<<n):
            if (i>>j)&1 and v>>(i^(1<<j))&1:v^=1<<i
    return v
def flin(coeff,q):
    r=0
    for j in bits(coeff):r^=q[j]
    return r
def compiler(j,w,raw,out,base,events,pre=(),post=(),ccz=False,flip7=False):
    """Emit the actual logical gate stream from a selected live cache schedule.
    First pass fixes all pure-axis residues, second pass writes the gate operands.
    """
    M=1<<w
    H=1472//M
    hi=vals(raw[::M]);lo=vals(raw[:M])
    hist=list(base.values())
    q=base.copy()
    mon=[pack(np.arange(M)&i==i) for i in range(M)]
    if flip7:
        assert w==4
        mon[7]^=mon[6]
    for op,*z in events:
        if op=='new':
            i,a,b,v=z
            assert v==flin(a,q)&flin(b,q)
            q[i]=v;hist.append(v)
        elif op=='C':
            a,b=z;q[b]=q.get(b,0)^q[a]
            if not q[b]:del q[b]
        elif op=='M':del q[z[0]]
        elif op=='pair':
            s,y,t,u,v=z
            F=flin(u,q);G=flin(v,q)
            assert not (F|G|y|t)&1
            qq=xor(mon,y)&xor(mon,t)
            for i in bits(s):hi[i]^=F&G;lo[i]^=qq
        else:assert op in ('low','clear','mixed')
    assert q==base
    b={}
    for i,c in enumerate(hist):add(b,c,1<<i)
    hf=[0]*len(hist);lf=[0]*M
    for i,v in enumerate(hi):
        a=solve(b,v)
        assert a is not None,('unsolved',i,len(b),len(hist))
        for t in bits(a):hf[t]|=1<<i
        for t in bits(anf(lo[i],w)&~1):lf[t]|=1<<i
    if flip7:
        # Change the correction coordinates from m7 to m7 + m6.
        lf[6]^=lf[7]
    dim=len(b)
    g=InvolutionBuilder(11,7,j)
    def fan(w,s):
        for t in bits(s):
            if w==128:g.add('X',out[t])
            else:g.add('CX',w,out[t])
    for gate in pre:g.add(*gate)
    low={1<<t:t for t in range(w)}
    for t,b0 in low.items():fan(b0,lf[t])
    for i,c in enumerate(base):fan(c,hf[i])
    n=len(base);W=L=0
    wires={}
    for op,*z in events:
        if op=='new':
            t,a,b,_=z
            assert g.emit_product_to_target(list(bits(projected(a,128))),a>>128,list(bits(projected(b,128))),b>>128,t)==1
            fan(t,hf[n]);n+=1
        elif op=='C':g.add('CX',*z)
        elif op=='M':g.emit_hmr_and_repair(*z)
        elif op=='mixed':
            # Shared a_0 times a nonconstant middle monomial, reused at depth two.
            t,mid,extra,free_mask=z
            U=list(bits(projected(mid,128)))
            assert g.emit_product_to_target(U,mid>>128,[0],0,t)==1
            L+=1
            fan(t,free_mask)
            for top,s in extra:
                assert g.emit_product_fanout_inplace([t],0,list(bits(projected(top,128))),top>>128,[out[r] for r in bits(s)])==1
                W+=1
            g.emit_hmr_and_quad_phase(t,U,mid>>128,[0],0)
        elif op=='low':
            t,a,b,c=z
            assert t==a|b and a&b==0 and t not in low
            low[t]=c;wires[t]=a,b
            if flip7 and t==7:
                # x1 (x0 x2 + x2) = m7 + m6. Undo the CX immediately.
                assert (a,b)==(2,5)
                g.add('CX',low[4],low[b])
            g.add('CCX',low[a],low[b],c)
            if flip7 and t==7:g.add('CX',low[4],low[b])
            fan(c,lf[t]);L+=1
        elif op=='clear':
            t=z[0];a,b=wires.pop(t)
            c=low.pop(t)
            if flip7 and t==7:
                g.emit_hmr_and_repair(c,[(low[a],low[b]),(low[a],low[4])])
            elif a in low and b in low:g.emit_hmr_and_repair(c,[(low[a],low[b])])
            else:
                assert ccz and t.bit_count()==3
                r=g.next_bit;g.next_bit+=1
                g.add('HMR',c,r);g.add('CCZ',*bits(t),r)
        elif op=='pair':
            s,y,t,u,v=z
            def args(zmask,lmask):return list(bits(projected(zmask,128)))+[low[f] for f in bits(lmask)]
            assert g.emit_product_fanout_inplace(args(v,y),v>>128,args(u,t),u>>128,[out[r] for r in bits(s)])==1
            W+=1
    assert not wires and g.ccx_count==W+L+len(hist)-len(base)
    for gate in post:g.add(*gate)
    return g.ops,dict(hi=len(hist)-len(base),W=W,lo=L,span_high=dim,free_high=len(base))
def gauged(j):
    return [('CX',16+7*i,17+7*i) for i in range(j)]
def emit38(k,raw,base,ev,st):
    low=[('low',3,1,2,46),('low',5,1,4,47),('low',6,2,4,48),('low',7,3,4,49)]
    body=low[:]
    for e in ev:
        op=e[0]
        if op=='pair':
            _,s,a,b,u,v=e
            body.append(('pair',s,anf(a<<1,3),anf(b<<1,3),u,v))
        else:body.append(e)
    body.extend(('clear',i) for i in (7,6,5,3))
    out=[11+7*(i//6)+i%6 for i in range(30)]
    if not k:out.extend(17+7*i for i in range(5))
    ops,meta=compiler(5,3,raw,out,base,body,gauged(5),gauged(5))
    assert meta['hi']==st['high']
    return ops,dict(meta,**st)
def low_group(cols,slots):
    L={1,2,4,8};build=[]
    for t in cols:
        if t in L:continue
        a,b=f.factors(t,sorted(L))
        build.append(('low',t,a,b,slots[len(build)]));L.add(t)
    return build
def finish_low(build):return [('clear',t) for _,t,*_ in reversed(build)]
def emit47pair(p,cols,B):
    s,a,b,F,G=p
    u,v=solve(B,F),solve(B,G)
    assert u is not None and v is not None
    return ('pair',s,sum(1<<cols[i] for i in bits(a)),sum(1<<cols[i] for i in bits(b)),u,v)
def axes(perm):
    return [[sum(1<<perm[j] for j in bits(u)) for u in g] for g in f.G555]
def b4cache(seed=143,omit=0,k=4,perm=(0,1,2,3),frontseed=89,join=0):
    x,y=ends(aw,k)
    base,d=f.highset(x,y,True,())
    X,ix,fan=f.coeffs(x,y)
    opts=[0,frontseed]
    gg=axes(perm)
    gr=f.front(X,fan,join,opts[1],gg)+[f.group(X,gg[2],fan,{22:12,20:8}[len(ix)],seed)]
    T,step=extension(d,base.values(),[p for g in gr for p in g['pairs']],92,4)
    q=base.copy();ev=[]
    rng=random.Random(22+k)
    m=(1<<92)-1
    for t in range(46,125):
        for trial in range(500):
            a,b=[sum(1<<w for w in q if w<128 and rng.randrange(2)) for _ in range(2)]
            v=flin(a,q)&flin(b,q)
            if lift(v&m,T,92)!=v:continue
            if solve(lookup(q,m),v&m) is None:
                q[t]=v;ev.append(('new',t,a,b,v));break
        else:raise ValueError('constrained decoder')
    B=lookup(q,m)
    for g in gr[:2]:
        build=low_group(g['cols'],[125,126,127])
        ev.extend(build)
        ev.extend(emit47pair(p,g['cols'],B) for p in g['pairs'])
        ev.extend(finish_low(build))
    cols=gr[2]['cols']
    order=[i for i in range(4) if i!=omit]+[omit,4]
    build=low_group([cols[i] for i in order],[125,126,127,0,0])
    ev.extend(build[:3])
    rem=gr[2]['pairs'];stages=[];ranks=[]
    for stage in range(3):
        wait=sum(1<<j for j in order[3+stage:])
        now=[p for p in rem if not (p[1]|p[2])&wait]
        rem=[p for p in rem if (p[1]|p[2])&wait]
        ev.extend(emit47pair(p,cols,B) for p in now)
        stages.append(len(now))
        if not rem:break
        want=[v for p in rem for v in p[3:]]
        free=[v&m for v in base.values()]
        live=[v&m for v in q.values()]
        ranks.append(len(span(free+want)))
        assert ranks[-1]<len(q)
        phi=l._choose_phi_184(live,want,free,92)
        hit=[w for w,v in q.items() if (v&phi).bit_count()%2]
        t=hit[0]
        for j in hit[1:]:q[j]^=q[t];ev.append(('C',t,j))
        ev.append(l._measure_185(q,t,93));B=lookup(q,m)
        ev.append((*build[3+stage][:-1],t))
    ev.extend(finish_low(build))
    ev.extend(l._terminal_185(base,q,93))
    out=[11+7*(i//6)+i%6 for i in range(30)]
    ops,st=compiler(5,4,d,out,base,ev,gauged(5),gauged(5))
    return ops,dict(st,tail_functional=T,tail_step=step,late_seed=seed,perm=list(perm),omit=omit,late_writes=stages,late_ranks=ranks)
def cubic_terminal(base,cache,H,debug=False):
    """Bootstrap a quadratic erasure basis or add a cubic phase correction when necessary."""
    q=cache.copy();live=base.copy();pending=[i for i in q if i not in base]
    S={};terms=[];rep=[];ev=[];shift=8192
    for i in live:l._extend_quad(S,terms,live,i,H)
    cc=0
    while pending:
        R=S.copy()
        for i in pending:
            w=add(R,q[i],1<<(shift+i))
            if w is not None:break
        else:
            if debug:timer('terminal rank',len(live),len(pending),len(S),len(R),H-len(R))
            missing=H-len(R)
            hits=[]
            for a,b,c in combinations(list(live)[1:],3):
                v=live[a]&live[b]&live[c]
                v0=solve(R,v)
                if v0 is not None and v0>>shift:
                    hits.append((v0,v,(a,b,c)))
            if debug:timer('cubic candidates',len(hits))
            if not hits:return None
            v0,v,term=hits[0]
            i=next(bits(v0>>shift))
            w=v0^(1<<len(terms))
            terms.append(term)
            cc+=1
        for bit in bits((w>>shift)^(1<<i)):
            q[i]^=q[bit];ev.append(('C',bit,i))
        live[i]=q[i];pending.remove(i)
        rep.append(('M',i,[terms[j] for j in bits(projected(w,shift))]))
        l._extend_quad(S,terms,live,i,H)
    if debug:timer('cubic count',cc)
    return ev+rep[::-1]
def b0_tuned(trials=(0,1,2),debug=False):
    """Memoize identical deterministic steering calls across terminal choices."""
    (p,g),opts=prep38(0)
    old=cache89._terminal_185;oldphi=cache89._choose_phi_184
    st_old=cache89._steer_call;oldm=InvolutionBuilder.emit_hmr_and_repair
    memo={};res={};attempts=[]
    saved={};future={};active={};anchors=[]
    def extra_anchor(q,rels):
        # Tag the q summands of a relation among cache, remaining desired columns
        # and quadratics of the 17 terminal anchors.
        B=lookup(q,(1<<184)-1)
        V=list(q.values())[:9]+[flin(solve(B,v),q) for v in anchors]
        assert len(V)==17
        S=span(V+[a&b for a,b in combinations(V,2)])
        N=span([projected(u,184) for u in V])
        for t in rels:
            if add(S,t,0) is not None:continue
            add(N,t&((1<<184)-1))
        for w,v in q.items():
            r=add(S,v,v)
            if r is not None and solve(N,projected(r,184)) is None:return projected(r,184)
        return 0
    def correct(self,i,terms):
        oldm(self,i,[t for t in terms if len(t)<3])
        for t in terms:
            if len(t)==3:self.add('CCZ',*t,self.next_bit-1)
    def steer(h,q,g,rng,bud,n,mask=1):
        active[0]=q
        if not run and seq and seq>=94:future.setdefault(seq,g[0])
        key=(h,tuple(q.items()),tuple(g),str(rng.bit_generator.state),bud,mask)
        if key in memo:
            v,after=memo[key]
            rng.bit_generator.state=after
            return v
        v=st_old(h,q,g,rng,bud,n,mask);memo[key]=v,rng.bit_generator.state
        return v
    def trial(base,q,H):
        return cubic_terminal(base,q,H,debug)
    def choose(live,keep,free,H):
        nonlocal seq
        seq+=1
        if seq==1:anchors[:]=keep[:8]
        if run and seq>=99:
            if seq==99:
                q=active[0];saved['basis']=extra_anchor(q,list(future[i] for i in range(99,104)))
                if debug:timer('preserve',saved['basis'])
            keep=keep+[saved['basis']]
            if run>1:
                live=live[:]
                random.Random(run*17+seq).shuffle(live)
        return oldphi(live,keep,free,H)
    cache89._terminal_185=trial;cache89._steer_call=steer;cache89._choose_phi_184=choose
    InvolutionBuilder.emit_hmr_and_repair=correct
    try:
        for run in trials:
            seq=0
            ops,st=cache89.compile_leader_38(aw,0,g,**opts)
            st.pop('elapsed_s')
            ccz=sum(o[0]=='CCZ' for o in ops);st.update(trial=run,conditional_ccz=ccz,terminal_anchor=saved.get('basis'))
            attempts.append([run,st['ccx'],ccz])
            if debug:timer('trial',run,seq,st['ccx'],ccz)
            if run==0:res['conditional']=ops,st
            if not ccz and st['ccx']<=281:
                res['chosen']=ops,st;break
    finally:
        cache89._terminal_185=old;cache89._steer_call=st_old;cache89._choose_phi_184=oldphi
        InvolutionBuilder.emit_hmr_and_repair=oldm
    return res,attempts
def hunt4(k,perm):
    x,y=ends(aw,k)
    X,ix,fan=f.coeffs(x,y)
    g=axes(perm)[2]
    base,d=f.highset(x,y,True,())
    free=[v&((1<<92)-1) for v in base.values()]
    for seed in range(40,400):
        try:group=f.group(X,g,fan,{22:12,20:8}[len(ix)],seed)
        except ValueError:continue
        pairs=group['pairs']
        for omit in range(4):
            cut=(1<<omit)|16
            keep=[p for p in pairs if (p[1]|p[2])&cut]
            if len(keep)>44:continue
            R=len(span(free+[v for p in keep for v in p[3:]]))
            if R<92:
                want=[p for p in pairs if (p[1]|p[2])&16]
                S=len(span(free+[v for p in want for v in p[3:]]))
                if S<=90:return seed,omit
    return None
