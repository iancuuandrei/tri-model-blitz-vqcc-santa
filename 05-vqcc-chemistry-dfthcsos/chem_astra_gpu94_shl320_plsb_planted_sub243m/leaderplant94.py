# Astra 94. Direct B0 compilation without endpoint controls. Five high outputs added.
# Modified #93 for symbolic operation lists only.
# SPDX-License-Identifier: Apache-2.0
"""Astra 89. Extends Astra 86 to m=20 and m=22 with an unjoined fallback. Table-derived version of Astra 84's 5+5+5 follower.
Regenerate the two joined writes and the delayed last group from the mixed tensor.
"""
import ctypes as ct
import itertools, os, time
from pathlib import Path
import numpy as np
import gates77 as km
import leaders as lead
from columns93 import pack, unpack, bits, xor, dbits, mixes, colbasis, gd
ranklib=ct.CDLL(str(Path(__file__).parent/'planes89.dll'))
ranklib.plane84.argtypes=[ct.c_int]*7+[ct.c_void_p]*3
ranklib.plane84.restype=ct.c_int
# Spanning flags. Each scratch product is formed once from its own flag and address bits.
G555=[[1,2,3,7,11],[4,8,12,13,14],[5,6,9,10,15]]
def tt(k,M=16):return pack((np.arange(M)&k)==k)
def coeffs(x,y,M=16):
    t=mixes(dbits(x^y),M);idx,fan=colbasis(t)
    Z=t[:1472,idx].reshape(1472//M,M,-1)
    A=Z.copy()
    for b in range(M.bit_length()-1):
        a=np.arange(M);q=a[(a>>b)&1==1];A[:,q]^=A[:,q^(1<<b)]
    return A,idx,fan
def matcheck(X,ps):
    H,L,m=X.shape;Z=np.zeros_like(X)
    for s,a,b,f,g in ps:
        assert 0<s<1<<m and 0<=f<1<<H and 0<=g<1<<H
        Z^=(unpack(f,H)[:,None,None]*unpack(a,L)[None,:,None]^unpack(g,H)[:,None,None]*unpack(b,L)[None,:,None])*unpack(s,m)[None,None,:]
    assert np.array_equal(Z,X)
def solve84(X,dts,seed,bw=16,tries=3):
    H,L,m=X.shape
    M=X[1:].reshape(H-1,L*m)
    phi=lead._gf2_nullspace(M)
    d=len(phi);log=np.zeros(64,'i4')
    if d>63:phi=phi[np.random.default_rng(seed).permutation(d)[:63]]
    p=np.ascontiguousarray(phi.reshape(-1,L,m).astype('u4')@(np.uint32(1)<<np.arange(m,dtype='u4')),dtype='u4')
    buf=np.zeros((256,3),'u4')
    for dt in dts:
        if dt>d or dt<1 or (m*L-dt)%2:continue
        n=ranklib.plane84(m,L,len(p),dt,bw,seed+100*dt,tries,p.ctypes.data,buf.ctypes.data,log.ctypes.data)
        assert n>=0,n
        if n:break
    else:raise ValueError((m,L,d,dts,log[:20]))
    p=buf[:n].astype(int).tolist()
    B=np.array([np.outer(unpack(z,L),unpack(s,m)).ravel() for s,a,b in p for z in [a,b]],'u1').T
    G=lead._gf2_solve_mat(B,M.T)
    assert np.array_equal(B@G&1,M.T)
    out=[(s,a,b,pack(G[2*i])<<1,pack(G[2*i+1])<<1) for i,(s,a,b) in enumerate(p)]
    matcheck(X,out)
    return out,dict(m=m,L=L,matrix_rank=m*L-d,codim=dt,beam=bw,seed=seed,pool=log[:dt+1].tolist())
def odd(X,seed,dt,bw,tries):
    H,L,m=X.shape
    M=X[1:].reshape(H-1,L*m)
    phi=lead._gf2_nullspace(M);d=len(phi);log=np.zeros(64,'i4')
    assert (H,L)==(92,5) and d>=dt and (m*L-dt)%2==1
    p=np.ascontiguousarray(phi.reshape(-1,L,m).astype('u4')@(np.uint32(1)<<np.arange(m,dtype='u4')),dtype='u4')
    buf=np.zeros((256,3),'u4')
    n=ranklib.plane84(m,L,d,dt,bw,seed,tries,p.ctypes.data,buf.ctypes.data,log.ctypes.data)
    if n==0:raise ValueError(('pool',seed,log[dt]))
    assert 2*n+1==m*L-dt
    ps=buf[:n].astype(int).tolist()
    B=np.array([np.outer(unpack(z,L),unpack(s,m)).ravel() for s,a,b in ps for z in [a,b]],'u1').T
    R=lead._gf2_nullspace(np.vstack([B.T,M]));assert len(R)==dt
    allq=lead._gf2_nullspace(B.T);assert len(allq)==dt+1
    extra=next(c for c in allq if np.any((M@c)&1))
    yy=np.vstack([R,extra]).reshape(dt+1,L,m).astype('u4')@(np.uint32(1)<<np.arange(m,dtype='u4'))
    return ps,B,M,yy,log[:dt+1].tolist()
def lincond(Y,L,m):
    z=np.bitwise_xor.reduce(Y[:,list(bits(L))],axis=1).tolist()
    z[-1]|=1<<m
    return z
def compatible(a,b,m):
    mask=(1<<m)-1
    for y in range(1,32):
        for z in range(1,4):
            mat={}
            cond=lincond(a,y,m)+lincond(b,z,m)
            for t in cond:lead._add(mat,t&mask,t>>m)
            s=0
            for j in sorted(mat):
                row,rhs=mat[j]
                if (row&s).bit_count()%2!=rhs:s|=1<<j
            if all((t&s).bit_count()%2==(t>>m) for t in cond):return y,z,s
    raise ValueError('no matching singleton')
def finish(X,res,s,y,fan,cols):
    ps,B,M,yy,log=res
    B=np.column_stack([B,np.outer(unpack(y,5),unpack(s,len(fan))).ravel()])
    H=lead._gf2_solve_mat(B,M.T)
    assert np.array_equal(B@H&1,M.T)
    z=[(v,a,b,pack(H[2*i])<<1,pack(H[2*i+1])<<1) for i,(v,a,b) in enumerate(ps)]
    tail=pack(H[-1])<<1
    matcheck(X,z+[(s,y,0,tail,0)])
    return dict(cols=cols,pairs=[(xor(fan,v),a,b,f,g) for v,a,b,f,g in z],codim=len(yy)-1,pool=log,rank=91),tail

def group(X,cols,fan,dt,seed):
    pairs,info=solve84(X[:,cols],[dt],seed,16,5)
    return dict(info,cols=cols,pairs=[(xor(fan,v),a,b,f,g) for v,a,b,f,g in pairs])
def front(X,fan,join,seed,groups=G555):
    m=len(fan)
    P,Q,R=groups
    if not join:
        dt={20:8,22:12}[m]
        return [group(X,C,fan,dt,seed+i) for i,C in enumerate([P,Q])]
    dt={20:9,22:13}[m]
    u=odd(X[:,P],seed,dt,32,8);v=odd(X[:,Q],seed+1,dt,32,8)
    y1,y2,s=compatible(u[3],v[3],m)
    left,f=finish(X[:,P],u,s,y1,fan,P+Q[:2]);right,g=finish(X[:,Q],v,s,y2,fan,Q)
    left['pairs'].append((xor(fan,s),y1,y2<<5,f,g))
    left.update(joined_mask=s,joined_y=y1,joined_z=y2,search_seed=seed)
    return [left,right]
def joint(x,y,opts):
    join,seed,trial,late,_=opts
    X,idx,fan=coeffs(x,y)
    first=front(X,fan,join,seed)
    last=group(X,G555[2],fan,{20:8,22:12}[len(fan)],trial)
    return first+[dict(last,late=late)]
from leaders import (_span,_add,_solve,_lookup,_intersect_spans,_choose_phi_184,_measure_185,_terminal_185,_steer_call)
def wire(j):return 17+7*(j-30) if j>=30 else 11+(j//6)*7+j%6
def factors(m,live):
    for x in live:
        if x&m==x and x^m in live:return x,x^m
    raise ValueError((m,list(live)))
def capacity(groups,extra=0):
    return [82-sum(c.bit_count()>1 for c in b['cols'])+extra for b in groups]
def chunks(pairs,base,cap,rng):
    # Every block must fit the current high register INCLUDING the permanent columns.
    def make(seq):
        Z=_span(base);q=[];left=[]
        for i in seq:
            p=pairs[i];T=Z.copy();_add(T,p[3]);_add(T,p[4])
            if len(T)<=cap:Z=T;q.append(p)
            else:left.append(p)
        return q,left
    n=len(pairs);seq=list(range(n))
    if cap>=92:return [pairs]
    for j in range(90):
        if j:rng.shuffle(seq)
        a,b=make(seq)
        if not b:return [a]
        if len(_span(base+[v for p in b for v in p[3:]]))<=cap:return [a,b]
    # Three-block fallback for a full-width group.
    out=[]
    while seq:
        a,b=make(seq);assert len(a)
        out.append(a);seq=[pairs.index(p) for p in b]
    return out
def rot(x,checks):
    a=x.copy()
    for j,S in checks:
        assert j in list(bits(S))
        for i in bits(S^(1<<j)):a[:,j]^=a[:,i]
    return a
def highset(x,y,use_gauge,checks):
    d=dbits(x^y);p=dbits(x);a=np.arange(1473)//16
    base={128:(1<<93)-1}
    for b in range(7):base[4+b]=pack((np.arange(93)>>b)&1)
    # B0 starts with zero payload. G is itself an OUTPUT on this transition.
    if not use_gauge:
        assert not x.any() and not checks
        assert np.array_equal(gd(y),gd(y[::16])[a])
    else:assert np.array_equal(gd(x),gd(y))
    if use_gauge:
        bank=8 if use_gauge=='toggle' else 16
        assert np.array_equal(gd(x),gd(x[::bank])[np.arange(len(x))//bank])
        for j in range(5):base[17+7*j]=pack(gd(x[::16,j]))
    t=rot(d,checks);z=rot(p,checks)
    for j,S in checks:
        assert not t[:,j].any() and np.array_equal(z[:,j],z[::16,j][a])
        base[wire(j)]=pack(z[::16,j])
    assert len(_lookup(base,(1<<92)-1))==len(base)
    return base,t
def assemble(x,y,groups,k,seed=84,use_gauge=True,checks=(),label='staged',special=None):
    t0=time.time();base,d=highset(x,y,use_gauge,checks); rng=np.random.default_rng(seed)
    MA=(1<<92)-1;free=[v&MA for v in base.values()]
    q=base.copy();events=[];costs=[];reserved=set();full=(1<<93)-1;ns=len(base)
    hist=list(q.values());Lmask=0
    toggle=use_gauge=='toggle'
    frozen=[];given={w:v for w,v in base.items() if w==128 or w<11}
    gw=[17+7*j for j in range(5)]
    if toggle:
        assert not checks and not special
        frozen=[pack(gd(x[0:1472:16,j])^gd(x[8::16,j])) for j in range(5)]
        assert len(_span(free+frozen))==18
        q=given.copy()
    # For the masked-syndrome experiment, reserve one clean wire, d=u.D.
    # It collects only linear fanout when u annihilates each mixed output mask.
    if special:
        u,target,low_piece,high_piece=special
        assert not checks and not ((target&u).bit_count()&1)
        assert not any((p[0]&u).bit_count()%2 for z in groups for p in z['pairs'])
        assert all(m.bit_count()<=2 for m in bits(low_piece))
    def alloc():
        return next(v for v in range(46,127 if special else 128) if v not in q and v not in reserved)
    def create(a,b,val):
        w=alloc();q[w]=val;events.append(('new',w,a,b,len(hist)));hist.append(val)
    def release(keep):
        phi=_choose_phi_184([v&MA for v in q.values()],keep,free+frozen,92)
        hits=[w for w,v in q.items() if (v&phi).bit_count()%2]
        assert hits and min(hits)>=46
        w=hits[0]
        for j in hits[1:]:q[j]^=q[w];events.append(('C',w,j))
        events.append(_measure_185(q,w,93))
    def steer(want,cap):
        assert len(_span(want+(free+frozen if len(q)>=ns and not (toggle and gw[0] not in q) else [])))<=cap
        while True:
            live=[v&MA for v in q.values()];B=_span(live)
            need=[v for v in want if _add(B,v) is None]
            if not need:break
            if len(q)>=cap:release(_intersect_spans(live,free+want,92))
            got=_steer_call(92,q,need,rng,250000,1,1)
            if got is None:got=_steer_call(92,q,need,rng,3000000,1,0)
            assert got is not None,('steering',len(q),len(need))
            create(*got[:3])
    def toggle_wires():
        z={w:v for w,v in q.items() if w not in gw}
        B=_lookup(z,MA);controls=[_solve(B,v) for v in frozen]
        assert all(w is not None for w in controls)
        events.append(('toggle',controls))
    if toggle:
        # Construct the 87-dim complement of the five low-half gauge words.
        # It contains all five differences. Their value on the tail is immaterial as b=0 there.
        T=_span(free+frozen);complement=frozen.copy()
        for i in rng.permutation(92):
            if _add(T,1<<int(i)) is None:complement.append(1<<int(i))
        assert len(complement)==79
        steer(complement,87);assert len(q)==87
        toggle_wires();q.update({w:base[w] for w in gw})
        assert len(_lookup(q,MA))==92
    # Track product residues on both axes at legal cells. A separate binary decoder proves the result.
    lo=[pack(v) for v in d[:16].T];hi=[pack(v) for v in d[::16].T]
    if not use_gauge:
        assert k==0
        hi.extend(pack(v) for v in gd(y[::16]).T)
        lo.extend([0]*5)
    def event_product(p,B,cols):
        s,yv,zv,f,g=p
        if checks:
            for j,S in checks:
                if ((s&S).bit_count()&1) ^ ((s>>j)&1):s^=1<<j
            assert not any(s>>j&1 for j,_ in checks)
        wf,wg=_solve(B,f),_solve(B,g)
        assert wf is not None and wg is not None
        F=G=0
        for w in bits(wf):F^=q[w]
        for w in bits(wg):G^=q[w]
        assert F&MA==f and G&MA==g
        l1=xor([tt(i) for i in cols],yv);l2=xor([tt(i) for i in cols],zv)
        assert not (F|G|l1|l2)&1
        for j in bits(s):lo[j]^=l1&l2;hi[j]^=F&G
        events.append(('pair',s,wg,wf,yv,zv))
    def begin(cols):
        nonlocal Lmask
        L={1<<i:i for i in range(4)};build=[]
        for u in cols:
            assert u.bit_count()==1 or not (Lmask>>u)&1
            Lmask|=1<<u
            if u not in L:
                a,b=factors(u,L);w=alloc();reserved.add(w)
                build.append((L[a],L[b],w));L[u]=w
        events.append(('start',cols,build,[L[c] for c in cols]))
        return build
    def finish(build):
        events.append(('end',build));reserved.clear()
    for z,cap in zip(groups,capacity(groups,ns-int(bool(special)))):
        cols=z['cols'];ps=z['pairs'];begin_hi=len(hist)
        if z.get('late') is not None and cap<92:
            # At four low products the high register has one extra slot. Emit
            # every pair independent of the deferred monomial before building it.
            late=z['late'];early=[p for p in ps if not ((p[1]|p[2])>>late)&1]
            rest=[p for p in ps if ((p[1]|p[2])>>late)&1]
            assert len(q)==92 and cap==90 and cols==[5,6,9,10,15]
            assert len(_span(free+frozen+[v for p in rest for v in p[3:]]))<=cap
            order=[i for i in range(5) if i!=late]+[late]
            order=sorted(order[:-1],key=lambda i:cols[i].bit_count())+[late]
            c1=[cols[i] for i in order[:-1]]
            release([v for p in early for v in p[3:]])
            build=begin(c1);B=_lookup(q,MA)
            for s0,yy,zz,ff,gg in early:
                remap=lambda m:sum(((m>>i)&1)<<j for j,i in enumerate(order[:-1]))
                event_product((s0,remap(yy),remap(zz),ff,gg),B,c1)
            want=[v for p in rest for v in p[3:]]
            keep=_intersect_spans([v&MA for v in q.values()],free+frozen+want,92)
            release(keep)
            L={1<<i:i for i in range(4)}
            L.update(dict(zip(c1,[w for a,b,w in build])))
            mon=cols[late];a,b=factors(mon,L);w=alloc();reserved.add(w);L[mon]=w
            last=(L[a],L[b],w);build=build+[last]
            Lmask|=1<<mon
            events.append(('start',cols,[last],[L[c] for c in cols]))
            steer(want,cap)
            B=_lookup(q,MA)
            for p in rest:event_product(p,B,cols)
            finish(build)
            costs.append(dict(cols=cols,capacity=[91,90],blocks=[len(early),len(rest)],writes=len(ps),high=len(hist)-begin_hi,low=5,d=z['codim'],delayed=mon))
            continue
        blocks=chunks(ps,free+frozen,cap,rng)
        want=[v for p in blocks[0] for v in p[3:]]
        while len(q)>cap:
            release(_intersect_spans([v&MA for v in q.values()],free+want,92))
        build=begin(cols)
        for block in blocks:
            want=[v for p in block for v in p[3:]]
            steer(want,cap)
            B=_lookup(q,MA)
            for p in block:event_product(p,B,cols)
        finish(build)
        costs.append(dict(cols=cols,capacity=cap,blocks=[len(b) for b in blocks],writes=len(ps),high=len(hist)-begin_hi,low=len(build),d=z['codim']))
    assert Lmask==65534
    # Complete the residual pure-high span, including the sole tail address.
    b={}
    for i,v in enumerate(hist):_add(b,v,1<<i)
    extra=0
    while any(_solve(b,v) is None for v in hi):
        if len(q)==ns+82-int(bool(special)):release(free)
        pool=list(q)[1:]
        for trial in range(3000):
            a=g=0
            for w in pool:
                c=int(rng.integers(4));a^=(c&1)<<w;g^=(c>>1)<<w
            F=G=0
            for w in bits(a):F^=q[w]
            for w in bits(g):G^=q[w]
            if _add(b,F&G,1<<len(hist)) is None:create(a,g,F&G);break
        else:raise AssertionError('high completion')
        extra+=1
    if toggle:
        toggle_wires()
        for w in gw:del q[w]
    terminal=_terminal_185(given if toggle else base,q,93);assert terminal is not None
    hfan=[0]*len(hist);lfan=[0]*16
    anf={}; 
    for mon in range(16):_add(anf,tt(mon),1<<mon)
    for j in range(len(hi)):
        for i in bits(_solve(b,hi[j])):hfan[i]|=1<<j
        for i in bits(_solve(anf,lo[j])):lfan[i]|=1<<j
    # The low and high axes include the same intercept.
    bld=km.InvolutionBuilder();bld.emit_gauge_conjugation()
    def rotate(rows):
        for j,S in rows:
            for i in bits(S^(1<<j)):bld.add('CX',wire(i),wire(j))
    rotate(checks)
    def fan(w,s):
        if special and (s&u).bit_count()%2:
            if w==128:bld.add('X',127)
            else:bld.add('CX',w,127)
        for j in bits(s):
            if w==128:bld.add('X',wire(j))
            else:bld.add('CX',w,wire(j))
    for i,w in enumerate(base):
        if not toggle or w not in gw:fan(w,hfan[i])
    first_toggle=True;low_sent=set()
    if special:
        # q contains the terminal high functions. Express g(h) using their
        # linear and quadratic products, then handle the degree <= 2 low ANF.
        tmp=dict(q);tmp[127]=high_piece
        repair=_measure_185(tmp,127,93)[2]
        for mon in bits(low_piece):repair.append(tuple(bits(mon)) or (128,))
        events.append(('masked',repair))
    for ev in events+terminal:
        typ,*op=ev
        if typ=='new':
            w,a,g,i=op
            assert bld.emit_product_to_target(list(bits(a&((1<<128)-1))),a>>128,list(bits(g&((1<<128)-1))),g>>128,w)==1
            fan(w,hfan[i])
        elif typ=='start':
            cols,build,lw=op
            for a,g,w in build:bld.add('CCX',a,g,w)
            for m,w in zip(cols,lw):
                if m not in low_sent:fan(w,lfan[m]);low_sent.add(m)
        elif typ=='end':
            for a,g,w in reversed(op[0]):bld.emit_hmr_and_repair(w,[(a,g)])
        elif typ=='pair':
            s,A,B,Y,Z=op
            U=list(bits(A&((1<<128)-1)))+[lw[j] for j in bits(Y)]
            V=list(bits(B&((1<<128)-1)))+[lw[j] for j in bits(Z)]
            bld.emit_product_fanout_inplace(U,A>>128,V,B>>128,[wire(j) for j in bits(s)])
        elif typ=='toggle':
            for j,g in enumerate(op[0]):
                assert bld.emit_product_to_target([3],0,list(bits(g&((1<<128)-1))),g>>128,gw[j])==1
            if first_toggle:
                for i,w in enumerate(base):
                    if w in gw:fan(w,hfan[i])
            first_toggle=False
        elif typ=='masked':
            # Conjugate the parity into an actual pivot which is disjoint from target.
            # u.target=0 implies a pivot outside target need not exist in this
            # representation. Use CNOTs to move fanout to the parity basis too.
            j=next(bits(u));p=wire(j)
            for i in bits(u^(1<<j)):bld.add('CX',wire(i),p)
            bld.emit_product_fanout_inplace([p],0,[127],1,[wire(i) for i in bits(target&~(1<<j))])
            for i in bits(u^(1<<j)):bld.add('CX',wire(i),p)
            bld.emit_hmr_and_repair(127,op[0])
        elif typ=='C':bld.add('CX',*op)
        elif typ=='M':bld.emit_hmr_and_repair(*op)
        else:raise ValueError(typ)
    rotate(reversed(checks));bld.emit_gauge_conjugation()
    writes=sum(len(z['pairs']) for z in groups)+int(bool(special))
    stats=dict(k=k,mode=label,stages=costs,W=writes,hi=len(hist)-ns+10*toggle,lo=11,conjugation_ccx=10*toggle,ccx=bld.ccx_count,hmr=bld.next_bit,
        n_extra_93=extra,high_history_rank=len(b),free_high=ns,checks=checks,use_gauge=use_gauge,seed=seed,
        quad_rank=len(_span(list(base.values())+[a&b for a,b in itertools.combinations(base.values(),2)])),
        fan_weights=[p[0].bit_count() for z in groups for p in z['pairs']],elapsed_s=round(time.time()-t0,3))
    assert bld.ccx_count==writes+len(hist)-ns+11+10*toggle
    return bld.ops,stats

