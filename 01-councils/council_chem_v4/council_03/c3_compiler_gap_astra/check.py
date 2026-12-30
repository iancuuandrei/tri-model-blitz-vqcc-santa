# SPDX-License-Identifier: Apache-2.0
"""Council 3 seat 1. Windows CPU only. See REPORT.md for the constructions."""
import sys, os, json, time, hashlib, random, gzip, itertools, math
from pathlib import Path
import psutil
D=Path(__file__).resolve().parent
P=psutil.Process()
assert len(P.cpu_affinity())==1 and os.environ['CUDA_VISIBLE_DEVICES'] in ('','-1')
assert sys.flags.isolated and sys.dont_write_bytecode and Path.cwd()==D
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import numpy as np
ROOT=D.parents[3]
REF=ROOT/'sota_strike/chem_astra_gpu94_shl320_plsb_planted_sub243m'
SOURCE=REF.parent/'chem_astra89_certify_v7apex_267m_allgreen/release/submission.npz'
VER=ROOT/'data/official/verifiers/dfthcsos/scoreinfra'
SCHEMA=D.parents[1]/'DISCOVERY_ARCHIVE/SCHEMA.json'
sys.path[:0]=[str(REF),str(VER)]
import leader as l
import cache89, follower93 as f
from costs_prepare import SpinFreeData_V1
from gates77 import InvolutionBuilder
from columns93 import pack,unpack,bits,xor,mixes,colbasis,gd,dbits,ends
from leader import _add as add, _solve as solve, _span as span, _lookup as lookup, _gf2_nullspace as null
from itertools import combinations
sha=lambda b:hashlib.sha256(b).hexdigest()
A=1473
with np.load(SOURCE,allow_pickle=False) as data:
    aw=data['angle_words']
word_pin=sha(aw.tobytes())
assert word_pin=='e2260c4e92c1f3a6a17d0c42bedb13d9bb57d9448caa393a86aaefabdcc82f99'
assert aw.shape==(A,75) and aw.min()>=0 and aw.max()<128
aw=aw.astype('u1')
def batch(j,table=aw):
    out=np.pad(table,((0,0),(0,(-75)%j))).reshape(A,-1,j).transpose(1,0,2)
    return list(zip([np.zeros_like(out[0]),*out[:-1]],out))
def vec(q):return ((q[:,:,None]>>np.arange(7))&1).astype('u1').reshape(A,-1)
def rank(v):return len(span(pack(i) for i in v.T))


def prep38(k):
    opts=json.loads((REF/'schedules.json').read_text())['B'][k]
    if k==0:opts=json.loads((REF/'control/late/trials.json').read_text())[2]
    if k in (3,6,9):opts=json.loads((REF/f'control/new{k}.json').read_text())
    x,y=ends(aw,k)
    opt=opts['opts']
    if opts['m']==22:
        return f.joint(x,y,opt),opt
    a,b,c,d,seed,n,anc,start,lim,pool,cut=opt
    p=l.solve_m8_paired_planes(dbits(x^y),[],[d],a+7919*k,1,b,c)
    gauges=[pack(v) for v in gd(aw[::8,:5]).T]
    return (p,gauges),dict(sched_seed=seed,n_threads=1,n_pref_lock=n,n_keep_anc_override=anc,prefix_start=start,budget=lim,pairs_cached=p,verify=False,pool=pool,cut=cut,hop=opts.get('hop'))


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
HOPS={(1098,i):h for i,h in enumerate([9594197,2976509,7134864,3572441,3059863,3247974,1130921,268930,444297,78864,52215,16194,18880,26831,699,2716,112,12,86,230,18,19,17,62],68)}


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
def compiler(j,w,raw,out,base,events,pre=(),post=(),ccz=False):
    """Emit the actual logical gate stream from a selected live cache schedule.
    First pass fixes all pure-axis residues, second pass writes the gate operands.
    """
    M=1<<w
    H=1472//M
    hi=vals(raw[::M]);lo=vals(raw[:M])
    hist=list(base.values())
    q=base.copy()
    mon=[pack(np.arange(M)&i==i) for i in range(M)]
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
            g.add('CCX',low[a],low[b],c);fan(c,lf[t]);L+=1
        elif op=='clear':
            t=z[0];a,b=wires.pop(t)
            c=low.pop(t)
            if a in low and b in low:g.emit_hmr_and_repair(c,[(low[a],low[b])])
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
def b4cache(seed=143,omit=0,k=4,perm=(0,1,2,3)):
    x,y=ends(aw,k)
    base,d=f.highset(x,y,True,())
    X,ix,fan=f.coeffs(x,y)
    opts=json.loads((REF/'schedules.json').read_text())['B'][k]['opts']
    gg=axes(perm)
    gr=f.front(X,fan,0,opts[1],gg)+[f.group(X,gg[2],fan,12,seed)]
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


def b1circuit():
    k=1
    raw=dbits(aw[:,:5]^aw[:,5:10])
    ((pairs,dt),gg),opts=prep38(k)
    base=highbase(3,{17+i*7:v for i,v in enumerate(gg)},184)
    p=order_pairs(pairs,len(base),[projected(v,184) for v in base.values()],12,89+503)
    ev,st=b1cache(p,base,raw,k,1098,92,12)
    return emit38(1,raw,base,ev,st)
def expected(x,y):
    # Packed directed transitions. Bit i tests (i,x[i]); bit i+A tests (i,y[i]).
    addr=vals((np.arange(A)[:,None]>>np.arange(11))&1)
    addr=[v|v<<A for v in addr]
    left,right=vals(vec(x)),vals(vec(y))
    return addr+[a|b<<A for a,b in zip(left,right)],addr+[b|a<<A for a,b in zip(left,right)]
def replay(ops,orig,goal):
    q=orig+[0]*(128-len(orig))
    ones=(1<<(2*A))-1
    ph=[]
    for op,*z in ops:
        if op in ('CZ','Z','NEG','CCZ') and z[-1]>=len(ph):return 'outcome'
        if op=='CX':q[z[1]]^=q[z[0]]
        elif op=='CCX':q[z[2]]^=q[z[0]]&q[z[1]]
        elif op=='X':q[z[0]]^=ones
        elif op=='HMR':
            if z[1]!=len(ph):return 'outcome'
            ph.append(q[z[0]]);q[z[0]]=0
        elif op=='NEG':ph[z[0]]^=ones
        elif op=='Z':ph[z[1]]^=q[z[0]]
        elif op=='CZ':ph[z[2]]^=q[z[0]]&q[z[1]]
        elif op=='CCZ':ph[z[3]]^=q[z[0]]&q[z[1]]&q[z[2]]
        else:return 'illegal'
    if any(ph):return 'phase'
    if q[:11]!=goal[:11]:return 'selection'
    if q[11:len(orig)]!=goal[11:]:return 'word'
    if any(q[len(orig):]):return 'workspace'
    return 'ok'
def checktrace(ops,x,y):
    n=11+7*x.shape[1];width=n
    schema={'X':(1,0),'CX':(2,0),'CCX':(3,0),'HMR':(1,1),'NEG':(0,1),'Z':(1,1),'CZ':(2,1),'CCZ':(3,1)}
    counts=dict.fromkeys(schema,0)
    for op,*z in ops:
        lq,lb=schema[op]
        assert len(z)==lq+lb and len(set(z[:lq]))==lq
        assert all(isinstance(t,int) and 0<=t<128 for t in z[:lq])
        if lq:width=max(width,max(z[:lq])+1)
        if op=='HMR':assert n<=z[0] and z[-1]==counts['HMR']
        elif lb:assert 0<=z[-1]<counts['HMR']
        counts[op]+=1
    a,b=expected(x,y)
    assert replay(ops,a,b)=='ok',replay(ops,a,b)
    # Replay full mutated gate streams, including suffix faults and gate deletions.
    errors={}
    def reject(name,mut,orig=a):
        out=replay(mut,orig,b)
        assert out!='ok',name
        errors[name]=out
    for name,i in [('flip_address',10),('flip_low',11),('flip_last',n-1),('dirty_work',n)]:
        reject(name,ops+[('X',i)])
    for label,typ in [('missing_compute','CCX'),('missing_phase','CCZ' if counts['CCZ'] else 'CZ'),('missing_erase','HMR'),('missing_word_write','CX')]:
        for idx,e in enumerate(ops):
            if e[0]==typ and (typ!='CX' or 11<=e[-1]<n):
                out=replay(ops[:idx]+ops[idx+1:],a,b)
                if out!='ok':errors[label]=[idx,out];break
        else:raise ValueError(label)
    # Redirect a measurement onto another work wire, retaining a valid outcome id.
    i=next(i for i,e in enumerate(ops) if e[0]=='HMR')
    q=ops[i][1]
    for w in range(n,128):
        if q==w:continue
        outcome=replay(ops[:i]+[('HMR',w,ops[i][2])]+ops[i+1:],a,b)
        if outcome!='ok':
            errors['wrong_measurement_target']=[i,w,outcome]
            break
    assert len(errors)==9
    return dict(counts=counts,CCX=counts['CCX'],mean_magic=counts['CCX']+0.5*counts['CCZ'],q=width,
                n_gates=len(ops),directed=2*A,selection_unchanged=True,workspace_zero=True,Z_POW=0,
                HMR_residual=0,all_outcomes=True,mutations=errors,rejected=len(errors))


def tensor(d,w):
    M=1<<w
    t=mixes(d,M)
    ii,fan=colbasis(t)
    X=t[:1472,ii].reshape(1472//M,M,-1).copy()
    for b in range(w):
        a=np.arange(M)
        e=a[(a>>b)&1==1]
        X[:,e]^=X[:,e^(1<<b)]
    return X,ii,fan
def simple_pairs(X):
    """Odd-length groups couple two output columns through a shared fanout."""
    H,L,m=X.shape
    out=[]
    for j in range(0,m-1,2):
        u,v=(vals(X[:,:,b]) for b in [j,j+1])
        if L%2:
            out.append((3<<j,1,2,u[0],v[1]));u[1]^=v[1];v[0]^=u[0]
            I=[[1]+list(range(2,L)),[0]+list(range(2,L))]
        else:I=[list(range(L))]*2
        for arr,ls,s in [(u,I[0],1<<j),(v,I[1],2<<j)]:
            for a,b in zip(ls[::2],ls[1::2]):out.append((s,1<<a,1<<b,arr[a],arr[b]))
    if m%2:
        for i in range(0,L,2):
            out.append((1<<(m-1),1<<i,(1<<(i+1)) if i+1<L else 0,pack(X[:,i,-1]),pack(X[:,i+1,-1]) if i+1<L else 0))
    return out
def plane_group(X,cols,fan,seed,beam=4):
    Y=X[:,cols];H,L,m=Y.shape;dt=m//2+L-3;dt-=(dt-L*m)&1
    if L*m<=H-1:
        ps=simple_pairs(Y);codim=0
    else:
        try:
            ps,info=f.solve84(Y,list(range(dt,1,-2)),seed,beam,1)
            codim=info['codim']
        except ValueError:
            ps=simple_pairs(Y);codim=0
    return dict(cols=cols,pairs=[(xor(fan,s),a,b,F,G) for s,a,b,F,G in ps],codim=codim)
def raw47(j,d,base=None,pre=(),post=(),split='555',seed=111,ccz=False):
    """H=92+1 exact. Drop the high monomial supported on the singleton before mixed writes."""
    X,ix,fan=tensor(d,4)
    if base is None:base=highbase(4,{},92)
    first=11+7*j;avail=128-first
    columns=f.G555 if split=='555' else [list(range(1,9)),list(range(9,16))]
    groups=[plane_group(X,cols,fan,seed+i) for i,cols in enumerate(columns)]
    ev=[];q=base.copy()
    # High degree hierarchy on 0..92. Work on 0..91 first to make tail removable.
    mask=(1<<92)-1
    while len(q)<92:
        b=lookup(q,mask)
        for a,c in combinations(list(q)[1:],2):
            v=q[a]&q[c]
            if solve(b,v&mask) is None:
                t=first+len(q)-len(base)
                q[t]=v;ev.append(('new',t,1<<a,1<<c,v));break
        else:raise ValueError('high basis')
    B=lookup(q,mask)
    tail=first+92-len(base)
    assert tail<128
    Q=lookup(q)
    for a,c in combinations(list(q)[1:],2):
        v=q[a]&q[c]
        if solve(Q,v) is None:
            ev.extend([('new',tail,1<<a,1<<c,v),('M',tail,[(a,c)])]);break
    else:raise ValueError('high extension')
    for group in groups:
        cols=group['cols'];slots=list(range(tail,128))
        build=low_group(cols,slots)
        ev.extend(build)
        ev.extend(emit47pair(p,cols,B) for p in group['pairs'])
        ev.extend(finish_low(build))
    ev.extend(l._terminal_185(base,q,93))
    out=list(range(11,first))
    ops,meta=compiler(j,4,d,out,base,ev,pre,post,ccz)
    return ops,dict(meta,m=len(ix),split=split,codims=[g['codim'] for g in groups],tail_released=True,cache_evictions=0)

def gen38(j,d,seed,debug=False):
    """Complete arbitrary real repackings. Rank-one steering constrained to the span
    of requested high columns, followed by streaming one pair at a time."""
    raw,ii,fan=tensor(d,3)
    pairs=[(xor(fan,s),a<<1,b<<1,F,G) for s,a,b,F,G in simple_pairs(raw[:,1:])]
    pure=vals(d[::8])
    for s,a,b,F,G in pairs:
        for i in bits(s):pure[i]^=F&G
    base=highbase(3,{},184)
    start=11+j*7;cap=len(base)+128-start-4
    slots=list(range(start+4,128))
    low=[('low',3,1,2,start),('low',5,1,4,start+1),('low',6,2,4,start+2),('low',7,3,4,start+3)]
    ev=low[:];q=base.copy();rng=np.random.default_rng(seed)
    hist=span(base.values())
    def make(a,b,v):
        t=next(i for i in slots if i not in q)
        assert add(hist,v) is None
        ev.append(('new',t,a,b,v));q[t]=v
    # Public degree-2 anchor columns. Termination only uses HMR and Clifford corrections.
    rr=random.Random(243+seed)
    def draw(qw):
        return sum(1<<w for w in qw if w!=128 and rr.getrandbits(1))
    while len(q)<len(base)+17:
        a,b=draw(base),draw(base)
        v=flin(a,base)&flin(b,base)
        if solve(hist,v) is None:make(a,b,v)
    anchor=list(q.values())
    target=[v for p in pairs for v in p[3:]]
    full=target+pure+anchor
    # Fill just the needed high subspace where feasible, not an arbitrary 185-table.
    dim=len(span(full))
    assert dim>=157
    n=6
    while len(q)<cap:
        if len(q)<cap-2*n:
            if dim==185:
                a,b=draw(q),draw(q)
                v=flin(a,q)&flin(b,q)
                if solve(hist,v) is None:make(a,b,v)
                continue
            want=full
        else:want=target[:2*n]
        if debug and len(q)>=cap-2*n:timer(len(q),len(span(list(q.values())+want))-len(q))
        got=l._steer_call(185,q,want,rng,120000,1,0)
        if got is None:raise ValueError(('38 prefix',len(q),dim))
        make(*got[:3])
    pending=pairs;releases=0
    def drop(keep):
        nonlocal releases
        keep=l._intersect_spans(list(q.values()),anchor+keep,185)
        if len(keep)>=len(q):raise ValueError('capacity')
        phi=l._choose_phi_184(list(q.values()),keep,anchor,185)
        hits=[w for w,v in q.items() if (v&phi).bit_count()%2]
        t=hits[0];assert t in slots
        for j in hits[1:]:q[j]^=q[t];ev.append(('C',t,j))
        ev.append(l._measure_185(q,t,185));releases+=1
    while pending:
        b=lookup(q);after=[]
        for s,a,b2,F,G in pending:
            u,v=solve(b,F),solve(b,G)
            if u is not None and v is not None:ev.append(('pair',s,a,b2,u,v))
            else:after.append((s,a,b2,F,G))
        pending=after
        if not after:break
        need=[v for p in after for v in p[3:]]
        drop(need);b=lookup(q)
        goal=next(v for v in need if solve(b,v) is None)
        assert solve(hist,goal) is None
        got=l._steer_call(185,q,[goal],rng,10000,1,0)
        assert got
        make(*got[:3])
    extra=0
    for v in pure:
        if solve(hist,v) is not None:continue
        drop([])
        got=l._steer_call(185,q,[v],rng,10000,1,0)
        assert got
        make(*got[:3]);extra+=1
    term=l._terminal_185(base,q,185)
    if term is None:raise ValueError('38 terminal')
    ev.extend(term);ev.extend(finish_low(low))
    ops,meta=compiler(j,3,d,list(range(11,start)),base,ev)
    return ops,dict(meta,m=len(ii),seed=seed,split='38',cache_evictions=releases,rank_mixed_high=rank(raw[:,1:].reshape(len(raw),-1).T),target_dim=dim,completion=extra)


import io, collections
START=time.monotonic()
rows={}
families={}
def encode(z):return json.dumps(z,separators=(',',':'),default=lambda x:x.item()).encode('ascii')
def save(tag,x,y,built,kind='real'):
    ops,meta=built
    bs=encode(ops);digest=sha(bs)
    # Verify a decoder readback, not the emitter's internal representation.
    reread=json.loads(bs)
    rec=checktrace(reread,x,y)
    assert tag not in rows
    row=dict(k=int(tag.split('/')[-1]),J=x.shape[1],fixture=kind,sha256=digest,src=sha(x.tobytes()),dst=sha(y.tobytes()),**rec,plan=meta)
    rows[tag]=row
    archive.write(b'['+encode(tag)+b','+bs+b']\n')
    return row
def price(J,t):
    # #89 effective normalization is inferred from the supplied certified score.
    eff=267477822.73494348/((6439+2*3817)*405)
    z=SpinFreeData_V1(11,127,37,76,10,7)
    a,b=z.outer_state_prep_qubit_cost(),z.inner_state_prep_qubit_cost()
    costs=[z.outer_state_prep(),z.inner_state_prep(),z.givens_rotations()]
    persistent=a['persistent']+b['persistent'];temp=max(a['temporary'],b['temporary'])
    Q=persistent+7*J+max(temp,117-7*J)
    assert (costs,persistent,temp)==([335,4154,1950],83,287)
    return dict(Q=Q,CCX_pass=t,T_nl=sum(costs),T_total=sum(costs)+2*t,projected_score=eff*(sum(costs)+2*t)*Q,lambda_ref=eff)
def combine(label,j,ids,table,checks=0):
    bb=batch(j,table)
    assert len(bb)==len(ids)
    for k,(i,(x,y)) in enumerate(zip(ids,bb)):
        v=rows[i]
        assert v['src']==sha(x.tobytes()) and v['dst']==sha(y.tobytes()) and v['J']==j and k==v['k']
        assert v['HMR_residual']==0 and v['q']<=128 and v['rejected']>=6
    vals=[rows[i] for i in ids]
    assert all(r['counts']['CCZ']==0 for r in vals)
    ccx=sum(r['CCX'] for r in vals)
    families[label]=dict(**price(j,ccx),J=j,K=len(ids),verified_loaders=ids,counts=[r['CCX'] for r in vals],peak_Q_angle=max(r['q'] for r in vals),
        synthetic_checks_per_row=checks,padding=j*len(ids)-75,word_bytes_sha256=sha(table.tobytes()),directed=sum(r['directed'] for r in vals))
    timer(label,ccx,families[label]['projected_score'])
def exact_B():
    for j in (4,3):
        splits=['555','38'] if j==4 else ['555','87','38']
        bb=batch(j)
        for split in splits:
            label=f'real_j{j}_{split}'
            ids=[]
            for k,(x,y) in enumerate(bb):
                d=vec(x^y);tag=f'{label}/{k}'
                if split=='38':
                    for r in range(10):
                        try:built=gen38(j,d,134+k+501*r);break
                        except ValueError as ex:timer('retry',k,r,str(ex))
                    else:raise ValueError((j,k))
                else:built=raw47(j,d,split=split,seed=111+k)
                row=save(tag,x,y,built);ids.append(tag)
                assert row['plan']['m']==j*6
                if k%5==0:timer(tag,row['CCX'])
            combine(label,j,ids,aw)
        best=[min([f'real_j{j}_{s}/{k}' for s in splits],key=lambda t:rows[t]['CCX']) for k in range(len(bb))]
        combine(f'real_j{j}_best',j,best,aw)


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


FOLLOW=(4,5,7,8,10,11,13,14)

def random_checks(j,r):
    rng=np.random.default_rng(430+100*j+r)
    ls=[6*i+t for t in range(3) for i in range(j)]
    for _ in range(2000):
        m=np.zeros((r,6*j),dtype='u1')
        m[:,ls[:r]]=np.eye(r,dtype='u1')
        m[:,ls[r:]]=rng.integers(0,2,(r,len(ls)-r),dtype='u1')
        if all(rank(m[:,i*6:i*6+3])==3 for i in range(j)):break
    else:raise ValueError('checks')
    assert rank(m)==r
    return m,[(t,pack(row)) for t,row in zip(ls[:r],m)]
def pc(q):return ((q[:,:,None]>>np.arange(6))&1).astype('u1').reshape(A,-1)
def unpc(z,sgn):
    q=z.reshape(A,-1,6)@(1<<np.arange(6,dtype='u1'))
    return q^((q&32)<<1)^(sgn<<6)
def exposed(x,y,checks):
    j=x.shape[1];gx,gy=gd(x),gd(y)
    assert np.array_equal(gx,gy) and np.array_equal(gx,gx[::16][np.arange(A)//16])
    pre=gauged(j)
    words={17+7*i:pack(c) for i,c in enumerate(gx[::16].T)}
    d=vec(x^y)
    for i in range(j):d[:,7*i+6]^=d[:,7*i+5]
    for t,M in checks:
        w=7*(t//6)+t%6
        for b in bits(M^(1<<t)):
            s=7*(b//6)+b%6
            pre.append(('CX',11+s,11+w));d[:,w]^=d[:,s]
        g=pc(x)@unpack(M,j*6)&1
        assert not d[:,w].any() and np.array_equal(g,g[::16][np.arange(A)//16])
        words[11+w]=pack(g[::16])
    return d,highbase(4,words,92),pre,pre[::-1]
def follower5(x,y,k,m,first=False,checklist=()):
    import leaderplant94
    X,idx,fan=f.coeffs(x,y)
    assert len(idx)==m
    split='555' if m>=20 else '87'
    cols=f.G555 if split=='555' else [list(range(1,9)),list(range(9,16))]
    groups=[plane_group(X,c,fan,79+i+k) for i,c in enumerate(cols)]
    if not first and split=='555' and not checklist:
        pairs=groups[-1]['pairs']
        groups[-1]['late']=min(range(5),key=lambda j:sum((p[1]|p[2])>>j&1 for p in pairs))
    for s in range(8):
        try:
            if first:ops,st=leaderplant94.assemble(x,y,groups,k,590+s,False)
            else:ops,st=f.assemble(x,y,groups,k,590+s,True,checklist)
            break
        except (ValueError,AssertionError):
            if s>=1:groups[-1].pop('late',None)
    else:raise ValueError(('follower',k,m))
    meta={k:v for k,v in st.items() if k in ('hi','W','lo','seed','free_high','high_history_rank','stages')}
    return ops,dict(meta,m=m,split=split)
def fixture(j,r,n,plant=False):
    """High-only syndrome on n increments, or common endpoint syndrome on n batches.
    In both cases count the mixed-output checks of each constrained transition once."""
    rng=np.random.default_rng(32000+10*j+r)
    M,checks=random_checks(j,r)
    ref=batch(j);x0=np.zeros_like(ref[0][0]);g=gd(ref[0][1])
    s=rng.integers(0,2,(93,r),dtype='u1')[np.arange(A)//16]
    assert rank(s)==r
    table=[];control={}
    if plant:active=list(range(n))
    elif j==4:active=list(range(1,n+1))
    else:active=list(FOLLOW)
    assert len(active)==n
    for k,(x,y) in enumerate(ref):
        prev=table[-1] if table else x0
        if k in active:
            z=rng.integers(0,2,(A,6*j),dtype='u1')
            sigma=s if plant else rng.integers(0,2,(93,r),dtype='u1')[np.arange(A)//16]
            z[:,[i for i,_ in checks]]^=(z@M.T&1)^sigma
            assert np.array_equal(z@M.T&1,sigma)
            if not plant:z^=pc(prev)
            nxt=unpc(z,g)
            assert rank(mixes(vec(prev^nxt),16))==6*j-r
        elif j==4:
            # Rejoin the source at the first unrestricted batch; padding is the real last row.
            nxt=y
        else:
            assert k or not plant
            origin=k if not plant else (1,2,3,6,9,12,1)[k-n]
            lft,rgt=ref[origin];nxt=prev^lft^rgt
            control[k]=origin
            if plant and k==14:
                # A distinct full-rank delta. The additional address-linear word write is free.
                nxt=nxt.copy();nxt[:,0]^=(np.arange(A,dtype='u2')&1).astype('u1')
        if k not in active:assert rank(mixes(vec(prev^nxt),16))==6*j
        table.append(nxt)
    a=np.concatenate(table,axis=1)
    assert not a[:,75:].any()
    return a[:,:75],active,control,checks
def synth_B(leaders):
    descriptions={}
    for j,r,n in [(4,4,16),(4,6,16),(4,8,16),(4,8,8),(4,8,10),(4,8,12),(5,8,8),(5,10,8),(5,12,8)]:
        for plant in (False,True):
            label=f'syn_j{j}_r{r}x{n}_'+('plant' if plant else 'delta')
            table,active,control,checks=fixture(j,r,n,plant)
            ids=[]
            for k,(x,y) in enumerate(batch(j,table)):
                tag=f'{label}/{k}'
                if k not in active:
                    if j==4:
                        source=f'real_j4_555/{k}'
                        if rows[source]['src']==sha(x.tobytes()) and rows[source]['dst']==sha(y.tobytes()):
                            ids.append(source);continue
                        built=raw47(4,vec(x^y),seed=111+k)
                    else:
                        src=control[k];ops,meta=leaders[src]
                        if plant and k==14:ops=ops+[('CX',0,11)]
                        built=ops,dict(meta,real_delta=src)
                else:
                    # Reuse identical tested endpoints in the nested J4 r=8 prefixes.
                    key=(j,r,k,plant)
                    if key in descriptions:
                        ids.append(descriptions[key]);continue
                    if j==4:
                        args=(vec(x^y),) if not k else exposed(x,y,checks if plant else ())
                        split='555' if r==4 or not k else '87'
                        built=raw47(4,*args,split=split,seed=610+k)
                    elif plant and k:
                        built=raw47(5,*exposed(x,y,checks),split='555' if r<12 else '87',seed=610+k)
                    else:built=follower5(x,y,k,j*6-r,first=not k)
                    assert built[1]['m']==6*j-r
                    descriptions[key]=tag
                save(tag,x,y,built,'synthetic');ids.append(tag)
            combine(label,j,ids,table,r*n)
            families[label].update(checks=checks,planted=plant,active=active)


def hunt4(k,perm):
    x,y=ends(aw,k)
    X,ix,fan=f.coeffs(x,y)
    g=axes(perm)[2]
    base,d=f.highset(x,y,True,())
    free=[v&((1<<92)-1) for v in base.values()]
    for seed in range(40,400):
        try:group=f.group(X,g,fan,12,seed)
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

late_opts={4:(143,0),8:(155,0),11:(86,1),13:(170,2),14:(757,2)}
def real5():
    ids=[];leaders={};selected={}
    b0,tries=b0_tuned()
    save('b0_cubic/0',*ends(aw,0),b0['conditional'])
    assert 'chosen' in b0
    for k,(x,y) in enumerate(batch(5)):
        if k==0:built=b0['chosen']
        elif k==1:built=b1circuit()
        elif k in late_opts:built=b4cache(*late_opts[k],k)
        elif k in FOLLOW:
            for perm in [(0,2,1,3),(0,3,1,2),(2,0,3,1),(3,0,2,1)]:
                perm_opt=hunt4(k,perm)
                if perm_opt:
                    try:built=b4cache(*perm_opt,k,perm)
                    except (AssertionError,ValueError):continue
                    timer('late',k,perm,perm_opt)
                    break
            else:
                pp,op=prep38(k)
                ops,st=f.assemble(x,y,pp,k,op[-1],True)
                st.pop('elapsed_s',None);st.pop('fan_weights',None)
                built=ops,st
        else:
            pp,op=prep38(k)
            ops,st=cache89.compile_leader_38(aw,k,pp[1],**op)
            st.pop('elapsed_s',None);st.pop('fan_weights',None)
            built=ops,st
        if k not in FOLLOW:leaders[k]=built
        tag=f'real_j5/{k}';ids.append(tag)
        rr=save(tag,x,y,built);timer(tag,rr['CCX'])
        if k in FOLLOW:selected[k]=built
    combine('real_j5',5,ids,aw)
    return leaders,selected


def tri(k,depth):
    """4+3+4 pivot fiber. Ablate the rewiring alone on an identical partition."""
    x,y=ends(aw,k)
    base,d=f.highset(x,y,True,())
    X,idx,fan=tensor(d,4);m=len(idx)
    H=np.arange(92)
    A0=X[:,1,:].copy()
    v=np.zeros((12,8,m),dtype='u1')
    v.reshape(96,m)[:92]=A0
    for bit in (1,2,4):
        for i in range(8):
            if bit&i:v[:,i]^=v[:,i^bit]
    if depth:X[:,1,:]=v[H>>3,0]
    groups=[[1,2],[4,8,12,13,14],[3,7,11],[5,10,15],[6,9]]
    ev=[];q=base.copy();mask=(1<<92)-1
    while len(q)<92:
        b=lookup(q,mask)
        for a,c in combinations(list(q)[1:],2):
            h=q[a]&q[c]
            if solve(b,h&mask) is None:
                t=46+len(q)-len(base);q[t]=h;ev.append(('new',t,1<<a,1<<c,h));break
        else:raise ValueError('high basis')
    B=lookup(q,mask)
    tail=125
    for a,c in combinations(list(q)[1:],2):
        h=q[a]&q[c]
        if solve(lookup(q),h) is None:
            ev.extend([('new',tail,1<<a,1<<c,h),('M',tail,[(a,c)])]);break
    extra_counts=[]
    if depth:
        for t in range(1,8):
            mid=solve(B,pack(H&t==t))
            # CNOT can distribute the top-independent vector for free. Top=11
            # has middle values 0..3 only; coefficients t>=4 there are unconstrained.
            centered=v[:,t,:]^v[0,t,:]
            if t>=4:centered[-1]=0
            free_mask=xor(fan,pack(v[0,t,:]))
            ix,ff=colbasis(centered)
            extra=[]
            for b0,s0 in zip(ix,ff):
                r=pack(centered[H>>3,b0])
                assert 0<r<mask
                extra.append((solve(B,r),xor(fan,s0)))
            extra_counts.append(len(extra))
            ev.append(('mixed',tail,mid,extra,free_mask))
    for group in groups:
        pp=plane_group(X,group,fan,97)
        lo=low_group(group,[125,126,127])
        ev.extend(lo)
        ev.extend(emit47pair(p,group,B) for p in pp['pairs'])
        ev.extend(finish_low(lo))
    ev.extend(l._terminal_185(base,q,93))
    out=[11+7*(i//6)+i%6 for i in range(30)]
    ops,meta=compiler(5,4,d,out,base,ev,gauged(5),gauged(5))
    return ops,dict(meta,m=m,split='4+3+4' if depth else '4+7',nonlinear_fanouts=extra_counts,low_groups=groups)


def joint_rank(x,y):
    # Polynomials in selector and word bits of degree <=2, with no pure address terms.
    a=vals((np.arange(A)[:,None]>>np.arange(11))&1)
    w,v=vals(vec(x)),vals(vec(y))
    def polys(w):
        return w+[s&t for s,t in combinations(w,2)]+[s&t for s in w for t in a]
    left,right=polys(w),polys(v)
    # A joint column has delta in the high block and the forward value below it.
    # After elimination the low-only image is exactly the invariant values.
    z={}
    for s,t in zip(left,right):add(z,((s^t)<<A)|s)
    inv=[v[0] for p,v in z.items() if p<A]
    gauge=vals(gd(x)) if np.array_equal(gd(x),gd(y)) else []
    known=span([(1<<A)-1]+a+gauge+[s&t for s,t in combinations(a+gauge,2)])
    n=len(known)
    for t in inv:add(known,t)
    return dict(linear_invariants=len(w)-len(span(s^t for s,t in zip(w,v))),quadratic_columns=len(left),delta_rank=len(z)-len(inv),
                invariant_image_rank=len(inv),additional_quadratic_values=len(known)-n)
def symmetric_candidates(k):
    x,y=ends(aw,k)
    d=dbits(x^y)
    mixed=mixes(d,16);basis=null(mixed)
    a=vals(dbits(x));c=vals(d)
    mspan=span(vals(mixed));accepted=0;bydegree=[0]*5;hits=0
    pick=None
    for m in range(1,1<<len(basis)):
        u=xor(vals(basis.T),m)
        du=xor(c,u)
        assert du
        low=anf((du&65535)^((du&1)*65535),4)
        deg=max([i.bit_count() for i in bits(low)]+[0])
        bydegree[deg]+=1
        val=xor(a,u)&~du
        assert val==(xor(vals(dbits(y)),u)&~du)
        xmix=pack(mixes(unpack(val,A)[:,None],16)[:,0])
        inspan=solve(mspan,xmix) is not None
        hits+=inspan
        if deg<=2:
            accepted+=1
            if pick is None:
                ix,fan=colbasis(mixed)
                t=fan[0]
                hi=pack(unpack(du,A)[::16])
                pick=(u,t,low,hi,val)
    return pick,dict(k=k,mixed_checks=len(basis),tested=(1<<len(basis))-1,degree_hist=bydegree,eligible_CZ=accepted,masked_in_mixed_span=hits)
def masked(k,p):
    u,t,low,hi,val=p
    x,y=ends(aw,k)
    assert (u&t).bit_count()%2==0
    yy=y.copy()
    for b in bits(t):
        yy[:,b//6]^=unpack(val,A)*((1<<(b%6))*(3 if b%6==5 else 1))
    X,idx,fan=f.coeffs(x,yy)
    assert len(idx)==22
    gs=[plane_group(X,c,fan,89+i) for i,c in enumerate(f.G555)]
    for seed in range(89,96):
        try:
            ops,meta=f.assemble(x,yy,gs,k,seed,True,special=(u,t,low,hi))
            break
        except (ValueError,AssertionError):continue
    else:raise ValueError('masked')
    return ops,dict(hi=meta['hi'],W=meta['W'],lo=meta['lo'],word_mask=u,output_mask=t,symmetric_ones=val.bit_count(),stages=meta['stages'])

def ccz_probe(built):
    """Erase a low quadratic parent before its last cubic child; pay one CCZ_IF."""
    ops,meta=built
    for i,e in enumerate(ops[:-3]):
        if e[0]!='HMR' or ops[i+1][0]!='CZ' or e[2]!=ops[i+1][3]:continue
        p,q=sorted(ops[i+1][1:3])
        if p>=4 or q<46:continue
        for j in range(i+2,min(len(ops)-1,i+15),2):
            r=ops[j];z=ops[j+1]
            if r[0]!='HMR' or z[0]!='CZ' or r[2]!=z[3]:break
            if r[1]!=q:
                if q in z[1:3]:break
                continue
            if max(z[1:3])>=4 or p in z[1:3]:break
            new=ops[:i]+[('HMR',q,e[2]),('CZ',*z[1:3],e[2]),('HMR',e[1],e[2]+1),('CCZ',p,*z[1:3],e[2]+1)]
            for t in ops[i+2:j]:new.append((*t[:-1],t[-1]+1))
            new.extend(ops[j+2:])
            return new,dict(lifetime_reduced=q,former_child=i,former_parent=j)
    raise ValueError('no early erase')
def additional(selected,leaders):
    cc={};a={}
    for k,(x,y) in enumerate(batch(5)):
        real=leaders.get(k) or selected.get(k)
        stats=joint_rank(x,y)
        pick,measure=symmetric_candidates(k)
        if pick:
            tag=f'word_mask/{k}'
            v=save(tag,x,y,masked(k,pick))
            measure['controlled_ccx']=v['CCX']
        tag=f'early_cubic/{k}'
        v=save(tag,x,y,ccz_probe(real))
        measure.update(ccz_probe=v['mean_magic'])
        if k in (0,1,4):
            w=3 if k!=4 else 4
            d=vec(x^y);X,ii,_=tensor(d,w)
            full=1472//(1<<w)
            F=X[:,1:].reshape(full,-1)
            g=vals(gd(x[::1<<w])) if k else []
            base=highbase(w,{17+7*i:t for i,t in enumerate(g)},full)
            b=[projected(v,full) for v in base.values()]
            dim=len(span(b+vals(F)))
            r=rank(F.T)
            group_ranks=[rank(X[:,grp].reshape(full,-1).T) for grp in f.G555] if w==4 else [r]
            a[k]=dict(m=len(ii),high_axis_rank=r,span_including_free=dim,free=len(base),high_lower=dim-len(base),
                      low_decoder=(1<<w)-w-1,groups=group_ranks,writes_lower=sum((r0+1)//2 for r0 in group_ranks))
        cc[k]=dict(**stats,**measure)
        if k in (1,4):
            for depth in (False,True):
                tag=('triple' if depth else 'ablation')+f'/{k}'
                r=save(tag,x,y,tri(k,depth))
                timer(tag,r['CCX'])
        timer('sym',k,stats['additional_quadratic_values'],measure.get('controlled_ccx'))
    return cc,a


def stage0():
    """Choose a graph chart on the reachable words, independently of traversal direction.
    The secondary register is exactly zero after the first shear on both endpoints."""
    y=vec(aw[:,:5]);r=random.Random(92173)
    sub=[rank(y[i:i+16]) for i in range(0,A,16)]
    assert max(sub)<=16
    for attempt in range(4000):
        mat=unpack(r.getrandbits(21*14),21*14).reshape(14,21)
        x=y[:,:21]^((y[:,21:]@mat)&1)
        if all(rank(x[i:i+16])==sub[i//16] for i in range(0,A,16)):break
    else:raise ValueError('no injective chart')
    start=[('CX',32+i,11+j) for i in range(14) for j in range(21) if mat[i,j]]
    raw_borrow_fail=sum(1 for t in y[:,21:].T if t.any())
    # Synthesize all 14 simultaneous affine shears using only a partial high basis.
    xx=vals(x)
    for trial in range(20):
        q=highbase(4,{},92);plan=[]
        while len(q)<88:
            a,b=[sum(1<<j for j in q if j<128 and r.getrandbits(1)) for _ in range(2)]
            z=flin(a,q)&flin(b,q)
            if solve(lookup(q),z) is None:
                t=46+len(plan);q[t]=z;plan.append((a,b,t))
        S={}
        for w,z in q.items():
            lifted=pack(unpack(z,93)[np.arange(A)//16])
            for i,v in enumerate(xx):add(S,v&lifted,1<<(i*129+w))
        out=[solve(S,t) for t in vals(y[:,21:])]
        if None not in out:break
    else:raise ValueError('no restricted graph map')
    g=InvolutionBuilder()
    for a,b,t in plan:
        g.emit_product_to_target(list(bits(a)),0,list(bits(b)),0,t)
    for target,m in enumerate(out):
        for i in range(21):
            a=projected(m>>(i*129),129)
            g.emit_product_to_target(list(bits(projected(a,128))),a>>128,[11+i],0,32+target)
    for a,b,t in reversed(plan):
        g.emit_hmr_and_quad_phase(t,list(bits(a)),0,list(bits(b)),0)
    # The central loader uses the 14 newly clean public wires as the first 14 ancillas.
    # All HMRs still occur strictly on private workspace.
    middle,meta=raw47(3,x,split='555',seed=83)
    assert max(w for o,*z in middle for w in (z[:-1] if o in ('HMR','Z','CZ','NEG') else z))<127
    gates=[];n=0
    def append(block):
        nonlocal n
        for op,*z in block:
            if op=='HMR' and z[0]<46:
                t=z[0];assert 32<=t<46
                gates.extend([('CX',t,127),('CX',127,t)]);z[0]=127
            if op in ('HMR','Z','CZ','CCZ','NEG'):z[-1]+=n
            gates.append((op,*z))
        n+=sum(o[0]=='HMR' for o in block)
    append(start);append(g.ops)
    split=len(gates)
    # Explicit stage boundary verification on both endpoint words.
    zero=np.zeros_like(aw[:,:5]);goal=np.zeros_like(zero)
    goal[:,:3]=x.reshape(A,3,7)@(1<<np.arange(7,dtype='u1'))
    a,_=expected(zero,aw[:,:5]);b,_=expected(zero,goal)
    assert replay(gates,a,b)=='ok'
    append(middle)
    _,b=expected(zero,goal)
    assert replay(gates,a,b)=='ok'
    append(g.ops);append(start[::-1])
    return gates,dict(pivot_trials=attempt+1,design_trials=trial+1,design_rank=len(S),basis_high=len(q),graph_masks=out,chart=vals(mat),bank_ranks=sub,
                      zero_both_directions=True,dirty_without_chart=raw_borrow_fail,borrowed_qubits=14,stage_boundary=split,
                      clear_and_restore_each=g.ccx_count,primary=meta,primary_ccx=sum(o[0]=='CCX' for o in middle))


def file_sha(p):
    with open(p,'rb') as f0:return hashlib.file_digest(f0,'sha256').hexdigest()
def dump(path,ob):
    Path(path).write_text(json.dumps(ob,default=lambda x:x.item(),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def discovery():
    real=families['real_j5']
    return dict(discovery_id='D-CHEM-0032',
      title='Constrained high-address interpolation and deferred low monomials on FeMoCo76o113e',
      source_run='chem_v4_council/council_03/c3_compiler_gap_astra',
      status_tag='VERIFIED',parent_experiment_passed=False,
      hypothesis='An extra high-address column for the singleton at address 1472 is avoidable. The smaller J repackings and staged B0 borrowing might also reduce the score.',
      mechanism='Solve for a linear functional T on the complete banks that respects every known high wire and every residual, including products of the two T-evaluations. Place the high decoder inside this hyperplane. Delay low monomials until the remaining high columns admit a rank drop. Keep a terminal high combination in the quadratic span of the public controls and protected directions.',
      component='angle_compiler',
      requires=['#89 angle words', 'J=5 and the matching high-only sign chart', 'A=1473', 'Apache-2.0 #94 CPU plane and steering kernels'],
      provides=['replayable exact gate lists','one-column terminal interpolation','deferred 3/4/5 low schedule','bidirectional graph-chart borrowing demonstration'],
      incompatible_with=['assuming words start clean on the reverse pass','direct reuse of the J=5 gauge in the exact J=4 or J=3 repackings'],
      relaxes_assumptions=['independent final high decode','entire last low group resident together','extra terminal CCX whenever the original quadratic peeling stalls'],
      resource_delta=dict(CCX_pass_vs_89=real['CCX_pass']-3817,CCX_pass_vs_94=real['CCX_pass']-3812,
                          unchanged_Q=405,CCX_pass=real['CCX_pass'],projected_score=real['projected_score']),
      assumptions=['reachable endpoints at all 1473 valid rows','logical XOR/CX/CCX gates and ideal HMR outcomes','projected scores hold #89 normalization fixed'],
      evidence=['receipt.json','circuits.jsonl.gz','REPORT.md'],
      counterexamples=['The zero-input assumption fails on the reverse B0 endpoint.',
                       'Exact J=4 and J=3 both lose at fixed chemistry despite cheaper registers.',
                       'Reusing a mixed product in the tested three-factor implementation increased CCX.'],
      implementation_patch='check.py implements extension, b1cache, b4cache, b0_tuned, gen38, raw47, masked and stage0. No verifier edits.',
      reproduction_command=r'python -I -B ..\guard.py check.py',
      unresolved_questions=['Can a mixed-intermediate solver reduce the number of independent high columns needed by many shared planes?', 'Can guarded steering at prefix dimension 68 be amortized over the other leaders?', 'Can a bank chart be cleared for much less than two complete shears?'])
def record(stats,bounds):
    import jsonschema
    schema=json.loads(SCHEMA.read_bytes())
    jsonschema.Draft202012Validator.check_schema(schema)
    validator=jsonschema.Draft202012Validator(schema)
    disc=discovery();validator.validate(disc)
    dump('discovery.json',disc)
    validator.validate(json.loads(Path('discovery.json').read_bytes()))
    files=[SOURCE,SCHEMA,VER/'circuits.py',VER/'costs_prepare.py',D/'check.py',D.parent/'guard.py',D.parent/'limit.py',
           *(REF/n for n in ('leader.py','leaders.py','gates77.py','leader.dll','leader.cpp','planes89.dll','planes89.cpp','hybrid77.dll','hybrid77.cpp',
                           'follower93.py','columns93.py','leaderplant94.py','cache89.py','schedules.json','control/new3.json','control/new6.json','control/new9.json','control/late/trials.json'))]
    pins={str(p.relative_to(ROOT)):file_sha(p) for p in files}
    count=0;names=set()
    with gzip.open('circuits.jsonl.gz','rb') as fin:
        for line in fin:
            tag,gates=json.loads(line)
            assert sha(encode(gates))==rows[tag]['sha256'] and tag not in names
            names.add(tag);count+=1
    assert names==set(rows)
    totals=dict(traces=count,directed=sum(r['directed'] for r in rows.values()),mutation_rejections=sum(r['rejected'] for r in rows.values()),
                min_mutations=min(r['rejected'] for r in rows.values()),max_circuit_Q=max(r['q'] for r in rows.values()),
                conditional_CCZ_traces=sum(bool(r['counts']['CCZ']) for r in rows.values()),HMR_residual=0,Z_POW=0)
    assert totals['min_mutations']>=6 and totals['max_circuit_Q']<=128
    verify=dict(schema='2020-12',valid=True,sha256=file_sha('discovery.json'))
    env=dict(os=sys.platform,python=sys.version,affinity=P.cpu_affinity(),env={key:os.environ[key] for key in
            ('CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')},
            numpy=np.__version__,isolated=sys.flags.isolated,dont_write_bytecode=sys.dont_write_bytecode)
    res=dict(SPDX='Apache-2.0',source_word_sha256=word_pin,packed_word_sha256=sha(aw.tobytes()),source_pins=pins,discovery=verify,
             scope='VERIFIED via gate replay on the two required endpoint classes; all scores PROJECTED. No new official certification.',
             price_basis=dict(certified_89=267477822.73494348,original_pass=3817,T=[335,4154,1950],persistent=83,temporary=287,
                              lambda_eff_basis='inferred from #89 score, held fixed even for synthetic resource comparisons'),
             totals=totals,environment=env,gate_archive_sha256=file_sha('circuits.jsonl.gz'),
             gate_format='gzip JSONL [tag, gates]. Wires 0..10 select, then J words of 7 little-endian qubits. Last operand of HMR, NEG, Z, CZ, CCZ is a classical outcome. SHA256 is over compact JSON gates only.',
             families=families,word_controls=stats,rank_bounds=bounds,rows=rows)
    dump('receipt.json',res)
    res.update(peak_RSS_bytes=P.memory_info().peak_wset,elapsed_s=round(time.monotonic()-START,3))
    assert res['peak_RSS_bytes']<880_000_000 and 'torch' not in sys.modules
    dump('receipt.json',res)
    timer('complete',totals,res['peak_RSS_bytes'])
def main():
    global archive
    with gzip.GzipFile('circuits.jsonl.gz','wb',compresslevel=1,mtime=0) as archive:
        leaders,selected=real5()
        staged=stage0()
        timer('stage',save('stage_borrow/0',*ends(aw,0),staged)['CCX'])
        stats,bounds=additional(selected,leaders)
        exact_B()
        synth_B(leaders)
    record(stats,bounds)
if __name__=='__main__':main()

