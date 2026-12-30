# SPDX-License-Identifier: Apache-2.0
"""Shared gate helpers extracted from paircost/{streaming,compact,whole}.py.
This build has no dependency on the previous pair coefficients or phase fit.
"""
from pathlib import Path
import hashlib, json, struct
import numpy as np
from primitives import Tape, K, NW, ONE, plus, dirty, fan, anf, lookup, add_mod, add0
from front import front_start
from bm import mainstage
import idle,pairroute
from logic import plain
from binary import encode
from audit_cost import count
from exception import offset
from screen import N

HERE=Path(__file__).resolve().parent
X=list(range(22))


def cost_partition(n,lo):
    return (1<<lo)-1-lo+max(0,n-lo-1)

def groups(v):
    # Row-basis Gaussian decomposition. Every direction needs at most one
    # product with the current prefix, no matter how many outputs use it.
    basis={};combo=[]
    for j,w in enumerate(v):
        while w:
            k=w.bit_length()-1
            if k not in basis:basis[k]=[w,[]]
            m,x=basis[k];x.append(j);w^=m
    return list(basis.values())

def xag(c,x,y,vals,release=False,lo=None):
    """Compute XOR lookup or HMR-uncompute it with branch-complete signs."""
    n=len(x);assert len(vals)==1<<n
    if lo is None:
        lo=max(k for k in range(1,n+1) if cost_partition(n,k)<=len(c.free))
    assert 1<=lo<=n and cost_partition(n,lo)<=len(c.free)
    ms=[c.hmr(w) for w in y] if release else None
    mask=(1<<len(y))-1
    vs=[v&mask for v in anf(vals)]
    ls={1<<i:w for i,w in enumerate(x[:lo])};keep=[]
    for k in range(1,1<<lo):
        if k not in ls:
            b=k&-k
            a,z=ls[b],ls[k-b]
            ls[k]=c.and_compute(a,z)
            keep.append((a,z,ls[k]))
    low=[ls[i] for i in range(1,1<<lo)]
    def linear(w,pat):
        for i,z in enumerate(y):
            if pat>>i&1:
                if release:
                    if w is None:c.neg(ms[i])
                    else:c.z(w,ms[i])
                else:c.xor(z,ONE if w is None else w)
    linear(None,vs[0])
    for i,w in enumerate(low):linear(w,vs[i+1])
    def walk(k,s,t):
        base=k<<lo
        linear(s,vs[base])
        for pat,ids in groups(vs[base+1:base+(1<<lo)]):
            a=low[ids[0]]
            for j in ids[1:]:c.cx(low[j],a)
            targets=[w for i,w in enumerate(ms if release else y) if pat>>i&1]
            if release:
                for m in targets:c.cz(s,a,m)
            else:fan(c,targets,[s,a],[])
            for j in ids[1:]:c.cx(low[j],a)
        for i in range(t,n-lo):
            start=base+(1<<(i+lo))
            if not any(vs[start:]):continue
            u=c.and_compute(s,x[i+lo])
            walk(k+(1<<i),u,i+1)
            c.and_erase(s,x[i+lo],u)
    for i,w in enumerate(x[lo:]):walk(1<<i,w,i+1)
    for a,z,t in reversed(keep):c.and_erase(a,z,t)

def xor_fn(c,src,dst,table):
    # For sufficient clean scratch use an XOR-AND factorization of all
    # quadratic residuals. Otherwise the reversible shared ANF compiler wins.
    choices=[]
    def attempt(fn):
        at=len(c.ops);state=c.free[:];peak=c.stage_peaks[c.tags[-1][1]];pk=c.peak
        fn()
        seq=c.ops[at:];del c.ops[at:]
        choices.append((c.toffolis_exp(seq),len(seq),seq,c.stage_peaks[c.tags[-1][1]],c.peak))
        assert set(c.free)==set(state)
        c.free=state;c.stage_peaks[c.tags[-1][1]]=peak;c.peak=pk
    n=len(src)
    attempt(lambda:lookup(c,src,dst,table))
    if n<=8:
        for lo in range(1,n+1):
            if cost_partition(n,lo)<=len(c.free):attempt(lambda:xag(c,src,dst,table,lo=lo))
    # Also try a change to complemented high digits and a folded coordinate
    # frame. These are inexpensive on the arithmetic benchmark.
    def changed(piv,neg,fold):
        at=len(c.ops)
        for i in range(n):
            if neg>>i&1:c.x(src[i])
        for i in range(n):
            if fold>>i&1:c.cx(src[piv],src[i])
        undo=c.mirror(c.ops[at:])
        vs=[table[(i^(fold if i>>piv&1 else 0))^neg] for i in range(1<<n)]
        lookup(c,src,dst,vs)
        c.ops.extend(undo)
    if n>2:
        for neg in [0,(1<<n)-1]:
            for fold in [0,(1<<(n-1))-1]:
                if neg or fold:attempt(lambda:changed(n-1,neg,fold))
    _,_,best,peak,pk=min(choices,key=lambda a:a[:2])
    c.ops.extend(best);c.stage_peaks[c.tags[-1][1]]=peak;c.peak=pk

def add_unsigned(c,src,target,table,limit):
    # Compute only live columns. Negative summands have been turned into
    # subtractions in the surrounding complement frame.
    assert min(table)>=0
    hi=min(len(target),int(max(table)).bit_length())
    while hi>0:
        lo=max(0,hi-limit)
        v=(table>>lo)&((1<<(hi-lo))-1)
        if lo==len(target)-1:
            xor_fn(c,src,target[lo:],v)
        elif max(v):
            word=c.alloc(hi-lo);at=len(c.ops)
            xor_fn(c,src,word,v)
            undo=c.mirror(c.ops[at:])
            add_mod(c,word,target[lo:])
            c.ops.extend(undo)
            c.free_(word)
        hi=lo

def plus_one(c,tgt):
    if len(c.free)>=2 and NW.plan(max(0,len(tgt)-2),len(c.free))[0] is not None:
        plus(c,[ONE],tgt)
    else:
        w=c.alloc()[0];c.x(w);add_mod(c,[w],tgt);c.x(w);c.free_([w])

def ctrl_poly(c,src,pol,ctl,dst):
    t=c.alloc()[0];plain(c,t,src,pol)
    c.ccx(t,ctl,dst)
    m=c.hmr(t);c.free_([t])
    plain(c,None,src,pol,phase=m)

def top(c,U,V,F,coeff):
    # With the new unsigned controls there is no constant shift, no parity
    # adjustment of the low numerator bit, and no aliased selector at phase 11.
    orig=idle.TAPS
    try:
        idle.TAPS={}
        reg,finish=mainstage(c,U,V,F,coeff)
    finally:idle.TAPS=orig
    fixed=[i for i,o in enumerate(c.ops) if o[0]=='ZP' and o[2]==1<<62]
    assert len(fixed)==1
    i=fixed[0]
    assert c.ops[i-1]==c.ops[i+1] and c.ops[i-1][0]=='X'
    # Keep the stage offsets intact by replacing the constant Clifford by I.
    c.ops[i]=('ZP',c.ops[i][1],0,None)
    return reg,finish

def front(c):
    pre=Tape(36);pre.variant='root'
    F,dd,v=front_start(pre)
    assert dd+v==X
    j,=[i for i,op in enumerate(pre.ops) if op[0]=='ZP']
    w=pre.ops[j][1];assert pre.ops[j-1]==pre.ops[j+1] and pre.ops[j-1][0]=='X'
    pre.ops[j-1:j+2]=[('ZP',w,1<<61,None)]
    fixed=X+F+[pre.rare]
    perm=dict(zip(fixed+[w for w in range(36) if w not in fixed],range(36)))
    norm_rev=pre.rev(pre.ops)
    # No measured [k>=7] control in the new scale code.
    debt=pre.fold_e_phase
    norm_rev=[o for o in norm_rev if not(o[0] in ('Z','CZ') and o[-1]==debt)]
    nqubits=dict(X=1,Z=1,CX=2,CZ=2,CCZ=3,CSWAP=3,SWAP=2,CCX=3,ANDC=3,ANDE=3,HMR=1,CANDC=3,CANDE=3,ZP=1,PUSH=0,POP=0,BST0=0)
    boff=c.nbits;c.nbits+=pre.nbits
    def mapops(ops):
        for op in ops:
            if op[0] in ('BBEG','BEND'):continue
            n=nqubits[op[0]]
            targets=[perm[z] for z in op[1:1+n]]
            post=op[1+n:]
            if op[0]!='ZP':post=tuple(None if t is None else boff+t for t in post)
            yield (op[0],*targets,*post)
    return list(mapops(pre.ops)),list(mapops(norm_rev))

def verify(c,fit,numeric,n=2048):
    x=np.arange(1,n+1,dtype=np.int64)
    if n>256:x[256:]=np.random.default_rng(42).integers(1,N+1,n-256)
    k,q,p,u,y,r=numeric(x)
    w=pairroute.observable(y,k)
    expected=(w.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)
    for i,di in enumerate(fit['delta']):
        expected+=(((w>>i)&1)*di).astype(np.uint64)
    sim=K.Sim(n,c.cap,seed=1897);sim.set_word(X,x)
    start=sim.q.copy()
    sim.run(c.ops)
    diff=(sim.ang+(sim.sign.astype(np.uint64)<<63)-expected).view(np.int64)
    bad=np.flatnonzero(diff)
    print('sample',n,'data differences',int((sim.q!=start).sum()),'phase errors',len(bad),[(int(x[i]),int(diff[i])) for i in bad[:6]],flush=True)
    assert np.array_equal(sim.q,start) and not len(bad)

def emit(c,data,folder,fit):
    out=HERE/folder;out.mkdir(exist_ok=True)
    kmx=K.kmx_text(c,X)
    lines=[line for line in kmx.splitlines() if not (line.startswith('Z_POW') and line.endswith(' 0.0'))]
    kmx='\n'.join(lines)+'\n'
    path=out/'invsqrt.kmx'
    path.write_text(kmx,encoding='ascii',newline='\n')
    kmb=encode(kmx);(out/'invsqrt.kmb').write_bytes(kmb)
    n=struct.unpack_from('<I',kmb,20)[0]
    audit=count(path)
    assert n==c.cap and audit['expected']==c.toffolis_exp()
    assert audit['phases']['arbitrary']==33 and audit['phases']['direct_t']==1
    phase=fit['charge']
    data.update(q=n,expected_score=n*(audit['expected']+phase),phase=phase,margin=fit['min_slack'],audit=audit,operations=len(lines)-23,sha256=hashlib.sha256(kmb).hexdigest())
    (out/'cost.json').write_text(json.dumps(data,indent=2)+'\n')
    print('num ops',len(lines)-23,'A',audit['expected'],'phase',phase,'score',data['expected_score'],flush=True)
    return data
