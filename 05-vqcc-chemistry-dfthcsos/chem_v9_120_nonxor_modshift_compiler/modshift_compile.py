# SPDX-License-Identifier: Apache-2.0
"""Clean modular shifts, high-only function compiler, and identical replay wrappers.
A conjugation that is not XOR is a diagnostic only, never submission code."""
from audit120 import *
from native import Emit, ONE, each, linear
import compile_table as d
from functools import lru_cache
import itertools

def join(*stages):
    out=[]
    base=0
    for stage in stages:
        n=0
        for op in stage:
            if op[0] in ('HMR','Z','CZ','NEG'):
                out.append((*op[:-1],op[-1]+base))
                n+=int(op[0]=='HMR')
            else:out.append(op)
        base+=n
    return out

def shift(w,a,b):
    return ((w.astype('i4')+(a[np.arange(len(w))//16].astype('i4')<<(7-b)))&127).astype('u1')

def high_basis(e,alpha,b):
    """Make target columns linear combinations of a small live register.
    Exact cuts from #103 on a greedily expanded ANF scaffold. All births kept."""
    H=len(alpha)
    assert 65<=H<=100 and alpha.shape==(H,5)
    live={128:(1<<H)-1,**{4+i:packed((np.arange(H)>>i)&1) for i in range(7)}}
    stack=[]
    goals=[packed((col>>i)&1) for col in alpha.T for i in range(b)]
    rng=np.random.default_rng(120+b)
    # Bootstrap diagonals, then steer into the missing target subspace.
    mon={1<<i:4+i for i in range(7)}
    queue=iter(sorted((j for j in range(1,H) if j.bit_count()>1),key=lambda j:(j.bit_count(),j)))
    while True:
        S=d._lookup(live)
        T=S.copy()
        need=[x for x in goals if d._add(T,x) is None]
        if not need:break
        assert len(e.free)>b
        gap=H+2-2*len(live)-len(need)
        cand=d._steer_cut_call(H,live,need,rng,2048,1,z0_mask=0) if gap<=6 else None
        if cand:
            u,v,x=cand[:3]
        else:
            while True:
                j=next(queue)
                i=j&-j
                if j^i not in mon:continue
                q,t=mon[i],mon[j^i]
                x=live[q]&live[t]
                if d._solve(S,x) is None:break
            u,v=1<<q,1<<t
        w=e.scratch(u,v,'alpha')
        live[w]=x
        if not cand:mon[j]=w
        stack.append((w,u,v))
    a=[d._solve(S,x) for x in goals]
    assert all(v is not None for v in a)
    return [a[i*b:(i+1)*b] for i in range(5)],stack

def adder(e,targets,addends,subtract=False):
    """Mod 2**b. Carry = c XOR ((z XOR c) AND (a XOR c)).
    Consume high-to-low so every measured product has all controls intact."""
    if subtract:
        for t in targets:e.ops.append(('X',t))
    c0=0
    steps=[]
    for t,v in zip(targets[:-1],addends[:-1]):
        u=(1<<t)^c0
        v0=v^c0
        w=e.scratch(u,v0,'adder')
        # A linear change of basis is sufficient to represent c_next.
        steps.append((w,u,v0,t,v,c0))
        c0^=1<<w
    e.ops+=linear(c0^addends[-1],targets[-1])
    for w,u,v0,t,v,ci in reversed(steps):
        e.undo(w,u,v0)
        e.ops+=linear(ci^v,t)
    if subtract:
        for t in targets:e.ops.append(('X',t))

def alpha_layer(a,b,op):
    e=Emit()
    aa,stack=high_basis(e,a,b)
    for j in range(5):
        targets=list(range(11+j*7+7-b,18+j*7))
        if op=='xor':
            for t,v in zip(targets,aa[j]):e.ops+=linear(v,t)
        else:
            assert op in ('+','-')
            adder(e,targets,aa[j],op=='-')
    for w,u,v in reversed(stack):e.undo(w,u,v)
    assert len(e.free)==82
    return e.ops,dict(alpha=e.stats.get('alpha',0),adder=e.stats.get('adder',0))

def entry_mask(a,b):
    """XOR (-a) into the active lanes. Try the OR recurrence for affine a."""
    neg=(-a.astype(int))&((1<<b)-1)
    ops,n=alpha_layer(neg,b,'xor')
    if not n['alpha']:return ops,n
    e=Emit()
    aa,stack=high_basis(e,a,b)
    if stack:return ops,n
    for j in range(5):
        history=[]
        carry=0
        for i,v in enumerate(aa[j]):
            t=18+7*j-b+i
            e.ops+=linear(carry^v,t)
            if i==b-1:break
            if carry:
                q=e.scratch(carry,v,'alpha')
                history.append((q,carry,v))
                carry^=1<<q
            carry^=v
        for q,u,v in reversed(history):e.undo(q,u,v)
    alt=e.stats.get('alpha',0)
    return (e.ops,dict(alpha=alt,adder=0)) if alt<n['alpha'] else (ops,n)

def compile_transition(core,a_prev,a_next,b,first=False):
    """Implement exactly the requested permutation for general z, plus a
    correct zero boundary for the equal-shift construction. Verify before saving."""
    if first:
        assert np.array_equal(a_prev,a_next)
        pre,n=entry_mask(a_prev,b)
    else:pre,n=[],dict(alpha=0)
    sub,sc=alpha_layer(a_prev,b,'-')
    add,ac=alpha_layer(a_next,b,'+')
    return join(sub,pre,core,add),dict(sub=sc,add=ac,entry_xor=n['alpha'],core=sum(o[0]=='CCX' for o in core))

def alpha(A,b,mode,seed=120):
    H=(A+15)//16
    rng=np.random.default_rng(seed+A+100*b)
    if mode=='affine':
        # The first five high banks are untouched, including rows 0..75.
        V=rng.integers(0,1<<b,(4,5),dtype='u1')
        V[0]|=1
        a=np.zeros((H,5),dtype='u1')
        for i,col in enumerate(V):
            a[(np.arange(H)>>(3+i))&1==1]^=col
    else:
        assert mode=='perbank'
        a=rng.integers(0,1<<b,(H,5),dtype='u1')
        a[:5]=0
    return a

def negative_and_phase():
    test=[]
    # Exhaustive cross product of all b-bit addends and data, including
    # each possible spill, with each measurement outcome a formal variable.
    for b in (3,4,7):
        N=1<<(2*b)
        x=np.arange(N,dtype=np.int64)
        w0=np.zeros((N,5),dtype='u1')
        w0[:,0]=(x>>b)<<(7-b)
        for sub in (False,True):
            e=Emit()
            adder(e,list(range(18-b,18)),[1<<i for i in range(b)],sub)
            y=w0.copy()
            y[:,0]=(((x>>b)+(-1 if sub else 1)*(x&((1<<b)-1)))<<(7-b))&127
            expect=start(N,y,128,e.nb,False)
            final=play(N,128,e.nb,e.ops,start(N,w0,128,e.nb,False))
            assert matches(final,expect) and e.stats['adder']==b-1
            test.append(dict(b=b,subtract=sub,pairs=N,ccx=e.stats['adder'],phase_coefficients=e.nb))
    A=1501
    zero=np.zeros((94,5),dtype='u1')
    one=zero.copy();one[:,0]=1
    # Forward 0 -> 1, same circuit replay 1 -> 2, true inverse 1 -> 0.
    plus,_=alpha_layer(one,7,'+')
    minus,_=alpha_layer(one,7,'-')
    # Force every declared public wire to be counted even by sparse circuits.
    def circuit(ops):return km.Circuit.from_file(io.BytesIO(kc.encode_kmb(ops+[('X',45),('X',45)])),format='kmb')
    bad=circuit(plus)
    identity=circuit([])
    try:c.recover_words_from_circuits([identity]*14+[bad],num_vectors=A,num_angles=75,shots_per_address=12,seed=120)
    except c.InvalidCircuits as err:
        msg=str(err)
        assert 'reverse ANGLE_14' in msg,msg
    else:raise AssertionError('unequal-shift witness accepted')
    z=np.zeros((A,5),dtype='u1')
    x=shift(z,one,7)
    assert matches(play(A,128,30,minus,start(A,x,128,30,False)),start(A,z,128,30,False))
    return dict(adders=test,counterexample=msg,first_pass=1,replayed=2,true_inverse=0,peak_bytes=peak())

def checked_loader(core_kmb,X,Y,a_prev,a_next,b,*,method='conjugate',first=False,
                   tagged_previous=0,output=None,seed=120):
    """Compile and audit a physical base transition.

    core_kmb is the canonical 11+35-bit KMB XOR by X^Y. X,Y are A-by-5
    seven-bit arrays. Offsets have shape (ceil(A/16),5) and range [0,2**b).
    At the entry supply X=0 and a_prev=0. For a tagged input the base core
    must already toggle word_0 bit 0 at every address. The caller chooses
    'strict', 'conjugate', 'tagged_affine' or 'tagged_perbank'. Returns
    (canonical bytes, verification receipt). No file on a failed check.
    """
    assert b in (3,4,7)
    A=len(X)
    assert 1024<A<=1600
    def validate(u,shape,limit):
        v=np.asarray(u)
        if v.shape!=shape or v.dtype.kind not in 'ui' or v.min()<0 or v.max()>=limit:
            raise ValueError(f'expected unsigned values below {limit} with shape {shape}')
        return v.astype('u1')
    X,Y=[validate(w,(A,5),128) for w in (X,Y)]
    p,q=[validate(a,((A+15)//16,5),1<<b) for a in (a_prev,a_next)]
    if first and (X.any() or p.any()):raise ValueError('B0 must start at zero')
    x,y=shift(X,p,b),shift(Y,q,b)
    nq,nb,core=kc.decode_kmb(core_kmb)
    symbolic(core,nq,nb,X,Y,True,False)
    if method=='conjugate':
        if first:
            ops,info=compile_transition(core,q,q,b,first=True)
        else:
            replay=shift(shift(y,-p.astype(int),b)^X^Y,q,b)
            invalid=np.flatnonzero((replay!=x).any(axis=1))
            if len(invalid):
                raise ValueError(f'reverse replay fails at {len(invalid)} addresses, first {invalid[0]}')
            ops,info=compile_transition(core,p,q,b)
    elif method=='strict':
        from strict120 import strict_transition
        ops,info=strict_transition(core,X,Y,p,q,b)
    elif method in ('tagged_affine','tagged_perbank'):
        from variable120 import variable
        if tagged_previous not in (0,1) or not np.all((X[:,0]&1)==tagged_previous) or not np.all((Y[:,0]&1)==1-tagged_previous):
            raise ValueError('expected a uniform marker bit that toggles on every row')
        if b==7 and ((p[:,0]|q[:,0])&1).any():raise ValueError('marker would change under addition')
        p0,p1=(q,p) if tagged_previous else (p,q)
        ops,info=variable(core,p0,p1,b,method.split('_')[1])
    else:raise ValueError(method)
    raw=kc.encode_kmb(ops)
    if output is None:
        receipt=audit(raw,x,y,method,seed)
        receipt.update(components=info)
    else:
        dst=Path(output).resolve()
        if not dst.is_relative_to(ROOT) or dst.suffix!='.kmb':raise ValueError('use a KMB path under the project directory')
        if dst.exists() or dst.with_suffix('.json').exists():raise FileExistsError(dst)
        receipt=save(dst,raw,x,y,method,seed,components=info)
    return raw,receipt

if __name__=='__main__':
    r=negative_and_phase()
    for A,b,mode in itertools.product((1501,1588),(3,4,7),('affine','perbank')):
        a=alpha(A,b,mode)
        ops,m=alpha_layer(a,b,'+')
        H=len(a)
        N=H*16
        rng=np.random.default_rng(A+b)
        x=rng.integers(0,128,(N,5),dtype='u1')
        nq,nb,decoded=kc.decode_kmb(kc.encode_kmb(ops))
        assert matches(play(N,nq,nb,decoded,start(N,x,nq,nb,False)),start(N,shift(x,a,b),nq,nb,False))
        r[f'{A}_{b}_{mode}']=m|dict(Q=nq,ops=len(ops))
    print(r,peak())
    dump('proof.json',r)
