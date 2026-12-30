# SPDX-License-Identifier: Apache-2.0
# Modified for Astra 134. See NOTICE.
"""Astra 100. Two low bases for the D-CHEM-0032 staged terminal construction.
Uses the Astra 97 version of the Astra 96 compiler and Astra 93 plane solver.
"""
import random
import numpy as np
import council96 as c
import follower93 as f
import leader as l
from columns93 import bits, ends, xor

# All low functions are bitsets of ANF monomial indices. Bit zero denotes 1.
def mapped(pairs,basis):
    return [(s,xor(basis,a),xor(basis,b),F,G) for s,a,b,F,G in pairs]

def disjoint(X,fan,seeds):
    # The mixed coefficients at 9,11,13 vanish. These two sets are each
    # closed under Boolean multiplication, so pure low repair stays sparse.
    assert len(fan)==16 and not X[:,[9,11,13]].any()
    groups=[]
    for cols,seed in zip(([1,2,4,3,5,7],[8,6,10,12,14,15]),seeds,strict=True):
        g=f.group(X,cols,fan,4,seed)
        groups.append(mapped(g['pairs'],[1<<i for i in cols]))
    return groups,[[3,5,7],[6,10,12,14,15]]

def shifted(X,shifts):
    # Shear the first two linear low controls into selected later columns.
    # Applying the inverse shear to the two coefficient blocks preserves
    # the complete mixed tensor without changing the address or any word.
    P,Q,R=f.G555
    Y=X.copy()
    basis=[1<<i for i in range(16)]
    for j,w in zip(P[:2],shifts,strict=True):
        assert 0<=w<1024
        for bit in bits(w):
            a=(Q+R)[bit]
            Y[:,j]^=X[:,a]
            basis[a]^=1<<j
    return Y,basis

def rank20(X,fan,seeds,shifts,omit):
    assert len(fan)==20 and 0<=omit<4
    Y,basis=shifted(X,shifts)
    P,Q,R=f.G555
    front=f.group(Y,P,fan,10,seeds[0])
    assert front['matrix_rank']==90
    # Join the two rank-91 singleton writes with a common fanout. Only
    # linear controls from Q are needed during the final R stage.
    ylast=f.odd(Y[:,R],seeds[2],9,32,8)
    ymid=f.odd(Y[:,Q],seeds[1],9,32,8)
    yr,yq,s=f.compatible(ylast[3],ymid[3],20)
    last,F=f.finish(Y[:,R],ylast,s,yr,fan,R)
    mid,G=f.finish(Y[:,Q],ymid,s,yq,fan,Q)
    last['pairs'].append((xor(fan,s),yr,yq<<5,F,G))
    groups=[mapped(g['pairs'],[basis[i] for i in cols]) for g,cols in
            ((front,P),(mid,Q),(last,R+Q[:2]))]
    assert list(map(len,groups))==[45,45,46]
    return groups,[P[2:],Q[2:],[v for j,v in enumerate(R[:4]) if j!=omit]+[R[omit],15]]

def staged_pairs(block,fan,seed,dt):
    """Choose an independent span of paired products. Front-load products
    with no dependence on monomials 14 or 15, freeing both late wires.
    A pair (a,b) can share fanout s exactly if both a*s and b*s annihilate
    all selected null rows. Work directly in the 96-bit coefficient space.
    """
    assert block.shape==(92,6,16) and dt in (4,6)
    mat=block[1:].reshape(91,96)
    null=l._gf2_nullspace(mat)
    assert len(null)>=dt
    rng=random.Random(seed)
    need=(96-dt)//2
    for attempt in range(10):
        cols=[f.pack(row) for row in null]
        orth=[cols[i] for i in rng.sample(range(len(cols)),dt)]
        eq=[[xor([(r>>(16*i))&65535 for i in range(6)],a) for r in orth] for a in range(64)]
        span={}
        ps=[]
        for width,goal in ((4,10),(5,18),(6,need)):
            choices=[(a,b) for a in range(1,1<<width) for b in range(a+1,1<<width) if a^b>b]
            rng.shuffle(choices)
            for a,b in choices:
                if len(ps)>=goal:break
                B=l._span(eq[a]+eq[b])
                free=[i for i in range(16) if i not in B]
                for _ in range(4):
                    v=rng.randrange(1,1<<len(free))
                    s=sum(1<<free[i] for i in bits(v))
                    for j in sorted(B):
                        if (B[j][0]&s).bit_count()%2:s|=1<<j
                    t=span.copy()
                    if any(l._add(t,sum(s<<(16*i) for i in bits(x))) is not None for x in (a,b)):continue
                    span=t;ps.append((s,a,b));break
        if len(ps)==need:break
    else:raise ValueError('incomplete paired basis')
    B=np.array([np.outer(f.unpack(z,6),f.unpack(s,16)).ravel() for s,a,b in ps for z in (a,b)],'u1').T
    V=l._gf2_solve_mat(B,mat.T)
    expanded=[(s,a,b,f.pack(V[2*i])<<1,f.pack(V[2*i+1])<<1) for i,(s,a,b) in enumerate(ps)]
    f.matcheck(block,expanded)
    return [(xor(fan,s),a,b,F,G) for s,a,b,F,G in expanded]

def sparse_basis(X,shifts):
    # Adding x1 or x2 preserves closure of the second group. The first
    # coefficient block can then have rank 90 instead of 91.
    P=[1,2,4,3,5,7]
    Q=[8,6,10,12,14,15]
    basis=[1<<i for i in range(16)]
    Y=X.copy()
    for j,w in zip((2,4),shifts,strict=True):
        assert 0<=w<64
        for bit in bits(w):
            a=Q[bit]
            Y[:,j]^=X[:,a]
            basis[a]^=1<<j
    return Y,basis,P,Q

def priority66(X,fan,row):
    assert len(fan)==16 and not X[:,[9,11,13]].any()
    if row.get('flip7'):
        X=X.copy()
        X[:,6]^=X[:,7]
    Y,basis,P,Q=sparse_basis(X,row['shifts'])
    groups=[]
    for cols,seed,dt in zip((P,Q),row['seeds'],row['codim'],strict=True):
        if row.get('dt8'):
            from gl11_125 import staged_pairs_dt8
            pairs=staged_pairs_dt8(Y[:,cols],fan,seed,dt)
        else:
            pairs=staged_pairs(Y[:,cols],fan,seed,dt)
        groups.append(mapped(pairs,[basis[i] for i in cols]))
    return groups,[[3,5,7],[6,10,12,14,15]]


def remap(axes):
    """The columns of M map the internal low coordinate to the physical one.
    Reduce M to the identity with row XOR, giving a CX circuit for M^{-1}."""
    order=[xor(axes,i) for i in range(16)]
    assert sorted(order)==list(range(16)) and order[0]==0
    rows=[sum(((a>>j)&1)<<i for i,a in enumerate(axes)) for j in range(4)]
    ops=[]
    def add(i,j):
        rows[j]^=rows[i]
        ops.append(('CX',i,j))
    for j in range(4):
        if not (rows[j]>>j)&1:add(next(i for i in range(j+1,4) if (rows[i]>>j)&1),j)
        for i in range(4):
            if i!=j and (rows[i]>>j)&1:add(j,i)
    assert rows==[1,2,4,8]
    return np.r_[np.arange(1472).reshape(92,16)[:,order].ravel(),1472],ops

def balanced(X,fan,row):
    """Use one change of basis to obtain three rank-90 coefficient blocks."""
    assert len(fan)==20
    P,Q,R=f.G555
    Y=X.copy()
    basis=[1<<i for i in range(16)]
    for j,w in zip((1,2,4,8),row['shifts'],strict=True):
        assert 0<=w<32
        for bit in bits(w):
            a=R[bit]
            Y[:,j]^=X[:,a]
            basis[a]^=1<<j
    groups=[]
    for cols,seed in zip((P,Q,R),row['seeds'],strict=True):
        g=f.group(Y,cols,fan,10,seed)
        assert g['matrix_rank']==90 and len(g['pairs'])==45
        groups.append(mapped(g['pairs'],[basis[i] for i in cols]))
    omit=row['omit']
    assert 0<=omit<4
    return groups,[P[2:],Q[2:],[v for j,v in enumerate(R[:4]) if j!=omit]+[R[omit],15]]


def describe(words,row):
    x,y=ends(words,row['k'])
    if 'axes' in row:
        ix,_=remap(row['axes'])
        x,y=x[ix],y[ix]
    base,d=f.highset(x,y,True,())
    X,idx,fan=f.coeffs(x,y)
    if row['method']=='balanced_555':
        groups,lows=balanced(X,fan,row)
    elif row['method']=='priority_66':
        groups,lows=priority66(X,fan,row)
    elif row['method']=='sparse_66':
        groups,lows=disjoint(X,fan,row['seeds'])
    else:
        assert row['method']=='shear_555'
        groups,lows=rank20(X,fan,row['seeds'],row['shifts'],row['omit'])
    return base,d,groups,lows

def stages(base,groups,lows):
    # Emit each write as soon as its low controls are live. Verify the
    # projected high dimension before giving up one high wire per step.
    mask=(1<<92)-1
    free=[v&mask for v in base.values()]
    batches=[];ranks=[]
    rem=groups[-1]
    for j in (3,4,5):
        wait=sum(1<<t for t in lows[-1][j:])
        batches.append([p for p in rem if not (p[1]|p[2])&wait])
        rem=[p for p in rem if (p[1]|p[2])&wait]
        if j<5:ranks.append(len(c.span(free+[v for p in rem for v in p[3:]])))
    assert not rem
    return batches,ranks

def compile100(words,row):
    k=row['k']
    base,d,groups,lows=describe(words,row)
    batches,ranks=stages(base,groups,lows)
    assert ranks[0]<=91 and ranks[1]<=90
    pairs=sum(groups,[])
    mon=[f.tt(i) for i in range(16)]
    if row.get('flip7'):mon[7]^=mon[6]
    for v in (9,11,13) if row['method'] in ('sparse_66','priority_66') else ():
        # Check the corresponding pure low coefficients independently.
        assert not np.bitwise_xor.reduce(d[[i for i in range(16) if i&v==i]],axis=0).any()
        assert all(not ((c.anf(xor(mon,a)&
                                    xor(mon,b),4)>>v)&1)
                   for _,a,b,_,_ in pairs)
    T,step=c.extension(d,base.values(),pairs,92,4)
    q=base.copy();ev=[]
    rng=random.Random(22+k)
    mask=(1<<92)-1
    for w in range(46,125):
        for _ in range(500):
            a,b=[sum(1<<i for i in q if i<128 and rng.randrange(2)) for _ in range(2)]
            v=c.flin(a,q)&c.flin(b,q)
            if c.lift(v&mask,T,92)!=v:continue
            if c.solve(c.lookup(q,mask),v&mask) is None:
                q[w]=v;ev.append(('new',w,a,b,v));break
        else:raise ValueError('constrained decoder')
    def emit(block):
        B=c.lookup(q,mask)
        for s,a,b,F,G in block:
            u,v=c.solve(B,F),c.solve(B,G)
            assert u is not None and v is not None
            ev.append(('pair',s,a,b,u,v))
    for block,cols in zip(groups[:-1],lows[:-1],strict=True):
        build=c.low_group(cols,[125,126,127])
        ev.extend(build);emit(block);ev.extend(c.finish_low(build))
    build=c.low_group(lows[-1],[125,126,127,0,0])
    ev.extend(build[:3])
    for j,block in enumerate(batches):
        emit(block)
        if j==2:break
        want=[v for pending in batches[j+1:] for p in pending for v in p[3:]]
        free=[v&mask for v in base.values()]
        live=[v&mask for v in q.values()]
        phi=l._choose_phi_184(live,want,free,92)
        hit=[i for i,v in q.items() if (v&phi).bit_count()%2]
        t=hit[0];assert t>=46
        for i in hit[1:]:q[i]^=q[t];ev.append(('C',t,i))
        ev.append(l._measure_185(q,t,93))
        ev.append((*build[3+j][:-1],t))
    ev.extend(c.finish_low(build))
    ev.extend(l._terminal_185(base,q,93))
    out=[11+7*(i//6)+i%6 for i in range(30)]
    ops,st=c.compiler(5,4,d,out,base,ev,c.gauged(5),c.gauged(5),flip7=row.get('flip7',False))
    if 'axes' in row:
        _,cx=remap(row['axes'])
        ops=cx+ops+cx[::-1]
    assert st['hi']==79 and st['lo']==sum(map(len,lows)) and st['W']==len(pairs)
    return ops,dict(st,tail_functional=T,tail_step=step,late_writes=list(map(len,batches)),late_ranks=ranks)
