# SPDX-License-Identifier: Apache-2.0
"""Fold the first five MAIN decisions into a divisor-dependent centering subtract."""
from lower import *
from model import div
from fold import bins

def prefix(m):
    # q in [2^m,2^(m+1)). Every possible y belongs to one or two consecutive bins.
    # A bin is 2^22 final phase-word units. Its top half is identified by y[21].
    d,l,h=bins(m)
    t=21-m
    least=np.maximum(8,((1<<27)+l)//(d<<(t+1)))
    most=np.minimum(15,((1<<27)+h)//(d<<(t+1)))
    assert np.all((most>=least)&(most<=least+1))
    multi=(least!=most)
    threshold=((least+1)*d)<<(t+1)
    assert np.all(np.abs(((1<<27)+l-threshold)[multi]) < (d<<t)[multi])
    assert np.all(np.abs(((1<<27)+h-threshold)[multi]) < (d<<t)[multi])
    return least-8,multi

def e_sop(values):
    """Integer cover of true intervals by aligned binary subcubes."""
    n=len(values)
    L=n.bit_length()-1
    assert n==1<<L
    best=None
    for flip in (0,1):
        active=set(i for i,v in enumerate(values) if int(v)^flip)
        chosen=[]
        while active:
            seed=min(active)
            a=set([seed])
            flags=(1<<L)-1
            for k in range(L):
                b={i^(1<<k) for i in a}
                if b<=active:
                    a.update(b)
                    flags^=1<<k
            chosen.append((flags,seed&flags))
            active-=a
        cand=(sum(max(1,(mask.bit_count()-1)**2) for mask,v in chosen),flip,chosen)
        if best is None or cand<best:best=cand
    return best[1:]

def toggle(c,t,ctrl,values,extra=()):
    flip,terms=e_sop(values)
    if flip:terms=[(0,0)]+terms
    for mask,a in terms:
        w=[x for i,x in enumerate(ctrl) if mask>>i&1]
        z=[x for i,x in enumerate(ctrl) if mask>>i&1 and not (a>>i&1)]
        neg(c,z)
        con=w+list(extra)
        mcx(c,con,t,sorted(set(range(c.next))-set(con)-{t}-set(c.free)))
        neg(c,z)

def folded(c,v,U):
    c.tag('FOLD')
    m=len(v)
    F=U+c.alloc(24-len(U))
    for w in F[len(U):]:c.cx(U[-1],w)
    t=21-m
    lo,multi=prefix(m)
    D=[ONE]+v+[ONE]
    # R0 = N - (25 + sum_i (2 b_i - 1)2^i) d 2^t  mod 2^24.
    # If two bins meet in this root interval the centered R0 is strictly inside (-D,D).
    for i in (0,3,4):
        fadd(c,None,D,F[t+i:])
    q=c.alloc(1)[0]
    for i in (2,1,0):
        ctrl=1^((lo>>i)&1)
        toggle(c,q,v,ctrl)
        fadd(c,q,D,F[t+i:])
        toggle(c,q,v,ctrl)
    # Choose the true adjacent bin. In the two-bin case the add flips the sign.
    # In a one-bin interval the correction always adds D.
    c.x(q)
    c.x(F[-1])
    toggle(c,q,v,multi,[F[-1]])
    c.x(F[-1])
    fadd(c,q,D,F[t:])
    toggle(c,q,v,multi,[F[-1]])
    c.x(q)
    c.free_([q])
    return F

def mainstage(c,v,U):
    F=folded(c,v,U)
    m=len(v)
    c.tag('MAIN')
    Y,rem=divide(c,F,v,20-m,m,2,keep=True)
    # divide returns the leading sign without complementing it.
    c.x(Y[-1])
    return Y,rem

def test_main(m):
    import model
    c=circuit(m)
    c.alloc(4)
    v=list(range(22-m,22))
    U=list(range(22-m))+c.alloc(5)
    Y,rem=mainstage(c,v,U)
    print(m,c.peak,c.live,report(c),len(c.ops))
    x=np.r_[np.arange(1,1111),np.random.default_rng(m).integers(1,3133453,4412)]
    k,n,d,a=model.domain(x,m)
    u=np.minimum((1<<(26-m))-1,np.rint((1<<27)*((d<<(9-m))/np.sqrt(n)-1)).astype(np.int64))
    y,r=div((1<<27)+u,d,m,25-m,m)
    sim=K.Sim(len(x),c.peak,seed=m)
    sim.set_word(v,d>>1)
    sim.set_word(U,u)
    initial=sim.q.copy()
    sim.run(c.ops)
    lo,multi=prefix(m)
    ix=(d>>1)&((1<<m)-1)
    z=sim.get_word(Y)
    got=z+((8+lo[ix]+multi[ix]*(1-(z>>21)))<<22)
    bad=np.flatnonzero(got!=y)
    print('bad',len(bad),'free dirty',int(sim.q[c.free].sum()))
    assert not len(bad),list(zip(x[bad[:6]],got[bad[:6]],y[bad[:6]]))
    assert not sim.q[c.free].any()
    sim.run(K.Circ.mirror_blocks(c.ops,c.blocks))
    assert np.array_equal(initial,sim.q) and not sim.sign.any()

if __name__=='__main__':
    test_main(6);test_main(5)
