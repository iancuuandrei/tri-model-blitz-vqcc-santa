# SPDX-License-Identifier: Apache-2.0
"""A non-restoring inverse-series correction implemented entirely on the DIV2 digits."""
from lower import *
from pack import packed_sum
from series import series,ho

def erase_fraction(c,sig,terms,wire):
    """The numerator is even at the last decision. Sum of parities mod four.
    A low bit is linear and its carry is a quadratic expression. Factor it over GF(2)."""
    linear=0
    pairs=set()
    one=terms.get(0,0)%4
    first=0
    second=0
    for mask,coef in terms.items():
        if not mask:continue
        if coef&2:second^=mask
        if coef&1:
            if one&1:second^=mask
            second^=first&mask
            for i in range(first.bit_length()):
                if first>>i&1:
                    for j in range(mask.bit_length()):
                        if mask>>j&1 and i!=j:pairs.symmetric_difference_update([(min(i,j),max(i,j))])
            first^=mask
    def clear(t,lin,k):
        if k:c.x(t)
        for i in range(lin.bit_length()):
            if lin>>i&1:c.cx(sig[i],t)
        c.free_([t])
    clear(wire[0],first,one&1)
    if len(wire)==1:return
    assert len(wire)==2
    t=wire[1]
    while pairs:
        u,v=min(pairs)
        a=[u]+sorted(i+j-v for i,j in pairs if v in (i,j) and u not in (i,j))
        b=[v]+sorted(i+j-u for i,j in pairs if u in (i,j) and v not in (i,j))
        for i in a:
            for j in b:
                if i==j:second^=1<<i
                else:pairs.symmetric_difference_update([(min(i,j),max(i,j))])
        for r in (a,b):
            for i in r[1:]:c.cx(sig[i],sig[r[0]])
        c.ccx(sig[u],sig[v],t)
        for r in (b,a):
            for i in r[1:]:c.cx(sig[i],sig[r[0]])
    clear(t,second,one&2)

def correct(c,m,P,guard=1,mode=.75):
    """Solve 2P+1 = U-H(U), where H(U) is the inverse series of the wanted correction.
    Decisions become the result in place. One extension bit bounds the signed remainder."""
    c.tag('HO')
    t={p:d for p,d in series(m,guard,mode)}
    W=27-m
    assert len(P)==W-1
    R=c.alloc(guard+1)+P+c.alloc(1)
    c.x(R[guard])
    c.cx(P[-1],R[-1])
    sig={}
    terms=defaultdict(int)
    for p in reversed(range(W-1)):
        j=p+guard
        s=sig[p]=R[j+2]
        c.cx(R[j],R[j+1])
        c.x(R[j+1]);c.cx(s,R[j+1]);c.x(R[j])
        if p in t:
            packed_sum(c,sig,R[:j+2],t[p])
            for mask,n in t[p].items():terms[mask]+=n
    erase_fraction(c,sig,terms,R[:guard+1])
    out=R[guard+1:]
    neg(c,out[:-1])
    return out

def test(m,cap=None):
    c=circuit(m,cap)
    c.alloc(4)
    P=list(range(22-m))+c.alloc(4)
    assert len(P)==26-m
    R=correct(c,m,P)
    print(m,'peak',c.peak,'in_use',c.live,'ops',len(c.ops),report(c))
    val=np.random.default_rng(m).integers(-(1<<(25-m)),518207 if m==6 else 1024502,2000)
    sim=K.Sim(len(val),c.peak,seed=m)
    sim.q[:c.live-1]=np.random.default_rng(42).integers(0,2,(c.live-1,len(val)))
    sim.set_word(P,val)
    initial=sim.q.copy()
    sim.run(c.ops)
    out=sim.get_word(R,True)
    y=ho(val,m,1,.75)
    bad=np.flatnonzero(out!=y)
    print('bad',len(bad),'free dirty',int(sim.q[c.free].sum()))
    assert not len(bad),list(zip(val[bad[:6]],out[bad[:6]],y[bad[:6]]))
    assert not sim.q[c.free].any()
    sim.run(K.Circ.mirror_blocks(c.ops,c.blocks))
    assert np.array_equal(initial,sim.q) and not sim.sign.any()

if __name__=='__main__':
    test(6);test(5)
