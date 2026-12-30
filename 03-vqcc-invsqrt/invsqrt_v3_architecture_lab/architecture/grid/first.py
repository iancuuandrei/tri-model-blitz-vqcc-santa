"""Compile the first signed digit on the physical Q36 interface.
A step source does not fit beside the input. Stream disjoint chunks or
exploit the common high part and the small sign-dependent difference.
"""
from shell_gate import *
import mid,forest
def first(kind='step',chunk=4):
    c=C.Tape(36);c.variant='root'
    c.alloc(5)
    c.tag('INITIAL')
    shifted=kind=='shift'
    c.flip(G)
    if not shifted:C.W.plus_one(c,G)
    flag=c.alloc()[0];c.cx(G[-1],flag)
    c.tag('STEP17')
    v=np.arange(128,dtype=np.int64)
    d=257+2*v
    pos=-threshold(1<<17,d,3);neg=threshold(-(1<<17),d,3)
    if shifted:pos=-mid.theta(1<<17,d)-1;neg=mid.theta(-(1<<17),d)+1
    def frame():
        for w in G:c.xor(w,flag,C.ONE)
    frame()
    if kind in ('tri','tri2','tri3','tri2m','tri2x','forest','shift'):
        # ceil(q(q+1)/4) = 64q - sum of pairwise XORs in
        # columns i+j-2>=0. The (0,1) term has weight 1/2.
        center=(v+128)*(v+129)
        center=(center+2)//4
        c.tag('TRIANGULAR')
        if kind in ('forest','shift'):forest.add(c)
        else:
            C.plus(c,C.V+[C.ONE],G[6:])
            c.flip(G)
            for i in range(7):
                pivot=C.V[i]
                start=max(2-i,i+1)
                high=C.V[start:]
                for w in high:c.cx(pivot,w)
                c.x(pivot)
                C.plus(c,high+[pivot],G[i+start-2:])
                c.x(pivot)
                for w in high:c.cx(pivot,w)
            c.flip(G)
        frame()
        c.tag('TAIL')
        tail=np.r_[center-pos,neg-center]
        if kind!='tri':
            C.plus(c,C.V[2:],G)
            tail=tail-np.tile(v>>2,2)
            size=2 if kind=='tri3' else 3
            lower=tail.reshape(2,1<<size,-1).min(axis=(0,2))
            if shifted:lower=np.array([11,11,11,11,11,11,13,15],dtype=np.int64)
            if shifted:
                # 11,11,11,11,11,11,13,15 from just two prefix products.
                a=c.and_compute(C.V[5],C.V[6])
                m=c.and_compute(a,C.V[4])
                c.xor(m,C.ONE,a)
                C.plus(c,[C.ONE,m,a,C.ONE],G)
                c.xor(m,C.ONE,a)
                c.and_erase(a,C.V[4],m)
                c.and_erase(C.V[5],C.V[6],a)
            else:C.W.add_unsigned(c,C.V[-size:],G,lower,4)
            tail=tail-np.tile(lower[v>>(7-size)],2)
        if kind in ('tri2m','tri2x','forest','shift'):
            # Measured lookup. Both directions use independent HMR
            # results and the same two-variable table expansion.
            ws=c.alloc(2)
            assert tail.min()==0 and tail.max()==3
            def vector(release):
                if kind!='tri2m':
                    from vector import vector as v3
                    v3(c,C.V+[flag],ws,tail,release)
                else:C.W.xag(c,C.V+[flag],ws,tail,release=release,lo=2)
            at=len(c.ops)
            vector(False)
            start=len(c.ops);C.plus(c,ws,G)
            undo=c.rev(c.ops[start:])
            vector(True)
            def reverse():
                vector(False);c.ops.extend(undo);vector(True)
            c.install(at,reverse)
            c.free_(ws)
        else:C.W.add_unsigned(c,C.V+[flag],G,tail,chunk)
        return c,flag
    elif kind=='step':
        C.W.add_unsigned(c,C.V+[flag],G,np.r_[pos,neg],chunk)
    elif kind=='split':
        C.W.add_unsigned(c,C.V,G,pos,chunk)
        C.W.add_unsigned(c,C.V+[flag],G,np.r_[d*0,neg-pos],chunk)
    elif kind=='linear':
        # The monotone part in q is injected from existing wires. The
        # remaining transfer contains the unsigned quadratic part.
        C.plus(c,C.V,G[6:])
        C.W.add_unsigned(c,C.V,G,pos-(v<<6),chunk)
        C.W.add_unsigned(c,C.V+[flag],G,np.r_[d*0,neg-pos],chunk)
    else:raise KeyError(kind)
    frame()
    return c,flag
def check(c,flag,x,shifted=False):
    k,q,d,g=normalized(x)
    sim=C.K.Sim(len(x),36,seed=9021)
    sim.set_word(G,g);sim.set_word(C.V,q-128);sim.set_word(C.F,k);sim.set_word([26],k==9)
    start=sim.q.copy()
    p=~g if shifted else -g
    pn=np.where(p>=0,1<<17,-(1<<17))
    expect=(mid.theta(pn,d) if shifted else threshold(pn,d))-g
    sim.run(c.ops)
    assert np.array_equal(sim.get_word(G,True),expect)
    assert np.array_equal(sim.q[flag],p<0)
    assert not sim.q[c.free].any()
    assert np.array_equal(sim.q[15:27],start[15:27])
    sim.run(c.rev(c.ops))
    assert np.array_equal(sim.q,start) and not sim.sign.any() and not sim.ang.any()
def run():
    data=[]
    for kind in ('step','split','linear','tri','tri2','tri3','tri2m','tri2x','forest','shift'):
        for chunk in ((2,) if kind in ('tri2','tri2m','tri2x','forest','shift') else (3,) if kind=='tri3' else (3,4,5,6)):
            c,flag=first(kind,chunk)
            fw=c.toffolis_exp();rv=c.toffolis_exp(c.rev(c.ops))
            data.append(dict(method=kind,chunk=chunk,forward=fw,reverse=rv,combined=fw+rv,
                         peak=c.peak,ledger=c.summary(),instructions=len(c.ops)+len(c.rev(c.ops))))
            print(kind,chunk,fw,rv,fw+rv,flush=True)
    opt=min(data,key=lambda d:d['combined'])
    c,flag=first(opt['method'],opt['chunk'])
    x=np.arange(1,16385,dtype=np.int64);x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
    check(c,flag,x,opt['method']=='shift')
    doc=dict(attempts=data,best=opt,checked=len(x),failures=0)
    save('first.json',doc)
if __name__=='__main__':run()
