"""Emit both halves around the new coordinate. The grid is a numerical
interface, not a phase oracle or a gate of zero cost. Never emit a joined KMB
without implementing this interface reversibly.
"""
from coarse import *
import close as C
import bm,reduced,late
X=list(range(22));G=X[:15]
# The forward normalization leaves the k=9 product on wire 26. Coarse
# grids consume it directly as the scale tag in the low quotient digit.
P=[26]+G+[27,28,29]
def settings(drop,low,shifted=False):
    if shifted:
        assert (drop,low)==(2,2)
        return read(ROOT/'mid.json')
    return read(ROOT/('phase3.json' if not drop else f'phase3_{drop}_{low}.json'))
def features(x,drop,low,shifted=False):
    k,q,d,g=normalized(x)
    if shifted:
        from mid import midpoint
        p=4*midpoint(g,d)+2
    else:p=coarse(drop,low)(x,k,q,d,g)
    u,y,r,_=route(p,k,q)
    return k,q,p,u,y,r
def classify(drop,low,shifted):
    @lru_cache(None)
    def polynomials():
        k,q,p,u,y,r=features(np.arange(1,64,dtype=np.int64),drop,low,shifted)
        v=(y&33554431)+((q&7)<<25)+((r&3)<<28)
        pol=C.one_product([(v>>j)&1 for j in range(30)],(k==8).astype(int))[1]
        assert len(C.factors(pol)[1])<=1
        return None,pol
    return polynomials

def exterior(drop=0,low=0,borrow=True,shifted=False):
    ph=settings(drop,low,shifted)
    c=C.Tape(36);c.variant='root'
    c.tag('FOLD_K');assert c.alloc(8)==list(range(22,30))
    old=(C.numeric,C.coeff,C.classes,bm.row,reduced.prefix,reduced.TAPS)
    C.classes.cache_clear()
    try:
        reduced.TAPS={}
        C.numeric=lambda x:features(x,drop,low,shifted)
        C.coeff=dict(C.coeff,angles=[(1<<(28+i))+a for i,a in enumerate(ph['delta'])])
        if drop==0:
            c.tags.clear()
            U=C.seed(c,P)
        else:
            C.classes=classify(drop,low,shifted)
            a,b,l,h=C.F
            if low&1:c.x(P[0])
            c.xor(a,h,P[0],C.ONE if low&1 else None)
            c.cx(h,b);c.cx(h,l);c.x(h)
            U=[h]+P
            if drop==2 and borrow:
                # The fourth reverse workspace is still zero through
                # all rows down to the one at t=3. Insert the digit at t=2.
                def row(c,s,src,tgt,*args,**kw):
                    t=U.index(tgt[0])
                    if t==2 and low&2:c.x(P[1])
                    if t>=3:kw['extra']=(P[1],)
                    old[3](c,s,src,tgt,*args,**kw)
                bm.row=row
                if borrow!='rows':reduced.prefix=late.prefix
            elif drop==2 and low&2:c.x(P[1])
        reg,finish=C.W.top(c,U,C.V,C.F[:3],C.coeff)
        undo=c.rev(c.ops)
        ep=C.end(c,reg);finish()
        ledger=c.summary()
    finally:
        C.numeric,C.coeff,C.classes,bm.row,reduced.prefix,reduced.TAPS=old
        C.classes.cache_clear()
    c.ops.extend(undo)
    norm,back=C.W.front(c)
    if drop:back.insert(0,('ANDE',22,25,26))
    else:norm.append(('ANDE',22,25,26))
    ledger=[('NORM_ROOT_CENTRE',22,36,c.toffolis_exp(norm),c.toffolis_exp(back))]+ledger
    price=sum(u+v for _,_,_,u,v in ledger)
    assert c.toffolis_exp(norm+ c.ops+back)==price and c.peak==36
    return c,norm,back,dict(cost=price,angles=ph['charge'],limit=58000/36-price-ph['charge'],
                 ledger=ledger,endpoint=ep,free_digit=drop==2 and bool(borrow),
                 delayed_head=drop==2 and borrow is True,shifted=shifted)

def hybrid(x,ext,drop,low,seed=1771,reverse=None,bridge=None):
    c,norm,back,report=ext
    ph=settings(drop,low,report['shifted'])
    sim=C.K.Sim(len(x),36,seed=seed);sim.set_word(X,x)
    start=sim.q.copy()
    sim.run(norm)
    k,q,d,g=normalized(x)
    assert np.array_equal(sim.get_word(G,True),g)
    assert np.array_equal(sim.get_word(C.V),q-128)
    assert np.array_equal(sim.get_word(C.F),k)
    assert np.array_equal(sim.get_word(range(26,36)),(k==9) if drop else np.zeros_like(k))
    if bridge:
        p=bridge.forward(sim,d,g)
    else:
        assert not report['shifted']
        p=grid_direct(g,d,3,drop=drop)
    # The only non-gate operations. Replace the centered integer by the
    # NEW quotient and later recover it, preserving every spectator.
    if bridge and hasattr(bridge,'routing'):
        sim.run(bridge.routing)
        assert np.array_equal(sim.get_word(P[drop:],True),p)
    else:
        sim.set_word(G,0)
        sim.set_word(P[drop:],p)
    assert not sim.q[30:].any()
    if drop==2:assert not sim.q[P[1]].any()
    middle=sim.q.copy()
    sim.run(c.ops)
    assert np.array_equal(sim.q,middle),np.sum(sim.q!=middle,axis=1)
    code=sim.get_word(P[drop:],True)
    if bridge and hasattr(bridge,'routing'):sim.run(bridge.routing[::-1])
    else:sim.set_word(P[drop:],0)
    if bridge:bridge.backward(sim,d,code)
    else:
        g2=reverse(code,d,drop) if reverse else g
        sim.set_word(G,g2)
    assert np.array_equal(sim.get_word(G,True),g)
    sim.run(back)
    assert np.array_equal(sim.q,start),np.sum(sim.q!=start,axis=1)
    u,y,r,w=route((p<<drop)+low,k,q)
    expected=(w.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)
    for i,di in enumerate(ph['delta']):
        expected+=(((w>>i)&1)*di).astype(np.uint64)
    diff=(sim.ang+(sim.sign.astype(np.uint64)<<63)-expected).view(np.int64)
    bad=np.flatnonzero(diff)
    assert not len(bad),[(int(x[i]),int(diff[i])) for i in bad[:6]]
    return expected,w
if __name__=='__main__':
    runs={}
    for drop,low,borrow in [(0,0,False),(1,1,False),(2,2,False),(2,2,'rows'),(2,2,True)]:
        ext=exterior(drop,low,borrow)
        print(drop,low,borrow,ext[-1],flush=True)
        x=np.arange(1,8193,dtype=np.int64)
        x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
        hybrid(x,ext,drop,low)
        runs[f'{drop}_{low}_{borrow}']=ext[-1]
    save('outside.json',runs)
