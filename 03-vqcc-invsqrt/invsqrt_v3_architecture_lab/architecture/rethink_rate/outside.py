"""Close the test through linear DIV1/DIV2 and the physical endpoint.
Reserve a 19 -> 20 bit in-place map. Measure everything around it.
"""
from rate import *
import whole as w
import virtual as vt
import reduced
from class_opt import one_product
from logic import factors
W=np.load(HERE/'W.npy').astype(np.int64)
def corr(p):
    return 2*p+3*W[(p>>6)+4096]
def nu(x):
    k,q,p=raw(x)
    p^=np.maximum(k-7,0)
    u=corr(p)
    y,r=main(q,u)
    return k,q,p,u,y,r
@lru_cache(None)
def classes(after):
    k,q,p,u,y,r=nu(np.arange(1,256,dtype=np.int64))
    if after:v=(y&33554431)+((q&7)<<25)+((r&3)<<28);n=30
    else:v=(p&524287)+((q&127)<<19);n=26
    hi=w.quadratic(v,n,(k>=8).astype(np.int64))
    eight=one_product([(v[:63]>>i)&1 for i in range(n)],(k[:63]==8).astype(int))[1]
    return hi,eight

def create(solution=None):
    c,p=vt.build(36);c.variant='root'
    sol=(solution or read(HERE/'trits.json'))['fit']
    old=w.classes,w.coeff,reduced.TAPS
    try:
        w.classes=classes
        w.coeff=dict(w.coeff,angles=[(1<<(28+i))+a for i,a in enumerate(sol['delta'])])
        reduced.TAPS={}
        f=w.saturate(c,p)
        at=len(c.ops)
        u=c.alloc(1)+p
        reg,close=w.top(c,u,f)
        undo_a=c.rev(c.ops[:at])
        undo_b=c.rev(c.ops[at:])
        ep=w.end(c,f,reg)
        close()
        ledger=c.summary()
    finally:w.classes,w.coeff,reduced.TAPS=old
    before,back=w.front(c)
    ledger=[('NORM_ROOT_CENTRE',22,36,c.toffolis_exp(before),c.toffolis_exp(back))]+ledger
    gates=(before+c.ops[:at],c.ops[at:]+undo_b,undo_a+back)
    priced=sum(c.toffolis_exp(g) for g in gates)
    assert priced==sum(z[3]+z[4]for z in ledger)
    return p,u,gates,dict(price=priced,ledger=ledger,phase=sol['charge'],limit=58000/36-priced-sol['charge'],ep=ep,
             scale_costs=[[len(factors(z)[1]) for z in classes(k)] for k in (False,True)])
def backward(u):
    # The intervals are almost disjoint. The two candidate preimages
    # at a boundary have opposite parity. A search on U alone is unique.
    t=np.arange(-4096,4096,dtype=np.int64)
    lo=(t<<7)+3*W
    u=np.where(u<lo[0],u+(1<<20),u)
    ix=np.searchsorted(lo,u,side='right')-1
    assert np.all(ix>=0)
    ix-=((u-lo[ix])&1)
    assert np.all(ix>=0) and np.all((u-lo[ix])<=126)
    assert not np.any((u-lo[ix])&1)
    return (ix-4096)*64+((u-lo[ix])>>1)
def replay(last,make_bridge=None,solution=None):
    p,u,gates,out=create(solution)
    bridge=make_bridge(p,u,gates) if make_bridge else None
    print(out,flush=True)
    model=solution or read(HERE/'trits.json')
    ph=model['fit']
    allp=np.arange(-262144,262144,dtype=np.int64)
    assert np.array_equal(backward(wrap(corr(allp),20)),allp)
    delta=ph['delta'];margin=1<<62
    hsh=hashlib.sha256()
    for x in batches(last):
        a,b,d=gates
        s=w.K.Sim(len(x),36,seed=3185+int(x[0]))
        s.set_word(w.X,x);init=s.q.copy()
        k,q,pp,uu,y,r=nu(x)
        s.run(a)
        assert np.array_equal(s.get_word(p,True),pp)
        assert not s.q[u[0]].any()
        if bridge:
            bridge.forward(s)
            assert np.array_equal(s.get_word(u,True),uu)
        else:s.set_word(u,uu)
        mid=s.q.copy()
        s.run(b)
        assert np.array_equal(mid,s.q)
        if bridge:
            bridge.reverse(s)
            assert np.array_equal(s.get_word(p,True),pp)
        else:
            pre=backward(s.get_word(u,True))
            s.set_word(u,0);s.set_word(p,pre)
        s.run(d)
        assert np.array_equal(s.q,init)
        word=pairroute.observable(y,k)
        hsh.update(word.astype('<i8').tobytes())
        e=(word.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)
        for i,v in enumerate(delta):e+=(((word>>i)&1)*v).astype(np.uint64)
        true=s.ang+(s.sign.astype(np.uint64)<<63)
        assert np.array_equal(true,e)
        ref,tol=reference(x)
        slack=tol-np.abs((true-ref).view(np.int64))
        assert np.all(slack>0)
        if int(slack.min())<margin:margin=int(slack.min());which=int(x[slack.argmin()])
    if last==N:
        assert margin==ph['min_slack'] and which==ph['worst_x']
        assert hsh.hexdigest()==model['phase_word_sha256']
    out.update(checked=last,one_measurement_history=True,margin=margin,worst=which,phase_failures=0,data_failures=0,
       phase_word_sha256=hsh.hexdigest(),map='numerical three-unit correction, both directions')
    if bridge and hasattr(bridge,'price'):
        out.update(map='two numerical operations: residual E and overlapping transfer',width=bridge.m,
                   kernel=bridge.price,available=out['limit']-bridge.price)
    return out
if __name__=='__main__':
    quick='--quick' in sys.argv
    out=replay(8192 if quick else N)
    save('quick.json' if quick else 'outer.json',out)
